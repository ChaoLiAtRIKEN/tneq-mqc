"""Binary einsum lowering and deterministic mode allocation."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod

import numpy as np
import opt_einsum as oe


def tile_widths(shape: tuple[int, int, int], limit: int) -> tuple[int, int, int]:
    """Split all three dimensions, redistributing space left by thin axes."""
    if not 3 <= limit <= 100:
        raise ValueError("mode limit must be between 3 and 100")
    sizes = list(shape)
    for remaining, axis in zip((3, 2, 1), sorted(range(3), key=shape.__getitem__)):
        sizes[axis] = min(shape[axis], limit // remaining)
        limit -= sizes[axis]
    return tuple(sizes)


@dataclass(frozen=True)
class BinaryPlan:
    batch: str
    left: str
    contracted: str
    right: str
    output: str
    dimensions: dict[str, int]

    def shape(self, labels):
        return tuple(self.dimensions[i] for i in labels)

    def restore(self, result):
        order = self.batch + self.left + self.right
        return result.reshape(self.shape(order)).transpose([order.index(i) for i in self.output])


def lower_binary(equation: str, a: np.ndarray, b: np.ndarray):
    """Input equation already has explicit output, ellipses expanded by opt_einsum."""
    terms, out = equation.split("->")
    first, second = terms.split(",")
    dims = {}
    for term, array in ((first, a), (second, b)):
        local = {}
        for key, width in zip(term, array.shape, strict=True):
            if key in local and local[key] != width:
                raise ValueError("diagonal dimensions must agree")
            local[key] = width
            dims[key] = np.broadcast_shapes((dims.get(key, 1),), (width,))[0]
    batch = "".join(k for k in out if k in first and k in second)
    left = "".join(k for k in out if k not in second)
    right = "".join(k for k in out if k not in first)
    shared = "".join(k for k in dict.fromkeys(first) if k in second and k not in out)
    plan = BinaryPlan(batch, left, shared, right, out, dims)

    def arrange(term, array, rows, cols):
        labels = batch + rows + cols
        if term != labels:
            if len(set(term)) == len(term) == len(labels):
                array = array.transpose([term.index(k) for k in labels])
            else:
                # Trace, diagonal and one-sided sums are local to a single operand.
                array = oe.contract(f"{term}->{labels}", array, optimize=False)
        array = np.broadcast_to(array, plan.shape(labels))
        return array.reshape(*plan.shape(batch), prod(plan.shape(rows)), prod(plan.shape(cols)))

    return plan, arrange(first, a, left, shared), arrange(second, b, shared, right)


def steps(equation, arrays):
    """Use shape-only path search. Execution always goes through the engine."""
    _, path = oe.contract_path(equation, *arrays, optimize="greedy", einsum_call=True)
    return [(slots, expr) for slots, _, expr, _, _ in path]


@dataclass(frozen=True)
class ChainPlan:
    matrices: list[np.ndarray]
    output_axes: tuple[int, ...]


def plan_chain(equation: str, arrays: list[np.ndarray]) -> ChainPlan | None:
    """Follow an open matrix path after isolating any retained batch axes."""
    if len(arrays) < 3 or "->" not in equation:
        return None
    if "..." in equation:
        lhs, out, _ = oe.parser.parse_einsum_input((equation, *arrays))
    else:
        lhs, out = equation.replace(" ", "").split("->")
    terms = lhs.split(",")
    if len(terms) != len(arrays) or len(out) < 2 or len(set(out)) != len(out):
        return None
    if not set(out).issubset(lhs.replace(",", "")):
        return None  # Let the general parser reject nonexistent output symbols.
    if any(len(t) != a.ndim or len(set(t)) != len(t) or not a.size for t, a in zip(terms, arrays)):
        return None

    # TNEQ retains shared batch labels in the output. A label supplied by just
    # one operand can also be a batch axis when all operands use leading batches.
    batch = "".join(k for k in out if lhs.count(k) > 1)
    if len(out) - len(batch) > 2:
        batch = out[:-2]
        if any(t[:-2] != "".join(k for k in batch if k in t) for t in terms):
            return None
    endpoints = "".join(k for k in out if k not in batch)
    if len(endpoints) != 2:
        return None
    if batch:
        normalized = []
        for i, (term, array) in enumerate(zip(terms, arrays)):
            edge = "".join(k for k in term if k not in batch)
            if len(edge) != 2:
                return None
            # Align batch labels by name, inserting singleton axes for absent
            # labels. Keep broadcast dimensions as views until dispatch.
            order = "".join(k for k in batch if k in term) + edge
            aligned = array.transpose([term.index(k) for k in order])
            missing = tuple(j for j, k in enumerate(batch) if k not in term)
            normalized.append(np.expand_dims(aligned, missing) if missing else aligned)
            terms[i] = edge
        arrays = normalized

    incident = defaultdict(list)
    for i, term in enumerate(terms):
        if len(term) != 2:
            return None
        for axis, label in enumerate(term):
            incident[label].append((i, axis))

    if any(len(incident[label]) != 1 for label in endpoints):
        return None
    if any(len(edges) != 2 for label, edges in incident.items() if label not in endpoints):
        return None

    # Prefer the original row-to-column direction even when TNEQ sorts the
    # output axes in reverse. This preserves the calibrated physical layout.
    start, end = endpoints
    if incident[start][0][1] == 1 and incident[end][0][1] == 0:
        start, end = end, start

    ordered = []
    previous = None
    label = start
    while label != end:
        edges = incident[label]
        i, axis = edges[-1] if edges[0][0] == previous else edges[0]
        matrix = arrays[i] if axis == 0 else arrays[i].swapaxes(-1, -2)
        if ordered and ordered[-1].shape[-1] != matrix.shape[-2]:
            return None  # Broadcast bonds require the general lowering.
        ordered.append(matrix)
        previous, label = i, terms[i][1 - axis]

    if len(ordered) != len(arrays):
        return None  # A disconnected cycle also satisfies the degree test.
    order = batch + start + end
    return ChainPlan(ordered, tuple(order.index(k) for k in out))
