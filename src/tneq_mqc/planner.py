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
    transpose_output: bool


def plan_chain(equation: str, arrays: list[np.ndarray]) -> ChainPlan | None:
    """Follow a single open matrix path, independent of input and output order.

    Each index is a vertex and each matrix an edge. Only the requested open
    indices may have degree one. Anything else stays on the general einsum path.
    """
    if len(arrays) < 3:
        return None
    lhs, arrow, out = equation.replace(" ", "").partition("->")
    terms = lhs.split(",")
    if not arrow or len(out) != 2 or out[0] == out[1] or len(terms) != len(arrays):
        return None

    incident = defaultdict(list)
    for i, (term, matrix) in enumerate(zip(terms, arrays)):
        if len(term) != 2 or term[0] == term[1] or matrix.ndim != 2 or not matrix.size:
            return None
        for axis, label in enumerate(term):
            incident[label].append((i, axis))

    if any(len(incident[label]) != 1 for label in out):
        return None
    if any(len(edges) != 2 for label, edges in incident.items() if label not in out):
        return None

    # Prefer the original row-to-column direction even when TNEQ sorts the
    # output axes in reverse. This preserves the calibrated physical layout.
    start, end = out
    if incident[start][0][1] == 1 and incident[end][0][1] == 0:
        start, end = end, start

    ordered = []
    previous = None
    label = start
    while label != end:
        edges = incident[label]
        i, axis = edges[-1] if edges[0][0] == previous else edges[0]
        matrix = arrays[i] if axis == 0 else arrays[i].T
        if ordered and ordered[-1].shape[1] != matrix.shape[0]:
            return None  # Broadcast bonds require the general lowering.
        ordered.append(matrix)
        previous, label = i, terms[i][1 - axis]

    if len(ordered) != len(arrays):
        return None  # A disconnected cycle also satisfies the degree test.
    return ChainPlan(ordered, start != out[0])
