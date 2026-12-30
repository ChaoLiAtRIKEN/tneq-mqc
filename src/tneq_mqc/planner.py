"""Binary einsum lowering and deterministic mode allocation."""

import itertools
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


def simple_chain(equation, arrays):
    """Recognize consecutive rank-two products without traces or hyperedges."""
    terms, arrow, out = equation.replace(" ", "").partition("->")
    terms = terms.split(",")
    if not arrow or len(terms) != len(arrays) or len(terms) < 3:
        return False
    if any(len(term) != 2 or a.ndim != 2 for term, a in zip(terms, arrays)):
        return False
    links = terms[0][0] + "".join(t[1] for t in terms)
    return (
        len(set(links)) == len(links)
        and out == links[0] + links[-1]
        and all(t == links[i : i + 2] for i, t in enumerate(terms))
        and all(a.shape[1] == b.shape[0] for a, b in itertools.pairwise(arrays))
    )
