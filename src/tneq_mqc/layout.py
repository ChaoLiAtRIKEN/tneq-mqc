"""MQC3 graph layouts for dense, already scaled CZ banks."""

from collections.abc import Sequence
from itertools import pairwise
from math import pi

import numpy as np
from mqc3.circuit import CircuitRepr
from mqc3.circuit.ops import intrinsic
from mqc3.circuit.state import HardwareConstrainedSqueezedState
from mqc3.graph import GraphRepr, ops
from mqc3.graph.convert import BeamSearchConverter, BeamSearchConvertSettings

_HEIGHT = 101
_MAX_MODES = 100


def _validate(banks: Sequence[np.ndarray]) -> int:
    if len(banks) < 2:
        raise ValueError("a product needs at least two matrices")
    modes = 0
    for bank in banks:
        if bank.ndim != 2 or min(bank.shape) < 1 or bank.dtype.kind not in "biuf":
            raise ValueError("expected nonempty real matrices")
        if not np.isfinite(bank).all():
            raise ValueError("nonfinite optical input")
        modes += bank.shape[0]
    if any(a.shape[1] != b.shape[0] for a, b in pairwise(banks)):
        raise ValueError("incompatible matrix dimensions")
    modes += banks[-1].shape[1]
    if modes > _MAX_MODES:
        raise ValueError(f"need {modes} modes (maximum {_MAX_MODES})")
    return modes


def _place(graph: GraphRepr, banks: Sequence[np.ndarray], top: int = 0, start: int = 0) -> None:
    """Cross horizontal references and second-bank outputs with vertical hidden modes."""
    first, second = banks[:2]
    m, k = first.shape
    n = second.shape[1]
    put = graph.place_operation
    split = top + m + 2  # Row of the first hidden rotation.
    turn = k + 2  # Column of the reference readouts.

    for i in range(m):
        h = top + i + 2
        put(ops.Initialization((h, 0), -pi / 2, (-1, start + i)))
        put(ops.PhaseRotation((h, 1), pi / 2, swap=False))
        put(ops.Measurement((h, turn), pi / 2))

    for j in range(k):
        w = j + 2
        put(ops.Initialization((top, w), -pi / 2, (start + m + j, -1)))
        put(ops.PhaseRotation((top + 1, w), pi / 2, swap=False))
        for i in range(m):
            put(ops.ControlledZ((top + i + 2, w), float(first[i, j]), swap=False))
        put(ops.PhaseRotation((split, w), -pi / 2, swap=False))
        for i in range(n):
            put(ops.ControlledZ((split + 1 + i, w), float(second[j, i]), swap=False))
        put(ops.Measurement((split + 1 + n, w), pi / 2))

    for i in range(n):
        h = split + 1 + i
        put(ops.Initialization((h, 0), -pi / 2, (-1, start + m + k + i)))
        put(ops.PhaseRotation((h, 1), pi / 2, swap=False))
        if len(banks) == 2:
            put(ops.Measurement((h, turn), 0.0))
        else:
            put(ops.PhaseRotation((h, turn), -pi / 2, swap=False))
            put(ops.Measurement((h, turn + 1 + banks[2].shape[1]), pi / 2))

    # Continue the next vertical bank to the right of the reference readouts.
    if len(banks) >= 3:
        for j in range(banks[2].shape[1]):
            w = turn + 1 + j
            put(ops.Initialization((split - 1, w), -pi / 2, (start + m + k + n + j, -1)))
            put(ops.PhaseRotation((split, w), pi / 2, swap=False))
            for i in range(n):
                put(ops.ControlledZ((split + 1 + i, w), float(banks[2][i, j]), swap=False))
            if len(banks) == 3:
                put(ops.Measurement((split + 1 + n, w), 0.0))
            else:
                put(ops.PhaseRotation((split + 1 + n, w), -pi / 2, swap=False))
                put(ops.Measurement((split + 2 + n + banks[3].shape[1], w), pi / 2))

    # For a fourth bank, turn the third bank into vertical hidden modes
    # and write into new horizontal targets below the second bank.
    if len(banks) == 4:
        q, p = banks[3].shape
        for i in range(p):
            h = split + 2 + n + i
            put(ops.Initialization((h, turn - 1), -pi / 2, (-1, start + m + k + n + q + i)))
            put(ops.PhaseRotation((h, turn), pi / 2, swap=False))
            for j in range(q):
                put(ops.ControlledZ((h, turn + 1 + j), float(banks[3][j, i]), swap=False))
            put(ops.Measurement((h, turn + 1 + q), 0.0))


def stacked_chains(chains: Sequence[Sequence[np.ndarray]]) -> GraphRepr:
    """Pack equal-shaped two-, three-, or four-bank products into disjoint rows of one graph.

    Each product has consecutive modes in layer order. Replication adds rows
    and readouts but leaves both the number of steps and each path unchanged.
    """
    groups = [tuple(np.asarray(bank) for bank in chain) for chain in chains]
    if not groups or len(groups[0]) not in (2, 3, 4):
        raise ValueError("expected at least one chain of two through four banks")
    first = groups[0]
    modes = _validate(first)
    height = first[0].shape[0] + first[1].shape[1] + 4
    if len(first) == 4:
        height += first[3].shape[1] + 1
    if modes * len(groups) > _MAX_MODES:
        raise ValueError("stack exceeds 100 modes")
    if height * len(groups) > _HEIGHT:
        raise ValueError("stack exceeds 101 rows")
    steps = first[0].shape[1] + 3
    if len(first) >= 3:
        steps += 1 + first[2].shape[1]
    graph = GraphRepr(_HEIGHT, steps)
    _place(graph, first)
    for index, chain in enumerate(groups[1:], start=1):
        if len(chain) != len(first) or any(a.shape != b.shape for a, b in zip(chain, first)):
            raise ValueError("all stacked chains must have the same shapes")
        _validate(chain)
        _place(graph, chain, top=index * height, start=index * modes)
    return graph


def stacked_graph(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> GraphRepr:
    """Stack independent equal-shape matrix pairs vertically."""
    if len(pairs) == 0 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("expected at least one pair of matrices")
    return stacked_chains(pairs)


def _beam_graph(banks: Sequence[np.ndarray], modes: int) -> GraphRepr:
    circuit = CircuitRepr("dense")
    circuit.Q(modes - 1)
    for i in range(modes):
        circuit.set_initial_state(i, HardwareConstrainedSqueezedState(phi=0.0))
        circuit.Q(i) | intrinsic.PhaseRotation(pi / 2)
    start = 0
    for layer, bank in enumerate(banks):
        end = start + bank.shape[0]
        for (i, j), gain in np.ndenumerate(bank):
            circuit.Q(start + i, end + j) | intrinsic.ControlledZ(float(gain))
        if layer + 1 < len(banks):
            for j in range(end, end + bank.shape[1]):
                circuit.Q(j) | intrinsic.PhaseRotation(-pi / 2)
        start = end
    for i in range(modes):
        circuit.Q(i) | intrinsic.Measurement(pi / 2 if i < start else 0.0)
    settings = BeamSearchConvertSettings(n_local_macronodes=_HEIGHT, beam_width=2)
    return BeamSearchConverter(settings).convert(circuit)


def dense_graph(banks: Sequence[np.ndarray]) -> GraphRepr:
    """Lay out a chain in logical layer order. Every entry, including zero, gets a CZ."""
    arrays = [np.asarray(bank) for bank in banks]
    modes = _validate(arrays)
    height = arrays[0].shape[0] + arrays[1].shape[1] + 4
    if len(arrays) <= 3 and height <= _HEIGHT:
        return stacked_chains([arrays])
    return _beam_graph(arrays, modes)
