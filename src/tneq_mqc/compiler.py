"""Compile a real matrix chain to a feed-forward sequence of Gaussian gates."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import frexp, pi, sqrt

import numpy as np
from mqc3.circuit import BosonicState, CircuitRepr
from mqc3.circuit.ops import intrinsic as ops


@dataclass(frozen=True)
class OpticalPlan:
    circuit: CircuitRepr
    rows: int
    columns: int
    exponent: int
    layers: int


def compile_chain(matrices: Sequence[np.ndarray], *, max_modes: int = 100) -> OpticalPlan:
    """Each layer is a CZ bank. Interior -pi/2 rotations turn accumulated P into X."""
    if len(matrices) < 2:
        raise ValueError("a product needs at least two matrices")
    matrices = [np.asarray(a) for a in matrices]
    if any(a.ndim != 2 or np.iscomplexobj(a) or min(a.shape) < 1 for a in matrices):
        raise ValueError("expected nonempty real matrices")
    widths = [matrices[0].shape[0]] + [a.shape[1] for a in matrices]
    if any(a.shape[0] != w for a, w in zip(matrices, widths)):
        raise ValueError("incompatible matrix dimensions")
    n = sum(widths)
    if not n <= max_modes <= 100:
        raise ValueError(f"need {n} modes with a limit of {max_modes} (maximum 100)")

    circuit = CircuitRepr("tneq_mqc")
    circuit.Q(n - 1)
    for i in range(n):
        circuit.set_initial_state(i, BosonicState.vacuum())
    start = exponent = 0
    for layer, a in enumerate(matrices):
        a = np.asarray(a, dtype=np.float64)
        peak = float(np.max(np.abs(a)))
        if not np.isfinite(peak):
            raise ValueError("nonfinite optical input")
        # Scale each bank independently, retaining the exponent even for subnormals.
        shift = frexp(peak)[1] - 1 if peak else 0
        gains = np.ldexp(a, -shift)
        exponent += shift
        end = start + a.shape[0]
        for (i, j), gain in np.ndenumerate(gains):
            if gain:
                circuit.Q(start + i, end + j) | ops.ControlledZ(float(gain))
        if layer + 1 < len(matrices):
            for j in range(end, end + a.shape[1]):
                circuit.Q(j) | ops.PhaseRotation(-pi / 2)
        start = end

    # The last interior P contains only unused vacuum quadratures. Mix it
    # with a target, leaving different target amplitudes on separate channels.
    # This avoids subtracting two large signals to recover a tiny probability.
    angles = [pi / 2] * start + [0.0] * widths[-1]
    circuit.Q(start - 1) | ops.PhaseRotation(-pi / 2)
    circuit.Q(start, start - 1) | ops.BeamSplitter(sqrt(0.5), 0.0)
    for i, angle in enumerate(angles):
        circuit.Q(i) | ops.Measurement(angle)
    return OpticalPlan(circuit, widths[0], widths[-1], exponent, len(matrices))
