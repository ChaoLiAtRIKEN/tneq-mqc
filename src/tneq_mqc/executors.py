"""Gaussian simulation of MQC3 operations, independent of tensor shapes and weights."""

from math import cos, sin, sqrt
from typing import Protocol

import numpy as np
from mqc3.circuit import BosonicState, CircuitRepr
from mqc3.circuit.ops import intrinsic as ops


class Executor(Protocol):
    shots: int

    def run(self, circuit: CircuitRepr) -> np.ndarray:
        """Return covariance in terminal measurement order."""


def _sincos(angle):
    # Avoid mixing back-action into X through the roundoff in cos(pi/2).
    if abs(angle) == np.pi / 2:
        return (1.0 if angle > 0 else -1.0), 0.0
    return sin(angle), cos(angle)


def homodyne_map(circuit: CircuitRepr) -> np.ndarray:
    """Propagate coefficients of X and P in the initial independent vacuum basis."""
    n = circuit.n_modes
    if not 1 <= n <= 100 or any(
        not isinstance(state, BosonicState) or not state.is_vacuum()
        for state in circuit.initial_states
    ):
        raise ValueError("expected 1 to 100 vacuum modes")
    x, p = np.split(np.eye(2 * n), 2)
    rows = []
    measured = set()
    for gate in circuit:
        i, *other = gate.opnd().get_ids()
        if isinstance(gate, ops.Measurement):
            if i in measured:
                raise ValueError("duplicate homodyne measurement")
            measured.add(i)
            s, c = _sincos(gate.theta)
            rows.append(s * x[i] + c * p[i])
        elif measured:
            raise ValueError("only terminal measurements are supported")
        elif isinstance(gate, ops.ControlledZ):
            (j,) = other
            p[i] += gate.g * x[j]
            p[j] += gate.g * x[i]
        elif isinstance(gate, ops.PhaseRotation):
            s, c = _sincos(gate.phi)
            x[i], p[i] = c * x[i] - s * p[i], s * x[i] + c * p[i]
        elif isinstance(gate, ops.BeamSplitter):
            (j,) = other
            r = gate.sqrt_r
            t = sqrt(1 - r * r)
            s, c = _sincos(gate.theta_rel)
            # MQC3 intrinsic convention, exp(i theta_rel) (r I - i t sigma_x).
            xi, xj = r * x[i] + t * p[j], r * x[j] + t * p[i]
            pi, pj = r * p[i] - t * x[j], r * p[j] - t * x[i]
            x[i], p[i] = c * xi - s * pi, s * xi + c * pi
            x[j], p[j] = c * xj - s * pj, s * xj + c * pj
        else:
            raise TypeError("unsupported Gaussian operation")
    if not rows:
        raise ValueError("missing homodyne measurement")
    return np.stack(rows)


class GaussianSimulator:
    shots = 0

    def run(self, circuit: CircuitRepr) -> np.ndarray:
        h = homodyne_map(circuit)
        return (h @ h.T) * 0.5


class FiniteShotSimulator:
    def __init__(self, shots: int, seed=None):
        if not isinstance(shots, int) or shots < 2:
            raise ValueError("covariance requires at least two shots")
        self.shots = shots
        self.rng = np.random.default_rng(seed)

    def run(self, circuit: CircuitRepr) -> np.ndarray:
        h = homodyne_map(circuit)
        # Sampling independent quadratures avoids factoring an ill-conditioned covariance.
        draws = self.rng.standard_normal((self.shots, h.shape[1])) @ h.T
        draws -= draws.mean(axis=0)
        return (draws.T @ draws) * (0.5 / (self.shots - 1))
