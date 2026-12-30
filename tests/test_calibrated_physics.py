"""Propagate independent quadratures through the routed graph, without a path table."""

import numpy as np
import pytest
from mqc3.graph import ops

from tneq_mqc.calibration import (
    PathCalibration,
    compile_batch,
    compile_calibrated,
    decode_batch,
    decode_calibrated,
)


def live_gates(graph):
    # Follow horizontal wires and the vertical carry in macronode time order.
    wires, up = [-1] * graph.n_local_macronodes, -1
    for t in range(graph.n_total_macronodes):
        h, w = graph.get_coord(t)
        gate = graph.get_operation(h, w)
        if isinstance(gate, ops.Initialization):
            up, wires[h] = gate.initialized_modes
            continue
        if max(wires[h], up) >= 0:
            yield gate, [i for i in (wires[h], up) if i >= 0]
        if isinstance(gate, ops.Measurement):
            up = wires[h] = -1
        elif gate.swap:
            up, wires[h] = wires[h], up


def graph_samples(plan, physics):
    gates = list(live_gates(plan.graph))
    n = plan.modes
    refs = [i for i in range(n) if i % sum(plan.widths) < plan.rows]
    # Each column is one independent random variable, including fresh hop noise.
    hops = sum(i in refs for g, modes in gates if not isinstance(g, ops.Measurement) for i in modes)
    x, p = np.split(np.eye(2 * n, 2 * n + hops) / np.sqrt(2), 2)
    p[refs] *= np.sqrt(2 * physics.initial_variance)
    readings = np.full_like(x, np.nan)
    next_noise = 2 * n
    unrotated = set(refs)
    for gate, modes in gates:
        if isinstance(gate, ops.Measurement):
            (i,) = modes
            (theta,) = gate.parameters
            readings[i] = np.sin(theta) * x[i] + np.cos(theta) * p[i]
            continue
        if isinstance(gate, ops.ControlledZ):
            i, j = modes
            (gain,) = gate.parameters
            p[i] += gain * x[j]
            p[j] += gain * x[i]
        elif isinstance(gate, ops.PhaseRotation):
            (i,) = modes
            unrotated.discard(i)
            (phi,) = gate.parameters
            c, s = np.cos(phi), np.sin(phi)
            x[i], p[i] = c * x[i] - s * p[i], s * x[i] + c * p[i]
        else:
            assert isinstance(gate, ops.Wiring)
        for i in modes:
            if i in refs:
                # A wiring hop before R(+π/2) contributes via the initial P.
                axis = p if i in unrotated else x
                axis[i, next_noise] = np.sqrt(physics.variance_per_step)
                next_noise += 1

    # Opposite sigma points give exactly the propagated covariance with ddof=1.
    samples = np.vstack([readings.T, -readings.T]) * np.sqrt(next_noise - 0.5)
    return samples + np.linspace(-0.5, 0.5, n)  # Include per-mode DC offsets.


A = np.array([[1.5, -0.5, 0.25], [0.0, 1.0, -0.75]])
B = np.array([[0.25, -0.5], [1.0, 0.75], [0.125, 1.25]])


@pytest.mark.parametrize(
    "chain",
    [
        [A[:, 1:], B[:2]],
        [A, np.zeros((3, 1))],
        [A, B[:, :1]],
        [np.ldexp(A, 1000), np.ldexp(B, -984)],
        [A, B, np.array([[0.25, -0.75, 1.5], [1.0, 0.5, -0.25]])],
        [A, B, A, B],
    ],
    ids=["square", "zeros", "rectangular", "extreme-scale", "three-layers", "routed"],
)
def test_calibrated_graph_exact_moments(chain):
    physics = PathCalibration()
    plan = compile_calibrated(chain, physics)
    result = decode_calibrated(plan, graph_samples(plan, physics))
    np.testing.assert_allclose(result, np.linalg.multi_dot(chain), rtol=1e-11, atol=1e-12)


def test_calibration_requires_matching_path_noise():
    plan = compile_calibrated([A, B], PathCalibration())
    samples = graph_samples(plan, PathCalibration(variance_per_step=0.05))
    assert np.linalg.norm(decode_calibrated(plan, samples) - A @ B) > 0.01


def test_batch_with_replicas():
    physics = PathCalibration(copies=2)
    c, d = 2 * A[::-1], -3 * B[:, ::-1]
    plan = compile_batch([[A, B], [c, d]], physics)
    result = decode_batch(plan, graph_samples(plan, physics))
    np.testing.assert_allclose(result, [A @ B, c @ d], rtol=1e-11)


def test_replica_mean_near_float_limit():
    profile = PathCalibration(copies=2)
    a = np.ldexp([[1.5]], 1023)
    plan = compile_calibrated([a, np.ones((1, 1))], profile)
    result = decode_calibrated(plan, graph_samples(plan, profile))
    np.testing.assert_allclose(result, a, rtol=1.0e-12)


def test_born_outcome_packing():
    from tneq_mqc import HardwareExecutor, MPSBorn, OpticalEngine
    from tneq_mqc.born import example_cores

    class Propagation(OpticalEngine):
        def _calibrated_batch(self, chains):
            self.groups.append(len(chains))
            p = compile_batch(chains, self.executor.calibration)
            return decode_batch(p, graph_samples(p, self.executor.calibration))

    engine = Propagation(HardwareExecutor(calibration=PathCalibration(copies=3)), max_circuits=1)
    engine.groups = []
    assert engine.batch_capacity(88, 2, 8, complex_input=True) == 0
    m = MPSBorn(example_cores(), engine)
    p = m.full_probability([0, 1, 0, 0])
    assert p == pytest.approx(0.5 * 0.15**2 * 0.85)
    assert engine.groups == [2, 2, 2, 2]
