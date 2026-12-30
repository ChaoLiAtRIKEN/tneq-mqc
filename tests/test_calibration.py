"""Offline path calibration, graph dispatch and measurement-only decoding."""

import secrets
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mqc3.graph import GraphRepr, ops
from mqc3.pb.mqc3_cloud.program.v1 import circuit_pb2, graph_pb2, quantum_program_pb2
from mqc3.pb.mqc3_cloud.scheduler.v1 import job_pb2

from tneq_mqc import (
    HardwareExecutor,
    OpticalEngine,
    PathCalibration,
    compile_calibrated,
    decode_calibrated,
    hardware,
)
from tneq_mqc.calibration import compile_batch, graph_digest

I = np.eye(2)
A = np.array([[0.0, -1.0], [1.0, 0.0]])
CODES = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])


class SyntheticTransport:
    """Read only routing and measurement angles. Never inspect interaction strengths."""

    def __init__(self):
        self.jobs = []
        self.tag_blocks = False

    def __call__(self, job, *, credential):
        request = job_pb2.Job.FromString(job)
        self.jobs.append(request)
        program = request.program
        if program.format == quantum_program_pb2.REPRESENTATION_FORMAT_CIRCUIT:
            result = circuit_pb2.CircuitResult()
            for _ in range(request.settings.n_shots):
                shot = result.measured_vals.add()
                for mode in range(program.circuit.n_modes):
                    shot.measured_vals.add(index=mode, value=10.0)
            return result.SerializeToString()

        graph = GraphRepr.construct_from_proto(program.graph)
        routing = graph.io_modes_dict()
        result = graph_pb2.GraphResult(n_local_macronodes=graph.n_local_macronodes)
        for t in range(request.settings.n_shots):
            shot = result.measured_vals.add()
            for index in graph.get_readout_macronode_indices():
                pos = graph.get_coord(index)
                left, up, *_ = routing[pos]
                mode = max(left, up)
                signal = CODES[t, mode % 2]
                if graph.get_operation(*pos).parameters[0] == 0:
                    # For 2x2 products, give each six-mode block its own slope.
                    signal *= 1 + mode // 6 if self.tag_blocks else 0
                value = float(13 + signal)
                shot.measured_vals.add(
                    index=index, m_b=value if up >= 0 else 0, m_d=value if left >= 0 else 0
                )
        return result.SerializeToString()


@pytest.fixture
def transport(monkeypatch):
    dummy = secrets.token_hex(16)
    fake = SimpleNamespace(environ={"MQC3_CLIENT_TOKEN": dummy})
    monkeypatch.setattr(hardware, "os", fake)
    return SyntheticTransport()


def engine_with(transport, calibration, **kwargs):
    executor = HardwareExecutor(shots=4, enabled=True, transport=transport, calibration=calibration)
    return OpticalEngine(executor, **kwargs)


def test_fit_probe_variances_with_repeated_paths():
    # Two observations at length 2 average to 2.5.
    model = PathCalibration.fit([2, 0, 2, 6], [2.25, 2.0, 2.75, 3.5], copies=3)
    assert model.initial_variance == pytest.approx(2)
    assert model.variance_per_step == pytest.approx(0.25)
    assert model.copies == 3


def test_fit_zero_growth():
    model = PathCalibration.fit([1, 3, 5], [1.5, 1.5, 1.5])
    assert model == PathCalibration(initial_variance=1.5, variance_per_step=0)


@pytest.mark.parametrize(
    ("steps", "variances"),
    [
        ([1, 1], [1, 2]),
        ([1, 2], [1]),
        ([1, 2.5], [1, 2]),
        ([-1, 2], [1, 2]),
        ([1, 2], [1, np.nan]),
        ([1, 2], [0, 2]),
        ([1, 2], [3, 2]),  # Negative fitted growth.
        ([1, 2], [1, 3]),  # Negative fitted intercept.
    ],
)
def test_invalid_probe_data(steps, variances):
    with pytest.raises(ValueError):
        PathCalibration.fit(steps, variances)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("initial_variance", 0),
        ("variance_per_step", -1),
        ("variance_per_step", False),
        ("first_peak", "1"),
        ("first_peak", np.inf),
        ("first_peak", 1e-100),
        ("later_peak", 1e45),
        ("later_peak", np.nan),
        ("later_peak", 0),
        ("copies", 0),
        ("copies", 101),
        ("copies", 1.0),
        ("copies", True),
        ("pack_batch", 1),
        ("topology_sha256", 42),
        ("topology_sha256", "F" * 64),
        ("topology_sha256", "f" * 63),
    ],
)
def test_invalid_calibration(name, value):
    with pytest.raises(ValueError):
        PathCalibration(**{name: value})


def test_compiler_validation():
    cal = PathCalibration()
    with pytest.raises(TypeError, match="PathCalibration"):
        HardwareExecutor(calibration=object())
    with pytest.raises(TypeError, match="PathCalibration"):
        compile_calibrated([A, I], None)
    for chain in ([A], [A, I[:1]], [A, I * 1j], [A, I * np.nan], [A[:0], I]):
        with pytest.raises(ValueError):
            compile_calibrated(chain, cal)
    for limit in [5, 101, 6.0]:
        with pytest.raises(ValueError, match="mode"):
            compile_calibrated([A, I], cal, max_modes=limit)
    with pytest.raises(ValueError, match="equal-shaped"):
        compile_batch([[A, I], [A[:1], I]], cal)
    with pytest.raises(ValueError, match="capacity"):
        compile_batch([[A, I], [I, A]], cal, max_modes=11)
    plan = compile_batch([[A, I], [I, A]], cal)
    with pytest.raises(ValueError, match="decode_batch"):
        decode_calibrated(plan, np.zeros((4, plan.modes)))


def test_topology_pin_allows_new_gains_and_rejects_rerouting(transport):
    plan = compile_calibrated([A, I], PathCalibration())
    assert plan.reference_steps == (3, 3)
    assert plan.steps_before == ((1, 2), (1, 2))
    pinned = PathCalibration(topology_sha256=plan.topology_sha256)
    other = compile_calibrated([I, A], pinned)
    assert other.topology_sha256 == plan.topology_sha256
    assert other.graph_sha256 != plan.graph_sha256
    engine = engine_with(transport, pinned)
    assert engine.executor.prepare_graph(other.graph)
    wrong_graph = compile_calibrated([A[:1], I], PathCalibration()).graph
    with pytest.raises(ValueError, match="topology"):
        engine.executor.sample_graph(wrong_graph)
    with pytest.raises(ValueError, match="topology"):
        engine.matmul(A[:1], I)
    assert not transport.jobs

    gate = next(op for op in plan.graph.operations.values() if isinstance(op, ops.ControlledZ))
    gate.parameters[0] += 1
    assert graph_digest(plan.graph, topology=True) == plan.topology_sha256
    with pytest.raises(ValueError, match="changed"):
        decode_calibrated(plan, np.ones((4, 6)))


def test_hidden_channels_do_not_enter_decoder():
    plan = compile_calibrated([A, I], PathCalibration())
    samples = np.column_stack([CODES, np.zeros((4, 2)), CODES[:, ::-1]]) + 13
    decoded = decode_calibrated(plan, samples)
    assert np.any(decoded)
    samples[:, 2:4] = 1e12 * CODES
    np.testing.assert_array_equal(decode_calibrated(plan, samples), decoded)


@pytest.mark.parametrize("constant", [0, 0.1])
def test_one_degenerate_reference_rejects_entire_readout(constant):
    plan = compile_calibrated([A, I], PathCalibration())
    samples = np.arange(18, dtype=float).reshape(3, 6)
    samples[:, 1] = constant
    with pytest.raises(ValueError, match="Degenerate"):
        decode_calibrated(plan, samples)


def test_invalid_calibrated_readout():
    plan = compile_calibrated([A, I], PathCalibration())
    samples = np.arange(24).reshape(4, 6)
    for bad in (samples[0], samples[:1], samples[:, :-1], samples * 1j, samples * np.nan):
        with pytest.raises(ValueError, match="readout"):
            decode_calibrated(plan, bad)


@pytest.mark.parametrize("calibrated", [True, False])
def test_constant_target_controls_graph_and_legacy_results(transport, calibrated):
    engine = engine_with(transport, PathCalibration() if calibrated else None)
    np.testing.assert_array_equal(engine.matmul(A, I), np.zeros_like(A))
    (job,) = transport.jobs
    expected_format = (
        quantum_program_pb2.REPRESENTATION_FORMAT_GRAPH
        if calibrated
        else quantum_program_pb2.REPRESENTATION_FORMAT_CIRCUIT
    )
    assert job.program.format == expected_format
    assert (
        engine.stats.circuits == engine.stats.optical_blocks == engine.stats.optical_products == 1
    )
    assert engine.stats.total_shots == 4 and engine.stats.peak_modes == 6
    assert engine.stats.coverage == 1


@pytest.mark.parametrize(
    ("packed", "circuits", "peak", "slopes"),
    [(True, 2, 72, [1.5, 3.5, 5.5, 7.5, 9.5, 11.5, 1.5]), (False, 7, 12, [1.5] * 7)],
)
def test_batch_packing_averages_each_products_replicas(transport, packed, circuits, peak, slopes):
    transport.tag_blocks = True
    cal = PathCalibration(
        variance_per_step=0, first_peak=1, later_peak=1, copies=2, pack_batch=packed
    )
    engine = engine_with(transport, cal, max_circuits=circuits)
    result = engine.matmul(np.broadcast_to(A, (7, 2, 2)), I)
    np.testing.assert_array_equal(result, np.asarray(slopes)[:, None, None] * I)
    stats = engine.stats
    assert stats.circuits == len(transport.jobs) == circuits
    assert stats.peak_modes == peak and stats.total_shots == 4 * circuits
    assert stats.optical_products == 7 and stats.optical_blocks == 14
    assert stats.classical_fallbacks == 0


@pytest.mark.parametrize("allow_fallback", [False, True])
def test_preflight_counts_packed_graphs_before_dispatch(transport, allow_fallback):
    engine = engine_with(
        transport, PathCalibration(), max_modes=12, max_circuits=2, allow_fallback=allow_fallback
    )
    a = np.broadcast_to(A, (5, 2, 2))
    if allow_fallback:
        np.testing.assert_array_equal(engine.matmul(a, A), a @ A)
        assert engine.stats.classical_fallbacks == 5
    else:
        with pytest.raises(RuntimeError, match="3 circuits"):
            engine.matmul(a, A)
        assert engine.stats.classical_fallbacks == 0
    assert not transport.jobs
    assert engine.stats.circuits == engine.stats.optical_blocks == engine.stats.total_shots == 0


def test_replicas_clipped_to_mode_budget_and_fusion(transport):
    engine = engine_with(transport, PathCalibration(copies=100), max_modes=16)
    np.testing.assert_array_equal(engine.einsum("ab,bc,cd->ad", A, I, A), np.zeros_like(A))
    stats = engine.stats
    assert stats.circuits == len(transport.jobs) == 1
    assert stats.optical_products == stats.max_fused_products == stats.optical_blocks == 2
    assert stats.peak_modes == 16 and stats.total_shots == 4


@pytest.mark.parametrize(
    ("a", "b", "circuits", "peak"),
    [(1j * A, I, 1, 10), (np.ones((5, 6)), np.ones((6, 4)), 4, 12)],
)
def test_complex_and_tiled_dispatch(transport, a, b, circuits, peak):
    engine = engine_with(transport, PathCalibration(), max_modes=12)
    result = engine.matmul(a, b)
    assert result.dtype == np.result_type(a, b)
    np.testing.assert_array_equal(result, np.zeros((len(a), b.shape[1])))
    stats = engine.stats
    assert stats.circuits == stats.optical_blocks == len(transport.jobs) == circuits
    assert stats.peak_modes == peak and stats.total_shots == 4 * circuits
    assert stats.optical_products == 1 and stats.classical_fallbacks == 0


@pytest.mark.usefixtures("transport")
def test_transport_failure_does_not_trigger_classical_fallback():
    failing = Mock(side_effect=TimeoutError)
    engine = engine_with(failing, PathCalibration(), allow_fallback=True)
    with pytest.raises(RuntimeError, match="transport failed"):
        engine.matmul(A, I)
    failing.assert_called_once()
    assert engine.stats.classical_fallbacks == 0


def test_one_pin_preflights_short_final_group(transport):
    pin = compile_batch([[A, I]] * 12, PathCalibration()).topology_sha256
    engine = engine_with(transport, PathCalibration(topology_sha256=pin), max_circuits=2)
    with pytest.raises(ValueError, match="topology"):
        engine.matmul(np.broadcast_to(A, (13, 2, 2)), I)
    assert not transport.jobs


def test_pinned_uneven_tile_never_dispatches(transport):
    plan = compile_calibrated([A, I], PathCalibration())
    engine = engine_with(
        transport, PathCalibration(topology_sha256=plan.topology_sha256), max_modes=6
    )
    with pytest.raises(ValueError, match="topology"):
        engine.matmul(np.ones((3, 2)), I)
    assert not transport.jobs


def test_malformed_calibrated_cz_rejected_before_dispatch(transport):
    plan = compile_calibrated([A, I], PathCalibration())
    pinned = PathCalibration(topology_sha256=plan.topology_sha256)
    executor = engine_with(transport, pinned).executor
    next(
        op for op in plan.graph.operations.values() if isinstance(op, ops.ControlledZ)
    ).parameters.clear()
    with pytest.raises(ValueError, match="parameter count"):
        executor.sample_graph(plan.graph)
    assert not transport.jobs


def test_capacity_before_opt_out_of_packing():
    engine = OpticalEngine(HardwareExecutor(calibration=PathCalibration(pack_batch=False)))
    assert engine.batch_capacity(2, 2, 2) == 1
    assert engine.batch_capacity(99, 2, 2) == 0
