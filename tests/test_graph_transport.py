"""Offline graph routing and authenticated mock transport checks."""

import secrets
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mqc3.circuit import CircuitRepr, CircuitResult
from mqc3.circuit.ops import intrinsic
from mqc3.graph import GraphRepr, GraphResult, ops
from mqc3.graph.convert import GreedyConverter, GreedyConvertSettings
from mqc3.pb.mqc3_cloud.program.v1 import circuit_pb2, graph_pb2, quantum_program_pb2
from mqc3.pb.mqc3_cloud.scheduler.v1 import job_pb2

from tneq_mqc import hardware
from tneq_mqc.hardware import HardwareExecutor, graph_covariance, graph_samples


@pytest.fixture
def graph():
    # Logical 1 enters macronode 1 from above, 0 enters 2 from the left.
    g = GraphRepr(2, 2)
    g.place_operation(ops.Initialization((0, 0), theta=0.0, initialized_modes=(1, 0)))
    g.place_operation(ops.Measurement((1, 0), theta=0.0))
    g.place_operation(ops.Measurement((0, 1), theta=np.pi / 2))
    return g


ROWS = np.array([[7.0, 2.0], [-1.0, 3.0], [3.0, -4.0]])


@pytest.fixture
def mock_auth(monkeypatch):
    dummy = secrets.token_hex(16)
    monkeypatch.setattr(hardware, "os", SimpleNamespace(environ={"MQC3_CLIENT_TOKEN": dummy}))
    return dummy


def response():
    result = graph_pb2.GraphResult(n_local_macronodes=2)
    for i, (x, y) in enumerate(ROWS):
        shot = result.measured_vals.add()
        shot.measured_vals.add(index=1, m_b=y, m_d=-999)
        shot.measured_vals.add(index=2, m_b=999, m_d=x)
        if i % 2 == 0:
            shot.measured_vals.reverse()
    return result


def test_offline_replay_reorders_each_shot(graph, monkeypatch):
    environ = Mock()
    monkeypatch.setattr(hardware, "os", SimpleNamespace(environ=environ))
    payload = response().SerializeToString()
    samples = graph_samples(graph, payload, shots=3)
    assert samples.dtype == np.float64
    np.testing.assert_array_equal(samples, ROWS)
    np.testing.assert_allclose(graph_covariance(graph, payload, 3), np.cov(ROWS.T))
    transport = Mock()
    offline = HardwareExecutor(shots=3, transport=transport)
    job = job_pb2.Job.FromString(offline.prepare_graph(graph))
    assert job.program.format == quantum_program_pb2.REPRESENTATION_FORMAT_GRAPH
    assert job.program.graph == graph.proto()
    assert job.settings.n_shots == 3
    assert job.settings.backend == "qpu"
    assert job.settings.state_save_policy == job_pb2.JOB_STATE_SAVE_POLICY_NONE
    assert job.settings.timeout.seconds == 180
    with pytest.raises(RuntimeError, match="enabled=True"):
        offline.run_graph(graph)
    with pytest.raises(RuntimeError, match="trusted transport"):
        HardwareExecutor(enabled=True).sample_graph(graph)
    transport.assert_not_called()
    environ.get.assert_not_called()


def test_graph_transport_round_trip(graph, mock_auth):
    # Native SDK serialization, including its sorting of the macronodes.
    native = GraphResult.construct_from_proto(response())
    sent = []

    def transport(job, *, credential):
        sent.append((job, credential))
        return native.proto().SerializeToString()

    executor = HardwareExecutor(shots=3, enabled=True, transport=transport)
    np.testing.assert_array_equal(executor.sample_graph(graph), ROWS)
    np.testing.assert_allclose(executor.run_graph(graph), np.cov(ROWS.T))
    assert len(sent) == 2
    for job, credential in sent:
        assert job == executor.prepare_graph(graph)
        assert mock_auth.encode() not in job
        with pytest.raises(RuntimeError, match="expired"):
            credential.reveal()


def test_replay_matches_sdk_for_embedded_circuit():
    circuit = CircuitRepr("swapped paths")
    circuit.Q(0, 2) | intrinsic.ControlledZ(-0.5)
    circuit.Q(1, 2) | intrinsic.ControlledZ(1.0)
    for mode in [2, 0, 1]:
        circuit.Q(mode) | intrinsic.Measurement(0.0)
    graph = GreedyConverter(GreedyConvertSettings(n_local_macronodes=101)).convert(circuit)
    proto = graph_pb2.GraphResult(n_local_macronodes=101)
    shot = proto.measured_vals.add()
    for i in graph.get_readout_macronode_indices():
        shot.measured_vals.add(index=i, m_b=i + 0.5, m_d=-i)
    native = GraphResult.construct_from_proto(proto)
    expected = CircuitResult.construct_from_graph_result(native, graph)
    samples = graph_samples(graph, native.proto().SerializeToString(), 1)
    np.testing.assert_array_equal(samples, [[expected[0].get_value(i) for i in range(3)]])
    with pytest.raises(ValueError, match="shots"):
        graph_covariance(graph, native.proto().SerializeToString(), 1)


def test_both_input_channels_at_one_macronode():
    graph = GraphRepr(2, 2)
    graph.place_operation(ops.Initialization((0, 0), theta=0, initialized_modes=(0, 1)))
    graph.place_operation(ops.Measurement((0, 1), theta=0))
    proto = graph_pb2.GraphResult(n_local_macronodes=2)
    for x, y in ROWS:
        proto.measured_vals.add().measured_vals.add(index=2, m_b=x, m_d=y)
    np.testing.assert_array_equal(graph_samples(graph, proto.SerializeToString(), 3), ROWS)


def test_logical_capacity_and_noncanonical_operation_order():
    graph = GraphRepr(101, 2)
    result = graph_pb2.GraphResult(n_local_macronodes=101)
    shot = result.measured_vals.add()
    for i in range(100):
        graph.place_operation(ops.Initialization((i, 0), theta=0, initialized_modes=(-1, i)))
        graph.place_operation(ops.Measurement((i, 1), theta=0))
        shot.measured_vals.add(index=101 + i, m_d=i)
    # Reinsert the first terminal gate at the end of the operation table.
    graph.place_operation(graph.operations.pop((0, 1)))
    samples = graph_samples(graph, result.SerializeToString(), 1)
    np.testing.assert_array_equal(samples, np.arange(100)[None, :])
    graph.place_operation(ops.Initialization((100, 0), theta=0, initialized_modes=(-1, 100)))
    graph.place_operation(ops.Measurement((100, 1), theta=0))
    with pytest.raises(ValueError, match="100 unique logical modes"):
        HardwareExecutor().prepare_graph(graph)


@pytest.mark.parametrize(
    "problem", ["width", "count", "missing", "duplicate", "index", "nan", "inf", "type", "wire"]
)
def test_invalid_readout(graph, mock_auth, problem):
    result = response()
    row = result.measured_vals[1].measured_vals
    if problem == "width":
        result.n_local_macronodes = 3
    elif problem == "count":
        result.measured_vals.pop()
    elif problem == "missing":
        row.pop()
    elif problem == "duplicate":
        row[0].index = row[1].index
    elif problem == "index":
        row[0].index = 3  # in range, yet never requested
    elif problem == "nan":
        row[0].m_b = np.nan
    elif problem == "inf":
        row[1].m_d = np.inf
    elif problem == "type":
        result = circuit_pb2.CircuitResult()
        for x, y in ROWS:
            values = result.measured_vals.add().measured_vals
            values.add(index=0, value=x)
            values.add(index=1, value=y)
    payload = b"\xff" if problem == "wire" else result.SerializeToString()
    with pytest.raises(ValueError):
        graph_samples(graph, payload, shots=3)
    executor = HardwareExecutor(shots=3, enabled=True, transport=Mock(return_value=payload))
    with pytest.raises(RuntimeError, match="Invalid hardware readout") as exc:
        executor.run_graph(graph)
    assert exc.value.__context__ is None


@pytest.mark.parametrize("problem", ["duplicate", "gap", "dangling", "unread", "nonfinite", "grid"])
def test_invalid_graph_rejected_before_exchange(graph, problem, monkeypatch):
    if problem == "duplicate":
        graph.get_operation(0, 0).initialized_modes = [0, 0]
    elif problem == "gap":
        graph.get_operation(0, 0).initialized_modes = [0, 2]
    elif problem == "dangling":
        graph.place_operation(ops.Wiring((0, 1), swap=False))
    elif problem == "unread":
        graph.get_operation(1, 0).readout = False
    elif problem == "nonfinite":
        graph.get_operation(0, 1).parameters = [np.nan]
    elif problem == "grid":
        graph.operations.pop((1, 1))
    environ = Mock()
    monkeypatch.setattr(hardware, "os", SimpleNamespace(environ=environ))
    transport = Mock()
    with pytest.raises(ValueError):
        HardwareExecutor(enabled=True, transport=transport).run_graph(graph)
    environ.get.assert_not_called()
    transport.assert_not_called()


def test_invalid_arguments_and_calibration_guard(graph):
    circuit = CircuitRepr("test")
    circuit.Q(0) | intrinsic.Measurement(0.0)
    with pytest.raises(TypeError, match="GraphRepr"):
        HardwareExecutor().prepare_graph(circuit)
    with pytest.raises(TypeError, match="CircuitRepr"):
        HardwareExecutor().prepare(graph)
    with pytest.raises(TypeError, match="binary"):
        graph_samples(graph, response(), 3)
    with pytest.raises(ValueError, match="shots"):
        graph_samples(graph, b"", True)
    from tneq_mqc import PathCalibration

    calibrated = HardwareExecutor(calibration=PathCalibration())
    with pytest.raises(ValueError, match="graph"):
        calibrated.prepare(circuit)
    with pytest.raises(ValueError, match="graph"):
        calibrated.run(circuit)
    assert calibrated.prepare_graph(graph) == HardwareExecutor().prepare_graph(graph)


def test_binding_compares_exact_program_and_shot_count(graph):
    native = GraphResult.construct_from_proto(response())
    wire = HardwareExecutor(shots=3).prepare_graph(graph)
    payload = hardware.verified_graph_payload(wire, graph, native)
    np.testing.assert_array_equal(graph_samples(graph, payload, 3), ROWS)
    with pytest.raises(TypeError):
        hardware.verified_graph_payload(wire, None, native)
    with pytest.raises(ValueError, match="shot count"):
        hardware.verified_graph_payload(
            HardwareExecutor(shots=4).prepare_graph(graph), graph, native
        )
    graph.get_operation(0, 1).parameters[0] = 0.42
    with pytest.raises(ValueError, match="differs"):
        hardware.verified_graph_payload(wire, graph, native)


def test_check_before_sdk_duplicate_collapse(graph):
    wire = HardwareExecutor(shots=3).prepare_graph(graph)
    raw = response()
    shot = raw.measured_vals[0]
    shot.measured_vals.add(index=1, m_b=333)
    payload = hardware.verified_graph_payload(wire, graph, raw)
    with pytest.raises(ValueError, match="readout count"):
        graph_samples(graph, payload, 3)
