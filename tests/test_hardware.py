"""MQC3 device boundary tests with synthetic, local messages only."""

import os
import pickle
import secrets
import traceback
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mqc3.circuit import CircuitRepr
from mqc3.circuit.ops import intrinsic
from mqc3.pb.mqc3_cloud.program.v1 import circuit_pb2, quantum_program_pb2
from mqc3.pb.mqc3_cloud.scheduler.v1 import job_pb2

from tneq_mqc import hardware
from tneq_mqc.compiler import compile_chain
from tneq_mqc.decoder import decode
from tneq_mqc.executors import homodyne_map
from tneq_mqc.hardware import HardwareExecutor


@pytest.fixture
def circuit():
    # Deliberately reverse the order of terminal measurements.
    c = CircuitRepr("test")
    c.Q(0, 1) | intrinsic.ControlledZ(0.25)
    c.Q(1) | intrinsic.Measurement(0.0)
    c.Q(0) | intrinsic.Measurement(np.pi / 2)
    return c


def response(samples, indices=(0, 1)):
    result = circuit_pb2.CircuitResult()
    for row in samples:
        shot = result.measured_vals.add()
        for index, value in zip(indices, row):
            shot.measured_vals.add(index=index, value=value)
    return result.SerializeToString()


def test_disabled_and_offline_do_not_read_credentials(monkeypatch, circuit):
    environ = Mock()
    monkeypatch.setattr(hardware, "os", SimpleNamespace(environ=environ))
    transport = Mock()
    offline = HardwareExecutor(transport=transport)
    job = job_pb2.Job.FromString(offline.prepare(circuit))
    assert job.settings.n_shots == 1024
    assert job.settings.backend == "qpu"
    assert job.settings.state_save_policy == job_pb2.JOB_STATE_SAVE_POLICY_NONE
    assert job.program.format == quantum_program_pb2.REPRESENTATION_FORMAT_CIRCUIT
    assert job.program.circuit == circuit.proto()
    for executor in (
        offline,
        HardwareExecutor(enabled=True),
        HardwareExecutor(enabled="false", transport=transport),
    ):
        with pytest.raises(RuntimeError, match="enabled=True"):
            executor.run(circuit)
    environ.get.assert_not_called()
    transport.assert_not_called()


def test_no_credential_no_transport(monkeypatch, circuit):
    monkeypatch.delenv("MQC3_CLIENT_TOKEN", raising=False)
    transport = Mock()
    with pytest.raises(RuntimeError, match="credential is missing"):
        HardwareExecutor(enabled=True, transport=transport).run(circuit)
    transport.assert_not_called()


def test_transport_covariance_rotation_and_serialization(monkeypatch, circuit, capsys, caplog):
    samples = np.array([[1, 1], [2, 3], [7, 4]], dtype=float)
    captured = []

    def transport(job, *, credential):
        captured.append((job, credential, credential.reveal() == os.environ["MQC3_CLIENT_TOKEN"]))
        return response(samples)

    executor = HardwareExecutor(shots=3, enabled=True, transport=transport)
    reference = executor.prepare(circuit)
    for _ in range(2):
        dummy = secrets.token_hex(16)
        monkeypatch.setenv("MQC3_CLIENT_TOKEN", dummy)
        actual = executor.run(circuit)
        np.testing.assert_allclose(actual, np.cov(samples[:, ::-1], rowvar=False, ddof=1))
        job, credential, matched = captured[-1]
        assert matched
        assert job == reference
        assert dummy.encode() not in job
        assert dummy not in repr((executor, credential))
        with pytest.raises(TypeError):
            pickle.dumps(credential)
        with pytest.raises(RuntimeError, match="expired"):
            credential.reveal()
        output = capsys.readouterr()
        assert dummy not in caplog.text + output.out + output.err
    assert len(captured) == 2


def test_transport_failure_masks_exception_and_context(monkeypatch, circuit, capsys, caplog):
    dummy = secrets.token_hex(16)
    monkeypatch.setenv("MQC3_CLIENT_TOKEN", dummy)

    def failing(job, *, credential):
        raise RuntimeError(credential.reveal())

    executor = HardwareExecutor(enabled=True, transport=failing)
    with pytest.raises(RuntimeError, match="transport failed") as err:
        executor.run(circuit)
    assert err.value.__context__ is None and err.value.__cause__ is None
    output = capsys.readouterr()
    assert (
        dummy
        not in "".join(traceback.format_exception(err.value))
        + caplog.text
        + output.out
        + output.err
    )


@pytest.mark.parametrize(
    "payload",
    [
        b"invalid response",
        response([[1, 2]]),
        response([[1, 2], [5, np.nan]]),
        response([[1, 2], [5, 3]], (0, 0)),
        response([[1, 2], [5, 3]], (0, 2)),
        response([[1, 2], [5]]),
    ],
)
def test_failed_readout(monkeypatch, circuit, payload):
    monkeypatch.setenv("MQC3_CLIENT_TOKEN", secrets.token_hex(16))
    executor = HardwareExecutor(shots=2, enabled=True, transport=Mock(return_value=payload))
    with pytest.raises(RuntimeError, match="Invalid hardware readout"):
        executor.run(circuit)


@pytest.mark.parametrize("shots", [0, 1, 1.5, False, 2**31])
def test_bad_shots(shots):
    with pytest.raises(ValueError):
        HardwareExecutor(shots=shots)


def test_malformed_circuits(circuit):
    executor = HardwareExecutor()
    c = CircuitRepr("invalid")
    c.Q(1) | intrinsic.Measurement(0)
    with pytest.raises(ValueError, match="exactly one"):
        executor.prepare(c)
    c.Q(100) | intrinsic.Measurement(0)
    with pytest.raises(ValueError, match="100 modes"):
        executor.prepare(c)
    circuit.Q(0) | intrinsic.PhaseRotation(1.0)
    with pytest.raises(ValueError, match="terminal"):
        executor.prepare(circuit)
    c = CircuitRepr("invalid")
    c.Q(0) | intrinsic.Measurement(np.inf)
    with pytest.raises(ValueError, match="gate parameter"):
        executor.prepare(c)


def test_native_round_trip_from_circuit_to_decoded_product(monkeypatch):
    """Deterministic quadrature points isolate float32 wire error from shot noise."""
    a = np.array([[1.0, -0.5], [0.25, 0.0]])
    b = np.array([[0.5, 0.25], [0.25, 1.0]])
    plan = compile_chain([a, b])

    def transport(job, *, credential):
        message = job_pb2.Job.FromString(job)
        native = CircuitRepr.construct_from_proto(message.program.circuit)
        h = homodyne_map(native)
        # A symmetric pair per vacuum quadrature gives sample covariance H H^T / 2.
        samples = np.vstack((h.T, -h.T)) * np.sqrt((message.settings.n_shots - 1) / 4)
        return response(samples, range(native.n_modes))

    monkeypatch.setenv("MQC3_CLIENT_TOKEN", secrets.token_hex(16))
    executor = HardwareExecutor(shots=4 * plan.circuit.n_modes, enabled=True, transport=transport)
    measured = executor.run(plan.circuit)
    np.testing.assert_allclose(decode(plan, measured), a @ b, atol=1e-6)
