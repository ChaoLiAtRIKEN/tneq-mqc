"""Offline MQC3 jobs and an explicitly enabled, injected device transport."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from google.protobuf.message import DecodeError
from mqc3.circuit import CircuitRepr
from mqc3.graph import GraphRepr, GraphResult
from mqc3.graph.constant import BLANK_MODE
from mqc3.pb.mqc3_cloud.program.v1 import circuit_pb2, graph_pb2, quantum_program_pb2
from mqc3.pb.mqc3_cloud.program.v1.graph_pb2 import GraphOperation
from mqc3.pb.mqc3_cloud.scheduler.v1 import job_pb2

from .calibration import PathCalibration, graph_digest


class Credential:
    """Short-lived access for a trusted transport. Never include this in a job."""

    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    def reveal(self) -> str:
        """Access only while authenticating the connection."""
        if not self._value:
            raise RuntimeError("Credential has expired")
        return self._value

    def __reduce__(self):
        raise TypeError("Credentials cannot be serialized")


class Transport(Protocol):
    def __call__(self, job: bytes, *, credential: Credential) -> bytes:
        """Return CircuitResult or GraphResult bytes for exactly the submitted program.

        Authenticate separately. GraphResult has no graph identifier, so verify the
        returned compiled graph against the request before extracting result bytes.
        """
        ...


def _exchange(transport: Transport, job: bytes) -> bytes | None:
    """Confine auth to this frame. Never chain a transport error to the caller."""
    credential = Credential(os.environ.get("MQC3_CLIENT_TOKEN", ""))
    if not credential._value.strip():
        raise RuntimeError("Hardware credential is missing")
    try:
        response = transport(job, credential=credential)
        return response if isinstance(response, bytes) else None
    except Exception:  # noqa: BLE001 - arbitrary vendor errors can contain auth details
        # Caller raises outside this handler, so even __context__ is clean.
        return None
    finally:
        credential._value = ""


def _validate_shots(shots: int, minimum: int = 2) -> None:
    if type(shots) is not int or not minimum <= shots < 2**31:
        raise ValueError(f"Expected at least {minimum} shots within int32 range")


def _sample_covariance(samples: np.ndarray) -> np.ndarray:
    samples -= samples.mean(axis=0)
    return samples.T @ samples / (len(samples) - 1)


def _circuit_samples(payload: bytes, order: list[int], shots: int) -> np.ndarray:
    result = circuit_pb2.CircuitResult.FromString(payload)
    if len(result.measured_vals) != shots:
        raise ValueError("Unexpected shot count")
    samples = np.empty((shots, len(order)), dtype=float)
    for row, shot in enumerate(result.measured_vals):
        by_mode = {m.index: m.value for m in shot.measured_vals}
        if len(shot.measured_vals) != len(order) or len(by_mode) != len(order):
            raise ValueError("Unexpected mode count")
        samples[row] = [by_mode[index] for index in order]
    if not np.isfinite(samples).all():
        raise ValueError("Invalid homodyne readout")
    return samples


@dataclass(frozen=True)
class _GraphReadout:
    width: int
    modes: int
    # Each readout macronode carries up (b) and left (d) channels.
    channels: dict[int, tuple[int, int]]

    def samples(self, payload: bytes, shots: int) -> np.ndarray:
        if not isinstance(payload, bytes):
            raise TypeError("Expected binary MQC3 GraphResult")
        try:
            result = graph_pb2.GraphResult.FromString(payload)
        except DecodeError:
            raise ValueError("Malformed MQC3 GraphResult") from None
        if result.n_local_macronodes != self.width or len(result.measured_vals) != shots:
            raise ValueError("Unexpected graph width or shot count")
        samples = np.empty((shots, self.modes), dtype=float)
        for row, shot in enumerate(result.measured_vals):
            # Parse the protobuf directly. SDK GraphShotMeasuredValue would
            # silently collapse duplicate macronode IDs into a dictionary.
            if len(shot.measured_vals) != len(self.channels):
                raise ValueError("Unexpected graph readout count")
            seen = set()
            for value in shot.measured_vals:
                index = value.index
                if index not in self.channels or index in seen:
                    raise ValueError("Unexpected or duplicate macronode index")
                seen.add(index)
                if not math.isfinite(value.m_b) or not math.isfinite(value.m_d):
                    raise ValueError("Invalid homodyne readout")
                up, left = self.channels[index]
                if up != BLANK_MODE:
                    samples[row, up] = value.m_b
                if left != BLANK_MODE:
                    samples[row, left] = value.m_d
        return samples


# MQC3 1.0.0 mutable graph operations can lose parameters after construction.
# All other gate classes have a single angle or strength.
_ARITY = {
    GraphOperation.OPERATION_TYPE_WIRING: 0,
    GraphOperation.OPERATION_TYPE_BEAM_SPLITTER: 2,
    GraphOperation.OPERATION_TYPE_TWO_MODE_SHEAR: 2,
    GraphOperation.OPERATION_TYPE_ARBITRARY_FIRST: 3,
    GraphOperation.OPERATION_TYPE_ARBITRARY_SECOND: 3,
    GraphOperation.OPERATION_TYPE_MANUAL: 4,
}


def _graph_layout(graph: GraphRepr) -> tuple[graph_pb2.GraphRepresentation, _GraphReadout]:
    """Snapshot the native program and validate the routing before dispatch."""
    if not isinstance(graph, GraphRepr):
        raise TypeError("Expected MQC3 GraphRepr")
    if not 1 <= graph.n_local_macronodes <= 101 or graph.n_steps < 1:
        raise ValueError("Invalid graph dimensions")
    if len(graph.operations) != graph.n_total_macronodes or any(
        coord != op.macronode for coord, op in graph.operations.items()
    ):
        raise ValueError("Malformed graph layout")
    try:
        proto = graph.proto()
        routing = graph.io_modes_dict()
    except (IndexError, KeyError, TypeError, ValueError):
        raise ValueError("Malformed graph layout") from None
    if proto.nlffs or proto.functions:
        raise ValueError("Feedforward is unsupported")

    initialized = []
    measured = []
    channels = {}
    for op in proto.operations:
        if len(op.parameters) != _ARITY.get(op.type, 1):
            raise ValueError("Invalid graph gate parameter count")
        above, prior = op.displacement_k_minus_1, op.displacement_k_minus_n
        if not all(map(math.isfinite, (*op.parameters, above.x, above.p, prior.x, prior.p))):
            raise ValueError("Invalid graph parameter")
        left, up, right, down = routing[graph.get_coord(op.macronode)]
        if op.type == graph_pb2.GraphOperation.OPERATION_TYPE_INITIALIZATION:
            initialized.extend(i for i in (right, down) if i != BLANK_MODE)
        if op.type == graph_pb2.GraphOperation.OPERATION_TYPE_MEASUREMENT:
            if not op.readout:
                raise ValueError("Missing graph measurement readout")
            channels[op.macronode] = (up, left)
            measured.extend(i for i in (up, left) if i != BLANK_MODE)
        elif op.readout:
            # Extra requested diagnostics must be present but carry no logical result.
            channels[op.macronode] = (BLANK_MODE, BLANK_MODE)
    modes = len(initialized)
    if not 1 <= modes <= 100 or sorted(initialized) != list(range(modes)):
        raise ValueError("Expected 1 to 100 unique logical modes numbered from zero")
    if sorted(measured) != sorted(initialized):
        raise ValueError("Each logical mode needs exactly one graph measurement")
    return proto, _GraphReadout(proto.n_local_macronodes, modes, channels)


def verified_graph_payload(job: bytes, compiled_graph: GraphRepr, result: GraphResult) -> bytes:
    """Check SDK replay identity before returning bytes from a trusted adapter.

    The caller must bind the SDK response to its own submission ID. A second
    acquisition of the identical program has the same graph and shot count.
    """
    if not isinstance(compiled_graph, GraphRepr) or not isinstance(
        result, (GraphResult, graph_pb2.GraphResult)
    ):
        raise TypeError("Expected compiled graph and graph result")
    request = job_pb2.Job.FromString(job)
    if (
        request.program.format != quantum_program_pb2.REPRESENTATION_FORMAT_GRAPH
        or request.program.graph != compiled_graph.proto()
    ):
        raise ValueError("Returned graph differs from submitted graph")
    if (
        result.n_local_macronodes != compiled_graph.n_local_macronodes
        or len(result.measured_vals) != request.settings.n_shots
    ):
        raise ValueError("Returned graph width or shot count differs")
    raw = result.proto() if isinstance(result, GraphResult) else result
    return raw.SerializeToString(deterministic=True)


def graph_samples(graph: GraphRepr, payload: bytes, shots: int) -> np.ndarray:
    """Replay GraphResult bytes offline as a float64 array in logical mode order."""
    _validate_shots(shots, minimum=1)
    _, layout = _graph_layout(graph)
    return layout.samples(payload, shots)


def graph_covariance(graph: GraphRepr, payload: bytes, shots: int) -> np.ndarray:
    """Return centered, unbiased covariance of every logical mode offline."""
    _validate_shots(shots)
    return _sample_covariance(graph_samples(graph, payload, shots))


@dataclass(frozen=True, kw_only=True)
class HardwareExecutor:
    """Compile locally by default. Device execution needs an approved transport."""

    shots: int = 1024
    enabled: bool = False
    transport: Transport | None = field(default=None, repr=False)
    calibration: PathCalibration | None = None

    def __post_init__(self) -> None:
        _validate_shots(self.shots)
        if self.calibration is not None and not isinstance(self.calibration, PathCalibration):
            raise TypeError("Expected PathCalibration")

    def _job(self) -> job_pb2.Job:
        job = job_pb2.Job()
        job.settings.backend = "qpu"
        job.settings.n_shots = self.shots
        job.settings.timeout.seconds = 180
        job.settings.state_save_policy = job_pb2.JOB_STATE_SAVE_POLICY_NONE
        return job

    def _prepare(self, circuit: CircuitRepr) -> tuple[bytes, list[int]]:
        if self.calibration is not None:
            raise ValueError("Path calibration requires a graph instead of a circuit")
        if not isinstance(circuit, CircuitRepr):
            raise TypeError("Expected MQC3 CircuitRepr")
        if not 1 <= circuit.n_modes <= 100:
            raise ValueError("Hardware supports 1 to 100 modes")
        proto = circuit.proto()
        if proto.nlffs or proto.functions:
            raise ValueError("Feedforward is unsupported")
        order = []
        for op in proto.operations:
            if not all(map(math.isfinite, op.parameters)):
                raise ValueError("Invalid gate parameter")
            if op.type == circuit_pb2.CircuitOperation.OPERATION_TYPE_MEASUREMENT:
                order.append(op.modes[0])
            elif order:
                raise ValueError("All measurements must be terminal")
        if sorted(order) != list(range(proto.n_modes)):
            raise ValueError("Each mode needs exactly one measurement")

        job = self._job()
        job.program.format = quantum_program_pb2.REPRESENTATION_FORMAT_CIRCUIT
        job.program.circuit.CopyFrom(proto)
        return job.SerializeToString(deterministic=True), order

    def _prepare_graph(self, graph: GraphRepr) -> tuple[bytes, _GraphReadout]:
        proto, layout = _graph_layout(graph)
        if (
            self.calibration is not None
            and self.calibration.topology_sha256 is not None
            and graph_digest(graph, topology=True) != self.calibration.topology_sha256
        ):
            raise ValueError("Calibration topology mismatch")
        job = self._job()
        job.program.format = quantum_program_pb2.REPRESENTATION_FORMAT_GRAPH
        job.program.graph.CopyFrom(proto)
        return job.SerializeToString(deterministic=True), layout

    def prepare(self, circuit: CircuitRepr) -> bytes:
        """Build a credential-free Job protobuf offline, without a client."""
        return self._prepare(circuit)[0]

    def prepare_graph(self, graph: GraphRepr) -> bytes:
        """Build an offline Job containing the exact graph used for calibration."""
        return self._prepare_graph(graph)[0]

    def _sample(self, job: bytes, read: Callable[[bytes], np.ndarray]) -> np.ndarray:
        if self.enabled is not True or self.transport is None:
            raise RuntimeError("Hardware requires enabled=True and a trusted transport")
        payload = _exchange(self.transport, job)
        if payload is None:
            raise RuntimeError("Hardware transport failed. Check job status before retrying")
        try:
            return read(payload)
        except (ValueError, KeyError, DecodeError):
            # Keep raw vendor data out of traceback locals.
            del payload
        raise RuntimeError("Invalid hardware readout")

    def run(self, circuit: CircuitRepr) -> np.ndarray:
        """Estimate unbiased covariance in terminal measurement order."""
        job, order = self._prepare(circuit)
        samples = self._sample(job, lambda payload: _circuit_samples(payload, order, self.shots))
        return _sample_covariance(samples)

    def sample_graph(self, graph: GraphRepr) -> np.ndarray:
        """Return raw shots for all logical modes in ascending logical mode order."""
        job, layout = self._prepare_graph(graph)
        return self._sample(job, lambda payload: layout.samples(payload, self.shots))

    def run_graph(self, graph: GraphRepr) -> np.ndarray:
        """Estimate unbiased covariance in logical mode order for a prepared graph."""
        return _sample_covariance(self.sample_graph(graph))


def lower_to_machinery(circuit: CircuitRepr):
    """Offline graph embedding and machinery conversion for the MQC3 101-node layout."""
    from mqc3.graph.convert import GreedyConverter, GreedyConvertSettings
    from mqc3.machinery import MachineryRepr

    if not 1 <= circuit.n_modes <= 100:
        raise ValueError("expected 1 to 100 logical modes")
    graph = GreedyConverter(GreedyConvertSettings(n_local_macronodes=101)).convert(circuit)
    return MachineryRepr.from_graph_repr(graph)
