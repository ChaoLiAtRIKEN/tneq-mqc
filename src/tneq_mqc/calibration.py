"""Placement-aware optical precompensation and endpoint-only hardware decoding."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
from mqc3.graph import GraphRepr, ops
from mqc3.pb.mqc3_cloud.program.v1.graph_pb2 import GraphOperation

from .layout import dense_graph, stacked_chains


@dataclass(frozen=True, kw_only=True)
class PathCalibration:
    """Fixed variance model for X references prepared by a +pi/2 rotation.

    Defaults are an empirical MQC3 snapshot. Set variance_per_step=0 for a
    matched no-precompensation control. copies is a per-product upper bound.
    Pin topology_sha256 to restrict this snapshot to one physical layout.
    """

    initial_variance: float = 2.0876361824650225
    variance_per_step: float = 0.3711172696997663
    first_peak: float = 1.6
    later_peak: float = 0.8
    copies: int = 1
    pack_batch: bool = True
    topology_sha256: str | None = None

    @classmethod
    def fit(cls, steps, variances, **options):
        """Estimate V(L) = V0 + nu L from independent reference-path measurements.

        Use separate probe acquisitions with matching state preparation. Supply
        one terminal variance or shared write variance per propagation length.
        Do not include product targets or output errors.
        """
        x = np.asarray(steps, dtype=float)
        y = np.asarray(variances, dtype=float)
        if (
            x.ndim != 1
            or y.shape != x.shape
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or (y <= 0).any()
            or (x < 0).any()
            or (x != np.floor(x)).any()
            or np.unique(x).size < 2
        ):
            raise ValueError("Need positive observations at distinct nonnegative step counts")
        dx = x - x.mean()
        nu = float(dx @ (y - y.mean()) / (dx @ dx))
        v0 = float(y.mean() - nu * x.mean())
        return cls(initial_variance=v0, variance_per_step=nu, **options)

    def __post_init__(self):
        for name in ("initial_variance", "variance_per_step", "first_peak", "later_peak"):
            v = getattr(self, name)
            if (
                not isinstance(v, Real)
                or isinstance(v, bool)
                or not math.isfinite(v)
                or v < 0
                or (name != "variance_per_step" and v == 0)
                or v > float(np.finfo(np.float32).max)
                or (name.endswith("_peak") and v < float(np.finfo(np.float32).smallest_subnormal))
            ):
                raise ValueError(f"Invalid {name}")
        if type(self.copies) is not int or not 1 <= self.copies <= 100:
            raise ValueError("copies must be an integer in [1, 100]")
        if type(self.pack_batch) is not bool:
            raise ValueError("pack_batch must be boolean")
        pin = self.topology_sha256
        if pin is not None and (
            not isinstance(pin, str)
            or len(pin) != 64
            or any(c not in "0123456789abcdef" for c in pin)
        ):
            raise ValueError("Expected a lowercase topology SHA-256")


@dataclass(frozen=True)
class CalibratedPlan:
    graph: GraphRepr
    graph_sha256: str
    topology_sha256: str
    widths: tuple[int, ...]
    copies: int
    scales: tuple[float, ...]
    exponents: tuple[int, ...]
    reference_steps: tuple[int, ...]
    steps_before: tuple[tuple[int, ...], ...]

    @property
    def rows(self):
        return self.widths[0]

    @property
    def columns(self):
        return self.widths[-1]

    @property
    def modes(self):
        return sum(self.widths) * len(self.scales)

    @property
    def batch_size(self):
        return len(self.scales) // self.copies


def graph_digest(graph: GraphRepr, *, topology=False) -> str:
    """Hash routing and all settings. Only CZ strengths vary within a topology."""
    p = graph.proto()
    if topology:
        for op in p.operations:
            if op.type == GraphOperation.OPERATION_TYPE_CONTROLLED_Z:
                op.ClearField("parameters")
    return hashlib.sha256(p.SerializeToString(deterministic=True)).hexdigest()


def capacity(shape, max_modes):
    """Number of equal-shaped products that fit in disjoint rows."""
    rows = shape[0] + shape[2] + 4
    if len(shape) == 5:
        rows += shape[4] + 1
    return min(max_modes // sum(shape), max(1, 101 // rows))


def _normalize(matrices, max_modes):
    arrays = [np.asarray(a) for a in matrices]
    if len(arrays) < 2 or any(
        a.ndim != 2 or min(a.shape) < 1 or a.dtype.kind not in "biuf" for a in arrays
    ):
        raise ValueError("Expected at least two nonempty real matrices")
    widths = (arrays[0].shape[0], *(a.shape[1] for a in arrays))
    if any(a.shape[0] != w for a, w in zip(arrays, widths)):
        raise ValueError("Incompatible dimensions")
    if not sum(widths) <= max_modes <= 100:
        raise ValueError("Invalid mode budget")
    banks = []
    exponent = 0
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        peak = float(np.max(np.abs(a)))
        if not math.isfinite(peak):
            raise ValueError("Nonfinite optical input")
        shift = math.frexp(peak)[1] - 1 if peak else 0
        banks.append(np.ldexp(a, -shift))
        exponent += shift
    return widths, banks, exponent


def _paths(graph, references, inner):
    """Count actual operations between initialization and measurement per reference."""
    lengths = {i: 0 for i in references}
    edges = {}
    for pos, io in sorted(
        graph.io_modes_dict().items(), key=lambda item: graph.get_index(*item[0])
    ):
        for i in io[:2]:
            if i not in lengths:
                continue
            op = graph.get_operation(*pos)
            if isinstance(op, ops.Measurement):
                continue
            if isinstance(op, ops.ControlledZ):
                j = io[1] if io[0] == i else io[0]
                key = (i, j)
                if key in edges:
                    raise ValueError("Duplicate CZ on reference")
                edges[key] = (lengths[i], op)
            elif not isinstance(op, (ops.Wiring, ops.PhaseRotation)):
                raise TypeError("Unexpected gate on reference")
            lengths[i] += 1
    if len(edges) != len(references) * inner:
        raise ValueError("Graph lost a reference CZ gate")
    return lengths, edges


def compile_calibrated(
    matrices: Sequence[np.ndarray], calibration: PathCalibration, *, max_modes=100
):
    """Place and compensate a single real chain, optionally replicating two or three banks."""
    return compile_batch([matrices], calibration, max_modes=max_modes)


def compile_batch(chains, calibration: PathCalibration, *, max_modes=100) -> CalibratedPlan:
    """Place equal-shaped independent products on disjoint physical paths."""
    if not isinstance(calibration, PathCalibration):
        raise TypeError("Expected PathCalibration")
    if type(max_modes) is not int:
        raise ValueError("Invalid mode budget")
    data = [_normalize(chain, max_modes) for chain in chains]
    if not data or any(item[0] != data[0][0] for item in data):
        raise ValueError("Expected equal-shaped products")
    widths = data[0][0]
    slots = capacity(widths, max_modes) if len(widths) in (3, 4, 5) else 1
    if len(data) > slots:
        raise ValueError("Batch exceeds layout capacity")
    # Long chains keep one copy and the original single-graph routing.
    copies = min(calibration.copies, slots // len(data)) if len(widths) <= 4 else 1
    blocks, exponents, scales = [], [], []
    for _, banks, exponent in data:
        scale = 1.0
        for j, a in enumerate(banks[1:], start=1):
            bound = float(np.max(np.abs(a)))
            gain = calibration.later_peak / bound if bound else 1.0
            banks[j] = a * gain
            scale *= gain
        for _ in range(copies):
            blocks.append(banks)
            exponents.append(exponent)
            scales.append(scale)
    graph = dense_graph(blocks[0]) if len(blocks) == 1 else stacked_chains(blocks)
    topology = graph_digest(graph, topology=True)
    if calibration.topology_sha256 not in (None, topology):
        raise ValueError("Calibration topology mismatch")
    stride = sum(widths)
    refs = [g * stride + i for g in range(len(blocks)) for i in range(widths[0])]
    lengths, edges = _paths(graph, refs, widths[1])
    v0, nu = calibration.initial_variance, calibration.variance_per_step
    steps = []
    for g, banks in enumerate(blocks):
        first = banks[0].copy()
        start = g * stride
        for i in range(widths[0]):
            row = start + i
            before = []
            for t in range(widths[1]):
                b, _ = edges[row, start + widths[0] + t]
                before.append(b)
                first[i, t] *= (v0 + nu * lengths[row]) / (v0 + nu * b)
            steps.append(tuple(before))
        bound = float(np.max(np.abs(first)))
        scale = calibration.first_peak / bound if bound else 1.0
        scales[g] *= scale
        if not 0 < scales[g] < math.inf:
            raise ValueError("Invalid gain scale")
        for (i, t), value in np.ndenumerate(first):
            _, gate = edges[start + i, start + widths[0] + t]
            gate.parameters[0] = float(scale * value)
    return CalibratedPlan(
        graph,
        graph_digest(graph),
        topology,
        widths,
        copies,
        tuple(scales),
        tuple(exponents),
        tuple(lengths.values()),
        tuple(steps),
    )


def decode_batch(plan: CalibratedPlan, samples: np.ndarray) -> np.ndarray:
    """Decode centered endpoint correlations. No operand or hidden channel is used."""
    if graph_digest(plan.graph) != plan.graph_sha256:
        raise ValueError("Calibrated graph changed")
    samples = np.asarray(samples)
    if (
        samples.ndim != 2
        or samples.shape[1] != plan.modes
        or len(samples) < 2
        or samples.dtype.kind not in "fiu"
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Invalid calibrated readout")
    products = []
    stride = sum(plan.widths)
    for g, scale in enumerate(plan.scales):
        block = samples[:, g * stride : (g + 1) * stride]
        x = block[:, : plan.rows].astype(float)
        y = block[:, -plan.columns :].astype(float)
        # Remove a fixed offset first so constant columns center exactly.
        x -= x[0].copy()
        y -= y[0].copy()
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)
        power = np.einsum("si,si->i", x, x)
        if np.any(power <= 0) or not np.isfinite(power).all():
            raise ValueError("Degenerate reference signal")
        # Only shots are summed over. The contracted tensor index never appears.
        slope = (x.T @ y) / power[:, None]
        products.append(slope / scale)
    # Every replica in a group shares a power of two. Average before
    # restoring the exponent so the intermediate sum cannot overflow.
    mean = (
        np.asarray(products)
        .reshape(plan.batch_size, plan.copies, plan.rows, plan.columns)
        .mean(axis=1)
    )
    exponents = np.array(plan.exponents[:: plan.copies], dtype=int)
    with np.errstate(over="ignore"):
        result = np.ldexp(mean, exponents[:, None, None])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite calibrated result")
    return result


def decode_calibrated(plan: CalibratedPlan, samples: np.ndarray) -> np.ndarray:
    if plan.batch_size != 1:
        raise ValueError("Use decode_batch for multiple products")
    return decode_batch(plan, samples)[0]
