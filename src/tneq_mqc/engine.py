"""Optical planning, tiling and dispatch. No implicit recovery from execution errors."""

import itertools
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import prod

import numpy as np
import opt_einsum as oe

from .calibration import capacity, compile_batch, decode_batch
from .compiler import compile_chain
from .decoder import decode
from .executors import Executor, GaussianSimulator
from .hardware import HardwareExecutor
from .planner import lower_binary, plan_chain, steps, tile_widths


@dataclass
class Stats:
    circuits: int = 0
    peak_modes: int = 0
    total_shots: int = 0
    max_fused_products: int = 0
    optical_products: int = 0
    classical_fallbacks: int = 0
    optical_blocks: int = 0

    @property
    def coverage(self):
        total = self.optical_products + self.classical_fallbacks
        return self.optical_products / total if total else 0.0


def _dtype(arrays):
    dtype = np.result_type(*(a.dtype for a in arrays))
    if dtype.kind in "iub":
        return np.dtype("float64")
    if dtype not in (np.float32, np.float64, np.complex64, np.complex128):
        raise TypeError("expected float32/64 or complex64/128")
    return dtype


def _real_chain(arrays, complex_):
    if not complex_:
        return [np.asarray(a, dtype=np.float64) for a in arrays]
    first, *rest = [np.asarray(a, dtype=np.complex128) for a in arrays]
    return [np.concatenate((first.real, first.imag), axis=1)] + [
        np.block([[b.real, b.imag], [-b.imag, b.real]]) for b in rest
    ]


def _reconstruct(result, complex_):
    if complex_:
        real, imag = np.split(result, 2, axis=-1)
        return real + 1j * imag
    return result


class OpticalEngine:
    """Greedy fusion with optional explicit classical fallback for large products.

    By default, fuse a chain until the mode budget is full. Supply a positive
    fusion_depth to cap the number of products per circuit.
    max_circuits is a per-matmul budget across all broadcast batch members.
    Without a budget, all nonempty matrix products go through optical readout.
    """

    def __init__(
        self,
        executor: Executor | None = None,
        *,
        max_modes=100,
        fusion_depth=None,
        max_circuits=None,
        allow_fallback=False,
    ):
        if not isinstance(max_modes, int) or not 3 <= max_modes <= 100:
            raise ValueError("max_modes must be an integer from 3 to 100")
        if fusion_depth is None:
            # A product of k+1 matrices needs at least k+2 modes.
            fusion_depth = max_modes - 2
        if not isinstance(fusion_depth, int) or fusion_depth < 1:
            raise ValueError("fusion_depth must be a positive integer")
        if max_circuits is not None and (not isinstance(max_circuits, int) or max_circuits < 1):
            raise ValueError("max_circuits must be a positive integer")
        self.executor = GaussianSimulator() if executor is None else executor
        self.max_modes = max_modes
        self.fusion_depth = fusion_depth
        self.max_circuits = max_circuits
        self.allow_fallback = allow_fallback
        self.stats = Stats()

    @property
    def _calibration(self):
        return self.executor.calibration if isinstance(self.executor, HardwareExecutor) else None

    def batch_capacity(self, m, k, n, *, complex_input=False):
        """How many equal-shaped products can share one physical graph."""
        profile = self._calibration
        factor = 2 if complex_input else 1
        shape = (m, k * factor, n * factor)
        if any(d < 1 for d in shape) or sum(shape) > self.max_modes:
            return 0
        if profile is None or not profile.pack_batch:
            return 1
        return max(1, capacity(shape, self.max_modes) // profile.copies)

    def _calibrated_batch(self, chains):
        plan = compile_batch(chains, self._calibration, max_modes=self.max_modes)
        samples = self.executor.sample_graph(plan.graph)
        self.stats.circuits += 1
        self.stats.total_shots += self.executor.shots
        self.stats.peak_modes = max(self.stats.peak_modes, plan.modes)
        self.stats.max_fused_products = max(self.stats.max_fused_products, len(plan.widths) - 2)
        self.stats.optical_blocks += plan.batch_size * plan.copies
        return decode_batch(plan, samples)

    def _execute(self, matrices):
        if self._calibration is not None:
            return self._calibrated_batch([matrices])[0]
        plan = compile_chain(matrices, max_modes=self.max_modes)
        result = decode(plan, self.executor.run(plan.circuit))
        self.stats.circuits += 1
        self.stats.optical_blocks += 1
        self.stats.peak_modes = max(self.stats.peak_modes, plan.circuit.n_modes)
        self.stats.total_shots += self.executor.shots
        self.stats.max_fused_products = max(self.stats.max_fused_products, len(matrices) - 1)
        return result

    def matmul(self, a, b):
        """Multiply matrices with broadcast leading dimensions."""
        a, b = np.asarray(a), np.asarray(b)
        if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2]:
            raise ValueError("incompatible matrix dimensions")
        dtype = _dtype((a, b))
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
        if not (m and k and n and prod(batch)):
            return np.zeros((*batch, m, n), dtype=dtype)
        complex_ = dtype.kind == "c"
        factor = 2 if complex_ else 1
        shape = (m, k * factor, n * factor)
        tile = tile_widths(shape, self.max_modes)
        count = prod(batch) * prod((d + t - 1) // t for d, t in zip(shape, tile))
        group = 1
        if self._calibration is not None and self._calibration.pack_batch and tile == shape:
            group = self.batch_capacity(m, k, n, complex_input=complex_)
            count = (prod(batch) + group - 1) // group
        if self.max_circuits is not None and count > self.max_circuits:
            if not self.allow_fallback:
                raise RuntimeError(f"product needs {count} circuits, exceeding explicit budget")
            self.stats.classical_fallbacks += prod(batch)
            return np.matmul(a.astype(dtype, copy=False), b.astype(dtype, copy=False))

        if self._calibration is not None:
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite optical input")
            if self._calibration.topology_sha256 is not None:
                # Reject incompatible final tiles or partial packs before any
                # acquisition. Different group sizes can share a topology only
                # when automatic copy clipping gives identical block counts.
                if any(d % t for d, t in zip(shape, tile)):
                    raise ValueError("Uneven tiles require more than one calibration topology")
                last = prod(batch) % group
                if prod(batch) > group and last:
                    raise ValueError("Uneven packs require more than one calibration topology")
        a = np.broadcast_to(a, (*batch, m, k))
        b = np.broadcast_to(b, (*batch, k, n))
        output = np.empty((*batch, m, n), dtype)
        if group > 1 and prod(batch) > 1:
            indices = np.ndindex(batch)
            while chunk := list(itertools.islice(indices, group)):
                chains = [_real_chain([a[i], b[i]], complex_) for i in chunk]
                results = _reconstruct(self._calibrated_batch(chains), complex_)
                for index, value in zip(chunk, results, strict=True):
                    output[index] = value
                self.stats.optical_products += len(chunk)
            return output
        for index in np.ndindex(batch):
            first, second = _real_chain([a[index], b[index]], complex_)
            output[index] = _reconstruct(self._tiled(first, second, tile), complex_)
            self.stats.optical_products += 1
        return output

    def _tiled(self, a, b, tile):
        m, k, n = a.shape[0], a.shape[1], b.shape[1]
        tm, tk, tn = tile
        out = np.zeros((m, n))
        for i in range(0, m, tm):
            for j in range(0, n, tn):
                for t in range(0, k, tk):
                    out[i : i + tm, j : j + tn] += self._execute(
                        [a[i : i + tm, t : t + tk], b[t : t + tk, j : j + tn]]
                    )
        return out

    def chain(self, matrices: Sequence[np.ndarray]):
        """Fuse up to fusion_depth consecutive products within the physical mode budget."""
        arrays = [np.asarray(a) for a in matrices]
        if not arrays or any(a.ndim != 2 for a in arrays):
            raise ValueError("expected a nonempty matrix chain")
        if any(a.shape[1] != b.shape[0] for a, b in itertools.pairwise(arrays)):
            raise ValueError("incompatible chain dimensions")
        dtype = _dtype(arrays)
        complex_ = dtype.kind == "c"
        factor = 2 if complex_ else 1
        result = arrays[0].astype(dtype, copy=False)
        pos = 1
        while pos < len(arrays):
            width = result.shape[0] + factor * result.shape[1]
            end = pos
            while end < min(len(arrays), pos + self.fusion_depth):
                width += factor * arrays[end].shape[1]
                if width > self.max_modes or not arrays[end].size or not result.size:
                    break
                end += 1
            if end <= pos + 1:
                result = self.matmul(result, arrays[pos])
                pos += 1
            else:
                banks = _real_chain([result, *arrays[pos:end]], complex_)
                result = _reconstruct(self._execute(banks), complex_).astype(dtype)
                self.stats.optical_products += end - pos
                pos = end
        return result

    def einsum(self, equation: str, *operands):
        arrays = [np.asarray(a) for a in operands]
        chain = plan_chain(equation, arrays)
        if chain is not None:
            result = self.chain(chain.matrices)
            return result.T if chain.transpose_output else result
        for positions, expr in steps(equation, arrays):
            args = [arrays.pop(i) for i in positions]
            if len(args) == 2:
                plan, a, b = lower_binary(expr, *args)
                value = plan.restore(self.matmul(a, b))
            elif len(args) == 1:
                # A unary trace/permutation has no matrix product.
                value = oe.contract(expr, *args, optimize=False)
            else:
                raise ValueError("expected a binary contraction path")
            arrays.append(value)
        return arrays[0]


_active: ContextVar[OpticalEngine | None] = ContextVar("tneq_mqc_engine", default=None)


def current_engine() -> OpticalEngine:
    engine = _active.get()
    if engine is None:
        engine = OpticalEngine()
        _active.set(engine)
    return engine


@contextmanager
def use_engine(engine: OpticalEngine):
    """Select the executor even for an already compiled TNEQ strategy."""
    token = _active.set(engine)
    try:
        yield engine
    finally:
        _active.reset(token)
