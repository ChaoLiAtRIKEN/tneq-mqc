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
    max_circuits limits each binary or fused block across all broadcast batch members.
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
        pack_four_matrix_chains=False,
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
        if type(pack_four_matrix_chains) is not bool:
            raise ValueError("pack_four_matrix_chains must be boolean")
        self.pack_four_matrix_chains = pack_four_matrix_chains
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
        factor = 2 if complex_input else 1
        shape = (m, k * factor, n * factor)
        if any(d < 1 for d in shape) or sum(shape) > self.max_modes:
            return 0
        return self._pack_size(shape)

    def _pack_size(self, shape):
        profile = self._calibration
        if profile is None or not profile.pack_batch:
            return 1
        if len(shape) > 4:
            return (
                capacity(shape, self.max_modes)
                if len(shape) == 5 and self.pack_four_matrix_chains
                else 1
            )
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
        return self._products([a, b], _dtype((a, b)))

    def _products(self, matrices, dtype):
        """Dispatch one binary product or one fused segment across its batch."""
        batch = np.broadcast_shapes(*(a.shape[:-2] for a in matrices))
        m, n = matrices[0].shape[-2], matrices[-1].shape[-1]
        if any(not a.size for a in matrices):
            return np.zeros((*batch, m, n), dtype=dtype)
        complex_ = dtype.kind == "c"
        factor = 2 if complex_ else 1
        shape = (m, *(a.shape[-1] * factor for a in matrices))
        # Only binary products can need tiling. The chain planner already
        # ensured a fused segment fits, before considering batch replicas.
        tile = tile_widths(shape, self.max_modes) if len(matrices) == 2 else shape
        group = self._pack_size(shape) if tile == shape else 1
        count = ((prod(batch) + group - 1) // group) * prod(
            (d + t - 1) // t for d, t in zip(shape, tile)
        )
        products = len(matrices) - 1
        if self.max_circuits is not None and count > self.max_circuits:
            if not self.allow_fallback:
                raise RuntimeError(f"product needs {count} circuits, exceeding explicit budget")
            self.stats.classical_fallbacks += prod(batch) * products
            result = matrices[0].astype(dtype, copy=False)
            for a in matrices[1:]:
                result = np.matmul(result, a.astype(dtype, copy=False))
            return result

        if self._calibration is not None:
            if any(not np.isfinite(a).all() for a in matrices):
                raise ValueError("Nonfinite optical input")
            if self._calibration.topology_sha256 is not None:
                if any(d % t for d, t in zip(shape, tile)):
                    raise ValueError("Uneven tiles require more than one calibration topology")
                if prod(batch) > group and prod(batch) % group:
                    raise ValueError("Uneven packs require more than one calibration topology")
        arrays = [np.broadcast_to(a, (*batch, *a.shape[-2:])) for a in matrices]
        output = np.empty((*batch, m, n), dtype)
        indices = np.ndindex(batch)
        while chunk := list(itertools.islice(indices, group)):
            chains = [_real_chain([a[i] for a in arrays], complex_) for i in chunk]
            if len(chunk) > 1:
                results = self._calibrated_batch(chains)
            elif tile != shape:
                results = [self._tiled(*chains[0], tile)]
            else:
                results = [self._execute(chains[0])]
            for index, value in zip(chunk, results, strict=True):
                output[index] = _reconstruct(value, complex_)
            self.stats.optical_products += len(chunk) * products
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
        """Fuse a matrix chain, broadcasting leading dimensions across each block."""
        arrays = [np.asarray(a) for a in matrices]
        if not arrays or any(a.ndim < 2 for a in arrays):
            raise ValueError("expected a nonempty matrix chain")
        if any(a.shape[-1] != b.shape[-2] for a, b in itertools.pairwise(arrays)):
            raise ValueError("incompatible chain dimensions")
        # Validate all batches before the first acquisition, even for a split chain.
        np.broadcast_shapes(*(a.shape[:-2] for a in arrays))
        dtype = _dtype(arrays)
        complex_ = dtype.kind == "c"
        factor = 2 if complex_ else 1
        result = arrays[0].astype(dtype, copy=False)
        pos = 1
        while pos < len(arrays):
            width = result.shape[-2] + factor * result.shape[-1]
            end = pos
            while end < min(len(arrays), pos + self.fusion_depth):
                width += factor * arrays[end].shape[-1]
                if width > self.max_modes or not arrays[end].size or not result.size:
                    break
                end += 1
            if end <= pos + 1:
                result = self.matmul(result, arrays[pos])
                pos += 1
            else:
                result = self._products([result, *arrays[pos:end]], dtype)
                pos = end
        return result

    def einsum(self, equation: str, *operands):
        arrays = [np.asarray(a) for a in operands]
        chain = plan_chain(equation, arrays)
        if chain is not None:
            result = self.chain(chain.matrices)
            return result.transpose(chain.output_axes)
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
