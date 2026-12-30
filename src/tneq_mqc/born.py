"""Open-boundary MPS inference with optically contracted batches of prefixes."""

from __future__ import annotations

from functools import cached_property
from itertools import pairwise
from operator import index
from pathlib import Path

import numpy as np


def example_cores():
    """A four-site coherent binary Markov chain with a 15% flip rate."""
    transition = np.sqrt([[0.85, 0.15], [0.15, 0.85]])
    first = np.eye(2)[None, :, :] / np.sqrt(2)
    middle = transition[:, :, None] * np.eye(2)
    return first, middle, middle.copy(), transition[:, :, None]


def hermite_features(x, k):
    """TNEQ's normalized probabilist Hermite functions, with basis axis last."""
    x = np.asarray(x, dtype=float)
    features = np.empty(x.shape + (k,))
    features[..., 0] = (2 * np.pi) ** -0.25 * np.exp(-0.25 * x**2)
    if k > 1:
        features[..., 1] = x * features[..., 0]
    for j in range(2, k):
        features[..., j] = (
            x * features[..., j - 1] - np.sqrt(j - 1) * features[..., j - 2]
        ) / np.sqrt(j)
    return features


def inverse_cdf(grid, density, uniforms, legacy=False):
    """Invert one tabulated density per row, using a uniform draw per density.

    The default integrates the linear interpolant and inverts its quadratic
    integral. Legacy mode reproduces the indexing and epsilon of TNEQ 716ddf5.
    """
    x, y, u = [np.asarray(a, dtype=float) for a in (grid, density, uniforms)]
    if x.ndim != 1 or x.size < 2 or not np.all(np.diff(x) > 0):
        raise ValueError("grid must be strictly increasing with at least two points")
    if u.ndim != 1 or y.shape != (u.size, x.size):
        raise ValueError("expected grid (G,), density (S,G), uniforms (S,)")
    if not all(np.isfinite(a).all() for a in (x, y, u)) or np.any((u < 0) | (u > 1)):
        raise ValueError("inputs must be finite with uniforms in [0,1]")
    y = np.maximum(y, 0)
    rows = np.arange(u.size)
    if legacy:
        cdf = np.cumsum(y, axis=1)
        cdf /= cdf[:, -1:] + 1e-10
        j = np.minimum((cdf < u[:, None]).sum(axis=1), x.size - 2)
        left = cdf[rows, j]
        frac = (u - left) / (cdf[rows, j + 1] - left + 1e-10)
        return x[j] + frac * (x[j + 1] - x[j])

    peak = y.max(axis=1, keepdims=True)
    if np.any(peak == 0):
        raise ValueError("zero density on the grid, widen the sampling bounds")
    y /= peak
    dx = np.diff(x)
    area = 0.5 * dx * (y[:, 1:] + y[:, :-1])
    cdf = np.cumsum(area, axis=1)
    target = u * cdf[:, -1]
    j = np.minimum((cdf <= target[:, None]).sum(axis=1), x.size - 2)
    mass = (target - np.where(j == 0, 0.0, cdf[rows, j - 1])) / dx[j]
    left, right = y[rows, j], y[rows, j + 1]
    # Rationalizing the quadratic root also handles a constant segment.
    denom = left + np.sqrt(np.maximum(left**2 + 2 * (right - left) * mass, 0))
    frac = np.divide(2 * mass, denom, out=np.zeros_like(mass), where=denom > 0)
    result = x[j] + np.clip(frac, 0, 1) * dx[j]
    return np.where(u == 0, x[0], np.where(u == 1, x[-1], result))


def _rescale(a):
    peak = np.max(np.abs(a))
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("MPS must represent a finite, nonzero state")
    return a / peak


def _right_gauge(cores):
    """Classical QR preprocessing makes every unobserved suffix an identity."""
    canonical = [None] * len(cores)
    carry = np.ones((1, 1), dtype=cores[0].dtype)
    for i in reversed(range(len(cores))):
        block = _rescale(cores[i]) @ carry
        ldim, k, rdim = block.shape
        if ldim == 1:
            # Householder subtraction can erase a tiny first entry in a vector.
            block = _rescale(block)
            canonical[i] = block / np.linalg.norm(block)
            carry = np.ones((1, 1), dtype=block.dtype)
        else:
            q, r = np.linalg.qr(block.reshape(ldim, -1).T, mode="reduced")
            canonical[i] = q.T.reshape(-1, k, rdim)
            carry = _rescale(r.T)
    return tuple(canonical)


def _normalize(batch):
    """Normalize per sample and track the log squared norm before rescaling."""
    axes = tuple(range(1, batch.ndim))
    peak = np.max(np.abs(batch), axis=axes, keepdims=True)
    if not np.all(np.isfinite(peak)) or np.any(peak == 0):
        raise ValueError("prefix has zero or nonfinite norm")
    unit = batch / peak
    norm_sq = np.sum(np.abs(unit) ** 2, axis=axes, keepdims=True)
    log_weight = 2 * np.log(peak.astype(float)) + np.log(norm_sq.astype(float))
    return unit / np.sqrt(norm_sq), log_weight.reshape(-1)


def _gram(block):
    return np.einsum("skr,slr->skl", block, block.conj())


def _grid(density_matrix, features):
    # The only grid-dependent step is the local Born measurement.
    y = np.einsum("skl,gk,gl->sg", density_matrix.real, features, features)
    return np.maximum(y, 0)


class MPSBorn:
    """An immutable snapshot of uniform-K cores shaped (left, physical, right).

    The optical engine receives matrix products. QR gauge fixing, local
    measurements, normalization, and random draws use NumPy on the host.
    """

    def __init__(self, cores, engine=None):
        arrays = tuple(np.asarray(a) for a in cores)
        if not arrays or any(a.ndim != 3 or min(a.shape) < 1 for a in arrays):
            raise ValueError("expected nonempty rank-three MPS cores")
        self.k = arrays[0].shape[1]
        if arrays[0].shape[0] != 1 or arrays[-1].shape[2] != 1:
            raise ValueError("open boundaries must have dimension one")
        if any(a.shape[1] != self.k for a in arrays) or any(
            a.shape[2] != b.shape[0] for a, b in pairwise(arrays)
        ):
            raise ValueError("inconsistent physical or bond dimensions")
        if any(a.dtype.kind not in "iufc" for a in arrays):
            raise TypeError("MPS cores must be numeric")
        dtype = np.result_type(*arrays, np.float32)
        self.cores = tuple(a.astype(dtype, copy=True) for a in arrays)
        for a in self.cores:
            if not np.isfinite(a).all() or not np.any(a):
                raise ValueError("MPS cores must be finite and nonzero")
            a.flags.writeable = False
        if engine is None:
            from .engine import OpticalEngine

            engine = OpticalEngine()
        self.engine = engine

    @cached_property
    def canonical(self):
        """Run the host QR sweep only when a normalized observable needs it."""
        cores = _right_gauge(self.cores)
        for a in cores:
            a.flags.writeable = False
        return cores

    @classmethod
    def load(cls, path, engine=None):
        """Read a non-pickle NumPy checkpoint as a new model with a fresh, lazy gauge."""
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 1:
                raise ValueError("unsupported MPS checkpoint version")
            return cls([data[f"core_{i}"] for i in range(len(data.files) - 1)], engine)

    def save(self, path):
        arrays = {f"core_{i}": core for i, core in enumerate(self.cores)}
        with Path(path).open("wb") as stream:
            np.savez(stream, version=1, **arrays)

    def _sequence(self, sequence):
        sequence = tuple(index(v) for v in sequence)
        if len(sequence) != len(self.cores) or any(not 0 <= v < self.k for v in sequence):
            raise ValueError("expected one physical index per site in [0,K)")
        return sequence

    def forward(self, sequence):
        """Raw, unnormalized amplitude of one discrete outcome."""
        values = self._sequence(sequence)
        matrices = [a[:, v, :] for a, v in zip(self.cores, values)]
        result = self.engine.chain(matrices) if len(matrices) > 1 else matrices[0]
        return result.item()

    def prefix_step(self, prefix, site):
        """Contract S right-gauge prefixes at once and keep all K outcomes open."""
        if not 0 <= site < len(self.canonical):
            raise IndexError("invalid site")
        core = self.canonical[site]
        prefix = np.asarray(prefix)
        if prefix.ndim != 2 or prefix.shape[1] != core.shape[0] or not prefix.shape[0]:
            raise ValueError("prefix must have shape (samples, left bond)")
        block = self.engine.matmul(prefix, core.reshape(core.shape[0], -1))
        return block.reshape(len(prefix), self.k, core.shape[-1])

    def conditional_matrix(self, prefix, site):
        """Return S unit-trace reduced density matrices, each of shape (K,K)."""
        block, _ = _normalize(self.prefix_step(prefix, site))
        return _gram(block)

    def conditional_grid(self, prefix, site, grid):
        """Evaluate a complete Hermite density grid from one optical batch."""
        return _grid(self.conditional_matrix(prefix, site), hermite_features(grid, self.k))

    def _initial(self, count):
        if index(count) <= 0:
            raise ValueError("num_samples must be positive")
        return np.ones((count, 1), dtype=self.cores[0].dtype)

    def _log_weight(self, features, *, discrete=False):
        prefix = self._initial(1)
        logp = 0.0
        for i, feature in enumerate(features):
            if discrete:
                # Independent per-outcome scaling keeps a rare slice from sharing
                # a CZ gain scale with a dominant one.
                slices = self.canonical[i].transpose(1, 0, 2)
                capacity = getattr(self.engine, "batch_capacity", None)
                if capacity is not None and capacity(
                    *prefix.shape, slices.shape[-1], complex_input=np.iscomplexobj(slices)
                ) >= len(slices):
                    # Each outcome retains its own CZ scale and logical paths.
                    values = self.engine.matmul(prefix, slices).swapaxes(0, 1)
                else:
                    values = np.stack([self.engine.matmul(prefix, w) for w in slices], axis=1)
                block, _ = _normalize(values)
                selected = block[:, feature]
            else:
                block, _ = _normalize(self.prefix_step(prefix, i))
                selected = np.einsum("skr,k->sr", block, feature)
            if not np.any(selected):
                return -np.inf
            prefix, increment = _normalize(selected)
            logp += increment.item()
        return logp

    def log_probability(self, sequence):
        """Natural log of the joint discrete probability, including tiny events."""
        return self._log_weight(self._sequence(sequence), discrete=True)

    def full_probability(self, sequence):
        return float(np.exp(self.log_probability(sequence)))

    def density(self, x):
        """Joint continuous density with respect to Lebesgue measure."""
        if np.shape(x) != (len(self.cores),):
            raise ValueError("expected one coordinate per site")
        return float(np.exp(self._log_weight(hermite_features(x, self.k))))

    def marginal_probability(self, evidence):
        """Trace out every unobserved site for a mapping of site to discrete index."""
        choices = {index(i): index(v) for i, v in evidence.items()}
        if any(not 0 <= i < len(self.cores) or not 0 <= v < self.k for i, v in choices.items()):
            raise ValueError("invalid site or physical index")
        state = self._initial(1)
        probability = 1.0
        for i in range(max(choices, default=-1) + 1):
            blocks = [
                self.engine.chain([w.conj().T, state, w])
                for w in self.canonical[i].transpose(1, 0, 2)
            ]
            traced = np.sum(blocks, axis=0)
            if i in choices:
                state = blocks[choices[i]]
                total = np.trace(traced).real
                if total <= 0:
                    raise ValueError("nonpositive total Born weight")
                probability *= np.clip(np.trace(state).real / total, 0, 1)
                if probability == 0:
                    return 0.0
            else:
                state = traced
            state = _rescale(state)
        return float(probability)

    def sample_discrete(self, num_samples, seed=0):
        """Autoregressive draws from the computational basis, returned as integers."""
        prefix = self._initial(num_samples)
        rng = np.random.default_rng(seed)
        samples = np.empty((num_samples, len(self.cores)), dtype=int)
        rows = np.arange(num_samples)
        for i in range(len(self.cores)):
            block, _ = _normalize(self.prefix_step(prefix, i))
            cdf = np.cumsum(np.sum(np.abs(block) ** 2, axis=2), axis=1, dtype=float)
            draws = rng.random((num_samples, 1)) * cdf[:, -1:]
            values = np.minimum((cdf <= draws).sum(axis=1), self.k - 1)
            samples[:, i] = values
            prefix, _ = _normalize(block[rows, values])
        return samples

    def sample(self, num_samples, seed=0, bounds=(-5, 5), grid_size=1001, legacy=False):
        """Autoregressive Hermite draws, truncating each conditional to bounds."""
        prefix = self._initial(num_samples)
        rng = np.random.default_rng(seed)
        if grid_size < 2 or not np.isfinite(bounds).all() or not bounds[0] < bounds[1]:
            raise ValueError("expected increasing finite bounds and grid_size >= 2")
        grid = np.linspace(*bounds, grid_size)
        features = hermite_features(grid, self.k)
        samples = np.empty((num_samples, len(self.cores)))
        chunk = max(1, 1_000_000 // grid_size)
        for i in range(len(self.cores)):
            block, _ = _normalize(self.prefix_step(prefix, i))
            rho = _gram(block)
            for start in range(0, num_samples, chunk):
                subset = slice(start, start + chunk)
                y = _grid(rho[subset], features)
                samples[subset, i] = inverse_cdf(grid, y, rng.random(len(y)), legacy)
            observed = hermite_features(samples[:, i], self.k)
            if i + 1 < len(self.cores):
                prefix, _ = _normalize(np.einsum("skr,sk->sr", block, observed))
        return samples
