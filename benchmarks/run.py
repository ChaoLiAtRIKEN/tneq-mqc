"""Reproducible offline CPU and CUDA comparisons. One JSON object per observation."""

import argparse
import json
import platform
import resource
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

import mqc3
import numpy as np

from tneq_mqc import FiniteShotSimulator, MPSBorn, OpticalEngine
from tneq_mqc.born import example_cores

DTYPES = ("float32", "float64", "complex64", "complex128")
BATCHES = (1, 8, 32, 64, 88, 128)
SHOTS = (256, 1024, 4096, 8192)
BONDS = (2, 4, 8, 16, 32)
DEPTHS = (1, 2, 4, 8, 16, 24)
SITES = (4, 8, 16, 32, 64, 128, 256, 1024)
SEEDS = range(20)


def draw(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if dtype.startswith("complex"):
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def metrics(actual, expected):
    x, y = [np.ravel(a).astype(np.complex128) for a in (actual, expected)]
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid comparison")
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    error = np.linalg.norm(x - y)
    if min(nx, ny) == 0:
        raise ValueError("normalized comparison requires nonzero output")
    x, y = x / nx, y / ny
    return {
        "l2": float(error / ny if ny >= 1e-12 else error),
        "absolute": float(error),
        "fidelity": float(abs(np.vdot(x, y)) ** 2),
        "probability_tv": float(np.abs(abs(x) ** 2 - abs(y) ** 2).sum() / 2),
    }


def record(engine, started, **fields):
    stats = engine.stats
    if not stats.circuits or stats.peak_modes > 100 or stats.classical_fallbacks:
        raise AssertionError("unexpected optical coverage")
    return dict(
        **fields,
        **asdict(stats),
        coverage=stats.coverage,
        fallback=1 - stats.coverage,
        shots=engine.executor.shots,
        seconds=perf_counter() - started,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )


def core():
    for dtype, seed in product(DTYPES, SEEDS):
        rng = np.random.default_rng(seed)
        a, b = draw(rng, (5, 4), dtype), draw(rng, (4, 3), dtype)
        for shots in (0, *SHOTS):
            engine = OpticalEngine(FiniteShotSimulator(shots, seed + 1000) if shots else None)
            start = perf_counter()
            result = engine.matmul(a, b)
            yield record(
                engine, start, case="matrix", seed=seed, dtype=dtype, **metrics(result, a @ b)
            )


def prefix():
    for size, seed in product(BATCHES, SEEDS):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(size, 2))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for shots in (0, *SHOTS):
            engine = OpticalEngine(FiniteShotSimulator(shots, seed + 2000) if shots else None)
            model = MPSBorn(example_cores(), engine)
            ref = x @ model.canonical[1].reshape(2, 4)
            start = perf_counter()
            actual = model.prefix_step(x, 1).reshape(size, 4)

            def probs(y):
                y = (abs(y) ** 2).reshape(-1, 2, 2).sum(-1)
                return y / y.sum(axis=1, keepdims=True)

            delta = np.abs(probs(actual)[:, 0] - probs(ref)[:, 0])
            yield record(
                engine,
                start,
                case="prefix",
                seed=seed,
                batch=size,
                conditional_tv=float(delta.mean()),
                worst_tv=float(delta.max()),
                **metrics(actual, ref),
            )


def stress():
    # One sweep varies chain length at fixed chi. A separate sweep crosses
    # depth and bond dimension, including combinations requiring segmentation.
    cases = [(2, n, 8) for n in SITES] + [(b, 32, d) for b, d in product(BONDS, DEPTHS)]
    for bond, sites, depth in sorted(set(cases)):
        rng = np.random.default_rng(42)
        # Open-boundary MPS with orthogonal slices to control dynamic range.
        first = rng.normal(size=(1, 2, bond))
        last = rng.normal(size=(bond, 2, 1))
        first /= np.linalg.norm(first)
        last /= np.linalg.norm(last)
        q = np.linalg.qr(rng.normal(size=(sites - 2, 2, bond, bond)))[0]
        cores = [first, *np.moveaxis(q, 1, 2), last]
        values = rng.integers(2, size=sites)
        ref = np.ones((1, 1))
        for core, v in zip(cores, values):
            ref = ref @ core[:, v, :]
        engine = OpticalEngine(fusion_depth=depth)
        model = MPSBorn(cores, engine)
        start = perf_counter()
        actual = model.forward(values)
        yield record(
            engine,
            start,
            case="mps",
            bond=bond,
            sites=sites,
            depth=depth,
            seed=42,
            **metrics(actual, ref),
        )


def gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this stage")
    for dtype, size, seed in product(DTYPES, BATCHES, SEEDS):
        rng = np.random.default_rng(seed)
        a, b = draw(rng, (size, 2), dtype), draw(rng, (2, 4), dtype)
        ta, tb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        ref = ta @ tb
        torch.cuda.synchronize()
        elapsed = perf_counter() - t0
        host = ref.cpu().numpy()
        engine = OpticalEngine()
        start = perf_counter()
        y = engine.matmul(a, b)
        yield record(
            engine,
            start,
            case="cuda",
            seed=seed,
            dtype=dtype,
            batch=size,
            reference_seconds=elapsed,
            gpu_bytes=torch.cuda.max_memory_allocated(),
            torch=torch.__version__,
            device=torch.cuda.get_device_name(),
            **metrics(y, host),
        )


def sampling():
    # Independent enumeration of the four-site example and analytic Hermite moments.
    strings = np.array(list(product(range(2), repeat=4)))
    probabilities = 0.5 * np.prod(np.where(np.diff(strings) == 0, 0.85, 0.15), axis=1)
    amplitudes = np.sqrt(probabilities).reshape(2, 2, 2, 2)
    mean0, mean1 = [np.sum(amplitudes * np.flip(amplitudes, i)) for i in (0, 1)]
    joint = np.sum(amplitudes * np.flip(amplitudes, (0, 1)))
    target_corr = (joint - mean0 * mean1) / np.sqrt((2 - mean0**2) * (2 - mean1**2))
    # First-site continuous CDF from the reduced density on the two Hermite functions.
    grid = np.linspace(-5, 5, 10001)
    weights = np.exp(-(grid**2) / 2) * (0.5 + mean0 * grid + 0.5 * grid**2)
    cdf = np.r_[0.0, np.cumsum(weights[1:] + weights[:-1])]
    cdf /= cdf[-1]
    for seed, shots in product(SEEDS, (0, *SHOTS)):
        engine = OpticalEngine(FiniteShotSimulator(shots, seed + 3000) if shots else None)
        model = MPSBorn(example_cores(), engine)
        start = perf_counter()
        rng = np.random.default_rng(seed + 4000)
        d = np.concatenate([model.sample_discrete(88, rng) for _ in range(4)])
        x = np.concatenate([model.sample(88, rng, grid_size=501) for _ in range(4)])
        hist = np.bincount(d @ [8, 4, 2, 1], minlength=16) / len(d)
        sample_cdf = np.searchsorted(np.sort(x[:, 0]), grid, side="right") / len(x)
        diff = np.abs(sample_cdf - cdf)
        dc = np.corrcoef(d[:, :2].T)[0, 1]
        xc = np.corrcoef(x[:, :2].T)[0, 1]
        yield record(
            engine,
            start,
            case="sampling",
            seed=seed,
            batch=88,
            samples=len(x),
            discrete_tv=float(abs(hist - probabilities).sum() / 2),
            cdf_error=float(diff.max()),
            wasserstein=float(np.trapezoid(diff, grid)),
            discrete_corr=float(dc),
            continuous_corr=float(xc),
            target_discrete_corr=0.70,
            target_continuous_corr=float(target_corr),
        )


def wire():
    from mqc3.circuit import CircuitRepr
    from mqc3.pb.mqc3_cloud.scheduler.v1.job_pb2 import Job

    from tneq_mqc import GaussianSimulator, HardwareExecutor
    from tneq_mqc.hardware import lower_to_machinery

    class RoundTrip(GaussianSimulator):
        steps = 0
        readouts = 0

        def run(self, circuit):
            payload = HardwareExecutor().prepare(circuit)
            native = CircuitRepr.construct_from_proto(Job.FromString(payload).program.circuit)
            machine = lower_to_machinery(native)
            if len(machine.readout_macronode_indices) != native.n_modes:
                raise RuntimeError("routed readout count differs from terminal measurements")
            self.steps += machine.n_steps
            self.readouts += native.n_modes
            return super().run(native)

    for dtype, batch in product(("float64", "complex128"), BATCHES):
        rng = np.random.default_rng(42)
        a, b = draw(rng, (batch, 2), dtype), draw(rng, (2, 4), dtype)
        probe = RoundTrip()
        engine = OpticalEngine(probe)
        start = perf_counter()
        y = engine.matmul(a, b)
        yield record(
            engine,
            start,
            case="wire",
            seed=42,
            dtype=dtype,
            batch=batch,
            steps=probe.steps,
            readouts=probe.readouts,
            **metrics(y, a @ b),
        )


STAGES = {
    "wire": wire,
    "sampling": sampling,
    "core": core,
    "prefix": prefix,
    "stress": stress,
    "gpu": gpu,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    path = args.directory / (args.stage + ".jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".partial")
    with temp.open("w") as f:
        for count, row in enumerate(STAGES[args.stage](), 1):
            row.update(
                stage=args.stage,
                python=platform.python_version(),
                arch=platform.machine(),
                numpy=np.__version__,
                mqc3=mqc3.__version__,
            )
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
    temp.replace(path)
    print(args.stage, count, "observations")


if __name__ == "__main__":
    main()
