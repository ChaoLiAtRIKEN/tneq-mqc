"""One small, reproducible timing comparison. See benchmarks/ for multi-seed runs."""

import argparse
import time
import tracemalloc

import numpy as np

from tneq_mqc import FiniteShotSimulator, OpticalEngine


def timed(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    value = fn()
    dt = (time.perf_counter() - t0) * 1000
    memory = tracemalloc.get_traced_memory()[1] / 1024
    tracemalloc.stop()
    return value, dt, memory


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rng = np.random.default_rng(123)
    a, b = rng.normal(size=(32, 2)), rng.normal(size=(2, 4))

    reference, ms, kib = timed(lambda: a @ b)
    print("Method        L2 error    ms    Peak KiB  Modes  Shots  Optical  Fallback")
    print(f"NumPy         {0:8.2g} {ms:7.3f} {kib:8.1f}      0      0       0%       n/a")
    for name, engine in [
        ("Gaussian", OpticalEngine()),
        ("Sampled", OpticalEngine(FiniteShotSimulator(8192, seed=1))),
        ("Budgeted", OpticalEngine(max_modes=10, max_circuits=1, allow_fallback=True)),
    ]:
        result, ms, kib = timed(lambda engine=engine: engine.matmul(a, b))
        error = np.linalg.norm(result - reference) / np.linalg.norm(reference)
        s = engine.stats
        print(
            f"{name:<13} {error:8.2g} {ms:7.3f} {kib:8.1f}  {s.peak_modes:5}  "
            f"{s.total_shots:5}  {s.coverage:7.0%}  {1 - s.coverage:8.0%}"
        )
    print("Peak KiB measures traced allocations for this call.")


if __name__ == "__main__":
    main()
