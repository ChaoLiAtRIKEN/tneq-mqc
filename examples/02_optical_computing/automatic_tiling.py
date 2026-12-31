"""See how the optical engine splits a matrix product that exceeds 100 modes."""

import argparse

import numpy as np

from tneq_mqc import OpticalEngine


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rng = np.random.default_rng(20261231)

    # A real (m, k) @ (k, n) product needs m + k + n modes in a single circuit.
    # At n = 34 the planner splits both the rows and the contracted dimension.
    for n in (33, 34):
        a, b = rng.uniform(-1, 1, (2, n, n))
        engine = OpticalEngine(max_modes=100)
        result = engine.matmul(a, b)
        reference = a @ b
        np.testing.assert_allclose(result, reference, atol=1e-12, rtol=1e-12)

        stats = engine.stats
        assert stats.optical_products == 1 and stats.classical_fallbacks == 0
        assert stats.peak_modes <= engine.max_modes
        assert stats.circuits == (1 if n == 33 else 4)
        error = np.max(np.abs(result - reference))
        print(
            f"{n} × {n}  untiled modes = {3 * n}  circuits = {stats.circuits}  "
            f"peak modes = {stats.peak_modes}  max absolute error = {error:.3g}"
        )


if __name__ == "__main__":
    main()
