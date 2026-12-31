"""Compare ideal and sampled homodyne reconstruction with NumPy."""

import argparse

import numpy as np

from tneq_mqc import FiniteShotSimulator, OpticalEngine


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    a = np.array([[1.0, -2.0], [0.25, 0.75]])
    b = np.array([[1.0, 0.0, 3.0], [0.5, -1.0, 2.0]])
    ideal = OpticalEngine()
    result = ideal.matmul(a, b)
    np.testing.assert_allclose(result, a @ b, atol=1e-12)
    print("Reconstructed product\n", result)
    print("Modes used", ideal.stats.peak_modes)
    print("Sampled product\n", OpticalEngine(FiniteShotSimulator(8192, seed=10)).matmul(a, b))


if __name__ == "__main__":
    main()
