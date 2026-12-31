"""Reuse a single contracted prefix batch across a Hermite grid."""

import argparse

import numpy as np

from tneq_mqc.born import MPSBorn, example_cores


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    model = MPSBorn(example_cores())
    grid = np.linspace(-6, 6, 501)
    density = model.conditional_grid(np.ones((1, 1)), 0, grid)
    print("First-site density integral =", np.trapezoid(density[0], grid))
    draws = model.sample(88, seed=7, grid_size=501, bounds=(-6, 6))
    print("First five continuous samples\n", draws[:5])


if __name__ == "__main__":
    main()
