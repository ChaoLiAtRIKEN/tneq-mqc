"""Use the built-in model or pass a checkpoint from train_mps.py."""

import argparse
from itertools import product

import numpy as np

from tneq_mqc.born import MPSBorn, example_cores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="Optional .npz file from train_mps.py")
    path = parser.parse_args().checkpoint
    model = MPSBorn.load(path) if path else MPSBorn(example_cores())
    print("P(all zeros) =", model.full_probability([0] * len(model.cores)))
    print("Joint density at the origin =", model.density(np.zeros(len(model.cores))))
    if model.k ** len(model.cores) <= 32:
        total = sum(
            model.full_probability(s) for s in product(range(model.k), repeat=len(model.cores))
        )
        np.testing.assert_allclose(total, 1.0, atol=1e-10)
        print("Total discrete probability =", total)


if __name__ == "__main__":
    main()
