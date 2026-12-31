"""Draw correlated bit strings from the demonstration or a trained model."""

import argparse

import numpy as np

from tneq_mqc.born import MPSBorn, example_cores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="Optional .npz file from train_mps.py")
    path = parser.parse_args().checkpoint
    model = MPSBorn.load(path) if path else MPSBorn(example_cores())
    draws = model.sample_discrete(512, seed=7)
    print("First five samples\n", draws[:5])
    print("Empirical P(first = 0) =", np.mean(draws[:, 0] == 0))
    print("Model P(first = 0) =", model.marginal_probability({0: 0}))


if __name__ == "__main__":
    main()
