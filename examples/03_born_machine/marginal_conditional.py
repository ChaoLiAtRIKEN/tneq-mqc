"""Compare traced marginals with a batch of conditional reduced states."""

import argparse

import numpy as np

from tneq_mqc.born import MPSBorn, example_cores


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    model = MPSBorn(example_cores())
    print("P(first = 0, last = 0) =", model.marginal_probability({0: 0, 3: 0}))
    # Each possible first outcome is one row of the batch at site 1.
    prefix = model.prefix_step(np.ones((1, 1)), 0)[0]
    rho = model.conditional_matrix(prefix, 1)
    conditionals = np.diagonal(rho, axis1=1, axis2=2).real
    np.testing.assert_allclose(conditionals, [[0.85, 0.15], [0.15, 0.85]])
    print("P(second | first)\n", conditionals)


if __name__ == "__main__":
    main()
