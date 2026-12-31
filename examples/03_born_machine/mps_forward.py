"""Contract a discrete string through four MPS cores."""

import argparse

import numpy as np

from tneq_mqc.born import MPSBorn, example_cores


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    model = MPSBorn(example_cores())
    bits = (0, 0, 1, 1)
    amplitude = model.forward(bits)
    reference = np.linalg.multi_dot([a[:, b, :] for a, b in zip(model.cores, bits)]).item()
    np.testing.assert_allclose(amplitude, reference, rtol=1e-10)
    print("Optical amplitude for", bits, "=", amplitude)


if __name__ == "__main__":
    main()
