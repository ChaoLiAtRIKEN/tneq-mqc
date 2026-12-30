"""Fit a small binary Born machine classically and save its NumPy checkpoint."""

import argparse
from itertools import product

import numpy as np

from tneq_mqc.born import MPSBorn


def train(seed=7, steps=300):
    """Enumerate four-bit amplitudes and differentiate their log likelihood."""
    rng = np.random.default_rng(seed)
    # Synthetic noisy copies of one latent bit.
    data = rng.integers(0, 2, (512, 1)) ^ (rng.random((512, 4)) < 0.1)
    counts = np.bincount(data @ np.array([8, 4, 2, 1]), minlength=16) + 1
    target = counts / counts.sum()
    strings = np.array(list(product(range(2), repeat=4)))
    cores = [rng.uniform(0.1, 1.0, (l, 2, r)) for l, r in [(1, 2), (2, 2), (2, 2), (2, 1)]]
    for step in range(steps + 1):
        selected = [a[:, v, :].transpose(1, 0, 2) for a, v in zip(cores, strings.T)]
        left = [np.ones((16, 1, 1))]
        for mat in selected:
            left.append(left[-1] @ mat)
        amp = left[-1][:, 0, 0]
        weights = amp**2 + 1e-12
        loss = -target @ np.log(weights / weights.sum())
        if step in (0, steps):
            print(f"Step {step}, cross-entropy {loss:.6f}")
        if step == steps:
            break
        derivative = 2 * amp * (1 / weights.sum() - target / weights)
        right = np.ones((16, 1, 1))
        for i in reversed(range(4)):
            grad = np.einsum(
                "s,sl,sk,sr->lkr",
                derivative,
                left[i][:, 0],
                np.eye(2)[strings[:, i]],
                right[:, :, 0],
            )
            right = selected[i] @ right
            cores[i] -= 0.2 * grad / max(1.0, np.linalg.norm(grad))
    return cores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="trained.npz")
    args = parser.parse_args()
    MPSBorn(train()).save(args.checkpoint)
    print("Wrote", args.checkpoint)
