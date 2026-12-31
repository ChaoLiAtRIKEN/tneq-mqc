"""Learn four patch maps on the CPU and simulate classification of held-out 3s and 5s."""

import argparse
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from tneq_qc import QCTN, BackendFactory, EngineCommon, TNTensor

from tneq_mqc import FiniteShotSimulator, OpticalEngine
from tneq_mqc.tneq import contract_chain

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.common.datasets import digits
from examples.common.visualization import digit_grid, simulation_args


def _patches(images):
    x = np.asarray(images, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (8, 8) or not ((x >= 0) & (x <= 16)).all():
        raise ValueError("Expected an (N, 8, 8) batch with pixel intensities in [0, 16]")
    x = x.reshape(-1, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 4, 16) / 16
    return np.concatenate([np.ones_like(x[:, :, :1]), x], axis=2)


def _project(patches, weights):
    """Apply the same local feature maps during training and inference."""
    return [
        torch.einsum("bi,lir->blr", patch, w)
        for patch, w in zip(patches.unbind(1), weights, strict=True)
    ]


def fit_classifier(images, labels, steps=180):
    """Train four local feature maps on a batched, differentiable TNEQ graph."""
    x = torch.from_numpy(_patches(images))
    if np.shape(labels) != (len(x),) or not np.isin(labels, [3, 5]).all():
        raise ValueError("Provide one label, 3 or 5, per image")
    y = torch.tensor(np.where(np.asarray(labels) == 5, 1.0, -1.0))
    # The original checkpoint seeded PyTorch before QCTN initialization.
    # Keep that draw order local to this example.
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        net = QCTN("-1-A-4-B-4-C-4-D-1-", backend=backend)
        cpu = EngineCommon(backend=backend, strategy="einsum_default")
        rng = torch.Generator().set_state(torch.get_rng_state())
    widths = [1, 4, 4, 4, 1]
    weights = [
        torch.nn.Parameter(torch.randn(l, 17, r, dtype=torch.float64, generator=rng) * 0.20)
        for l, r in pairwise(widths)
    ]
    opt = torch.optim.Adam(weights, lr=0.015, weight_decay=0.0005)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for name, local in zip("ABCD", _project(x, weights), strict=True):
            net.cores_weights[name] = TNTensor(local, has_batch=True)
        value = cpu.contract(net)
        scores = (value.tensor * value.scale).reshape(-1)
        torch.nn.functional.softplus(-y * scores).mean().backward()
        opt.step()
    return [w.detach().numpy() for w in weights]


def classify(images, weights, *, engine=None, strategy="mqc"):
    """Project the four patches locally and submit the whole batch as one QCTN."""
    patches = torch.from_numpy(_patches(images))
    with torch.no_grad():
        tensors = [torch.as_tensor(w, dtype=patches.dtype) for w in weights]
        matrices = [m.numpy() for m in _project(patches, tensors)]
    return contract_chain(matrices, engine=engine, strategy=strategy).reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = simulation_args(parser)
    torch.set_num_threads(1)
    train, (images, labels) = digits()
    weights = fit_classifier(*train)

    simulator = FiniteShotSimulator(args.shots, seed=args.seed) if args.shots else None
    optical = OpticalEngine(simulator)
    scores = classify(images, weights, engine=optical)
    reference = classify(images, weights, strategy="einsum_default")
    if args.shots is None:
        np.testing.assert_allclose(scores, reference, atol=1e-11, rtol=1e-11)
    predictions = np.where(scores >= 0, 5, 3)
    correct = np.sum(predictions == labels)
    print("Correct", correct, "of", len(labels))
    print("Disagreements with CPU", np.sum(predictions != np.where(reference >= 0, 5, 3)))
    print(optical.stats)

    if args.save_dir:
        title = f"True → predicted · {correct}/{len(labels)} correct"
        digit_grid(args, __file__, title, images, labels=labels, predictions=predictions)


if __name__ == "__main__":
    main()
