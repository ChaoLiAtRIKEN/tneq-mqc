"""Fit one normalized 28 x 28 image on the CPU and simulate its optical reconstruction."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tneq_qc import QCTN, BackendFactory, EngineCommon, TNTensor

from tneq_mqc import FiniteShotSimulator, OpticalEngine, current_engine, use_engine

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.common.datasets import load_mnist
from examples.common.visualization import figure, simulation_args


def _network(graph):
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    with torch.random.fork_rng(devices=[]):
        return QCTN(graph, backend=backend)


def _image(net, evaluator):
    value = evaluator.contract(net)
    # Output pixels (u,v) precede input coordinates (i,j) in the TNEQ graph.
    return (value.tensor * value.scale).permute(2, 0, 3, 1).reshape(28, 28)


def _image_net(a, b):
    net = _network("-7-A-8-B-4-\n-7-A-1-B-4-")
    net.cores_weights["A"] = TNTensor(a)
    net.cores_weights["B"] = TNTensor(b)
    return net


def reconstruct(a, b, *, engine=None, strategy="mqc"):
    """Reconstruct a normalized image from two trained cores."""
    net = _image_net(torch.as_tensor(a), torch.as_tensor(b))
    with torch.no_grad(), use_engine(engine if engine is not None else current_engine()):
        return _image(net, EngineCommon(backend=net.backend, strategy=strategy)).numpy()


def fit_image(image, steps=1000):
    """Fit a single 28 x 28 image using the classical TNEQ strategy."""
    target = torch.as_tensor(image, dtype=torch.float64)
    if target.shape != (28, 28) or not target.isfinite().all() or not target.norm():
        raise ValueError("Supply one nonzero finite 28 x 28 image")
    target = target / target.norm()
    rng = torch.Generator().manual_seed(42)
    cores = [
        torch.nn.Parameter(0.05 * torch.randn(shape, dtype=torch.float64, generator=rng))
        for shape in [(7, 7, 8, 1), (8, 1, 4, 4)]
    ]
    net = _image_net(*cores)
    cpu = EngineCommon(backend=net.backend, strategy="einsum_default")
    opt = torch.optim.Adam(cores, lr=0.01)
    for step in range(steps):
        if step in (400, 700, 900):
            opt.param_groups[0]["lr"] *= 0.25
        opt.zero_grad(set_to_none=True)
        (_image(net, cpu) - target).square().mean().backward()
        opt.step()
    return [core.detach().numpy() for core in cores]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mnist", type=Path, required=True, help="Single image saved as a .npy file"
    )
    args = simulation_args(parser)
    torch.set_num_threads(1)
    source = load_mnist(args.mnist)
    a, b = fit_image(source)
    target = source / np.linalg.norm(source)
    reference = reconstruct(a, b, strategy="einsum_default")

    simulator = FiniteShotSimulator(args.shots, seed=args.seed) if args.shots else None
    optical = OpticalEngine(simulator)
    result = reconstruct(a, b, engine=optical)
    if args.shots is None:
        np.testing.assert_allclose(result, reference, atol=1e-12)
    print("Reconstruction error against normalized input", np.linalg.norm(result - target))
    print("Optical error against CPU fit", np.linalg.norm(result - reference))
    print(optical.stats)

    if args.save_dir:
        views = np.stack([target, reference, result])
        with figure(args, __file__, "MNIST reconstruction", (9, 3.5)) as fig:
            titles = ("Normalized input", "CPU fit", "Optical readout")
            for ax, image, title in zip(fig.subplots(1, 3), views, titles, strict=True):
                ax.imshow(image, cmap="gray_r", vmin=views.min(), vmax=views.max())
                ax.set_title(title)
                ax.set_axis_off()


if __name__ == "__main__":
    main()
