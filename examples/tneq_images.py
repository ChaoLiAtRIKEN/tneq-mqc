"""Train with TNEQ on a CPU and switch to the MQC strategy for image inference."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from tneq_qc import QCTN, BackendFactory, EngineCommon, TNTensor

from tneq_mqc import OpticalEngine, current_engine, use_engine
from tneq_mqc.tneq import contract_chain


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


def digits():
    """Return disjoint train and test splits of scikit-learn's 8 x 8 digits."""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    data = load_digits()
    rows = np.flatnonzero(np.isin(data.target, [3, 5]))
    train, test = train_test_split(
        rows, test_size=0.25, random_state=42, stratify=data.target[rows]
    )
    return [(data.images[idx], data.target[idx]) for idx in (train, test)]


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
    parser.add_argument("--mnist", type=Path, help="One 28 x 28 image saved as a NumPy .npy file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mnist:
        source = np.load(args.mnist, allow_pickle=False).astype(float)
        a, b = fit_image(source)
        optical = OpticalEngine()
        result = reconstruct(a, b, engine=optical)
        np.testing.assert_allclose(result, reconstruct(a, b, strategy="einsum_default"), atol=1e-12)
        print("Reconstruction error", np.linalg.norm(result - source / np.linalg.norm(source)))
        print(optical.stats)
        return

    train, (images, labels) = digits()
    weights = fit_classifier(*train)
    optical = OpticalEngine()
    scores = classify(images, weights, engine=optical)
    reference = classify(images, weights, strategy="einsum_default")
    np.testing.assert_allclose(scores, reference, atol=1e-11, rtol=1e-11)
    print("Correct", np.sum(np.where(scores >= 0, 5, 3) == labels), "of", len(labels))
    print(optical.stats)


if __name__ == "__main__":
    main()
