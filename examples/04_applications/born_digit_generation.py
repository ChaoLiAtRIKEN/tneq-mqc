"""Train or load an MPS for 3s and 5s and simulate optical sampling of binary images."""

import argparse
import sys
from pathlib import Path

import numpy as np
import opt_einsum as oe
import torch
from tneq_qc import QCTN, BackendFactory, EngineCommon, TNTensor

from tneq_mqc import FiniteShotSimulator, MPSBorn, OpticalEngine
from tneq_mqc.tneq import born_machine_from_mps, sample_discrete

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.common.datasets import digits
from examples.common.visualization import digit_grid, simulation_args


def _initial_weights(bits, rank):
    """Initialize a coherent mixture using smoothed per-cluster pixel counts."""
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        cluster = KMeans(n_clusters=rank, random_state=42, n_init=12).fit_predict(bits)
    freq = np.eye(2)[bits]
    prior = 1.5 * freq.mean(0) + 0.002
    counts = np.bincount(cluster)
    prob = np.stack(
        [(freq[cluster == i].sum(0) + prior) / (count + 1.504) for i, count in enumerate(counts)]
    )
    weights = []
    for i in range(bits.shape[1]):
        core = np.eye(rank)[:, None, :] * np.sqrt(prob[:, i, :, None])
        if i == 0:
            core = (np.sqrt(counts / len(bits)) @ core.reshape(rank, -1)).reshape(1, 2, rank)
        if i == bits.shape[1] - 1:
            core = core.sum(2, keepdims=True)
        weights.append(torch.nn.Parameter(torch.tensor(core)))
    return weights


def fit_born(images, rank=8, steps=20):
    """Fit by maximum likelihood. Compute amplitudes and the partition sum with TNEQ."""
    bits = (np.asarray(images).reshape(-1, 64) >= 8).astype(np.int64)
    weights = _initial_weights(bits, rank)
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    names = [oe.get_symbol(i) for i in range(64)]

    def graph(power):
        widths = [int(w.shape[-1]) ** power for w in weights]
        return QCTN("-1-" + "".join(f"{k}-{d}-" for k, d in zip(names, widths)), backend=backend)

    with torch.random.fork_rng(devices=[]):
        amplitudes, partition = graph(1), graph(2)
    cpu = EngineCommon(backend=backend, strategy="einsum_default")
    opt = torch.optim.Adam(weights, lr=0.006)
    tokens = torch.tensor(bits.T)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for key, w, x in zip(names, weights, tokens, strict=True):
            amplitudes.cores_weights[key] = TNTensor(w.permute(1, 0, 2)[x], has_batch=True)
            left, _, right = w.shape
            transfer = torch.einsum("air,bis->abrs", w, w).reshape(left**2, right**2)
            partition.cores_weights[key] = TNTensor(transfer)
        psi, z = cpu.contract(amplitudes), cpu.contract(partition)
        log_norm = (z.tensor * z.scale).squeeze().log()
        log_abs = (psi.tensor * psi.scale).abs().clamp(min=1e-90).log()
        loss = log_norm - 2 * log_abs.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 2.0)
        opt.step()

    # Pair neighboring pixels into one site with four outcomes per optical step.
    cores = [w.detach().numpy() for w in weights]
    return [
        np.einsum("iak,kbj->iabj", a, b).reshape(a.shape[0], 4, b.shape[2])
        for a, b in zip(cores[::2], cores[1::2])
    ]


def generate(cores, *, engine=None, count=32, seed=42):
    """Sample 32 four-level sites and unpack each outcome into two pixels."""
    if len(cores) != 32 or any(core.ndim != 3 or core.shape[1] != 4 for core in cores):
        raise ValueError("Expected a paired checkpoint with 32 four-level sites")
    model = born_machine_from_mps(cores)
    codes = sample_discrete(model, count, seed=seed, engine=engine)
    return np.stack([codes // 2, codes % 2], axis=-1).reshape(count, 8, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Load a paired 32-site MPSBorn .npz")
    parser.add_argument("--samples", type=int, default=32, help="Number of images (default: 32)")
    parser.add_argument("--output", type=Path, help="Save samples to a new .npy file")
    args = simulation_args(parser)
    if args.samples < 1:
        parser.error("--samples must be positive")
    torch.set_num_threads(1)
    if args.checkpoint:
        cores = MPSBorn.load(args.checkpoint).cores
    else:
        (images, _), _ = digits()
        cores = fit_born(images)

    # Use distinct random streams for simulated measurements and drawing digit pixels.
    simulator = FiniteShotSimulator(args.shots, seed=args.seed + 1000) if args.shots else None
    engine = OpticalEngine(simulator)
    draws = generate(cores, engine=engine, count=args.samples, seed=args.seed)
    print(engine.stats)
    for row in np.hstack(draws[:4]):
        print("".join("██" if pixel else "  " for pixel in row))
    if args.output:
        with args.output.open("xb") as f:
            np.save(f, draws, allow_pickle=False)
    if args.save_dir:
        digit_grid(args, __file__, "Born machine samples", draws)


if __name__ == "__main__":
    main()
