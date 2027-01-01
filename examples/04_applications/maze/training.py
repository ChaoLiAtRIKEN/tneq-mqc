"""Fit the 16 | 3 | 16 MC_Maze Born machine from a single Jenkins NWB file."""

from __future__ import annotations

import hashlib
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import opt_einsum as oe

from tneq_mqc import MPSBorn

SEED = 1729
BOND = 4
NWB_SHA256 = "a27f84f9c31f077011062fd99a6ced199fdf19e656151f056c3c6244a408a3c4"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_nwb(path):
    """Recreate NLB unit order, firing counts and hand velocity in 14 windows per trial."""
    if _sha256(path) != NWB_SHA256:
        raise ValueError("Expected the Jenkins full train NWB from DANDI 000128/0.220113.0400")

    import h5py
    from scipy.signal import decimate

    with h5py.File(path, "r") as f:
        trials = f["intervals/trials"]
        split = trials["split"][:].astype(str)
        trial_ids = trials["id"][:]
        # Align to the first 5 ms bin at or after movement onset. Pool ten bins
        # at a time. Half-open windows cover [-250, 450) ms relative to this bin.
        anchor = np.ceil((trials["move_onset_time"][:] * 200).round(7)).astype(int) * 5
        edges = anchor[:, None] + np.arange(-250, 451, 50)
        units = f["units"]
        # The published column indices count held-in units before held-out ones.
        order = np.argsort(units["heldout"][:], kind="stable")
        spikes = (units["spike_times"][:] * 1000).round(6).astype(np.int64)
        trains = np.split(spikes, units["spike_times_index"][:-1])
        counts = np.stack([np.diff(np.searchsorted(trains[i], edges)) for i in order], axis=-1)

        # Map acquisition timestamps to the 1 kHz grid, preserving gaps between trials.
        series = f["processing/behavior/hand_vel"]
        data = series["data"]
        ticks = np.rint(series["timestamps"][:] * 1000).astype(int)
        velocity = np.full((ticks[-1] + 1, 2), np.nan)
        velocity[ticks] = data[:].astype(float) * data.attrs["conversion"] + data.attrs.get(
            "offset", 0
        )

    # Match NLB's 500th-order FIR, then average ten 5 ms samples. Each 50 ms
    # velocity window starts 100 ms after its corresponding neural window.
    grid = anchor[:, None] + 100 + np.arange(-250, 450, 5)
    filtered = decimate(velocity, 5, axis=0, n=500, ftype="fir")[grid // 5]
    if not np.isfinite(filtered).all():
        raise ValueError("Hand velocity has a gap within the filter support")
    return counts, filtered.reshape(-1, 14, 10, 2).mean(2), split, trial_ids


def _features(counts, velocities, fit_trials):
    """Use only fit_trials for unit selection, clustering and velocity quantization."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    from sklearn.cluster import KMeans

    rates = counts[fit_trials].sum((0, 1))
    top = np.argsort(-rates, kind="stable")[:32]
    active = counts[..., top] > 0
    corr = np.corrcoef(active[fit_trials].reshape(-1, 32).T)
    dist = squareform(np.clip(1 - np.abs(corr), 0, 1), checks=False)
    order = leaves_list(linkage(dist, method="average", optimal_ordering=True))

    fit = KMeans(n_clusters=8, n_init=40, random_state=SEED)
    centers = fit.fit(velocities[fit_trials].reshape(-1, 2)).cluster_centers_
    # Slowest first. Order the remaining seven clusters by polar angle.
    angle = np.arctan2(centers[:, 1], centers[:, 0])
    angle[np.linalg.norm(centers, axis=1).argmin()] = -np.inf
    centers = centers[angle.argsort()]
    states = ((velocities[..., None, :] - centers) ** 2).sum(-1).argmin(-1)
    return active[..., order].astype(np.uint8), top[order], states, centers


def _patterns(active, states):
    bits = (states[..., None] >> np.arange(2, -1, -1)) & 1
    joint = np.concatenate([active[..., :16], bits, active[..., 16:]], axis=-1)
    return joint.reshape(-1, 35).astype(np.uint8)


def _initial_weights(x):
    """Start with a coherent mixture of four smoothed product states."""
    import torch
    from sklearn.cluster import KMeans

    labels = KMeans(BOND, n_init=6, random_state=SEED).fit_predict(x.astype(float))
    fractions = np.bincount(labels) / len(x)
    means = np.stack([x[labels == k].mean(0) for k in range(BOND)])
    rates = 0.7 * means + 0.3 * x.mean(0)
    amplitudes = np.sqrt(np.stack([1 - rates, rates], axis=-1))
    weights = []
    for i in range(x.shape[1]):
        core = np.eye(BOND)[:, None, :] * amplitudes[:, i, :, None]
        if i == 0:
            core = np.einsum("i,ijk->jk", np.sqrt(fractions), core)[None]
        if i == x.shape[1] - 1:
            core = core.sum(-1, keepdims=True)
        weights.append(torch.nn.Parameter(torch.tensor(core, dtype=torch.float64)))
    return weights


def _dev_loss(model, x):
    """Independent log-likelihood check using the normalized right-canonical MPS."""
    v = np.ones((len(x), 1))
    for col, core in zip(x.T, model.canonical, strict=True):
        v = np.einsum("bi,bij->bj", v, core.transpose(1, 0, 2)[col])
    return float(-2 * np.log2(np.abs(v[:, 0])).mean())


def _fit(x, steps, dev=None):
    """Optimize normalized likelihood with shared TNEQ amplitude and partition graphs."""
    import torch
    from tneq_qc import QCTN, BackendFactory, EngineCommon, TNTensor

    weights = _initial_weights(x)
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    names = [oe.get_symbol(i) for i in range(len(weights))]

    def graph(power):
        dimensions = [w.shape[-1] ** power for w in weights]
        body = "".join(f"{k}-{d}-" for k, d in zip(names, dimensions, strict=True))
        return QCTN("-1-" + body, backend=backend)

    amplitudes, partition = graph(1), graph(2)
    engine = EngineCommon(backend=backend, strategy="einsum_default")
    bits = torch.tensor(x.T.copy(), dtype=torch.long)
    opt = torch.optim.LBFGS(
        weights,
        max_iter=1,
        max_eval=20,
        history_size=24,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-11,
    )

    def closure():
        opt.zero_grad(set_to_none=True)
        for key, w, col in zip(names, weights, bits, strict=True):
            amplitudes.cores_weights[key] = TNTensor(w.permute(1, 0, 2)[col], has_batch=True)
            left, _, right = w.shape
            transfer = torch.einsum("air,bis->abrs", w, w).reshape(left**2, right**2)
            partition.cores_weights[key] = TNTensor(transfer)
        # TNEQ prints the full shape of each site on the first compilation.
        with redirect_stdout(StringIO()):
            psi, z = engine.contract(amplitudes), engine.contract(partition)
        log_norm = (z.tensor * z.scale).squeeze().log()
        log_amp = (psi.tensor * psi.scale).abs().clamp_min(1e-120).log()
        loss = log_norm - 2 * log_amp.mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        return loss

    # Evaluate every second update. The first pass chooses a duration only.
    best_loss, best_step = np.inf, 0
    for step in range(steps + 1):
        if step:
            opt.step(closure)
        if dev is not None and (step % 2 == 0 or step == steps):
            model = MPSBorn([w.detach().numpy() for w in weights])
            score = _dev_loss(model, dev)
            if score < best_loss:
                best_loss, best_step = score, step
            if step - best_step >= 32:
                break
    return MPSBorn([w.detach().numpy() for w in weights]), best_step, best_loss


def train(nwb: Path, out: Path, steps: int = 120) -> None:
    """Select the training duration by trial, refit, and export the untouched validation split."""
    if steps < 1:
        raise ValueError("steps must be a positive integer")
    counts, velocity, split, trial_ids = _read_nwb(nwb)

    import h5py
    import scipy
    import sklearn
    import torch
    from threadpoolctl import threadpool_limits

    train_idx, val_idx = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    perm = np.random.default_rng(SEED).permutation(train_idx)
    dev, inner = perm[:344], perm[344:]
    print(
        f"Selecting up to {steps} training steps on {len(inner)} trials with {len(dev)} for validation"
    )
    with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        x, _, b, _ = _features(counts, velocity, inner)
        _, best, nll = _fit(_patterns(x[inner], b[inner]), steps, _patterns(x[dev], b[dev]))
        print(
            f"Refitting on {len(train_idx)} trials for {best} steps (internal NLL {nll:.6f} bits)"
        )
        x, units, b, centers = _features(counts, velocity, train_idx)
        model, _, _ = _fit(_patterns(x[train_idx], b[train_idx]), best)

    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "born_chi4.npz"
    model.save(checkpoint)
    np.savez_compressed(
        out / "validation.npz",
        trial_id=trial_ids[val_idx],
        units=units,
        centers=centers,
        x=x[val_idx].reshape(-1, 32),
        b=b[val_idx].ravel(),
        v=velocity[val_idx].reshape(-1, 2),
    )
    metadata = {
        "nwb_sha256": NWB_SHA256,
        "checkpoint_sha256": _sha256(checkpoint),
        "sites": len(model.cores),
        "params": sum(core.size for core in model.cores),
        "bond": BOND,
        "seed": SEED,
        "order": [*units[:16].tolist(), "b2", "b1", "b0", *units[16:].tolist()],
        "centroids": centers.tolist(),
        "train_counts": np.bincount(b[train_idx].ravel()).tolist(),
        "train_trials": len(train_idx),
        "train_windows": int(b[train_idx].size),
        "internal_dev_trials": len(dev),
        "max_steps": steps,
        "step": best,
        "internal_nll_bits": nll,
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
    }
    (out / "training.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
