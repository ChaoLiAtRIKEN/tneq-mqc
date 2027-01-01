"""Sample 16 neurons on either side of three fixed hand-movement bits."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from tneq_mqc import FiniteShotSimulator, HardwareExecutor, MPSBorn, OpticalEngine
from tneq_mqc.tneq import as_mps, born_machine_from_mps, contract_chain

BLOCKS = (3, 3, 3, 3, 4)
CIRCUITS = 1 + 2 * len(BLOCKS)
PER_BATCH = 5  # Each arm needs 60 modes plus one mode per row, at most 40 rows.


def _mixed_model(model):
    """Move the canonical center to the three behavior sites of a TNEQ Born machine."""
    shapes = [(1, 2, 4)] + [(4, 2, 4)] * 33 + [(4, 2, 1)]
    if [a.shape for a in model.cores] != shapes or np.iscomplexobj(model.cores[0]):
        raise ValueError("Expected 35 real binary sites with bond dimension 4")
    cores = list(as_mps(born_machine_from_mps(model)).canonical)
    # Right-canonical cores already contract to identity from the right. Sweep
    # the first 16 sites so their unobserved bits can likewise be summed away.
    for j in range(16):
        a = cores[j]
        q, r = np.linalg.qr(a.reshape(-1, a.shape[-1]))
        cores[j] = q.reshape(*a.shape[:2], -1)
        cores[j + 1] = np.einsum("ij,jkb->ikb", r, cores[j + 1])
    left = [a.transpose(2, 1, 0) for a in reversed(cores[:16])]
    return cores[16:19], left, cores[19:]


def _expand(cores):
    """Preserve earlier binary outcomes while appending the next outcome."""
    return [np.kron(np.eye(2**j), a.reshape(len(a), -1)) for j, a in enumerate(cores)]


def _contract(chain, executor):
    """Fuse the entire chain into one TNEQ-MQC circuit, or use exact CPU arithmetic."""
    if executor is None:
        return np.linalg.multi_dot(chain)
    engine = OpticalEngine(executor=executor, max_circuits=1, allow_fallback=False)
    # The pinned TNEQ compiler prints its strategy search on every block.
    with redirect_stdout(StringIO()):
        result = contract_chain(chain, strategy="mqc", engine=engine)
    stats = engine.stats
    if (
        stats.circuits != 1
        or stats.max_fused_products != len(chain) - 1
        or stats.peak_modes != len(chain[0]) + sum(a.shape[1] for a in chain)
        or stats.total_shots != executor.shots
        or stats.classical_fallbacks
    ):
        raise RuntimeError("Expected one fused optical circuit without fallback")
    return result


def _normalize(rows):
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Invalid conditional amplitudes")
    return rows / norms


def _draw(branches, uniforms):
    """Choose one outcome for each row from squared bond-vector lengths."""
    weights = (branches**2).sum(axis=2)
    total = weights.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(total) & (total > 0)):
        raise ValueError("Cannot sample an empty or nonfinite distribution")
    cdf = np.cumsum(weights / total, axis=1)
    cdf[:, -1] = 1.0
    choices = (cdf <= uniforms[:, None]).sum(axis=1)
    return choices, _normalize(branches[np.arange(len(choices)), choices])


def _arm(cores, state, uniforms, executor):
    """Sample successive blocks, feeding each selected branch into the next circuit."""
    bits = []
    start = 0
    for width, u in zip(BLOCKS, uniforms, strict=True):
        chain = [state, *_expand(cores[start : start + width])]
        amplitudes = _contract(chain, executor).reshape(len(state), 2**width, -1)
        outcomes, state = _draw(amplitudes, u)
        bits.append((outcomes[:, None] >> np.arange(width - 1, -1, -1)) & 1)
        start += width
    return np.hstack(bits).astype(np.uint8)


def _sample(model, labels, uniforms, executor):
    center, left, right = model
    matrices = _contract(_expand(center), executor).reshape(4, 8, 4).transpose(1, 0, 2)
    conditioned = matrices[labels]

    # Drawing a column by its squared norm gives the correct left marginal.
    _, state = _draw(conditioned.transpose(0, 2, 1), uniforms[0])
    split = 1 + len(BLOCKS)
    x = _arm(left, state, uniforms[1:split], executor)[:, ::-1]

    # Discard the auxiliary column. Rebuild the boundary from the sampled left
    # bits and the full measured matrix to retain dependencies across halves.
    state = np.ones((len(x), 1))
    for core, bit in zip(reversed(left), x.T, strict=True):
        state = _normalize(np.einsum("ni,nij->nj", state, core.transpose(1, 2, 0)[bit]))
    state = _normalize(np.einsum("ni,nij->nj", state, conditioned))
    y = _arm(right, state, uniforms[split:], executor)
    return np.hstack([x, y]).reshape(-1, 8, 32)


def generate(
    model: MPSBorn,
    per_state: int = 128,
    shots: int = 8192,
    *,
    hardware: HardwareExecutor | None = None,
    on_batch=None,
) -> dict[str, np.ndarray]:
    """Return (replicate, movement state, neuron) bits for CPU, simulation and optional QPU.

    Pass on_batch(index, draws) to save each completed batch. Indices start at 1.
    """
    if not isinstance(per_state, int) or per_state < 1:
        raise ValueError("per_state must be a positive integer")
    if hardware is not None and (
        not isinstance(hardware, HardwareExecutor)
        or hardware.shots != shots
        or hardware.calibration is None
        or hardware.calibration.copies != 1
    ):
        raise ValueError("Use a calibrated HardwareExecutor with matching shots and copies=1")
    model = _mixed_model(model)
    batches = []
    for batch, start in enumerate(range(0, per_state, PER_BATCH), 1):
        labels = np.tile(np.arange(8), min(PER_BATCH, per_state - start))
        # The three methods share uniforms but evolve along their own trajectories.
        uniforms = np.random.default_rng(51000 + batch).random((CIRCUITS, len(labels)))
        simulator = FiniteShotSimulator(shots, seed=61000 + batch)
        samples = {
            "cpu": _sample(model, labels, uniforms, None),
            "sim": _sample(model, labels, uniforms, simulator),
        }
        if hardware is not None:
            samples["qpu"] = _sample(model, labels, uniforms, hardware)
        batches.append(samples)
        if on_batch is not None:
            on_batch(batch, samples)
    return {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
