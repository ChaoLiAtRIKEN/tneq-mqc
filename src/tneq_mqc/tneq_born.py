"""TNEQ model import and batched optical sampling for open-boundary MPS."""

from __future__ import annotations

import numpy as np
import torch
from tneq_qc import BackendFactory, BornMachine, TNTensor

from .born import MPSBorn
from .engine import OpticalEngine
from .networks import contract_chain
from .strategy import _site_graph, as_mps


def born_machine_from_mps(cores) -> BornMachine:
    """Embed (left, physical, right) cores in a CPU PyTorch BornMachine.

    The MPS needs a common physical dimension and uniform internal bond.
    Each fresh input is |0>. Only the corresponding slice of each TNEQ
    gate is populated. The final one-site gate keeps the original bond
    basis so that seeded finite-shot simulations use the same circuits.
    """
    mps = cores if isinstance(cores, MPSBorn) else MPSBorn(cores)
    n, k = len(mps.cores), mps.k
    bond = mps.cores[0].shape[2]
    if any(a.shape[2] != bond for a in mps.cores[:-1]):
        raise ValueError("Expected a uniform internal bond dimension")
    dtype = mps.cores[0].dtype.name
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype=dtype)
    with torch.random.fork_rng(devices=[]):
        model = BornMachine(_site_graph(n, bond, k), k, backend=backend).auto_init()
    tn = model._submodules["tn"]
    weights = []
    for i, ((_, gate), core) in enumerate(zip(tn.named_cores(), mps.cores, strict=True)):
        data = np.zeros(gate.shape, dtype=core.dtype)
        if n == 1:
            data[0] = core[0, :, 0]
        elif i == n - 1:
            data[:] = core[:, :, 0]
        elif i == 0:
            data[0, 0] = core[0]
        else:
            data[:, 0] = core
        weights.append(TNTensor(torch.from_numpy(data)))
    tn.set_cores(weights)
    return model


class _PrefixProducts:
    """Send each batched prefix update through the active TNEQ strategy."""

    def __init__(self, engine):
        self.engine = engine

    def matmul(self, prefix, core):
        return contract_chain([prefix, core], engine=self.engine)


def _sampler(model, engine):
    if getattr(model, "_mx_graph", None) is not None:
        raise ValueError("Use TNEQ's general sampler for custom measurement layouts")
    return as_mps(model, engine=_PrefixProducts(engine))


def sample_discrete(
    model: BornMachine, num_samples: int, seed=0, engine: OpticalEngine | None = None
) -> np.ndarray:
    """Return integer outcomes of shape (num_samples, sites) from a TNEQ model.

    Prepare a fresh right-canonical snapshot on the host. For each site a
    single QCTN contract call advances all samples and candidate values.
    Optical mode limits can split that call into several circuits. Host-side
    normalization and seeded draws select the next prefixes.
    """
    return _sampler(model, engine).sample_discrete(num_samples, seed=seed)


def sample(
    model: BornMachine,
    num_samples: int,
    seed=0,
    bounds=(-5, 5),
    grid_size=1001,
    legacy=False,
    *,
    engine: OpticalEngine | None = None,
) -> np.ndarray:
    """Draw continuous Hermite samples with the same batched TNEQ prefix updates.

    The host evaluates the grid and inverts the CDF. Set legacy=True to
    reproduce the interpolation convention of the pinned TNEQ revision.
    """
    return _sampler(model, engine).sample(
        num_samples, seed=seed, bounds=bounds, grid_size=grid_size, legacy=legacy
    )
