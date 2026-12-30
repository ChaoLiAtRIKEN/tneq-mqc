"""Contract two QCTN chains with the TNEQ optical strategy, offline by default."""

from string import ascii_lowercase, ascii_uppercase

import numpy as np
import torch
from tneq_qc import QCTN, BackendFactory, EngineCommon, TNTensor

from tneq_mqc import OpticalEngine, use_engine


def orthogonal_chain():
    """Two vectors and eleven real orthogonal matrices from the MQC3 benchmark."""
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, (1, 8))
    y = rng.uniform(-1, 1, (8, 1))
    matrices = []
    for _ in range(11):
        q, r = np.linalg.qr(rng.standard_normal((8, 8)))
        matrices.append(q * np.where(np.diag(r) < 0, -1.0, 1.0))
    return [x, *matrices, y]


def ising_chain(k=2.0, distance=49):
    """Zero field, open boundaries. A common Boltzmann factor cancels in C(r)."""
    t = np.exp(-2 * k)
    transfer = np.array([[1.0, t], [t, 1.0]])
    return [transfer] * distance


def correlation(weights):
    same = weights[0, 0] + weights[1, 1]
    opposite = weights[0, 1] + weights[1, 0]
    return (same - opposite) / (same + opposite)


def contract(matrices, optical):
    """Build a TNEQ graph. Only the strategy chooses the execution order."""
    names = (ascii_uppercase + ascii_lowercase)[: len(matrices)]
    graph = f"-{matrices[0].shape[0]}-" + "".join(
        f"{name}-{a.shape[1]}-" for name, a in zip(names, matrices, strict=True)
    )
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    net = QCTN(graph, backend=backend)
    for name, a in zip(names, matrices, strict=True):
        net.cores_weights[name] = TNTensor(torch.tensor(a, dtype=torch.float64))
    with torch.no_grad(), use_engine(optical):
        value = EngineCommon(backend=backend, strategy="mqc").contract(net)
    # TNEQ orders the two open indices. Both observables are transpose invariant.
    return (value.tensor * value.scale).numpy()


def main():
    chain = orthogonal_chain()
    for name, matrices, observe, reference, modes in [
        ("Orthogonal", chain, np.ndarray.item, np.linalg.multi_dot(chain).item(), 98),
        ("Ising", ising_chain(), correlation, np.tanh(2.0) ** 49, 100),
    ]:
        optical = OpticalEngine()
        result = observe(contract(matrices, optical))
        stats = optical.stats
        np.testing.assert_allclose(result, reference, atol=1e-12, rtol=1e-12)
        assert stats.circuits == 1 and stats.peak_modes == modes
        assert stats.classical_fallbacks == 0 and stats.max_fused_products == len(matrices) - 1
        print(f"{name}   {result:.10f}   {stats}")


if __name__ == "__main__":
    main()
