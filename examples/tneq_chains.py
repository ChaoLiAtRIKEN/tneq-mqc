"""Contract four QCTN chains with the TNEQ optical strategy, offline by default."""

import numpy as np

from tneq_mqc import OpticalEngine
from tneq_mqc.tneq import contract_chain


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
    """Return the matrix product in row-column order, including nonsymmetric outputs."""
    return contract_chain(matrices, engine=optical)


def main():
    a, b = np.random.default_rng(20261231).uniform(-1, 1, (2, 33, 33))
    x, y = np.random.default_rng(42).uniform(-1, 1, (2, 98))
    chain = orthogonal_chain()
    # The original dot-product graph placed y on the reference side.
    for name, matrices, reference, modes in [
        ("Matrix multiplication", [a, b], a @ b, 99),
        ("Inner product", [y[None, :], x[:, None]], x @ y, 100),
        ("Orthogonal", chain, np.linalg.multi_dot(chain).item(), 98),
        ("Ising", ising_chain(), np.tanh(2.0) ** 49, 100),
    ]:
        optical = OpticalEngine()
        result = contract(matrices, optical)
        if name == "Ising":
            result = correlation(result)
        stats = optical.stats
        np.testing.assert_allclose(result, reference, atol=1e-12, rtol=1e-12)
        assert stats.circuits == 1 and stats.peak_modes == modes
        assert stats.classical_fallbacks == 0 and stats.max_fused_products == len(matrices) - 1
        print(name, np.squeeze(result) if np.size(result) == 1 else result.shape, stats)


if __name__ == "__main__":
    main()
