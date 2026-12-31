"""Compare one product per circuit with automatic fusion of a TNEQ matrix chain."""

import argparse

import numpy as np

from tneq_mqc import OpticalEngine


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


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from tneq_mqc.tneq import contract_chain

    chain = orthogonal_chain()
    reference = np.linalg.multi_dot(chain)
    print(f"NumPy result = {reference.item():.8f}")

    # The full chain needs one mode at each end and twelve groups of eight in between.
    for label, engine in [
        ("One product at a time", OpticalEngine(fusion_depth=1)),
        ("Automatic fusion", OpticalEngine()),
    ]:
        result = contract_chain(chain, engine=engine)
        np.testing.assert_allclose(result, reference, atol=1e-12, rtol=1e-12)
        stats = engine.stats
        assert stats.optical_products == 12 and stats.classical_fallbacks == 0
        if engine.fusion_depth == 1:
            assert stats.circuits == 12 and stats.max_fused_products == 1
        else:
            assert stats.circuits == 1 and stats.max_fused_products == 12
            assert stats.peak_modes == 98
        print(
            f"{label}  result = {result.item():.8f}  circuits = {stats.circuits}  "
            f"peak modes = {stats.peak_modes}  products per circuit = {stats.max_fused_products}"
        )


if __name__ == "__main__":
    main()
