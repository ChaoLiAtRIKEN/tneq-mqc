"""Simulate a batch one item at a time and preview how a graph packs independent items."""

import argparse
from itertools import pairwise

import numpy as np

from tneq_mqc import OpticalEngine, PathCalibration
from tneq_mqc.calibration import capacity, compile_batch


def shared_matrix():
    """Use fresh inputs with the same dimensions as the four-product hardware example."""
    rng = np.random.default_rng(42)
    left = rng.uniform(-1, 1, (4, 3, 3))
    right = rng.uniform(-1, 1, (1, 3, 3))

    engine = OpticalEngine()
    result = engine.einsum("bij,bjk->bik", left, right)
    np.testing.assert_allclose(result, left @ right, atol=1e-12, rtol=1e-12)
    assert engine.stats.circuits == 4 and engine.stats.classical_fallbacks == 0
    print(
        f"Four products with a shared 3 × 3 matrix used {engine.stats.circuits} simulated circuits."
    )

    # Each pair occupies its own nine modes in the same graph.
    pairs = [[a, right[0]] for a in left]
    plan = compile_batch(pairs, PathCalibration())
    assert plan.batch_size == 4 and plan.modes == 36
    print(f"Graph preview for {plan.batch_size} products together uses {plan.modes} modes.")


def classifier_chains():
    """Use synthetic matrices with the dimensions of the digit classifier."""
    rng = np.random.default_rng(16)
    widths = (1, 4, 4, 4, 1)
    layers = [rng.normal(size=(20, m, n)) for m, n in pairwise(widths)]

    # Fusion combines the three products within each item.
    engine = OpticalEngine()
    scores = engine.chain(layers)
    a, b, c, d = layers
    np.testing.assert_allclose(scores, a @ b @ c @ d, atol=1e-12, rtol=1e-12)
    assert engine.stats.max_fused_products == 3 and engine.stats.classical_fallbacks == 0
    assert engine.stats.circuits == 20 and engine.stats.peak_modes == 14
    print(f"Twenty fused chains used {engine.stats.circuits} simulated circuits of 14 modes each.")

    # Packing puts several independent chains on disjoint paths in one graph.
    chains = list(zip(*layers, strict=True))
    slots = capacity(widths, max_modes=100)
    profile = PathCalibration()
    plans = [compile_batch(chains[i : i + slots], profile) for i in range(0, len(chains), slots)]
    sizes = [plan.batch_size for plan in plans]
    peak = max(plan.modes for plan in plans)
    assert sizes == [7, 7, 6] and peak == 98
    print(f"Graph previews hold {sizes} chains with a peak of {peak} modes.")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print("Synthetic inputs match the dimensions used in the hardware examples.")
    print("The simulator runs each item separately. The packed graphs are compiled offline only.")
    shared_matrix()
    classifier_chains()


if __name__ == "__main__":
    main()
