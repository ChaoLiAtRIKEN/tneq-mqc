"""Compare finite-shot TNEQ estimates with NumPy for two fixed inputs.

Each budget gives one simulated estimate. The hardware chart in docs/experiments.md
averages the decoded outputs of successive runs.
"""

import argparse

import numpy as np

from tneq_mqc import FiniteShotSimulator, OpticalEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shots",
        type=int,
        nargs="+",
        default=[256, 1024, 4096],
        help="Shot counts per circuit (default: 256 1024 4096)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Simulator seed (default: 42)")
    args = parser.parse_args()
    if min(args.shots) < 2:
        parser.error("each shot count must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    from tneq_mqc.tneq import contract_chain

    a, b = np.random.default_rng(20261231).uniform(-1, 1, (2, 33, 33))
    x, y = np.random.default_rng(42).uniform(-1, 1, (2, 98))
    # Keep y on the reference side of the original inner-product graph.
    for name, matrices, reference, modes in [
        ("33 × 33 matrix product", [a, b], a @ b, 99),
        ("98-dimensional inner product", [y[None, :], x[:, None]], x @ y, 100),
    ]:
        ideal = OpticalEngine()
        exact = contract_chain(matrices, engine=ideal)
        np.testing.assert_allclose(exact, reference, atol=1e-12, rtol=1e-12)
        assert ideal.stats.circuits == 1 and ideal.stats.peak_modes == modes
        assert ideal.stats.classical_fallbacks == 0
        norm = np.linalg.norm(reference)
        print(f"{name}  modes = {modes}  NumPy norm = {norm:.6f}")

        # Restart the same random stream so larger budgets include the earlier draws.
        for shots in args.shots:
            engine = OpticalEngine(FiniteShotSimulator(shots, seed=args.seed))
            estimate = contract_chain(matrices, engine=engine)
            assert engine.stats.total_shots == shots and engine.stats.classical_fallbacks == 0
            error = np.linalg.norm(estimate - reference) / norm
            print(f"  shots = {shots:6d}  relative error = {error:.3%}")

    print("Sampling noise can increase the error at an individual step.")


if __name__ == "__main__":
    main()
