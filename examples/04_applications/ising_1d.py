"""Explore zero-field Ising correlations with TNEQ or recorded MQC3 estimates, offline."""

import argparse
import sys
from pathlib import Path

import numpy as np

from tneq_mqc import FiniteShotSimulator, OpticalEngine
from tneq_mqc.calibration import PathCalibration, compile_batch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.common.visualization import figure, simulation_args

COUPLINGS = np.linspace(-2, 2, 9)
DISTANCES = (2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49)


def ising_chain(k=2.0, distance=49):
    """Zero field, open boundaries. A common Boltzmann factor cancels in C(r)."""
    t = np.exp(-2 * k)
    transfer = np.array([[1.0, t], [t, 1.0]])
    return [transfer] * distance


def correlation(weights):
    """Compute the mean product of the two endpoint spins."""
    same = weights[..., 0, 0] + weights[..., 1, 1]
    opposite = weights[..., 0, 1] + weights[..., 1, 0]
    return (same - opposite) / (same + opposite)


def parallel_chain(distance):
    """Each layer has a batch axis for nine independent transfer matrices."""
    # Divide by the largest entry for either sign of K. The scale cancels in C(r).
    transfer = np.stack([ising_chain(k, 1)[0] * np.exp(min(0, 2 * k)) for k in COUPLINGS])
    return [transfer] * distance


def packed_plan(layers):
    """Transpose the TNEQ batch into independent chains for the offline layout preview."""
    chains = list(zip(*layers, strict=True))
    return compile_batch(chains, PathCalibration(pack_batch=True, copies=1))


def parallel(args, simulator):
    from tneq_mqc.tneq import contract_chain

    r = args.parallel
    layers = parallel_chain(r)
    engine = OpticalEngine(simulator)
    values = correlation(contract_chain(layers, engine=engine))
    exact = np.tanh(COUPLINGS) ** r
    if args.shots is None:
        np.testing.assert_allclose(values, exact, atol=1e-12, rtol=1e-12)

    # The simulator runs one circuit per input. Compile the packed device graph separately.
    plan = packed_plan(layers)
    print(f"TNEQ simulation used {engine.stats.circuits} separate circuits.")
    print(f"Offline preview fits {plan.batch_size} chains in one {plan.modes}-mode MQC3 graph.")
    print(f"   βJ     simulated C({r})        exact       abs error")
    for k, value, target in zip(COUPLINGS, values, exact, strict=True):
        print(f"{k:+5.1f}    {value:14.7f}   {target:11.7f}    {abs(value - target):.3g}")

    if args.save_dir:
        with figure(args, __file__, f"Nine Ising chains at distance {r}", (8, 4.5)) as fig:
            ax = fig.subplots()
            grid = np.linspace(-2, 2, 301)
            ax.plot(grid, np.tanh(grid) ** r, label="Exact solution")
            ax.scatter(COUPLINGS, values, color="#d4572b", zorder=3, label="TNEQ simulation")
            ax.set(xlabel="Coupling βJ", ylabel=f"Spin correlation C({r})")
            ax.legend()


def recorded_series():
    """Group the published aggregate estimates from three separate 8,192-shot runs."""
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "ising_correlations.csv"
    rows = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    for r in (1, 2, 3):
        points = rows[(rows["chains"] == 9) & (rows["distance"] == r)]
        yield f"C({r})", np.sort(points, order="betaJ")
    for length in (9, 17):
        yield f"{length} matrices", np.sort(rows[rows["matrices"] == length], order="distance")


def recorded(args):
    series = list(recorded_series())
    print("Recorded MQC3 estimates · three circuits, 8,192 shots each")
    print("The first three rows share all shots in one 72-mode circuit.")
    for name, rows in series:
        exact = np.tanh(rows["betaJ"]) ** rows["distance"]
        errors = np.abs(rows["estimate"] - exact)
        print(f"{name:12}  points={len(rows):2}  MAE={errors.mean():.6f}  max={errors.max():.6f}")
    if not args.save_dir:
        return

    with figure(
        args, __file__, "Ising correlations", (13, 4), label="Recorded MQC3 runs · 8,192 shots each"
    ) as fig:
        batch, short, long = fig.subplots(1, 3)
        grid = np.linspace(-2, 2, 301)
        for (name, rows), color in zip(series[:3], ("#008477", "#c24f23", "#0f689e"), strict=True):
            batch.plot(grid, np.tanh(grid) ** rows["distance"][0], color=color)
            batch.scatter(rows["betaJ"], rows["estimate"], color=color, label=name, zorder=3)
        batch.set(
            title="Nine chains in one circuit", xlabel="Coupling βJ", ylabel="Spin correlation C(r)"
        )
        batch.legend()
        for ax, (name, rows) in zip((short, long), series[3:], strict=True):
            r = rows["distance"]
            k = rows["betaJ"][0]
            ax.plot(r, np.tanh(k) ** r, color="#142e43", label="Exact")
            ax.vlines(
                r, rows["ci_low"], rows["ci_high"], color="#0f689e", label="95% bootstrap interval"
            )
            ax.scatter(r, rows["estimate"], color="#0f689e", zorder=3, label="MQC3")
            ax.set(
                title=f"{name} · βJ = {k:.4f}",
                xlabel="Separation r",
                xticks=r[:: len(r) // 4],
                ylim=(0.26, 1.34),
            )
        short.legend()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    points = parser.add_mutually_exclusive_group()
    points.add_argument("--distance", type=int, default=49, help="Bond count, 2–49 (default: 49)")
    points.add_argument("--curve", action="store_true", help="Simulate 11 separations at βJ = 2")
    points.add_argument(
        "--parallel",
        type=int,
        nargs="?",
        const=3,
        choices=(3, 4),
        help="Simulate nine couplings and preview one graph with 3 (default) or 4 matrices per chain",
    )
    points.add_argument(
        "--recorded",
        action="store_true",
        help="Score published MQC3 estimates without TNEQ or device access",
    )
    args = simulation_args(parser)
    if args.recorded:
        if args.shots is not None:
            parser.error("--shots is for simulation only. Recorded runs used 8,192 shots each.")
        return recorded(args)
    if not 2 <= args.distance <= 49:
        parser.error("--distance must be between 2 and 49 for a single optical circuit")

    simulator = FiniteShotSimulator(args.shots, seed=args.seed) if args.shots else None
    if args.parallel:
        return parallel(args, simulator)

    from tneq_mqc.tneq import contract_chain

    distances = DISTANCES if args.curve else (args.distance,)
    values = []
    for r in distances:
        optical = OpticalEngine(simulator)
        weights = contract_chain(ising_chain(distance=r), engine=optical)
        value = correlation(weights)
        values.append(value)
        exact = np.tanh(2.0) ** r
        if args.shots is None:
            np.testing.assert_allclose(value, exact, atol=1e-12, rtol=1e-12)
        stats = optical.stats
        assert stats.circuits == 1 and stats.peak_modes == 2 * (r + 1)
        assert stats.classical_fallbacks == 0 and stats.max_fused_products == r - 1
        print(
            f"C({r}) = {value:.8f}  exact = {exact:.8f}  absolute error = {abs(value - exact):.3g}"
        )
        print(stats)

    if args.save_dir:
        with figure(args, __file__, "Open Ising chain at βJ = 2", (7, 4)) as fig:
            ax = fig.subplots()
            r = np.arange(1, 50)
            ax.plot(r, np.tanh(2.0) ** r, label="Exact solution")
            ax.scatter(distances, values, color="#d4572b", zorder=3, label="Optical contraction")
            ax.set(xlabel="Separation r (bonds)", ylabel="Spin correlation C(r)")
            ax.legend()


if __name__ == "__main__":
    main()
