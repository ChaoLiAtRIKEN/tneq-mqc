"""Reproduce MC_Maze neural generation. The default only analyzes saved binary samples."""

import argparse
import sys
from contextlib import nullcontext
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

# Keep the same sibling imports in direct-script and python -m execution.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "examples.04_applications"

from .maze import records


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--recorded",
        nargs="?",
        type=Path,
        const=records.SAMPLES,
        metavar="CSV",
        help="Analyze the bundled experiment (default) or a new output CSV",
    )
    action.add_argument(
        "--simulate", action="store_true", help="Generate classical and finite-shot samples"
    )
    action.add_argument(
        "--train", type=Path, metavar="NWB", help="Fit on the Jenkins train file and exit"
    )
    action.add_argument(
        "--submit", action="store_true", help="Also generate on a live device via --transport"
    )
    parser.add_argument(
        "--transport", metavar="MODULE:FACTORY", help="Trusted deployment adapter for --submit"
    )
    parser.add_argument(
        "--per-state", type=int, help="Draws per movement state (simulation 128, live 5)"
    )
    parser.add_argument("--shots", type=int, help="Shots per circuit (default 8192)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Training destination or model to use instead of the bundled one",
    )
    parser.add_argument(
        "--steps", type=int, help="Maximum training steps for model selection (default 120)"
    )
    parser.add_argument(
        "--output", type=Path, metavar="CSV", help="Write new draws, one batch at a time"
    )
    parser.add_argument("--save-dir", type=Path, help="Save the comparison plot as mc_maze.png")
    args = parser.parse_args(argv)
    if args.submit != (args.transport is not None):
        parser.error("--submit and --transport must be supplied together")
    generating = args.simulate or args.submit
    if not generating and any(v is not None for v in (args.shots, args.per_state, args.output)):
        parser.error("--shots, --per-state and --output require --simulate or --submit")
    if args.train is None and args.steps is not None:
        parser.error("--steps requires --train")
    if args.train is not None and args.save_dir:
        parser.error("Use --save-dir during simulation or replay after training")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.shots is not None and not 2 <= args.shots < 2**31:
        parser.error("--shots must be between 2 and 2147483647")
    if args.per_state is not None and args.per_state < 1:
        parser.error("--per-state must be positive")
    if args.submit and args.output is None:
        args.output = Path("runs/mc-maze-hardware.csv")
    if args.output and args.output.exists():
        parser.error(f"Choose a new output file. {args.output} already exists")
    if args.save_dir:
        if (args.save_dir / "mc_maze.png").exists():
            parser.error("Choose a fresh --save-dir or move the previous mc_maze.png")
        if find_spec("matplotlib") is None:
            parser.error("PNG export needs the plots extra")
    if not generating and not args.train:
        args.recorded = args.recorded or records.SAMPLES
        if args.recorded == records.SAMPLES and args.model_dir:
            parser.error("The bundled draws must use the bundled validation reference")
    return args


def live_executor(args, shots):
    from tneq_mqc import HardwareExecutor, PathCalibration

    # Reuse the same explicit opt-in transport boundary as the single-job example.
    run_qpu = import_module("examples.05_hardware.run_qpu")
    return HardwareExecutor(
        shots=shots,
        enabled=True,
        calibration=PathCalibration(copies=1),
        transport=run_qpu.load_transport(args.transport),
    )


def run(args):
    from .maze.sampling import CIRCUITS, PER_BATCH, generate

    model = records.load_model(args.model_dir)
    per_state = args.per_state or (5 if args.submit else 128)
    shots = args.shots or 8192
    batches = (per_state + PER_BATCH - 1) // PER_BATCH
    circuits = CIRCUITS * batches
    print(
        f"{'Live MQC3 + simulation' if args.submit else 'Simulation only'}: "
        f"{circuits} circuits x {shots:,} shots = {circuits * shots:,} shots per backend",
        flush=True,
    )
    hardware = live_executor(args, shots) if args.submit else None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") if args.output else nullcontext() as stream:

        def save(batch, draws):
            if stream:
                records.write_batch(stream, (batch - 1) * PER_BATCH, draws)
            if args.submit:
                print(f"Saved batch {batch}/{batches} to {args.output}", flush=True)

        return generate(model, per_state, shots, hardware=hardware, on_batch=save)


def main(argv=None):
    args = options(argv)
    if args.train:
        from .maze.training import train

        out = args.model_dir or Path("runs/mc-maze-model")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise SystemExit("Training needs a new or empty --model-dir")
        train(args.train, out, args.steps or 120)
        print("Saved model and validation split to", out)
        return
    units, baseline = records.reference(args.model_dir)
    if args.recorded:
        print("Offline replay from", args.recorded.name)
        draws = records.read_samples(args.recorded)
    else:
        draws = run(args)
    print(f"{len(draws['cpu'])} patterns per state, 8 movement states, 32 neurons")
    profiles = {"real": baseline}
    for name, x in draws.items():
        profiles[name] = records.profile(x.transpose(1, 0, 2))
    records.report(units, profiles)
    if args.save_dir:
        from .maze.plotting import figure

        figure(args.save_dir / "mc_maze.png", units, profiles)


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as err:
        raise SystemExit(
            f"Missing {err.name}. See docs/mc-maze.md for optional dependencies."
        ) from None
    except (OSError, ValueError) as err:
        raise SystemExit(str(err)) from None
