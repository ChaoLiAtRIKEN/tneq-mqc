"""Common command-line options and optional PNG figures for the offline applications."""

from contextlib import contextmanager
from importlib.util import find_spec
from math import ceil
from pathlib import Path


def simulation_args(parser):
    """Add display and sampling options, keeping the training seed fixed."""
    parser.add_argument("--shots", type=int, help="Simulated shots per circuit (default: ideal)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument("--save-dir", type=Path, help="Save a new PNG in this directory")
    args = parser.parse_args()
    if args.shots is not None and args.shots < 2:
        parser.error("--shots must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.save_dir and find_spec("matplotlib") is None:
        parser.error("PNG export needs Matplotlib. Run python -m pip install -e '.[plots]'")
    return args


@contextmanager
def figure(args, script, title, size, *, label=None):
    """Save an explicitly requested figure without importing a GUI backend."""
    from matplotlib.figure import Figure

    path = args.save_dir / (Path(script).stem + ".png")
    label = label or (
        "Ideal simulation" if args.shots is None else f"Simulation · {args.shots:,} shots/circuit"
    )
    fig = Figure(figsize=size, layout="constrained")
    fig.suptitle(f"{title} · {label}")
    yield fig
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)
    print("Saved", path)


def digit_grid(args, script, title, images, *, labels=None, predictions=None):
    """Show every digit in batch order, marking incorrect predictions in red."""
    cols = min(8, len(images))
    rows = ceil(len(images) / cols)
    size = (max(6, cols * 1.2), 0.6 + rows * (1.45 if labels is not None else 1.2))
    with figure(args, script, title, size) as fig:
        for i, ax in enumerate(fig.subplots(rows, cols, squeeze=False).flat):
            ax.set_axis_off()
            if i >= len(images):
                continue
            ax.imshow(
                images[i],
                cmap="gray_r",
                interpolation="nearest",
                vmin=0,
                vmax=1 if labels is None else 16,
            )
            if labels is not None:
                correct = labels[i] == predictions[i]
                ax.set_title(
                    f"{labels[i]} → {predictions[i]}",
                    fontsize=10,
                    color="#22565f" if correct else "#c12d35",
                )
