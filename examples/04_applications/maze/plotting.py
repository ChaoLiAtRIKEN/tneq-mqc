"""Optional MC_Maze figure for the recorded and simulated experiments."""

from pathlib import Path

import numpy as np


def _scatter(ax, x, y, limits, color):
    """Only include entries defined in both groups when measuring agreement."""
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    ax.set(xlim=limits, ylim=limits)
    ax.plot(limits, limits, "--", color="#8395a5", lw=1)
    ax.scatter(x, y, s=11, color=color, alpha=0.48, edgecolors="none")
    if len(x) and np.ptp(x) and np.ptp(y):
        label = f"r = {np.corrcoef(x, y)[0, 1]:.3f}"
    else:
        label = "r undefined"
    ax.text(0.04, 0.9, label, va="center", transform=ax.transAxes, weight="bold")


def figure(path: Path, units: np.ndarray, profiles: dict):
    """Compare generated patterns against recorded activity with equal state weights."""
    from matplotlib.figure import Figure

    styles = {
        "cpu": ("Classical", "#17679b"),
        "sim": ("Finite-shot simulation", "#007d71"),
        "qpu": ("MQC3", "#c5541d"),
    }
    methods = [name for name in styles if name in profiles]
    upper = np.triu_indices(len(units), 1)
    modulation, pairs, counts = {}, {}, {}
    for name, data in profiles.items():
        rate = data["rate"]
        modulation[name] = (rate - rate.mean(0)).ravel()
        pairs[name] = data["within"][upper]
        counts[name] = data["count"].mean(0)

    limit = max(0.05, max(np.abs(m).max() for m in modulation.values())) * 1.08
    finite = np.concatenate([v[np.isfinite(v)] for v in pairs.values()])
    lo, hi = finite.min(initial=-0.05), finite.max(initial=0.05)
    pad = (hi - lo) * 0.08
    best = np.nanargmax(pairs["real"]) if np.isfinite(pairs["real"]).any() else None
    fig = Figure(figsize=(11.7, 2.4 * len(methods) + 1.4), layout="constrained")
    fig.suptitle(
        f"MC_Maze · Neural activity across {len(profiles['real']['rate'])} movement states",
        fontsize=15,
    )
    axes = fig.subplots(len(methods), 3, sharex="col", sharey="col", squeeze=False)
    for name, (motion, pair, count) in zip(methods, axes, strict=True):
        label, color = styles[name]
        motion.set_ylabel(label, color=color, weight="bold")
        _scatter(motion, modulation["real"], modulation[name], (-limit, limit), color)
        _scatter(pair, pairs["real"], pairs[name], (lo - pad, hi + pad), color)
        if best is not None and np.isfinite(pairs[name][best]):
            pair.scatter(
                pairs["real"][best], pairs[name][best], s=68, facecolor="none", edgecolor="#192d43"
            )
        count.plot(counts["real"], color="#253748", ls="--", label="Recorded")
        count.plot(counts[name], color=color, lw=2, label="Generated")
        count.legend(loc="upper right", frameon=False, bbox_to_anchor=(1, 0.82), fontsize=9)
        count.set(xlim=(0, len(units)), xticks=np.arange(0, len(units) + 1, 4))
        count.set_ylim(0, 1.3 * max(c.max() for c in counts.values()))
        tv = 0.5 * abs(profiles[name]["count"] - profiles["real"]["count"]).sum(1).mean()
        count.text(
            0.04,
            0.9,
            f"Mean TV across states = {tv:.3f}",
            transform=count.transAxes,
            weight="bold",
            va="center",
        )
        for ax in (motion, pair, count):
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(color="#e8edf1")
    for ax, title in zip(
        axes[0], ["Movement modulation", "Pair correlations", "Population activity"], strict=True
    ):
        ax.set_title(title, weight="bold", pad=10)
    axes[-1, 0].set_xlabel("Recorded change in firing probability")
    axes[-1, 1].set_xlabel("Recorded mean within-state correlation")
    axes[-1, 2].set_xlabel("Active neurons per 50 ms window")
    note = (
        "Scatter plots compare generated (y) and recorded (x) values. "
        "Curves show mean probability across states."
    )
    if best is not None and any(np.isfinite(pairs[name][best]) for name in methods):
        i, j = (units[index[best]] for index in upper)
        note += f" Rings mark units {i} and {j}."
    fig.supxlabel(note, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)
    print("Saved", path)
