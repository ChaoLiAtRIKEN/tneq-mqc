"""Summarize one 32-bit neural population per 50 ms window, stratified by movement."""

import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[3] / "benchmarks"
REFERENCE = DATA / "mc_maze_reference.json"
SAMPLES = DATA / "mc_maze_samples.csv"
LABELS = {"real": "Recorded neurons", "cpu": "Classical", "sim": "Finite shots", "qpu": "MQC3"}
PAIRS = np.triu_indices(32, 1)


def summarize(joint, counts):
    """The diagonal of X.T @ X counts active windows for each binary variable."""
    size = counts.sum(axis=1)
    if joint.shape != (8, 32, 32) or counts.shape != (8, 33) or np.any(size <= 0):
        raise ValueError("Expected observations in all eight movement states")
    second = joint / size[:, None, None]
    rate = np.diagonal(second, axis1=1, axis2=2)
    sd = np.sqrt(rate * (1 - rate))
    denom = sd[:, :, None] * sd[:, None, :]
    cov = second - rate[:, :, None] * rate[:, None, :]
    corr = np.divide(cov, denom, out=np.full_like(cov, np.nan), where=denom > 0)
    # Require all eight states for an equally weighted correlation. With very few
    # samples a neuron may never change state, making some correlations undefined.
    return {"rate": rate, "within": corr.mean(axis=0), "count": counts / size[:, None]}


def profile(groups):
    groups = [np.asarray(group, dtype=float) for group in groups]
    if any(
        group.ndim != 2 or group.shape[1] != 32 or not np.isin(group, (0, 1)).all()
        for group in groups
    ):
        raise ValueError("Expected binary samples with 32 columns")
    joint = np.stack([x.T @ x for x in groups])
    counts = np.stack([np.bincount(x.sum(axis=1).astype(int), minlength=33) for x in groups])
    return summarize(joint, counts)


def reference(model_dir=None):
    """The packaged reference has sufficient statistics, without raw NWB recordings."""
    if model_dir is None:
        data = json.loads(REFERENCE.read_text())
        return np.array(data["units"]), summarize(
            np.array(data["coactive"]), np.array(data["counts"])
        )
    with np.load(model_dir / "validation.npz", allow_pickle=False) as data:
        x, states = data["x"], data["b"]
        return data["units"], profile([x[states == i] for i in range(8)])


def load_model(model_dir=None):
    from tneq_mqc import MPSBorn

    if model_dir is None:
        return MPSBorn(json.loads(REFERENCE.read_text())["cores"])
    return MPSBorn.load(model_dir / "born_chi4.npz")


def write_batch(stream, offset, draws):
    """Store the binary outcomes of each method, never shots or transport data."""
    writer = csv.writer(stream, lineterminator="\n")
    if offset == 0:
        writer.writerow(["draw", "state", *draws])
    for i, state in np.ndindex(draws["cpu"].shape[:2]):
        patterns = ["".join(map(str, x[i, state])) for x in draws.values()]
        writer.writerow([offset + i, state, *patterns])
    stream.flush()


def read_samples(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if header[:4] != ["draw", "state", "cpu", "sim"] or header[4:] not in ([], ["qpu"]):
            raise ValueError("Expected draw,state,cpu,sim and optional qpu columns")
        methods = header[2:]
        rows = []
        for i, row in enumerate(reader):
            if len(row) != len(header) or row[:2] != [str(i // 8), str(i % 8)]:
                raise ValueError(f"Missing or unordered movement state on row {i + 2}")
            if any(len(word) != 32 or set(word) - {"0", "1"} for word in row[2:]):
                raise ValueError(f"Expected 32 binary digits on row {i + 2}")
            rows.append([list(word) for word in row[2:]])
    if not rows or len(rows) % 8:
        raise ValueError("Expected complete groups of eight states")
    bits = np.array(rows, dtype=np.uint8).reshape(-1, 8, len(methods), 32)
    return {key: bits[:, :, j] for j, key in enumerate(methods)}


def pearson(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def compare(target, generated):
    """Match modulation after centering each neuron's eight conditional rates."""
    a, b = target["rate"], generated["rate"]
    return {
        "modulation": pearson(a - a.mean(0), b - b.mean(0)),
        "pairs": pearson(target["within"][PAIRS], generated["within"][PAIRS]),
        "count_tv": float(np.abs(target["count"] - generated["count"]).sum(1).mean() / 2),
    }


def report(units, profiles):
    for key, data in profiles.items():
        pairs = data["within"][PAIRS]
        n = np.isfinite(pairs).sum()
        top = "unavailable"
        if n:
            k = np.nanargmax(pairs)
            i, j = units[PAIRS[0][k]], units[PAIRS[1][k]]
            top = f"{i} and {j} (r = {pairs[k]:.4f})"
        print(f"{LABELS[key]}: highest correlation {top}, {n}/496 pairs defined")
        if key != "real":
            metrics = compare(profiles["real"], data)
            for name, value in metrics.items():
                label = {
                    "modulation": "Modulation r",
                    "pairs": "Pair agreement r",
                    "count_tv": "Mean active-count TV",
                }[name]
                print("  " + label, "n/a" if value is None else f"{value:.6f}")
