"""Offline evidence check. Rebuild layout digests and re-score published QPU outputs.

No vendor client, captured raw shots, credentials or optional TNEQ checkout required.
The returned graph and measurement checks were performed during acquisition.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from qpu_cases import cases, references, stress_cases, stress_references

from tneq_mqc import HardwareExecutor, OpticalEngine, PathCalibration
from tneq_mqc.calibration import graph_digest

HERE = Path(__file__).resolve().parent


def unpack(values):
    y = np.asarray(values["real"])
    return y if values["imag"] is None else y + 1j * np.asarray(values["imag"])


def fit_probes(rows):
    """Reproduce the variance law from separate probe-path averages."""
    points = [(p["k"] + 1, p["terminal"]) for p in rows]
    for p in rows:
        points.extend(enumerate(p["writes"], 1))
    x, y = zip(*points)
    snapshot = PathCalibration.fit(x, y)
    expected = PathCalibration()
    np.testing.assert_allclose(
        [snapshot.initial_variance, snapshot.variance_per_step],
        [expected.initial_variance, expected.variance_per_step],
        rtol=1.0e-12,
    )
    return snapshot


def verify(row):
    """Check the native graph identity independently of the published estimate."""
    name, seed = row["name"], row["seed"]
    profile = PathCalibration(**row["calibration"])
    observed = []

    class Preview(HardwareExecutor):
        def sample_graph(self, graph):
            observed.append(graph_digest(graph))
            modes = sum(op.readout for op in graph.proto().operations)
            # Synthetic, independent columns for a shape trace only.
            return np.random.default_rng(88).normal(size=(64, modes))

    executor = Preview(shots=row["shots"], calibration=profile)
    engine = OpticalEngine(executor, max_modes=row["max_modes"], allow_fallback=False)
    task = (cases(seed) | stress_cases(seed))[name]
    task(engine)
    if asdict(engine.stats) != row["stats"] or observed != row["graph_sha256"]:
        raise ValueError(f"Layout or dispatch changed for {name} (seed {seed})")
    target = (references(seed) | stress_references(seed))[name]
    result = unpack(row["result"])
    if target.shape != result.shape:
        raise ValueError("Wrong output shape")
    l2 = np.linalg.norm(result - target) / np.linalg.norm(target)
    overlap = (
        abs(np.vdot(result, target)) ** 2 / (np.linalg.norm(result) * np.linalg.norm(target)) ** 2
    )
    expected = row["scores"]
    np.testing.assert_allclose(
        [l2, overlap], [expected["relative_l2"], expected["fidelity"]], atol=1.0e-12
    )
    return float(l2)


def main():
    with (HERE / "qpu_results.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    probes = [row for row in rows if row["phase"] == "probe"]
    if [p["k"] for p in probes] != [2, 4, 8, 16]:
        raise ValueError("Incomplete calibration records")
    snapshot = fit_probes(probes)
    print(
        f"Variance intercept {snapshot.initial_variance:.6f}, increment {snapshot.variance_per_step:.6f}"
    )
    suite = [row for row in rows if row["phase"] == "validation"]
    if len(suite) != 20 or len({(r["name"], r["seed"]) for r in suite}) != 20:
        raise ValueError("Incomplete validation records")
    jobs = 0
    for row in suite:
        error = verify(row)
        jobs += row["stats"]["circuits"]
        print(f"{row['seed']:>8}  {row['name']:<10}  relative error {error:7.3%}")
    if jobs != 23:
        raise ValueError("Unexpected graph count")
    print(f"Checked {len(suite)} outputs and {jobs} graph digests offline.")
    runs = [
        r for r in rows if r.get("name") == "dense33" and r["phase"] in ("validation", "repeat")
    ]
    if len(runs) != 3 or any(r["graph_sha256"] != runs[0]["graph_sha256"] for r in runs):
        raise ValueError("Incorrect 33x33 repetition")
    for row in runs:
        if row["phase"] == "repeat":
            verify(row)
    avg = np.mean([unpack(r["result"]) for r in runs], axis=0)
    ref = stress_references(runs[0]["seed"])["dense33"]
    ratio = np.linalg.norm(avg - ref) / np.linalg.norm(ref)
    print(f"Three 33x33 estimates, relative error of their mean {ratio:.3%}")
    for row in rows:
        if row["phase"] == "integration":
            ref = unpack(row["reference"])
            obs = unpack(row["result"])
            l2 = np.linalg.norm(obs - ref) / np.linalg.norm(ref)
            np.testing.assert_allclose(l2, row["scores"]["relative_l2"], atol=1.0e-12)
            print(f"{row['name']} relative error against saved reference {l2:.3%}")
    total = sum(len(row["graph_sha256"]) for row in rows)
    if total != 40:
        raise ValueError("Incomplete acquisition summary")
    print(
        f"Campaign contains {total} graphs, {sum(row['shots'] * len(row['graph_sha256']) for row in rows)} shots."
    )


if __name__ == "__main__":
    main()
