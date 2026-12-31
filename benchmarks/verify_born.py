"""Check the two published Born experiments offline from decoded probabilities."""

import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = np.array(["00", "01", "10", "11"])
METHODS = ("classic", "finite", "qpu")
INPUTS = ("3A", "3B", "3C", "3D", "5A", "5B", "5C", "5D")


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def probabilities(rows, prefix):
    p = np.array([[row[f"{prefix}_{pair}"] for pair in PAIRS] for row in rows], dtype=float)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability")
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)
    return p


def variation(rows, p, reference, field):
    tv = 0.5 * np.abs(p - reference).sum(axis=1)
    np.testing.assert_allclose(tv, [float(r[field]) for r in rows], rtol=0, atol=1e-12)
    return tv


def conditionals(rows):
    """Experiment A uses the same 32 input images at three independent sites."""
    sites = (7, 18, 26)
    keys = [(int(r["site"]), int(r["row"])) for r in rows]
    np.testing.assert_array_equal(keys, list(product(sites, range(1, 33))))
    indices = [r["test_set_index"] for r in rows]
    np.testing.assert_array_equal(indices, indices[:32] * 3)
    cpu, qpu = (probabilities(rows, method) for method in ("cpu", "qpu"))
    for method, p in (("cpu", cpu), ("qpu", qpu)):
        np.testing.assert_array_equal(PAIRS[p.argmax(1)], [r[f"{method}_top_pair"] for r in rows])
    tv = variation(rows, qpu, cpu, "tv").reshape(3, 32)
    return tv.mean(axis=1), np.count_nonzero(cpu.argmax(1) == qpu.argmax(1))


def completions(images, steps):
    """Replay all 16 decisions per draw. Compare only the 32 generated pixels."""
    draws = list(product(INPUTS, range(1, 5)))
    np.testing.assert_array_equal([(r["input"], int(r["draw"])) for r in images], draws)
    keys = [
        (int(r["step"]), int(r["site"]), r["input"], int(r["draw"]), r["method"]) for r in steps
    ]
    expected = [(s, s + 16, *draw, m) for s, draw, m in product(range(1, 17), draws, METHODS)]
    np.testing.assert_array_equal(keys, expected)
    p = probabilities(steps, "p")
    tv = variation(steps, p, probabilities(steps, "exact_same_history"), "tv_same_history")
    u = np.array([float(row["u"]) for row in steps])
    np.testing.assert_array_equal(u, np.random.default_rng(42).random(16 * 32).repeat(3))
    selected = PAIRS[(p.cumsum(1) <= u[:, None]).sum(1)]
    np.testing.assert_array_equal(selected, [r["drawn_pair"] for r in steps])

    suffix = {}
    unique = {}
    # CSV order is step, draw, method. Reassemble in method, draw, step order.
    for method, rows in zip(METHODS, selected.reshape(16, 32, 3).transpose(2, 1, 0), strict=True):
        bits = ["".join(row) for row in rows]
        np.testing.assert_array_equal(bits, [row[f"{method}_generated_bits"] for row in images])
        suffix[method] = np.array([list(b) for b in bits])
        unique[method] = [len(set(bits[i : i + 4])) for i in range(0, 32, 4)]

    scores = {}
    for a, b in combinations(METHODS, 2):
        key = f"{b}_vs_{a}"
        errors = np.count_nonzero(suffix[a] != suffix[b], axis=1)
        np.testing.assert_array_equal(errors, [int(r[f"pixel_differences_{key}"]) for r in images])
        scores[key] = (errors.sum(), np.count_nonzero(errors == 0))
    return tv.reshape(-1, 3).mean(axis=0), unique, scores


def main():
    means, matches = conditionals(read("born_conditionals.csv"))
    print("A. Fixed prefixes at sites 7, 18 and 26")
    print(f"Mean TV by site {means.round(6)}   Overall {means.mean():.6f}   Top pair {matches}/96")
    tv, unique, scores = completions(read("born_completions.csv"), read("born_steps.csv"))
    print("B. Conditional completion with four draws per input")
    print("Distinct lower halves in input order", *INPUTS)
    for i, method in enumerate(METHODS):
        print(f"{method:8} {unique[method]}   Mean TV against the same history {tv[i]:.6f}")
    for key, (errors, identical) in scores.items():
        print(f"{key:18} {errors}/1024 pixels differ   {identical}/32 draws identical")


if __name__ == "__main__":
    main()
