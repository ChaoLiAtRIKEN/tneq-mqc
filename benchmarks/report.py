"""Check the complete design, then write tables from raw observations."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

from run import BATCHES, BONDS, DEPTHS, DTYPES, SEEDS, SHOTS, SITES


def select(rows, **criteria):
    return [r for r in rows if all(r[k] == v for k, v in criteria.items())]


def ci(rows, name):
    values = [r[name] for r in rows]
    if len(values) != 20:
        raise ValueError("interval requires 20 seeds")
    avg = mean(values)
    half = 2.093 * stdev(values) / (len(values) ** 0.5)
    return f"{avg:.4f} ± {half:.4f}"


def load(directory):
    shots = (0, *SHOTS)
    design = {
        "core": (("dtype", "seed", "shots"), product(DTYPES, SEEDS, shots)),
        "gpu": (("dtype", "batch", "seed"), product(DTYPES, BATCHES, SEEDS)),
        "prefix": (("batch", "seed", "shots"), product(BATCHES, SEEDS, shots)),
        "sampling": (("seed", "shots"), product(SEEDS, shots)),
        "wire": (("dtype", "batch"), product(("float64", "complex128"), BATCHES)),
        "stress": (
            ("bond", "sites", "depth"),
            {(2, n, 8) for n in SITES} | {(b, 32, d) for b, d in product(BONDS, DEPTHS)},
        ),
    }
    data = {}
    for stage, (keys, expected) in design.items():
        rows = [
            json.loads(line) for line in (directory / f"{stage}.jsonl").read_text().splitlines()
        ]
        if Counter(tuple(r[k] for k in keys) for r in rows) != Counter(expected):
            raise ValueError(f"incomplete or duplicate observations for {stage}")
        for r in rows:
            if (
                r["stage"] != stage
                or r["coverage"] != 1
                or r["fallback"] != 0
                or r["classical_fallbacks"]
                or r["circuits"] < 1
                or not 0 < r["peak_modes"] <= 100
                or r["total_shots"] != r["shots"] * r["circuits"]
            ):
                raise ValueError(f"inconsistent execution accounting in {stage}")
            if (
                stage in ("prefix", "core", "gpu")
                and r["shots"] == 0
                and r.get("dtype", "float64") in ("float64", "complex128")
                and not r["l2"] < 1e-8
            ):
                raise ValueError(f"double-precision acceptance failed in {stage}")
        data[stage] = rows
    return data


def report(data):
    core, gpu, prefix, sampling, stress, wire = [
        data[k] for k in ("core", "gpu", "prefix", "sampling", "stress", "wire")
    ]
    text = []

    def para(s):
        text.append(s + "\n")

    def table(headers, body):
        text.append("| " + " | ".join(headers) + " |")
        text.append("|" + "---|" * len(headers))
        for row in body:
            text.append("| " + " | ".join(map(str, row)) + " |")
        text.append("")

    def peak(rows, key="l2"):
        return max(r[key] for r in rows)

    ideal = [
        r
        for r in core + gpu + prefix
        if not r["shots"] and r.get("dtype", "float64") in ("float64", "complex128")
    ]
    para("# Slurm simulation report")
    para(
        f"The {len(ideal)} small double-precision comparisons passed the relative L2 target of 1e-8. "
        f"The largest error was {peak(ideal):.3g}. The six stages produced {sum(map(len, data.values())):,} observations. "
        "All runs were offline. No QPU time or measured hardware accuracy is represented here."
    )
    para("## Execution and resources")
    cpu, device = core[0], gpu[0]
    para(
        f"Python {cpu['python']}, NumPy {cpu['numpy']}, MQC3 {cpu['mqc3']}. "
        f"CPU stages ran on {cpu['arch']}. The GPU reference used PyTorch {device['torch']} on {device['device']} with an {device['arch']} host. "
        "The optical simulator ran on the CPU in every stage. Each seed from 0 through 19 contributed one observation per core configuration."
    )
    table(
        [
            "Stage",
            "Rows",
            "Coverage",
            "Fallback",
            "Circuits",
            "Peak modes",
            "Shots per circuit",
            "Total draws",
            "Median ms",
            "Peak RSS MiB",
        ],
        (
            [
                name,
                len(rows),
                f"{min(r['coverage'] for r in rows):.0%}",
                f"{peak(rows, 'fallback'):.0%}",
                sum(r["circuits"] for r in rows),
                peak(rows, "peak_modes"),
                ", ".join(str(s) if s else "exact" for s in sorted({r["shots"] for r in rows})),
                sum(r["total_shots"] for r in rows),
                f"{1000 * median(r['seconds'] for r in rows):.2f}",
                f"{peak(rows, 'peak_rss_mib'):.1f}",
            ]
            for name, rows in data.items()
        ),
    )
    para(
        "Coverage counts logical matrix products routed to optical circuits, including each member of a broadcast batch. Fused products count individually. Host reshaping, reductions, QR preparation, grid evaluation, normalization and draws are outside this denominator. "
        "Zero shots denotes analytic covariance. Each physical tile receives its own shot budget. Times cover compilation, execution and per-case scoring after input preparation. RSS is the Linux process high-water mark at that observation."
    )
    para(
        f"GPU references used synchronized device products, with median time {1e6 * median(r['reference_seconds'] for r in gpu):.2f} µs and peak PyTorch allocation {peak(gpu, 'gpu_bytes') / 2**20:.2f} MiB. "
        "The device timings exclude transfers and optical scoring. These timings do not establish a speed advantage."
    )
    para("## Small numerical comparisons")
    para(
        "The CPU matrix is a 5 × 4 by 4 × 3 product. GPU comparisons use S × 2 by 2 × 4 for all six batch sizes. Inputs are seeded standard normals with independent imaginary parts where applicable. "
        "The score is the Frobenius error divided by the reference norm, switching to absolute error below a reference norm of 1e-12."
    )
    table(
        ["Dtype", "CPU maximum L2", "GPU maximum L2"],
        (
            [d, f"{peak(select(core, dtype=d, shots=0)):.3g}", f"{peak(select(gpu, dtype=d)):.3g}"]
            for d in DTYPES
        ),
    )
    para("## Finite shots")
    para(
        "Each ± gives a two-sided 95% Student t interval half-width for the mean over 20 seeds, using 19 degrees of freedom. Seeds vary both matrices and shot draws. Intervals are per cell. "
        "Fidelity is the squared absolute inner product of the normalized flattened outputs. Probability TV is half the L1 difference of their squared magnitudes."
    )
    table(
        ["Dtype", "Shots", "Relative L2", "Fidelity", "Probability TV"],
        (
            [
                d,
                s,
                *[
                    ci(select(core, dtype=d, shots=s), k)
                    for k in ("l2", "fidelity", "probability_tv")
                ],
            ]
            for d, s in product(DTYPES, SHOTS)
        ),
    )
    para("## Prefix accuracy")
    para(
        "For K = χ = 2, normalized real Gaussian prefix rows multiply the second right-canonical core of the example MPS. The score averages TV over the binary conditional distributions in each batch. It measures the error after local row normalization."
    )
    table(
        ["Batch", "Circuits", "Modes", *[f"{s} shots" for s in SHOTS]],
        (
            [
                b,
                peak(select(prefix, batch=b), "circuits"),
                peak(select(prefix, batch=b), "peak_modes"),
                *[ci(select(prefix, batch=b, shots=s), "conditional_tv") for s in SHOTS],
            ]
            for b in BATCHES
        ),
    )
    large = select(prefix, batch=88, shots=8192)
    para(
        f"At 88 prefixes and 8,192 shots the relative L2 was {ci(large, 'l2')}, with mean conditional TV {ci(large, 'conditional_tv')}. The largest single-row TV was {peak(large, 'worst_tv'):.3f}. "
        "For a practical mean TV target of 0.05 on this example, 32 prefixes at 4,096 shots or 88 at 8,192 are useful starting points. "
        "The 128-row batch uses two independent tiles. Its smaller average error than the 88-row batch at some budgets comes with twice as many shots. These results depend on the model and prefix distribution."
    )
    para("## Sampling")
    para(
        "For each seed, four batches of 88 draws from the four-site example give 352 discrete and 352 continuous samples. Discrete TV compares all 16 strings with exact enumeration. "
        "Maximum CDF error and Wasserstein-1 compare the first continuous coordinate to its Hermite marginal on [−5, 5] with 10,001 reference points. The sampler uses 501 points per conditional. Wasserstein-1 integrates the absolute CDF difference. "
        f"Pearson correlations use the first two sites. The targets are 0.7000 discrete and {sampling[0]['target_continuous_corr']:.4f} continuous on the full line. Even analytic covariance produces empirical sampling error."
    )
    table(
        [
            "Shots",
            "Discrete TV",
            "CDF error",
            "Wasserstein-1",
            "Discrete corr.",
            "Continuous corr.",
        ],
        (
            [
                s or "exact",
                *[
                    ci(select(sampling, shots=s), k)
                    for k in (
                        "discrete_tv",
                        "cdf_error",
                        "wasserstein",
                        "discrete_corr",
                        "continuous_corr",
                    )
                ],
            ]
            for s in (0, *SHOTS)
        ),
    )
    para("## Stress tests")
    para(
        f"Separate single-seed runs use open-boundary MPS amplitudes with orthogonal interior slices to limit conditioning effects. The largest error was {peak(stress):.3g}. "
        "The length sweep holds χ at 2 and requested fusion depth at 8. The depth sweep uses 32 sites. Values show the largest number of products actually fused per circuit after the capacity check."
    )
    table(
        ["Sites", "Circuits", "Peak modes", "Relative L2", "Seconds"],
        (
            [r["sites"], r["circuits"], r["peak_modes"], f"{r['l2']:.3g}", f"{r['seconds']:.3f}"]
            for r in select(stress, bond=2, depth=8)
        ),
    )
    table(
        ["Bond", *[str(d) for d in DEPTHS]],
        (
            [
                b,
                *[
                    select(stress, bond=b, sites=32, depth=d)[0]["max_fused_products"]
                    for d in DEPTHS
                ],
            ]
            for b in BONDS
        ),
    )
    para("## Offline MQC3 routing and wire precision")
    para(
        f"Each tile went through a credential-free Job protobuf round trip, greedy graph placement and machinery conversion with 101 local macronodes. Readout counts matched the logical mode counts. "
        f"Gaussian simulation of the deserialized circuit reached a maximum relative error of {peak(wire):.3g}. MQC3 stores parameters as float32. The double-precision threshold applies to the in-memory circuit. "
        "Placement checks connectivity only. The simulator does not model hardware loss, gain errors or the physical cluster state."
    )
    table(
        ["Dtype", "Batch", "Circuits", "Peak modes", "Routed steps", "L2 after serialization"],
        (
            [r["dtype"], r["batch"], r["circuits"], r["peak_modes"], r["steps"], f"{r['l2']:.3g}"]
            for r in wire
        ),
    )
    para(
        "See [reproduction instructions](../benchmarks/README.md) and [per-seed data](../benchmarks/results/)."
    )
    return "\n".join(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(report(load(args.directory)), encoding="utf-8")
