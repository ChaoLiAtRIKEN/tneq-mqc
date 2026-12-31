# Reproduce the benchmarks

Run commands from the project root after installing the package. Use a CPU environment with NumPy, MQC3 and opt_einsum. The GPU stage needs a CUDA-enabled PyTorch build suitable for the GPU node architecture. No TNEQ checkout is needed for these numerical kernels. The separate integration tests exercise TNEQ.

## Local runs

For a single CPU timing comparison and a look at optical coverage, run `python benchmarks/quick.py`. Use the multi-seed runs below for a fuller comparison.

```bash
for stage in core prefix stress sampling wire
do
    python benchmarks/run.py "$stage" runs
done
# On a CUDA node
python benchmarks/run.py gpu runs
python benchmarks/report.py runs runs/report.md
```

A stage writes one line per trial to a temporary file and replaces its result file only on completion. Use a fresh output directory for independent runs. To regenerate the checked-in report from the original observations, run `python benchmarks/report.py benchmarks/results runs/report.md` after creating `runs`.

## Slurm

Set `SLURM_ACCOUNT`, `CPU_PARTITION`, `GPU_PARTITION`, `CPU_PYTHON` and `GPU_PYTHON` in the submitting shell. Use absolute interpreter paths on a shared filesystem. The following example submits independent jobs with separate result files. Adjust the GPU resource flag to the local cluster.

```bash
mkdir -p runs
for stage in core prefix stress sampling wire
do
    sbatch --export=NIL --account="$SLURM_ACCOUNT" --partition="$CPU_PARTITION" \
        --job-name="mqc-$stage" benchmarks/run.sh "$stage" "$CPU_PYTHON" runs
done
sbatch --export=NIL --account="$SLURM_ACCOUNT" --partition="$GPU_PARTITION" \
    --gres=gpu:1 --job-name=mqc-gpu benchmarks/run.sh gpu "$GPU_PYTHON" runs
```

The launcher uses Slurm's NIL export mode and starts Python in a clean environment. It preserves the allocated GPU visibility, uses a temporary home, disables user site packages and limits BLAS to one thread. An optional fourth positional argument supplies import directories for offline installations. Never supply credentials. After all six jobs finish, run `python benchmarks/report.py runs runs/report.md`.

## Scope

- `core` covers four dtypes and five covariance estimators, including exact covariance.
- `prefix` sweeps sample counts and shots on the second core of a binary MPS.
- `sampling` checks joint bits against enumeration and first-site continuous values against a high-resolution reference. It also checks the correlation between the first two sites.
- `gpu` compares complete batched prefix-shaped products to CUDA matrix products.
- `stress` separates chain length from the depth and bond sweep. A requested depth exceeding capacity is segmented. One overlapping case is deduplicated.
- `wire` routes offline circuits and separately evaluates the effect of float32 protobuf serialization. No job is sent.

The design varies one set of factors at a time. It does not exhaust the Cartesian product of every axis. The report rejects missing or duplicated configurations, non-optical paths, unexpected shot accounting, more than 100 modes and double-precision errors at or above the acceptance threshold. See [the original report](../docs/benchmark.md) for scoring details.

## Recorded Ising correlations

Run `python examples/04_applications/ising_1d.py --recorded` to check [53 aggregate estimates](ising_correlations.csv) against `tanh(βJ) ** distance`. The CSV groups three separate acquisitions by `chains` and `matrices`. Each used 8,192 shots. The `distance` column counts bonds from the first spin. Values below `matrices` use intermediate channels. See the [experiment notes](../docs/experiments.md#ising-correlations) for the confidence intervals and calibration context. These runs are separate from the validation cases below.

## Recheck the calibrated graph backend

Run the following from a source checkout or the extracted source distribution. The scripts have no submission path. Use the project's development dependencies for the second command.

```bash
python benchmarks/qpu_verify.py
python benchmarks/qpu_sweep.py
```

The first script uses `qpu_results.jsonl`. It fits the packaged variance profile from four independent sign-probe summaries. It reconstructs graph digests on synthetic sample traces for the validation records and independently scores the **saved estimates** against NumPy. It checks each packed and tiled graph. It cannot independently authenticate hardware or recover raw homodyne measurements from aggregate data.

The second script uses an independent quadrature propagator from the tests to compare exact moments with each target under the assumed path model. It executes all 15 cases at seeds 70000 through 70019, with and without float32 wire conversion. Some fixed controls repeat across seeds. These noiseless moment calculations check the mathematics and transport precision. They do not predict finite-shot accuracy.

The [QPU evaluation](../docs/qpu.md) separates calibration, gain selection, controls, validation and framework integration. The release includes anonymized aggregate results for synthetic operands. Raw shots, service receipts and credentials stay outside the distribution.
