# TNEQ-MQC examples

[Getting started](#01-getting-started) · [Optical computing](#02-optical-computing) · [Born machine](#03-born-machine) · [Applications](#04-applications) · [Hardware](#05-hardware) · [中文指南](../docs/zh.md)

Run these commands from the repository root after the [base installation](../README.md#quick-start). All 21 scripts default to local execution. None of the commands on this page submits a hardware job.

**First circuit.** Multiply two matrices and check the answer against NumPy.

```bash
python examples/01_getting_started/matrix_multiplication.py
```

**First TNEQ model.** Complete the [TNEQ setup](../docs/tneq.md) to add PyTorch and the pinned TNEQ source. Then compare two contraction strategies on the same graph.

```bash
python examples/01_getting_started/tneq_quickstart.py
python examples/02_optical_computing/matrix_chain_fusion.py
```

The first script uses the [ASCII graph](../README.md#ascii-graph) behind the MNIST example with random weights. The second shows how the planner fits 12 products in one circuit. Add `--help` to any script to see its options.

## 01 Getting started

- [Matrix multiplication](01_getting_started/matrix_multiplication.py) compares NumPy, ideal optics and an 8,192-shot simulation on a seven-mode circuit.
- [Tensor contraction](01_getting_started/tensor_contraction.py) uses `bij,bjk->kbi` to exercise batches, complex inputs and output axis order.
- [TNEQ quickstart](01_getting_started/tneq_quickstart.py) checks the 28 × 28 output of a two-tensor network. Add `--born` to compute a marginal and draw bit strings, optionally from a [TNEQ checkpoint](../docs/tneq.md#load-a-trained-born-machine).

## 02 Optical computing

**Fusion** links consecutive operations. **Packing** runs independent inputs on separate paths within one graph. **Tiling** splits a product that exceeds the mode limit.

| Script | What to look for | Setup |
|---|---|---|
| [Matrix chain fusion](02_optical_computing/matrix_chain_fusion.py) | Two vectors and 11 orthogonal matrices. Compare 12 circuits with one 98-mode circuit. | TNEQ |
| [Batch parallelism](02_optical_computing/batch_parallelism.py) | Simulate items separately. Compile four products together and preview 20 synthetic classifier chains in groups of 7, 7 and 6. | Base |
| [Automatic tiling](02_optical_computing/automatic_tiling.py) | A 33 × 33 pair fits in 99 modes. A 34 × 34 pair would need 102, so the planner uses four circuits. | Base |
| [Shot scaling](02_optical_computing/shot_scaling.py) | Compare relative errors for 1,089 matrix entries and a single 98-dimensional inner product. | TNEQ |

```bash
python examples/02_optical_computing/shot_scaling.py --shots 8192 16384 32768 --seed 42
```

The simulator restarts the same random stream at each budget. Each result decodes one set of draws. The [hardware chart](../docs/experiments.md#shot-budget) instead averages separately decoded runs. Errors can rise at individual steps.

## 03 Born machine

These six examples need only the base package. They use a small matrix product state (MPS). Start with [an amplitude](03_born_machine/mps_forward.py), compute [probabilities](03_born_machine/probability.py), then compare [marginal and conditional probabilities](03_born_machine/marginal_conditional.py). Draw [continuous values](03_born_machine/continuous_sampling.py) or [discrete strings](03_born_machine/discrete_sampling.py).

To [train on synthetic four-bit data](03_born_machine/train_mps.py) and reuse the weights, choose a fresh checkpoint path.

```bash
python examples/03_born_machine/train_mps.py trained.npz
python examples/03_born_machine/probability.py trained.npz
python examples/03_born_machine/discrete_sampling.py trained.npz
```

This four-site checkpoint differs from the paired 32-site digit model below. The native TNEQ example uses `.safetensors` for its gate weights. See the [Born guide](../docs/born.md) for the model conventions.

## 04 Applications

All five applications use TNEQ. The Ising and MC_Maze examples can also analyze saved results with the base package alone. Training runs on the CPU. Ising and the digit examples default to ideal optical simulation. Add `--shots 8192 --seed 42` for simulated sampling noise. MC_Maze uses fixed sampling seeds for comparison with the published experiment.

After [TNEQ setup](../docs/tneq.md), install `applications` for the two scikit-learn digit examples and `plots` for optional PNG export. Neither Ising nor single-image reconstruction requires a dataset download.

```bash
python -m pip install -e '.[applications,plots]'
python examples/04_applications/ising_1d.py --parallel 3 --save-dir runs/gallery
python examples/04_applications/digit_classification.py --save-dir runs/gallery
python examples/04_applications/born_digit_generation.py --output generated.npy --save-dir runs/gallery
```

### Generate neural activity from hand movement

[MC_Maze](04_applications/mc_maze.py) uses a 35-site Born machine to generate 32 binary neuron states for each of eight movement conditions. Compare movement modulation, all 496 neuron pairs and the distribution of active neuron counts.

```bash
# Start here. No dataset download, TNEQ checkout or hardware access required.
python examples/04_applications/mc_maze.py --recorded

# After TNEQ setup, run a single 40-path batch, then the full comparison.
python examples/04_applications/mc_maze.py --simulate --per-state 5
python examples/04_applications/mc_maze.py --simulate --per-state 128 --shots 8192 --output runs/maze.csv

# With the plots extra, render the archived three-way comparison.
python examples/04_applications/mc_maze.py --recorded --save-dir runs/gallery
```

Use `--recorded runs/maze.csv` to inspect your new samples. See [the full procedure](../docs/mc-maze.md#reproduce-the-experiment) to train from the public NWB file, use your own fitted model or connect a trusted hardware transport.

### Complete handwritten digits

The [Born machine example](04_applications/born_digit_generation.py) can keep the top four rows of eight held-out images fixed and draw four lower halves per input. The 32 paths share one contraction at each of 16 steps. Each path uses its own previous draw.

```bash
# Recompute both recorded experiments with NumPy alone.
python benchmarks/verify_born.py

# Train locally and run ideal or finite-shot simulation.
python examples/04_applications/born_digit_generation.py --complete --output completed.npy
python examples/04_applications/born_digit_generation.py --complete --shots 8192 --save-dir runs/completion
```

The output has shape `(32, 8, 8)`. Reshape it to `(8, 4, 8, 8)` to group the four draws for each input. The input selection is fixed. Use `--seed` to change the sampling streams. The `--samples` option applies only to generation from scratch. [Compare the recorded MQC3 results with both references](../docs/experiments.md#conditional-digit-completion).

### Ising correlations

[Run the example](04_applications/ising_1d.py) in three ways. All commands stay offline.

```bash
# Recalculate the errors and plot the three recorded MQC3 runs
python examples/04_applications/ising_1d.py --recorded --save-dir runs/recorded

# Preview nine chains with four matrices each
python examples/04_applications/ising_1d.py --parallel 4 --save-dir runs/four

# Check the original distance sweep at βJ = 2
python examples/04_applications/ising_1d.py --curve --save-dir runs/distances
```

- **Recorded measurements.** One 72-mode circuit covered nine couplings from −2 to 2. The [published data](../benchmarks/ising_correlations.csv) include three distances per coupling and two separate runs with 9 and 17 matrices. Omit `--save-dir` to [check the errors](../docs/experiments.md#ising-correlations) without Matplotlib or TNEQ. The recorded shot count is fixed.
- **Parallel chains.** `--parallel 3` uses the same inputs as the parallel experiment. `--parallel 4` gives an even correlation curve. The simulator runs the nine chains separately and the compiler previews one packed graph of 72 or 90 modes, respectively. Only the 72-mode sweep has been measured on MQC3.
- **Single chain.** Choose `--distance 2` through `--distance 49`, or `--curve` for eleven distances. The default is 49. Add `--shots 8192` to sample either simulation mode locally.

### Handwritten digits

- [Digit classification](04_applications/digit_classification.py) trains on 273 handwritten 3s and 5s. It reports accuracy on 92 held-out images and disagreements with the CPU. The historical hardware panel used a [20-image subset](../docs/experiments.md#digit-classification).
- [Born digit generation](04_applications/born_digit_generation.py) samples 32 binary 8 × 8 images by default. Use `--samples N` to change the batch size or `--checkpoint paired.npz` to load trained four-level sites. The CPU samples two pixels at each of 32 sequential steps.
- [MNIST reconstruction](04_applications/mnist_reconstruction.py) needs one nonzero, finite 28 × 28 array in NumPy format. Save it as `image.npy` before running the following command. The script reports the reconstruction error and the difference from the classical fit separately.

```bash
python examples/04_applications/mnist_reconstruction.py --mnist image.npy --save-dir runs/gallery
```

Omit `--save-dir` and `--output` for console output only. Use a fresh destination when repeating a run. Each PNG takes its name from the script and identifies the source of the data. [Dataset helpers](common/datasets.py) and [plotting helpers](common/visualization.py) are shared by these applications. See the [gallery](../README.md#application-gallery) for recorded results.

## 05 Hardware

All three commands work with the base installation and no credentials.

```bash
python examples/05_hardware/compile_circuit.py
python examples/05_hardware/verify_measurements.py
python examples/05_hardware/run_qpu.py --shots 8192
```

1. [Compile](05_hardware/compile_circuit.py) a calibrated graph and a legacy circuit locally. Inspect the mode count, readout paths and graph digests.
2. [Verify](05_hardware/verify_measurements.py) the [published benchmark](../benchmarks/README.md#recheck-the-calibrated-graph-backend) layouts and scores from saved outputs. Raw shots and private hardware receipts are outside the repository.
3. [Preflight](05_hardware/run_qpu.py) a single 3 × 3 product. Live execution requires both `--submit` and `--transport MODULE:FACTORY`. The factory must come from your trusted deployment. Follow the [transport and calibration guide](../docs/hardware.md#trusted-transport-boundary) before submitting. This command only handles the small product.

See [what to validate next](../docs/experiments.md#what-to-validate-next) for proposed device tests and shot budgets.

## Moving from the flat layout

The paths below are relative to `examples/`. Update scripts that call the old paths.

| Previous entry | New location |
|---|---|
| `01_matrix_multiplication.py`, `02_tensor_contraction.py` | `01_getting_started/` with the number removed |
| `tneq_inference.py` | `01_getting_started/tneq_quickstart.py --born` |
| `tneq_chains.py` | `02_optical_computing/matrix_chain_fusion.py`, `02_optical_computing/shot_scaling.py` and `04_applications/ising_1d.py` |
| `03_mps_forward.py` through `07_discrete_sampling.py` and `train_mps.py` | `03_born_machine/` with numbers removed and `04_born_probability.py` renamed to `probability.py` |
| `tneq_images.py` | `04_applications/digit_classification.py` or `04_applications/mnist_reconstruction.py --mnist image.npy` |
| `tneq_born_digits.py` | `04_applications/born_digit_generation.py` |
| `08_benchmark.py` | [benchmarks/quick.py](../benchmarks/quick.py) at the repository root |
| `09_hardware.py` | `05_hardware/compile_circuit.py` |
