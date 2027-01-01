# <img src="docs/figures/tneq-mqc.svg" width="34" height="34" alt=""> TNEQ-MQC [![CI](https://github.com/ChaoLiAtRIKEN/tneq-mqc/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ChaoLiAtRIKEN/tneq-mqc/actions/workflows/ci.yml)

**Run tensor contractions with light.** Build a model in [TNEQ](https://github.com/minogame/tneq-qc) or write a NumPy-style `einsum`. TNEQ-MQC can fuse a chain of matrix products into a single optical circuit. Try it on a laptop, then run the same contraction on MQC3 hardware.

[Quick start](#quick-start) · [Architecture](#architecture) · [ASCII graph](#ascii-graph) · [Application gallery](#application-gallery) · [Guess the recording](#which-side-shows-the-real-brain-recording) · [Examples](examples/README.md) · [Hardware](#hardware-experiments) · [中文指南](docs/zh.md)

![One MNIST 5, its CPU reconstruction and the mean of three QPU reconstructions. Structural similarity to the target is 0.971 for the CPU and 0.958 for the QPU. The final panel shows the absolute difference between the two reconstructions.](docs/figures/mnist-reconstruction.png)

**Can light reconstruct a handwritten 5?** We fitted two tensors to one MNIST image on a CPU, then contracted them on a 73-mode MQC3 circuit. Averaging three hardware runs gave a structural similarity of **0.958** to the original. [Explore the two tensors](#ascii-graph) · [See the measurements](docs/experiments.md#image-reconstruction)

## Architecture

![A TNEQ model or NumPy arrays enter the TNEQ-MQC compiler. A simulator or MQC3 runs the resulting circuits. The CPU decodes the readout into a tensor.](docs/figures/architecture.svg)

- **Define a network.** [TNEQ](#use-a-tneq-model) handles modeling and training with PyTorch. Select `strategy="mqc"` for optical inference. [NumPy users](#start-with-numpy) can call `OpticalEngine` directly.
- **Fit the circuit.** The planner fuses consecutive products, splits oversized products into tiles and can pack independent products into one calibrated graph. Each circuit has a budget of **100 optical modes**.
- **Read the result.** Use ideal simulation, simulate a finite number of shots or connect a [hardware executor](docs/hardware.md). The CPU decodes correlations between measured signals and restores the tensor's scale and shape.

## Quick start

Start with Python 3.10+ on macOS or Linux. The [examples](examples/README.md) run offline by default. You can simulate your first circuit without a hardware account or API key.

```bash
git clone https://github.com/ChaoLiAtRIKEN/tneq-mqc.git
cd tneq-mqc
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt .
python examples/01_getting_started/matrix_multiplication.py
```

Look for `Modes used 7` between the ideal and sampled results. Installation downloads [MQC3 1.0.0](requirements.txt) from GitHub. If you already have that SDK, use `python -m pip install .`.

### Start with NumPy

Simulate the same 33 × 33 product we tested on MQC3 and check every output against NumPy.

```python
import numpy as np
from tneq_mqc import OpticalEngine

n = 33
a, b = np.random.default_rng(20261231).uniform(-1, 1, (2, n, n))
engine = OpticalEngine(max_circuits=1)
c = engine.einsum("ik,kj->ij", a, b)

np.testing.assert_allclose(c, a @ b, atol=1e-12, rtol=1e-12)
stats = engine.stats
print(f"Outputs {c.size:,}   Circuits {stats.circuits}   Peak modes {stats.peak_modes}")
```

```text
Outputs 1,089   Circuits 1   Peak modes 99
```

**Try the limit.** Set `n = 34` and run the block again. The one-circuit check stops the calculation because it would need 102 modes. Replace `OpticalEngine(max_circuits=1)` with `OpticalEngine()` and the same code uses four circuits, each within the 100-mode limit.

<details>
<summary><strong>Experiment with sampling noise</strong></summary>

A shot is one joint measurement of the circuit. Reuse `a`, `b` and `c` from above and experiment with the shot count.

```python
from tneq_mqc import FiniteShotSimulator, OpticalEngine

sampled = OpticalEngine(FiniteShotSimulator(8192, seed=10))
estimate = sampled.matmul(a, b)
error = np.linalg.norm(estimate - c) / np.linalg.norm(c)
print(f"Simulated relative error {error:.2%}")
```

With the original 33 × 33 inputs and seed 10, expect about **6.50%** simulated relative error. Real measurements also depend on device noise and calibration.

</details>

### Use a TNEQ model

From the same environment, add the [tested TNEQ revision](docs/tneq.md) and the dependencies for the digit examples. If you already have the checkout, skip the clone. Repeat the `export` line in each new shell.

```bash
git clone https://github.com/minogame/tneq-qc.git .deps/tneq-qc
git -C .deps/tneq-qc checkout 716ddf520a70b265be2a8fccb5d4619c137725b7
export PYTHONPATH="$PWD/.deps/tneq-qc${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -e '.[tneq,applications]'
python examples/01_getting_started/tneq_quickstart.py
```

The script checks the two-tensor graph below against TNEQ’s classical strategy. Add `--born` to measure a marginal and sample bit strings. [Use an existing model or checkpoint](docs/tneq.md#load-a-trained-born-machine).

## ASCII graph

Two lines describe the network behind the handwritten 5. Each letter identifies a tensor. Both rows pass through the same **A** and **B**. The numbers give the dimensions of the connecting and open legs.

```text
-7-A-8-B-4-
-7-A-1-B-4-
```

![Tensors A and B share legs of size 8 and 1. Grouping the outer legs gives a 49 by 8 matrix and an 8 by 16 matrix. Reordering the 784 outputs reconstructs a 28 by 28 digit.](docs/figures/mnist-graph.png)

The two left legs give **7 × 7 = 49** rows. The right legs give **4 × 4 = 16** columns. The shared legs contribute **8 × 1 = 8** modes, for **49 + 8 + 16 = 73** in total.

Switch from `einsum_default` to `mqc` to compare classical and optical contraction on the same model. This example uses random weights to check the wiring. The [MNIST script](examples/04_applications/mnist_reconstruction.py) learns the weights shown above.

```python
import torch
from tneq_qc import BackendFactory, EngineCommon, QCTN
from tneq_mqc import OpticalEngine, use_engine

graph = """-7-A-8-B-4-
-7-A-1-B-4-"""
backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
model = QCTN(graph, backend=backend).auto_init()
cpu = EngineCommon(backend, strategy="einsum_default")
optical = EngineCommon(backend, strategy="mqc")

with torch.no_grad(), use_engine(OpticalEngine()) as run:
    ref = cpu.contract(model)
    out = optical.contract(model)
    torch.testing.assert_close(ref.tensor * ref.scale, out.tensor * out.scale)
    pixels = (out.tensor * out.scale).permute(2, 0, 3, 1).reshape(28, 28)
    print(tuple(pixels.shape), run.stats.circuits, run.stats.peak_modes)
```

The last line prints `(28, 28) 1 73`. The permutation pairs each 7-dimensional index with a 4-dimensional index to form the two image coordinates.

## Application gallery

The **Hardware** sections show recorded MQC3 measurements. With the base package you can replay the MC_Maze and Ising results offline. After [TNEQ setup](#use-a-tneq-model), you can simulate all five applications locally. To [save your own plots](examples/README.md#04-applications), install the `plots` extra and add `--save-dir runs/gallery` to an application command.

### Which side shows the real brain recording?

A monkey steers a cursor around a wall. One side shows 32 neurons recorded during that movement. For the other, we gave a Born machine the speed and direction of the monkey’s hand and used an optical quantum processor to generate neural activity. **Pick A or B.**

![A cursor moves through a maze between two illustrations of the brain. Amber dots mark active neurons in each 50 ms window. The strips below show the history of all 32 neurons.](docs/figures/mc-maze.gif)

Each amber dot marks a neuron that fired at least once in 50 ms. The brain layouts are schematic.

<details>
<summary><strong>Reveal the answer</strong></summary>

**B is the recording. A was generated with light.** For each 50 ms window we chose a separate sample matching the hand movement. MQC3 contracted the tensors and a CPU sampled the firing pattern.

Which two neurons had the strongest positive correlation? Across the full experiment, **the same pair came first in both sets**. Agreement across all 496 pairs was weak (r = 0.24).

![Neurons 106 and 72 had the highest positive correlation in both sets. The correlation was 0.158 for the model and 0.174 for the recording.](docs/figures/mc-maze-pair.png)

**Hardware** · [Source](examples/04_applications/mc_maze.py) · [Reproduce the experiment](docs/mc-maze.md#reproduce-the-experiment) · [Compare all 496 pairs](benchmarks/mc_maze_pairs.csv)

```bash
# Recompute the three comparisons from saved samples
python examples/04_applications/mc_maze.py --recorded

# After TNEQ setup, generate 1,024 fresh patterns per method with the fitted model
python examples/04_applications/mc_maze.py --simulate --per-state 128 --shots 8192
```

</details>

### Reconstruct an MNIST image

**Hardware** · [See the CPU and QPU images](docs/experiments.md#image-reconstruction) · [Source](examples/04_applications/mnist_reconstruction.py)

Save a single 28 × 28 image as `image.npy` and run `python examples/04_applications/mnist_reconstruction.py --mnist image.npy`. The script normalizes the image, fits two tensors on the CPU and compares the optical reconstruction with the classical fit. For a toy version with no dataset, [draw a 5 in the terminal](#draw-a-5-in-your-terminal).

### Measure spin correlations in an Ising chain

**Hardware** · [Source](examples/04_applications/ising_1d.py) · [Measurements](benchmarks/ising_correlations.csv) · [Correlation versus distance](docs/experiments.md#ising-correlations)

How much of a correlation curve can one circuit measure? **Nine Ising chains shared one 72-mode circuit and 8,192 shots.** Each chain used three 2 × 2 transfer matrices at a different coupling. Across βJ values from −2 to 2, the measured endpoint correlation rose from −0.9404 to +0.9122. The mean absolute error across the nine points was **0.0202**.

![Nine parallel Ising chains on MQC3. Measured endpoint correlations follow tanh cubed of beta J. The largest absolute error was 0.0674 at beta J equal to −1.5.](docs/figures/ising-parallel.png)

The same shots also captured two shorter separations. Together they give **27 correlation estimates**. At negative coupling, spins alternate their preferred orientation, so the sign of the correlation changes with separation. [See all three curves and two longer chains](docs/experiments.md#ising-correlations).

```bash
# Score the published MQC3 results locally with the base package
python examples/04_applications/ising_1d.py --recorded

# Simulate nine chains with TNEQ and preview their packed layout
python examples/04_applications/ising_1d.py --parallel 3
```

### Contract eleven matrices in one circuit

**Hardware** · [Source](examples/02_optical_computing/matrix_chain_fusion.py) · [Reproduce the calculation](docs/experiments.md#one-circuit-for-a-matrix-chain)

![Logical coupling map for the chain. Two endpoint modes flank twelve groups of eight modes. The NumPy result is −1.154807 and the mean of four hardware runs is −1.155179.](docs/figures/matrix-chain.png)

Two length-eight vectors enclose eleven 8 × 8 orthogonal matrices. The compiler fuses **12 products into one 98-mode circuit**. The CPU reads one scalar at the end. The measured mean of four runs was **−1.155179**, compared with **−1.154807** from NumPy.

### Classify handwritten 3s and 5s

**Hardware** · [Source](examples/04_applications/digit_classification.py) · [Test split and selection](docs/experiments.md#digit-classification)

![All 20 hardware test images grouped by true digit. MQC3 predicted nine of ten 3s and all ten 5s correctly. The orange image is the one misclassified 3.](docs/figures/digit-classification.png)

The CPU maps four patches of each 8 × 8 image to four matrices. One 14-mode circuit contracts them into a score. On a balanced subset of 20 test images, **MQC3 matched all 20 CPU predictions**, including the one mistake.

Run `python examples/04_applications/digit_classification.py` to train on scikit-learn’s digits and evaluate the full test split. The ideal simulator got **89 of 92** right.

### Complete handwritten digits in parallel

**Hardware** · [Born machine example](examples/04_applications/born_digit_generation.py) · [Compare all 96 images](docs/experiments.md#conditional-digit-completion) · [Check the results offline](benchmarks/README.md#recorded-born-machine-experiments)

Give a Born machine the top half of a handwritten digit. How many ways can it finish the stroke? We hid the bottom four rows of eight test images and sampled four endings for each. Orange pixels show what the model generated.

![Eight inputs, all four MQC3 draws per input and the withheld originals. Seven inputs produced four distinct lower halves. On 5B, draws two and four matched.](docs/figures/born-completion.png)

**One circuit advanced all 32 samples by two pixels.** The CPU drew a pixel pair for each sample from the measured probabilities and fed the selected states into the next circuit. Completing all 32 images took **16 sequential circuits** at 8,192 shots each.

Using matched random numbers, MQC3 and the classical model agreed on **95.31% of generated pixels**. Seven inputs produced four distinct endings. For 5B, draws 2 and 4 coincided. [See how the probabilities changed at each step](docs/experiments.md#conditional-digit-completion).

```bash
# Check the published probabilities and replay the draws with NumPy alone.
python benchmarks/verify_born.py

# After TNEQ and applications setup, simulate the same task locally.
python examples/04_applications/born_digit_generation.py --complete --shots 8192
```

### Generate 32 images with a Born machine

**Hardware · Experiment C** · [Simulation code](examples/04_applications/born_digit_generation.py) · [Measurements and error analysis](docs/experiments.md#born-machine-samples) · [How batched sampling works](docs/tneq.md#batched-born-sampling)

**What can the model draw from a blank grid?** We trained a Born machine on handwritten 3s and 5s. At generation time it received no pixels or class labels. Here are all 32 samples from MQC3, in draw order.

![All 32 distinct 8 × 8 images generated from scratch on MQC3. Some strokes are broken or hard to recognize.](docs/figures/born-generation.png)

Each circuit advanced **32 images in parallel**. The CPU sampled two pixels per image from the measured probabilities and passed the selected states to the next circuit. The full batch took **32 sequential circuits × 8,192 shots** (262,144 shots in total).

**Compare the same draw across three methods.** Each triplet shows exact classical sampling in blue, finite-shot simulation in teal and MQC3 in orange. All three produced the same 5 in sample **17**. In sample **29**, the hardware and classical paths diverged at step 7 and ended up 10 pixels apart.

![All 32 triplets in draw order. Each numbered group compares classical sampling, 8,192-shot simulation and MQC3 hardware using matched random numbers.](docs/figures/born-generation-comparison.png)

All 32 hardware images were distinct. A ten-class digit classifier labeled **26 of 32** as a 3 or 5, compared with **31 of 32** in each reference batch. With matched random numbers, hardware and classical samples agreed on **93.99% of pixels**, including the background. [See the step-by-step errors](docs/figures/born-generation-errors.png).

<details>
<summary><strong>View the original ideal simulation and run both simulations locally</strong></summary>

![The original 32 binary digits in draw order from the ideal optical simulator.](docs/figures/born-samples.png)

After [setting up the application examples](examples/README.md#04-applications), run these commands from the repository root. Both run offline.

```bash
python examples/04_applications/born_digit_generation.py --output generated.npy
python examples/04_applications/born_digit_generation.py --shots 8192 --output finite.npy
```

</details>

## Hardware experiments

### What fits in one optical circuit?

- **33 × 33 matrix multiplication.** One run produced 1,089 entries with **13.16% relative error** against NumPy at 8,192 shots. This is the largest real square pair that fits in the current layout.
- **98-dimensional inner product.** Two length-98 real vectors use all 100 modes and produce one scalar. The first run had **2.66% relative error**.
- **Four products in parallel.** MQC3 multiplied four different 3 × 3 matrices by the same matrix in one set of 8,192 shots. The batch had **3.60% relative error**. [Preview packing offline](examples/02_optical_computing/batch_parallelism.py).
- **32 conditional distributions.** One 72-mode circuit evaluated four candidate pixel pairs for each of 32 inputs. Across three sites, the mean total variation distance to the classical model was **0.0275**. [Inspect the fixed-prefix experiment](docs/experiments.md#born-machine-conditional-probabilities).

### Do more shots help?

For the 33 × 33 inputs in the quick start, relative error fell from **13.16% to 7.62%** when we averaged four hardware runs of 8,192 shots each.

![Relative error at four cumulative shot counts. The 33 by 33 matrix product improves from 13.16% to 7.62%. Errors for the inner product and the chain rise at the third point, then fall to 1.24% and 0.032% respectively.](docs/figures/shot-budget.png)

Each curve tracks one input. For the matrix chain, errors ranged from 0.52% to 17.81% and nearly cancelled in the average. [See the individual runs](docs/experiments.md#shot-budget). We measured accuracy here. End-to-end speedup remains unproven.

<details>
<summary><strong>Check recorded hardware results offline</strong></summary>

```bash
python examples/05_hardware/verify_measurements.py
```

The script checks 23 circuit layouts and scores 20 saved outputs against NumPy. The median relative error was **3.78%**. The [hardware validation report (Chinese)](docs/qpu.md) includes the four-product batch. Its 33 × 33 test used a different input from the chart, with **12.08%** error for one run and **7.47%** for the mean of three.

[Reproduction notes](benchmarks/README.md) explain which results you can verify from the saved data.

</details>

## Examples

[Browse all 21 examples](examples/README.md) or start with a question.

- **How do I contract tensors?** [Multiply two matrices](examples/01_getting_started/matrix_multiplication.py) or [try a real and complex einsum](examples/01_getting_started/tensor_contraction.py).
- **What fits in one circuit?** Compare [chain fusion](examples/02_optical_computing/matrix_chain_fusion.py), [batch packing](examples/02_optical_computing/batch_parallelism.py) and [automatic tiling](examples/02_optical_computing/automatic_tiling.py). [Vary the shot count](examples/02_optical_computing/shot_scaling.py) for a matrix and a scalar.
- **How does a Born machine generate data?** [Follow an MPS from amplitude to samples](examples/README.md#03-born-machine) or [generate handwritten digits](examples/04_applications/born_digit_generation.py).
- **Can I check the hardware results locally?** [Compile a circuit](examples/05_hardware/compile_circuit.py) or [verify saved measurements](examples/05_hardware/verify_measurements.py).

<details>
<summary><strong>Train a small Born machine and sample it locally</strong></summary>

The [training example](examples/03_born_machine/train_mps.py) fits synthetic data on the CPU and writes a NumPy checkpoint. The next two commands load those weights.

```bash
python examples/03_born_machine/train_mps.py trained.npz
python examples/03_born_machine/probability.py trained.npz
python examples/03_born_machine/discrete_sampling.py trained.npz
```

[Explore Born machine sampling](docs/born.md)

</details>

### Draw a 5 in your terminal

Try a toy version of the opening experiment. One matrix stores three strokes. The other picks a stroke for each row. The patterns are hand-coded, so you can run it without MNIST or trained weights.

<details>
<summary><strong>Show the code and the resulting digit</strong></summary>

```python
import numpy as np
from tneq_mqc import OpticalEngine

rows = np.eye(3)[[0, 1, 1, 0, 2, 2, 0]]
strokes = np.array([[1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=float)

pixels = OpticalEngine().matmul(rows, strokes)
for row in pixels:
    print("".join("██" if value > 0.5 else "  " for value in row))
```

```text
██████████
██
██
██████████
        ██
        ██
██████████
```

Swap `1` and `2` in the row selection to draw a 2.

</details>

## Connect to MQC3

Already have device access? Run `python examples/05_hardware/run_qpu.py` to [prepare a calibrated graph](docs/hardware.md#prepare-a-calibrated-graph-offline) and inspect it offline first. Live execution requires an explicitly enabled `HardwareExecutor` and a trusted transport supplied by your deployment. [Follow the hardware guide](docs/hardware.md).

## Under the hood

The planner fuses consecutive products up to the mode budget. Set `fusion_depth=8` to retain the earlier 0.3.0 cap. [Explore automatic fusion](docs/tneq.md#automatic-chain-fusion).

<details>
<summary><strong>Check mode limits, circuit counts and fallback behavior</strong></summary>

- A real `(m, k) @ (k, n)` product needs `m + k + n` modes per copy. A complex product needs `m + 2k + 2n`. Larger products split into tiles. Each circuit uses its own shot budget.
- Inspect `engine.stats.circuits`, `peak_modes`, `total_shots` and `classical_fallbacks`. A permutation or a unary reduction can use zero circuits.
- `max_circuits` limits each matrix product or fused segment across its batch and tiles. The engine raises an error if the call exceeds that budget unless you opt into NumPy fallback with `allow_fallback=True`. A full tensor network can make several calls.
- The compiler accepts `float32`, `float64`, `complex64` and `complex128`. Use explicit conjugation with NumPy inputs. The [TNEQ adapter](docs/tneq.md) handles Hermitian views.

</details>

<details>
<summary><strong>How the vacuum simulator works</strong></summary>

For a real product $A_{m×k} B_{k×n}$ the compiler allocates $m+k+n$ vacuum modes. Each vacuum quadrature has variance $1/2$ in MQC3 units. The first bank of controlled-Z gates adds $A^T X_0$ to the middle momentum. A rotation by $-\pi/2$ turns it into the middle position. The next bank then gives

$X_1 = P_{1,0} + A^T X_0,\qquad P_2 = P_{2,0} + B^T X_1$.

The cross-covariance of the endpoints recovers the product.

$2\mathrm{Cov}(X_0, P_2) = AB$.

This identity uses independent initial modes. A balanced beam splitter mixes the first output with an interior quadrature. The decoder recombines the two homodyne channels before applying the covariance identity. The compiler rescales each bank by a power of two and records the sum of exponents for reconstruction. Additional CZ banks and rotations implement longer chains in the same circuit. The simulator propagates the actual MQC3 gates as a real linear quadrature map $H$. It returns $HH^T/2$ analytically or estimates covariance from independent vacuum draws using divisor $S-1$.

For complex matrices, the first bank carries $[\Re A,\Im A]$. Each following bank carries the real block matrix

$`\begin{pmatrix} \Re B & \Im B \\ -\Im B & \Re B \end{pmatrix}`$.

Reading the two output halves gives the real and imaginary parts. A complex product therefore needs $m+2k+2n$ modes.

</details>

## Related projects and citation

[TNEQ-QC](https://github.com/minogame/tneq-qc) provides the modeling and training framework. The [MQC3 SDK](https://github.com/HidehiroYonezawa/mqc3) provides optical circuits and hardware interfaces. For research use, cite [TNEQ-MQC](CITATION.cff) and record the commit you ran.

## Project links

[Contributing](CONTRIBUTING.md) · [CI](https://github.com/ChaoLiAtRIKEN/tneq-mqc/actions/workflows/ci.yml) · [Benchmarks](docs/benchmark.md) · [Extension interfaces](docs/v3.md) · [Security](SECURITY.md) · [Release checklist](docs/releasing.md)

TNEQ-MQC is available under the [MIT license](LICENSE). TNEQ and MQC3 keep their own licenses.
