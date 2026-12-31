# Experiments behind the README

The [README](../README.md) shows recorded MQC3 measurements for MNIST reconstruction, the matrix chain, the shot budget, digit classification, Born machine inference and Ising chains. The Ising and Born machine experiments used the TNEQ integration. The earlier demonstrations used TNEQ-MQC 0.3.0. All used MQC3 1.0.0. Each hardware graph ran with 8,192 shots and no fallback to classical matrix multiplication. Host code prepared inputs and decoded the measured correlations.

The hardware demonstrations used different inputs or runs from the [20-output validation campaign](qpu.md). The three digit experiments with the Born machine cover [single-step predictions](#born-machine-conditional-probabilities), [conditional generation](#conditional-digit-completion) and [generation from scratch](#born-machine-samples). A separate [MC_Maze experiment](mc-maze.md) uses hand movement to generate neural activity. Follow the [TNEQ setup](../README.md#use-a-tneq-model) to run the TNEQ examples offline. No device credentials or raw shots are included.

## Image reconstruction

![Comparison of the target image, a CPU fit, the QPU mean and the absolute QPU to CPU difference.](figures/mnist-reconstruction.png)

We used image 0 from the MNIST training split, a handwritten 5. We divided pixel intensities by 255, normalized the image to unit Frobenius norm and fitted two tensors with 1,000 Adam steps in float64. This experiment measures reconstruction of that one training image.

The [ASCII graph](../README.md#ascii-graph) figure displays the learned matrices and the classical fit. The cores have shapes `(7, 7, 8, 1)` and `(8, 1, 4, 4)`. Their shared bond has dimension 8. The contraction `ijax,axuv->iujv` yields a tensor of shape `(7, 4, 7, 4)`. Reshaping it restores the 28 × 28 image. The compiled product uses 16 + 8 + 49 = 73 logical modes.

We restored the original norm before scoring. We averaged the three decoded images pixel by pixel. Structural similarity (SSIM) uses a 7 × 7 window and data range 1. Relative error is the Frobenius norm of the difference divided by the norm of the reference.

| Estimate | Reference | Shots | SSIM | Relative error |
|---|---|---:|---:|---:|
| CPU fit | Original image | — | 0.9706 | 10.03% |
| QPU, first run | Original image | 8,192 | 0.9422 | 13.14% |
| QPU, mean of two | Original image | 16,384 | 0.9553 | 11.71% |
| QPU, mean of three | Original image | 24,576 | 0.9585 | 11.53% |
| QPU, mean of three | CPU fit | 24,576 | 0.9858 | 5.71% |

The first four rows include the error of fitting the image with two cores. The last row compares two executions of the same fitted network. The first three panels use a shared display range of 0 to 1. The orange panel uses 0 to 0.11 for the absolute pixel difference. All scores use the original floating-point values before display clipping.

## One circuit for a matrix chain

![Couplings for the two vectors and eleven orthogonal matrices in one optical graph.](figures/matrix-chain.png)

The two endpoints use one mode each. Twelve groups of eight intermediate modes bring the total to 98. Each of the eleven dense matrix blocks uses 64 controlled-Z couplings and the two vectors add eight each, for 720 in total. The diagram shows the logical coefficients before gate rescaling. Brighter, thicker lines indicate larger magnitudes.

The recorded run used an explicit depth of 12 with version 0.3.0. The current planner fits all 12 products in one circuit automatically. After [setting up TNEQ](tneq.md), use this code to check the ideal optical calculation from the same inputs.

```python
import numpy as np
from tneq_mqc import OpticalEngine
from tneq_mqc.tneq import contract_chain

rng = np.random.default_rng(42)
x = rng.uniform(-1, 1, (1, 8))
y = rng.uniform(-1, 1, (8, 1))
matrices = []
for _ in range(11):
    q, r = np.linalg.qr(rng.standard_normal((8, 8)))
    matrices.append(q * np.where(np.diag(r) < 0, -1.0, 1.0))

chain = [x, *matrices, y]
engine = OpticalEngine(max_circuits=1, allow_fallback=False)
result = contract_chain(chain, engine=engine)
np.testing.assert_allclose(result, np.linalg.multi_dot(chain), atol=1e-12, rtol=1e-12)
assert engine.stats.circuits == 1 and engine.stats.peak_modes == 98
print(result.item())  # approximately -1.154807
```

For the measured chain, NumPy gave −1.15480716. The fourth estimate landed on the opposite side of that reference from the first and third estimates.

| Run | QPU estimate | Individual relative error | Running mean |
|---:|---:|---:|---:|
| 1 | −1.262361 | 9.314% | −1.262361 |
| 2 | −1.148831 | 0.517% | −1.205596 |
| 3 | −1.260400 | 9.144% | −1.223864 |
| 4 | −0.949125 | 17.811% | −1.155179 |

## Shot budget

![Running relative errors for three fixed inputs at four shot budgets.](figures/shot-budget.png)

We kept the inputs and optical graph fixed within each row. Each column adds a run, averages the decoded outputs with equal weights and then computes relative error against NumPy. We used the Frobenius norm for matrices and absolute values for scalars.

| Fixed input | 8,192 shots | 16,384 shots | 24,576 shots | 32,768 shots |
|---|---:|---:|---:|---:|
| 33 × 33 matrix product | 13.162% | 9.881% | 8.556% | 7.620% |
| 98-dimensional inner product | 2.662% | 0.092% | 1.923% | 1.236% |
| 11-matrix chain | 9.314% | 4.398% | 5.980% | 0.032% |

The columns share earlier runs. Each row represents one input, so these curves cannot predict the accuracy of a new input. In particular, the final chain estimate benefited from cancellation. Pooling all raw shots before decoding instead gave a relative error of 1.68% for that chain.

The following code recreates the other two NumPy references. The 33 × 33 example here uses seed 20261231 and four runs. The [separate experiment in the validation report](qpu.md) used a different input and three runs.

```python
import numpy as np

a, b = np.random.default_rng(20261231).uniform(-1, 1, (2, 33, 33))
u, v = np.random.default_rng(42).uniform(-1, 1, (2, 98))
print(np.linalg.norm(a @ b))  # approximately 63.119295
print(u @ v)  # approximately 4.761771
```

## Digit classification

[Run the classifier](../examples/04_applications/digit_classification.py) with `python examples/04_applications/digit_classification.py`. The classifier and the Born machine both use 8 × 8 images from the digits dataset bundled with scikit-learn. We kept labels 3 and 5 and used a stratified 75/25 split with seed 42. That left 273 training images and 92 held-out images. The ideal classifier correctly labeled 89 of 92.

The [hardware panel](../README.md#classify-handwritten-3s-and-5s) shows a balanced subset of the held-out split. We used NumPy's `default_rng(42)` to draw ten indices per class without replacement, starting with 3, then shuffled the combined list. The figure groups the measured images by true digit and keeps acquisition order within each group.

Each 4 × 4 patch yields a matrix. The four matrices have widths 1, 4, 4, 4 and 1 along the chain, so each score takes one 14-mode circuit. A negative score predicts 3. Zero or a positive score predicts 5. At 8,192 shots per image, the QPU and CPU agreed on every label. They got nine of the ten 3s and all ten 5s right. No multi-image packing was used for this measurement.

## Born machine samples

**Experiment C** · [Hardware gallery](../README.md#generate-32-images-with-a-born-machine) · [Three-way comparison](figures/born-generation-comparison.png) · [Local simulator](../examples/04_applications/born_digit_generation.py)

The digit examples use E. Alpaydin and C. Kaynak’s [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) (UCI Machine Learning Repository, 1998), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected 3s and 5s from the scikit-learn copy, binarized the images for the Born experiments and masked the lower halves for completion.

For generation from scratch, all 32 paths started with the scalar 1. We used the same frozen matrix product state as in experiments A and B. Training used 273 images, a threshold of 8 on the original 0–16 intensity scale and a bond dimension of 8. Pairing adjacent pixels in reading order gives 32 sites with four outcomes each.

At every site, one TNEQ contraction on MQC3 produced candidate amplitudes for all 32 paths. The CPU normalized the squared amplitudes, sampled a pair for each image and propagated the selected measured states. The first circuit used 65 modes, the next 29 used 72 and the last two used 56 and 40. The batch used **262,144 shots** across 32 circuits. The paths within each circuit share the measurement batch.

### How closely did the samples match?

We paired each draw across methods using the same uniform random numbers (seed 42). Each method followed its own sampled pixels. Exact classical sampling reproduced the original ideal optical gallery pixel for pixel. The finite-shot simulator used 8,192 shots per step and a separate noise seed of 1042.

| Paired methods | Different pixels out of 2,048 | Pixel agreement | Identical images |
|---|---:|---:|---:|
| MQC3 and classical | 123 | 93.99% | 8/32 |
| Finite-shot simulation and classical | 60 | 97.07% | 20/32 |
| MQC3 and finite-shot simulation | 145 | 92.92% | 8/32 |

Pixel agreement includes blank background. It measures how closely paired draws tracked one another. To check the probabilities separately, we recomputed the exact four-outcome distribution given the pixels each path had already generated. Mean total variation distance across 32 steps × 32 paths was **0.0568 for MQC3** and **0.0174 for finite-shot simulation**. This measures next-pair predictions along the sampled paths.

![Mean conditional TV by step, pixel differences for each draw and classifier labels for all three methods. The largest mean hardware TV occurred at step 23.](figures/born-generation-errors.png)

Each batch contained 32 distinct images. None exactly matched a training image. A ten-class support vector machine labeled 16 hardware images as 3, 10 as 5 and six as other digits. It labeled 31 of 32 images as 3 or 5 in each reference batch. The classifier correctly identified 88 of the 92 held-out real digits. Generated samples have no target labels, so these counts give a rough indication of recognizability in one batch.

### Run the two simulations offline

Follow the [application setup](../examples/README.md#04-applications) and choose fresh output paths. Each command trains locally and writes a `(32, 8, 8)` array. Library versions can affect the retrained weights and individual draws.

```bash
python examples/04_applications/born_digit_generation.py --output generated.npy
python examples/04_applications/born_digit_generation.py --shots 8192 --output finite.npy
```

## Born machine conditional probabilities

**Experiment A** · [96 distributions](../benchmarks/born_conditionals.csv) · [Offline verification](../benchmarks/verify_born.py)

Can one circuit predict the next two pixels for 32 inputs? We selected 16 held-out 3s and 16 held-out 5s from the [digit split](#digit-classification). For each image, we supplied the true pixels before site 7, 18 or 26. Each site starts from its own observed prefix. No prediction from one circuit enters the next.

![Conditional probabilities on MQC3 versus the classical model at sites 7, 18 and 26, with total variation distance by input.](figures/born-conditionals.png)

We used the same trained, paired MPS as in Experiment B. Sites are numbered from 1 in row-major order. For each site, one 72-mode circuit contracted 32 prefix vectors with the site's tensor. The CPU normalized the squared amplitudes into probabilities for `00`, `01`, `10` and `11`. The three circuits used **24,576 shots** in total.

We measured total variation (TV) distance as half the sum of the four absolute probability differences. The mean TV was **0.0300** at site 7, **0.0242** at site 18 and **0.0282** at site 26. The most likely pair matched the classical prediction for **92 of 96** inputs. The overall mean of **0.02746** weights all rows equally. The 32 images have only 15 distinct prefixes at site 7.

## Conditional digit completion

**Experiment B** · [All draws](../benchmarks/born_completions.csv) · [Step probabilities](../benchmarks/born_steps.csv) · [Simulation code](../examples/04_applications/born_digit_generation.py)

How do predictions change when a model must continue its own strokes? We gave the model only the top four rows of eight held-out 8 × 8 digits. Each input started four paths. The original bottom rows stayed hidden throughout generation.

![Every digit completion. Blue is the exact classical model, teal a finite-shot simulation and orange the hardware run. The last column shows the withheld originals.](figures/born-comparison.png)

### What runs in parallel?

At each step the CPU stacks the 32 current states as rows of one matrix. TNEQ sends one contraction to MQC3 through `OpticalEngine` and `HardwareExecutor`. For the first 14 steps, the product is `(32, 8) @ (8, 32)` and fits in 72 modes. The last two steps use 56 and 40 modes. The host draws one pair per row from the measured probabilities and normalizes its measured branch for the next step.

One graph advances all 32 images by two pixels. The next graph depends on those results. **16 sequential graphs × 8,192 shots = 131,072 shots** for all 32 completions. Paths within a step share the same measurement batch. These counts alone do not establish a speedup or equal precision relative to separate runs.

### How close were the samples?

All three methods used the same random number for each path and step, then followed their own sampled histories. We counted differences only in the 32 generated pixels per draw. This compares paired samples. A plausible ending can differ from the original.

| Paired methods | Different pixels out of 1,024 | Pixel agreement | Identical lower halves |
|---|---:|---:|---:|
| MQC3 and classical | 48 | 95.31% | 15/32 |
| Finite-shot simulation and classical | 17 | 98.34% | 24/32 |
| MQC3 and finite-shot simulation | 53 | 94.82% | 13/32 |

Seven inputs produced four distinct endings on MQC3. For 5B, draws 2 and 4 coincided. We kept every draw, including repeated patterns and disconnected strokes.

![Mean conditional TV by generation step and differing pixels in each paired sample. The largest mean hardware TV occurred at step 15.](figures/born-errors.png)

For each method we recomputed the exact MPS distribution given the pixels **that method had actually drawn**. Mean TV over 512 distributions was **0.04994 on MQC3** and **0.01728 in finite-shot simulation**. This includes the effect of carrying the estimated state from step to step. Experiment A instead begins each site with observed pixels. Each experiment used one acquisition per step.

For example, 3A draw 1 had identical pixels across methods through step 14. At step 15, MQC3 assigned 6.54% probability to `00`, compared with 0.13% classically. The shared random number 0.0545 selected `00` on MQC3 and `10` classically. The resulting images differ by one pixel.

### Reproduce the comparisons

Run `python benchmarks/verify_born.py` from the checkout with NumPy. It checks Experiment A and replays the choices for Experiment B from decoded probabilities. See the [CSV fields and limits](../benchmarks/README.md#recorded-born-machine-experiments).

For a fresh simulation, follow the [application setup](../examples/README.md#04-applications). Both input sets use a fresh NumPy `default_rng(42)` to select held-out images without replacement, first 3s and then 5s. In Experiment B we chose four per class, used a separate seed 42 stream for the paired draws and seed 1042 for measurement noise. The simulations retrain the model locally by default. Exact draws can change across library versions.

```bash
python examples/04_applications/born_digit_generation.py --complete --output ideal.npy
python examples/04_applications/born_digit_generation.py --complete --shots 8192 --output finite.npy
```

## Ising correlations

[Application](../examples/04_applications/ising_1d.py) · [53 recorded estimates](../benchmarks/ising_correlations.csv) · [Parallel circuit diagram](../README.md#measure-spin-correlations-in-an-ising-chain)

An open chain at zero field has an exact answer at every distance. For coupling K = βJ and spins taking values ±1, the correlation of two spins separated by r bonds is `C(r) = tanh(K) ** r`. A negative coupling favors opposite neighbors. Odd separations then have negative correlation and even separations have positive correlation.

![Three separate MQC3 runs. Nine parallel chains yield three correlation curves. The nine-matrix chain tracks the decay with distance more closely than the seventeen-matrix chain.](figures/ising-distance.png)

### Nine couplings in one circuit

**Panel A** uses a single acquisition. Each of the nine open chains had four spins and three transfer matrices. TNEQ batched the chains along a shared axis. The calibrated optical engine fused two matrix products per chain, then placed the nine chains on separate paths in one 72-mode graph. All nine chains shared 8,192 shots.

The host forms a 2 × 2 matrix of weights from the readouts. For each spin pair, it divides the centered cross-covariance by the reference variance. The correlation is the sum of the diagonal weights minus the off-diagonal weights, divided by the sum of all four. A common positive scale cancels. The endpoint at βJ = 0 has exact value zero, so we report absolute errors.

The [standard decoder](hardware.md#batching-and-budgets) returns the endpoint matrix. For this experiment we also paired the same reference channels with the intermediate readouts at distances 1 and 2 in a separate offline analysis. These estimates share shots and can have correlated errors.

| Separation | Readout | Mean absolute error across nine couplings | Largest absolute error |
|---:|---|---:|---:|
| 1 | Intermediate | 0.0162 | 0.0456 |
| 2 | Intermediate | 0.0161 | 0.0454 |
| 3 | Endpoint | 0.0202 | 0.0674 |

At distance 3, βJ = −1.5 gave the largest error. MQC3 measured −0.8090 against −0.7416 from the exact solution. All eight nonzero endpoints had the expected sign.

### Following the decay along a chain

**Panels B and C** each use a separate 8,192-shot graph. We chose `βJ = arctanh(0.5 ** (1 / L))` for each length L to keep the exact endpoint at 0.5. Each point uses the first spin and the spin r bonds away.

- **Nine matrices.** At βJ ≈ 1.6287 all nine estimates decreased with distance. The mean absolute error over distances 1–9 was 0.0314. The endpoint was 0.4276.
- **Seventeen matrices.** At βJ ≈ 1.9465 the mean absolute error over distances 1–17 was 0.0957. Six adjacent steps rose, and one estimate exceeded 1. We retained all estimates without clipping. The endpoint was 0.5840.

These two runs illustrate how the estimated curves can differ. Coupling, gain and placement changed with length. A single acquisition at each setting cannot establish a universal depth limit.

The [CSV](../benchmarks/ising_correlations.csv) contains the 27 estimates from A, 9 from B and 17 from C. Each interval uses the 2.5th and 97.5th percentiles from 3,000 bootstrap resamples of whole shots within its run. The separate endpoint figure in the README used 5,000 resamples of the same parallel run. These intervals describe sampling variation within one run. The CSV supports recalculating the scores and plotting the estimates. It omits raw shots and private job metadata.

### Run the example offline

Start with the [base installation](../README.md#quick-start) to score all 53 estimates. Add the `plots` extra and pass `--save-dir runs/recorded` to draw the three panels.

```bash
python examples/04_applications/ising_1d.py --recorded
```

After [TNEQ setup](tneq.md), simulate the coupling sweep at either distance. The simulator executes nine separate circuits. Each command also compiles one packed hardware graph offline using `PathCalibration(pack_batch=True, copies=1)`.

```bash
python examples/04_applications/ising_1d.py --parallel 3
python examples/04_applications/ising_1d.py --parallel 4
```

The three-matrix preview uses 72 modes. The four-matrix preview uses 90 modes and 99 layout rows. **Only the three-matrix sweep has hardware data here.** The [calibrated engine](hardware.md#batching-and-budgets) requires `pack_four_matrix_chains=True` for the four-matrix layout. Nine five-matrix chains would need 108 modes, above the 100-mode limit.

### A 50-spin ideal reference

![Ideal optical simulation at eleven separations for beta J equal to 2. The exact endpoint at distance 49 is 0.166105.](figures/ising-correlation.png)

With βJ = 2, the ideal 50-spin example contracts 49 transfer matrices in a single 100-mode circuit. Its endpoint is 0.166105. The curve command performs an independent simulation at each of eleven distances. Use `--distance 49` for just the endpoint.

```bash
python examples/04_applications/ising_1d.py --curve
```

## What to validate next

The following are proposed measurements. The application commands simulate these workloads. A device run needs a [trusted transport](hardware.md#trusted-transport-boundary), a checked calibration and a hardware engine connected to the relevant contraction.

1. **Four transfer matrices per chain.** Test the 90-mode preview at the same nine couplings with 8,192 shared shots. Compare the endpoint curve with `tanh(βJ) ** 4` and check the intermediate channels separately. Repeat the three-matrix control to assess run-to-run variation.
2. **Packed digit classification.** Keep the original weights, image indices and ordering. Try seven scores in one 98-mode graph. If the scores are stable, finish the remaining groups of seven and six. Compare score differences and label changes against both CPU scores and the earlier one-image graphs. Check the six-item layout separately. Three graphs would use 24,576 shots at 8,192 per graph. Wall-clock speed needs a separate measurement.
3. **Repeat unconditional sampling.** Keep the [trained model and paired draws](#born-machine-samples) fixed across independent hardware runs to estimate how much the conditional probabilities vary from batch to batch.

Reuse the [matrix](#shot-budget) and [image](#image-reconstruction) results for comparisons with unchanged inputs and layouts. Repeat them when testing a new calibration, estimating run-to-run variation or investigating a regression. Keep training, tiling checks, ideal comparisons, compilation and saved-output verification offline.
