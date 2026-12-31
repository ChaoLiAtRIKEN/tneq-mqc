# TNEQ inference

Use [TNEQ commit 716ddf5](https://github.com/minogame/tneq-qc/tree/716ddf520a70b265be2a8fccb5d4619c137725b7) and MQC3 1.0.0. The TNEQ checkout needs to be importable before importing `tneq_mqc`. Use the virtual environment from the [base installation](../README.md#quick-start). Run the following from the project root. In a new shell, activate the environment and repeat the `export` line.

```bash
git clone https://github.com/minogame/tneq-qc.git .deps/tneq-qc
git -C .deps/tneq-qc checkout 716ddf520a70b265be2a8fccb5d4619c137725b7
export PYTHONPATH="$PWD/.deps/tneq-qc${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -e '.[tneq,dev]'
python examples/01_getting_started/tneq_quickstart.py
python -m pytest -q tests/test_strategy.py
```

## Contract a graph

```python
import tneq_mqc
from tneq_qc import BackendFactory, EngineCommon, QCTN, QCTNHelper

backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="complex128")
graph = QCTNHelper.mps(3, bond_dim=2, phys_dim=2)
qctn = QCTN(graph, backend=backend).auto_init()
engine = EngineCommon(backend="pytorch", strategy="mqc")
with tneq_mqc.use_engine(tneq_mqc.OpticalEngine()) as optical:
    result = engine.contract(qctn)
    print(result.tensor * result.scale)
    print(optical.stats)
```

Importing the plugin registers a `ContractionStrategy` under `mqc`. Each call obtains live graph wiring, Hermitian views, batch dimensions and scales via TNEQ's `assemble_global_einsum`. This helper also supports the native einsum strategy. The plugin uses it only to gather inputs. The numerical products run through the current optical engine. TNEQ caches the callable, so the callable looks up the engine again whenever it runs. A single open two-site TNEQ gate can require only a permutation. The three-site example above includes a matrix product.

The output is a `TNTensor` on the first input device. The PyTorch adapter moves operands to host memory for compilation and simulation. GPU transfers synchronize execution. A product of very small scale factors can underflow in TNEQ's flat equation assembly. For long MPS chains prefer `as_mps` and `log_probability`. Use `torch.no_grad()` with trainable tensors. Calling the plugin while autograd tracks inputs raises an inference-only error.

## Automatic chain fusion

Run these checks from the repository root. Each fused reference case fits in a single circuit with no fallback. The first script also runs the 12 products separately. The second compares ideal results and finite-shot estimates.

```bash
python examples/02_optical_computing/matrix_chain_fusion.py
python examples/02_optical_computing/shot_scaling.py
python examples/04_applications/ising_1d.py
```

`contract_chain` builds a TNEQ `QCTN`, calls `EngineCommon(...).contract(net)` and returns a NumPy array in row-column order. Pass matrices with shapes `(m, k)` or `(batch, m, k)`. A shared matrix or a size-one batch broadcasts over the other inputs. For an existing QCTN use the strategy directly as shown above.

```python
import numpy as np
from tneq_mqc import OpticalEngine
from tneq_mqc.tneq import contract_chain

rng = np.random.default_rng(42)
layers = [rng.normal(size=(20, m, n)) for m, n in [(1, 4), (4, 4), (4, 4), (4, 1)]]
optical = OpticalEngine()
scores = contract_chain(layers, engine=optical)
reference = contract_chain(layers, strategy="einsum_default")
np.testing.assert_allclose(scores, reference, atol=1e-11)
print(scores.shape, optical.stats)  # (20, 1, 1), 20 circuits, 3 fused products each
```

- **Matrix product and inner product.** The real 33 × 33 matrix product uses 99 modes. A row and a column of length 98 use 100 modes. Their references are NumPy products.

- **Orthogonal matrices.** Two length-eight vectors enclose eleven real 8 × 8 matrices. The 12 products need 98 modes and give approximately −1.15480716 with seed 42.
- **Open Ising chain.** At zero field and βJ = 2, each of the 49 bonds has a 2 × 2 transfer matrix with diagonal 1 and off-diagonal exp(−4). The common Boltzmann factor cancels in the correlation. For the endpoint weight matrix M, subtract the sum of the off-diagonal entries from the trace and divide by the sum of all entries. The result is tanh(2) raised to the 49th power, about 0.16610530. All 48 products fit in 100 modes. This example demonstrates ideal simulation.
- **Parallel Ising chains.** Run `python examples/04_applications/ising_1d.py --parallel 3`. Each of three layers has shape `(9, 2, 2)`. The first axis selects the coupling. TNEQ preserves that axis and returns nine endpoint matrices. The local simulation runs nine circuits. With a calibrated hardware executor, `pack_batch=True` and one copy, all nine chains fit into one 72-mode graph. [See the measurements and the four-matrix preview](experiments.md#ising-correlations).

For an open chain of rank-two tensors, the planner follows shared indices even if TNEQ changes operand order or reverses the two output indices. It transposes individual matrices as needed, then returns axes in the requested order. Represent boundary vectors as matrices of shape (1, d) and (d, 1). The planner keeps shared batch axes and fuses the products within each sample. Loops, branches and broadcast contraction bonds use the general planner.

By default, the available modes determine the fusion depth. Set `OpticalEngine(fusion_depth=8)` to keep the earlier cap or choose a smaller value to limit optical depth. A 51-spin chain with the same encoding requires two circuits. Check `optical.stats.circuits` and `optical.stats.max_fused_products` after a trial with fresh engine statistics. The `max_circuits` option applies to each binary product or fused segment across its batch and tiles. Inspect the total before selecting live hardware.

## Handwritten digits

Install the additional dependencies after the TNEQ setup above. Both 8 × 8 examples use scikit-learn's local digits dataset and a stratified split of 273 training images and 92 held-out images. The scripts train with the classical TNEQ strategy and PyTorch autograd, then use `mqc` for inference. They default to ideal simulation. See the [application examples](../examples/README.md#04-applications) for finite-shot simulation and PNG export.

```bash
python -m pip install -e '.[applications]'
python examples/04_applications/digit_classification.py
python examples/04_applications/born_digit_generation.py --output generated.npy
python examples/04_applications/born_digit_generation.py --complete --shots 8192
```

- [Classification](../examples/04_applications/digit_classification.py) divides each image into four patches. The CPU maps the patches to four matrices. A single batched QCTN evaluates the 92 scores. Positive scores and ties predict 5. Each sample takes 14 modes. See [hardware packing](hardware.md#batching-and-budgets) for an experimental layout that packs up to seven of these samples into one graph.
- [Generation](../examples/04_applications/born_digit_generation.py) trains a binary MPS using TNEQ graphs for amplitudes and normalization. The host groups pairs of pixels into 32 four-level sites. Sampling 32 images together takes 32 sequential optical steps with a peak of 72 modes. The output array has shape `(32, 8, 8)`. Choose a new file name for each run. Pass `--checkpoint paired.npz` to reuse compatible weights saved with `MPSBorn.save`.
- [Reconstruction](../examples/04_applications/mnist_reconstruction.py) uses one 28 × 28 image supplied as `python examples/04_applications/mnist_reconstruction.py --mnist image.npy`. The script normalizes it to unit Frobenius norm and fits two cores joined by an eight-dimensional bond. The optical contraction uses 49 + 8 + 16 modes. Compare the normalized result against the classical strategy before restoring the input norm.

With `--complete`, the CPU contracts the observed top halves with the first 16 sites of the right-canonical MPS. It repeats each of eight states four times. At each remaining site the example calls `contract_chain([state, core.reshape(len(core), -1)], engine=engine)` once. A typical product has shape `(32, 8) @ (8, 32)`. Reshaping the result to `(32, 4, 8)` exposes the four pixel pairs on each path. The CPU sums squared amplitudes over the last axis, samples each row and normalizes the selected states for the next step. [Inspect all 16 steps on MQC3](experiments.md#conditional-digit-completion).

## Batched Born sampling

Use a standard PyTorch TNEQ MPS Born machine, or import an open MPS with uniform internal bonds and a common physical dimension. The import preserves the last core and the original bond basis.

```python
from tneq_mqc import OpticalEngine
from tneq_mqc.born import example_cores
from tneq_mqc.tneq import born_machine_from_mps, sample_discrete

model = born_machine_from_mps(example_cores())
optical = OpticalEngine()
draws = sample_discrete(model, 32, seed=42, engine=optical)
print(draws.shape, optical.stats)  # (32, 4) for the four-site example
```

`sample_discrete` and the continuous Hermite sampler `sample` read the current model weights on each call. The CPU prepares a right-canonical MPS and performs normalization and random draws. Each site advances all prefixes through a TNEQ contraction. The next site depends on the sampled outcomes. Large batches can require multiple circuits per site. Both helpers accept an explicit optical engine or use the engine selected by `use_engine`. The generic `EngineCommon` sampling methods remain available for other graph and measurement layouts.

## Load a trained Born machine

Use the original graph, physical dimension, input preparation and a compatible dtype. This example loads the `tn` weights saved by TNEQ's MPS training scripts. For the bundled random demonstration, omit the `load_cores` line.

```python
import torch
from tneq_qc import BornMachine, DataGenerator, DiscreteDataGenerator, TNTensor
from tneq_mqc.tneq import preserve_measurements, sample, sample_discrete

model = BornMachine(graph, 2, backend=backend).auto_init(orthogonal=True)
model._submodules["tn"].load_cores("weights.safetensors")
combined = model.build()
engine = EngineCommon(backend=backend, strategy="mqc")
names = model.mx_core_names
zero = TNTensor(torch.diag(torch.tensor([1, 0], dtype=torch.complex128)))
all_zero = {name: zero for name in names}
one_site = {names[0]: zero}

with torch.no_grad():
    with preserve_measurements(combined):
        norm = engine.marginal_probability(combined, {})
    with preserve_measurements(combined):
        joint = engine.full_probability(combined, all_zero) / norm
    with preserve_measurements(combined):
        first = engine.marginal_probability(combined, one_site) / norm
    with preserve_measurements(combined):
        direct = engine.calculate_probability(combined, all_zero) / norm
    with preserve_measurements(combined):
        xs = engine.sample(
            combined, DataGenerator(backend, mx_K=2), names, num_samples=4, grid_size=41
        )
    with preserve_measurements(combined):
        bits = engine.sample_discrete(
            combined, DiscreteDataGenerator(backend), names, num_samples=4
        )
print(joint, first, direct, xs, bits)

print(sample_discrete(model, 88, seed=42))
print(sample(model, 88, seed=42))
```

Run `python examples/01_getting_started/tneq_quickstart.py --born --sites 3 --bond 2 --checkpoint weights.safetensors` with a matching gate checkpoint. To load a whole saved QCTN directly, call `qctn.load_cores(path)` on the matching graph. After loading new weights into the `tn` submodule, call `model.build()` again to reconstruct its conjugate branch and refresh any explicit `as_mps(model)` snapshots.

## Choosing a sampling path

* TNEQ's native probability methods return real Born weights. A combined graph already contains a conjugate branch. Normalize by the all-identity weight for an unnormalized model. `calculate_probability` leaves unspecified measurements as supplied, while `marginal_probability` inserts identities.
* At the pin, TNEQ saves references to mutable measurement wrappers. An assignment may change the data or shape captured in those references. Wrap **each** probability or sampling call in `preserve_measurements` when reusing a combined graph. It substitutes temporary wrappers and restores the originals on exit. Avoid concurrent mutation of a shared graph.
* Native `sample` expands each prefix over the entire grid. It also interpolates from the first CDF entry at or above the draw to the next one, which can extrapolate outside the bounds. The tests check parity with that behavior against a fixed Gaussian and a seeded classical TNEQ run.
* For standard unbatched `QCTNHelper.mps` models, `as_mps` prepares a normalized [MPS sampler](born.md) using the model's product input and gate weights. It absorbs the input vectors classically and exposes the last output through an identity core. The sampler groups prefixes into optical matrix products and evaluates the Hermite grid locally. It uses a bounded inverse by default. `legacy=True` reproduces the pinned interpolation rule. Custom measurement operators or other graph layouts belong on the native TNEQ path.
