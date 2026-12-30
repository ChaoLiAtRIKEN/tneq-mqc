# TNEQ inference

Use [TNEQ commit 716ddf5](https://github.com/minogame/tneq-qc/tree/716ddf520a70b265be2a8fccb5d4619c137725b7) and MQC3 1.0.0. The TNEQ checkout needs to be importable before importing `tneq_mqc`. Use the virtual environment from the [base installation](../README.md#quick-start). Run the following from the project root. In a new shell, activate the environment and repeat the `export` line.

```bash
git clone https://github.com/minogame/tneq-qc.git .deps/tneq-qc
git -C .deps/tneq-qc checkout 716ddf520a70b265be2a8fccb5d4619c137725b7
export PYTHONPATH="$PWD/.deps/tneq-qc${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -e '.[tneq,dev]'
python examples/tneq_inference.py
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

With the optional dependencies above, run `python examples/tneq_chains.py`. The [example](../examples/tneq_chains.py) builds both networks as TNEQ graphs and calls `EngineCommon(backend=backend, strategy="mqc").contract(net)` on the ideal simulator. It checks each result against an independent reference and verifies that each graph used one circuit with no fallback.

- **Orthogonal matrices.** Two length-eight vectors enclose eleven real 8 × 8 matrices. The 12 products need 98 modes and give approximately −1.15480716 with seed 42.
- **Open Ising chain.** At zero field and βJ = 2, each of the 49 bonds has a 2 × 2 transfer matrix with diagonal 1 and off-diagonal exp(−4). The common Boltzmann factor cancels in the correlation. For the endpoint weight matrix M, subtract the sum of the off-diagonal entries from the trace and divide by the sum of all entries. The result is tanh(2) raised to the 49th power, about 0.16610530. All 48 products fit in 100 modes. This example demonstrates ideal simulation.

For an open chain of rank-two tensors, the planner follows shared indices even if TNEQ changes operand order or reverses the two output indices. It transposes individual matrices as needed, then returns axes in the requested order. Represent boundary vectors as matrices of shape (1, d) and (d, 1). Loops, branches, batch indices and broadcast bonds use the general contraction planner.

By default, the available modes determine the fusion depth. Set `OpticalEngine(fusion_depth=8)` to keep the earlier cap or choose a smaller value to limit optical depth. A 51-spin chain with the same encoding requires two circuits. Check `optical.stats.circuits` and `optical.stats.max_fused_products` after a trial with fresh engine statistics. The `max_circuits` option limits each individual matrix multiplication, so it cannot guarantee a single circuit for the entire network.

## Load a trained Born machine

Use the original graph, physical dimension, input preparation and a compatible dtype. This example loads the `tn` weights saved by TNEQ's MPS training scripts. For the bundled random demonstration, omit the `load_cores` line.

```python
import torch
from tneq_qc import BornMachine, DataGenerator, DiscreteDataGenerator, TNTensor
from tneq_mqc.strategy import as_mps, preserve_measurements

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

fast = as_mps(model)
print(fast.sample_discrete(88, seed=42))
print(fast.sample(88, seed=42))
```

Run `python examples/tneq_inference.py --sites 3 --bond 2 --checkpoint weights.safetensors` with a matching gate checkpoint. To load a whole saved QCTN directly, call `qctn.load_cores(path)` on the matching graph. After loading new weights into the `tn` submodule, call `model.build()` again to reconstruct its conjugate branch and call `as_mps(model)` again to refresh the fast sampler.

## Choosing a sampling path

* TNEQ's native probability methods return real Born weights. A combined graph already contains a conjugate branch. Normalize by the all-identity weight for an unnormalized model. `calculate_probability` leaves unspecified measurements as supplied, while `marginal_probability` inserts identities.
* At the pin, TNEQ saves references to mutable measurement wrappers. An assignment may change the data or shape captured in those references. Wrap **each** probability or sampling call in `preserve_measurements` when reusing a combined graph. It substitutes temporary wrappers and restores the originals on exit. Avoid concurrent mutation of a shared graph.
* Native `sample` expands each prefix over the entire grid. It also interpolates from the first CDF entry at or above the draw to the next one, which can extrapolate outside the bounds. The tests check parity with that behavior against a fixed Gaussian and a seeded classical TNEQ run.
* For standard unbatched `QCTNHelper.mps` models, `as_mps` prepares a normalized [MPS sampler](born.md) using the model's product input and gate weights. It absorbs the input vectors classically and exposes the last output through an identity core. The sampler groups prefixes into optical matrix products and evaluates the Hermite grid locally. It uses a bounded inverse by default. `legacy=True` reproduces the pinned interpolation rule. Custom measurement operators or other graph layouts belong on the native TNEQ path.
