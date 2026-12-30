# TNEQ-MQC

Compile NumPy tensor contractions into continuous-variable optical circuits and reconstruct results from homodyne correlations. Run an ideal simulation, estimate finite-shot error or use the optional [TNEQ](docs/tneq.md) strategy for PyTorch inference.

[中文使用指南](docs/zh.md) · [Examples](#examples) · [MPS Born machines](docs/born.md) · [Benchmarks](docs/benchmark.md) · [Hardware](docs/hardware.md) · [QPU results](docs/qpu.md) · [Contributing](CONTRIBUTING.md)

## Install

Use Python 3.10 or later. From a checkout or an extracted source archive, run these commands on macOS or Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt .
python examples/01_matrix_multiplication.py
```

[requirements.txt](requirements.txt) installs [MQC3 1.0.0](https://github.com/HidehiroYonezawa/mqc3/tree/11ae79c60f123107fa2230dc1bf75ff474bd881e) from a pinned source archive. If you already have that SDK installed, use `python -m pip install .`. The distribution is `tneq-mqc` and the Python import is `tneq_mqc`.

After installation the nine numbered examples run offline. They require no hardware account, API token, PyTorch or TNEQ checkout. The hardware example only prepares graphs.

## Quick start

Compare a two-matrix contraction with NumPy, then switch to a seeded 8,192-shot simulation.

```python
import numpy as np
from tneq_mqc import FiniteShotSimulator, OpticalEngine

a = np.array([[1.0, -2.0], [0.25, 0.75]])
b = np.array([[1.0, 0.0, 3.0], [0.5, -1.0, 2.0]])
engine = OpticalEngine()
result = engine.matmul(a, b)
np.testing.assert_allclose(result, a @ b, atol=1e-12)
print(result)
print(engine.stats.peak_modes)

sampled = OpticalEngine(FiniteShotSimulator(8192, seed=10))
print(sampled.matmul(a, b))
```

The ideal result uses seven modes and matches the following product to floating-point precision.

```text
[[ 0.     2.    -1.   ]
 [ 0.625 -0.75   2.25 ]]
```

For higher-rank contractions use [`engine.einsum`](examples/02_tensor_contraction.py). For a matrix product state, [evaluate a probability](examples/04_born_probability.py) or [sample a bit string](examples/07_discrete_sampling.py) with `MPSBorn`.

## Optional TNEQ integration

Follow the [TNEQ setup instructions](docs/tneq.md) to install the PyTorch dependencies and put the pinned TNEQ checkout on `PYTHONPATH`. The `tneq` extra installs the dependencies. TNEQ itself is distributed separately at that revision.

Importing `tneq_mqc` registers `mqc` with TNEQ when the checkout is importable.

```python
import tneq_mqc
from tneq_qc import BackendFactory, EngineCommon, QCTN, QCTNHelper

backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
qctn = QCTN(QCTNHelper.mps(3, bond_dim=2), backend=backend).auto_init()
engine = EngineCommon(backend="pytorch", strategy="mqc")
result = engine.contract(qctn)
print(result.tensor * result.scale)
print(tneq_mqc.current_engine().stats)
```

For native TNEQ, `with tneq_mqc.use_engine(sampled):` selects that executor for calls in the current context, even when TNEQ has cached a compiled strategy. Use `torch.no_grad()` for weights that require gradients.

## Calibrated QPU graphs in 0.3.0

```python
import numpy as np
from tneq_mqc import HardwareExecutor, PathCalibration, compile_calibrated

profile = PathCalibration(copies=2)
a = np.array([[1., -0.5], [0.5, 1.]])
b = np.array([[0.75, -0.25], [0.25, 1.]])
plan = compile_calibrated([a, b], profile)
device = HardwareExecutor(shots=8192, calibration=profile)
wire = device.prepare_graph(plan.graph)
print(plan.modes, plan.graph.n_steps, plan.topology_sha256)
```

This prepares a graph offline. For a provisioned deployment, pass an explicitly enabled executor with the same calibration and a trusted graph transport to `OpticalEngine`. A missing profile selects the legacy circuit interface. See the [hardware guide](docs/hardware.md) for the transport contract and program checks.

The compiler places the actual gates, counts each reference path and adjusts first-bank CZ strengths. The graph keeps zero coefficients in place. Multiple independent products or copies can share a graph. The decoder normalizes the centered endpoint correlations by measured reference powers. The host never multiplies the two operand matrices in this path. It still reduces the measurement records over shots, which can cost more than small classical products.

### Recheck the recorded measurements

```bash
python benchmarks/qpu_verify.py
```

In one [hardware campaign](docs/qpu.md), 23 validation graphs at 8,192 shots per graph produced 20 scored outputs. Their median relative error was **3.78%** (range 0.31% to 12.08%). These figures describe the tested inputs and calibration. The script rebuilds graph digests and scores the saved estimates against NumPy. It runs offline and cannot authenticate the original measurements. The [benchmark notes](benchmarks/README.md) describe the aggregate data and a separate noiseless sweep.

## How the vacuum simulator works

```text
TNEQ graph → mqc strategy ─┐
NumPy / MPS prefixes ──────┴→ einsum planner → tiles and fused matrix chains
                                      ↓
                          MQC3 native circuit compiler
                                      ↓
                Gaussian simulation | finite shots | device adapter
                                      ↓
                    homodyne covariance → optical decoder
                                      ↓
                 axis restoration → NumPy array or TNTensor
```

For a real product $A_{m×k} B_{k×n}$ the compiler allocates $m+k+n$ vacuum modes. Each vacuum quadrature has variance $1/2$ in MQC3 units. The first bank of controlled-Z gates adds $A^T X_0$ to the middle momentum. A rotation by $-π/2$ turns it into the middle position. The next bank then gives

$$
X_1=P_{1,0}+A^T X_0,\qquad P_2=P_{2,0}+B^T X_1,\qquad
2\operatorname{Cov}(X_0,P_2)=AB.
$$

This identity uses independent initial modes. A balanced beam splitter mixes the first output with an interior quadrature. The decoder recombines the two homodyne channels before applying the covariance identity. The compiler rescales each bank by a power of two and records the sum of exponents for reconstruction. Additional CZ banks and rotations implement longer chains in the same circuit. The simulator propagates the actual MQC3 gates as a real linear quadrature map $H$. It returns $HH^T/2$ analytically or estimates covariance from independent vacuum draws using divisor $S-1$.

For complex matrices, the first bank carries $[\Re A,\Im A]$. Each following bank carries the real block matrix

$$
\begin{pmatrix}\Re B&\Im B\\-\Im B&\Re B\end{pmatrix}.
$$

Reading the two output halves gives the real and imaginary parts. A complex product therefore needs $m+2k+2n$ modes. Supply conjugation explicitly in the array API. The TNEQ adapter follows Hermitian views in the graph.

## Scope and limits

| Feature | Behavior |
|---|---|
| Contractions | float32, float64, complex64, complex128. Binary einsum supports free and contracted labels, diagonals, broadcast batches, ellipses and requested output order. General networks use opt_einsum greedy path planning. |
| Mode budget | Up to 100 logical modes. Split row, inner and column dimensions as needed. Sum inner partial products on the host. Each tile consumes an independent shot budget. |
| Fusion | `chain` and simple consecutive rank-two einsum products fuse up to `fusion_depth` products per circuit, default 8, subject to capacity. |
| Classical work | Graph analysis, permutations, unary reductions, QR preparation, local Born measurements and sampling run on the host. `stats.coverage` counts matrix products routed through optical execution. |
| Fallback | `OpticalEngine(max_circuits=32, allow_fallback=True)` uses NumPy for a matmul whose batch and tiles exceed the specified per-call budget. Without opt-in, exceeding a configured budget raises. Executor errors propagate. |
| TNEQ | PyTorch inference for `contract`, `calculate_probability`, `full_probability`, `marginal_probability`, `sample` and `sample_discrete`. Native checkpoints use `load_cores`. See [reusing measurement graphs](docs/tneq.md#choosing-a-sampling-path). |
| Fast MPS | `as_mps(model)` or `MPSBorn(cores)` makes a snapshot. One optical contraction of the prefix batch supplies all points of the local Hermite grid. Rebuild the snapshot after changing weights. |
| Gradients | Training through `mqc` is disabled. A small classical training example generates checkpoints. |
| Hardware | Opt-in calibrated graphs, independent copies, packed batches and verified graph replay. Live execution requires a separate trusted transport. Device accuracy depends on the inputs and calibration. |

## Examples

Run each file with `python examples/<filename>` after installation.

| File | Demonstration |
|---|---|
| [01_matrix_multiplication.py](examples/01_matrix_multiplication.py) | Ideal and sampled products |
| [02_tensor_contraction.py](examples/02_tensor_contraction.py) | Real and complex batched einsum |
| [03_mps_forward.py](examples/03_mps_forward.py) | Fused MPS amplitude |
| [04_born_probability.py](examples/04_born_probability.py) | Discrete probabilities and continuous density |
| [05_marginal_conditional.py](examples/05_marginal_conditional.py) | Traces and conditional matrices |
| [06_continuous_sampling.py](examples/06_continuous_sampling.py) | Hermite grid and bounded inverse CDF |
| [07_discrete_sampling.py](examples/07_discrete_sampling.py) | Autoregressive bit strings |
| [08_benchmark.py](examples/08_benchmark.py) | NumPy, Gaussian, finite shots and explicit fallback |
| [09_hardware.py](examples/09_hardware.py) | Pinned graph, copies, batch packing and legacy circuit preview |
| [train_mps.py](examples/train_mps.py) | Fit synthetic data and write a NumPy checkpoint |
| [tneq_inference.py](examples/tneq_inference.py) | Native PyTorch graph and optional safetensors checkpoint |

```bash
python examples/train_mps.py trained.npz
python examples/04_born_probability.py trained.npz
python examples/07_discrete_sampling.py trained.npz
```

## Verification and reproduction

From a Git checkout with the SDK installed, run

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check .
python -m build
python tools/audit_release.py dist
```

TNEQ tests require the pinned import path. The release audit requires a Git checkout with a local commit. It checks tracked files, reachable history and unpacked distribution contents for common credential patterns and personal paths. Tests also inject random dummy credentials and perturb measured covariance to check that outputs depend on optical readout.

The [six Slurm stages](benchmarks/README.md) include CPU simulation, CUDA references, 20-seed finite-shot comparisons, sampling, a separate MPS stress sweep through 1,024 sites and offline routing. The [report](docs/benchmark.md) includes confidence intervals and raw observations. In 400 small double-precision comparisons the largest relative error was 2.36e-16. For the real binary MPS at 88 prefixes, mean conditional TV error was 0.0376 at 8,192 shots. Serialized float32 gate parameters gave errors up to 5.02e-8 even before hardware noise.

## FAQ

**Can I infer a full density grid in one circuit?** With physical and bond dimensions two, 88 real prefixes take 94 modes. Complex prefixes take 100. Grid evaluation reuses the reduced density matrices on the host. Larger batches tile. At low shot counts smaller batches can improve accuracy.

**Why can native samples fall outside the grid?** TNEQ 716ddf5 can extrapolate in its inverse CDF. The standalone sampler integrates piecewise-linear densities and stays within bounds. Use `legacy=True` for a comparison of interpolation rules. See [sampling details](docs/born.md).

**Why did my contraction use zero circuits?** An open graph with a single tensor may only need a permutation. Check `stats.optical_products`, `stats.classical_fallbacks` and `stats.circuits`. Empty products and unary operations require no optical measurement.

**Can I send the serialized job directly?** The MQC3 1.0.0 standard client puts credentials into its submission message. The package requires a separate [trusted transport](docs/hardware.md) and explicit enablement. An offline routing success gives no guarantee of device acceptance.

**Is simulation faster than a classical contraction?** The simulator constructs and propagates gates on the CPU. It is meant for numerical validation and resource measurements. The timings here establish no hardware speedup.

## Contributing and citation

See the [contribution guide](CONTRIBUTING.md), [extension interfaces](docs/v3.md), [security policy](SECURITY.md) and [release checklist](docs/releasing.md). For research use, cite [TNEQ-MQC](CITATION.cff) and record the version, dependency revisions, shot count and calibration settings.

## License

[MIT](LICENSE) for this package. TNEQ and MQC3 retain their own licenses.
