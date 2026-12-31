# MPS Born inference

For an existing TNEQ model, use [batched Born sampling](tneq.md#batched-born-sampling) to run each prefix update through the TNEQ optical strategy. The [digit example](../examples/04_applications/born_digit_generation.py) trains on 3s and 5s and generates 32 images. The standalone interface below works without a TNEQ checkout.

`MPSBorn` takes a snapshot of an open-boundary matrix product state (MPS).
Each real or complex core has shape `(left bond, K, right bond)`. The two
outer bonds have size one. All sites use the same physical dimension `K`.
Sites and discrete outcomes start at zero.

```python
import numpy as np
from tneq_mqc import MPSBorn, OpticalEngine
from tneq_mqc.born import example_cores

optical = OpticalEngine()
model = MPSBorn(example_cores(), engine=optical)
bits = (0, 0, 1, 1)
print(model.forward(bits))
print(model.full_probability(bits))
print(model.marginal_probability({0: 0, 3: 0}))
print(model.density([0.0, 0.25, 0.5, 1.0]))
print(model.sample_discrete(88, seed=7).shape)
print(model.sample(88, seed=7, grid_size=501).shape)
print(optical.stats)
```

The example has an unbiased first bit and a 15% chance of changing each
successive bit. Its probability of starting and ending at zero is 0.33575.
Both samplers accept an integer seed or a NumPy `Generator`. The default seed
is zero. Reuse a generator for successive batches of distinct random draws.
The finite-shot executor has its own independent random stream.

## Amplitudes, probabilities, and scaling

For a discrete sequence `v`, `forward(v)` evaluates the raw amplitude

$$
  \psi(v) = A_0[:,v_0,:] \cdots A_{N-1}[:,v_{N-1},:].
$$

The engine fuses consecutive matrix products within its mode and depth
limits. A single-site forward lookup needs no product. Raw amplitudes can
underflow or overflow on long chains. For normalized measurements, use
`full_probability(v)` or `log_probability(v)`. Their target probabilities are
$|\psi(v)|^2 / \sum_w |\psi(w)|^2$. The latter accumulates natural log
probabilities before exponentiation and gives `-inf` for a zero-weight outcome.
Separate optical products for each discrete outcome allow independent
scaling of rare and dominant slices. Finite shots can still obscure rare events.

On its first use a classical right-to-left QR sweep builds and caches `model.canonical`, rescaling
intermediate factors and possibly shrinking redundant bonds. Each remaining
suffix contracts with its conjugate to the identity. The original weights
in `model.cores` are retained for `forward` and serialization. Those two operations skip QR preparation. To marginalize
over unobserved indices, `marginal_probability` advances a bond density
matrix through optical products $W_k^\dagger D W_k$ for the local
right-canonical slices $W_k$. It sums over missing outcomes, conditions on
observed ones, and skips the unobserved suffix. At finite shots, the ratio
of measured traces is clipped to [0, 1]. A nonpositive total trace raises
an error. A noisy trace estimate need not match a separately measured
conditional probability.

## Batched conditionals

Each row of a prefix represents a partial contraction in the right-canonical
basis. At site $i$, with incoming and outgoing bond dimensions $L,R$,
the optical engine contracts all $S$ prefixes at once,

$$
  Y = P_{S\times L}\,\mathrm{reshape}(A_i^{\rm canonical}, L, KR).
$$

`prefix_step` returns the result reshaped to $(S,K,R)$. The host computes
the local density matrices
$\rho_s = Y_s Y_s^\dagger / \|Y_s\|_F^2$. Their diagonals give conditional
discrete probabilities. For a grid of real Hermite features $\phi(x)$,
the density at every point is $\phi(x)^T \rho_s \phi(x)$. The host reuses
the same optical result for the entire grid and updates each next prefix
with the selected row or the observed feature projection.

```python
# One row for each possible first bit, followed by both second-bit densities.
prefix = model.prefix_step(np.ones((1, 1)), site=0)[0]
grid = np.linspace(-7, 7, 1001)
y = model.conditional_grid(prefix, site=1, grid=grid)
np.testing.assert_allclose(np.trapezoid(y, grid, axis=1), 1, atol=1e-8)
```

At $K=L=R=2$, a batch of 88 real prefixes uses $88+2+4=94$ modes.
Complex inputs require $88+4+8=100$ modes. Larger batches tile automatically
at the default settings. These are mode counts. Finite-shot accuracy depends
on the prefix distribution and the shot budget. Optical coverage refers
to requested tensor products. It excludes QR preprocessing, local Born
measurements, normalizations, and random draws.

## Continuous sampling and TNEQ compatibility

The feature basis follows the pinned TNEQ generator. For the probabilist
Hermite polynomials $\mathrm{He}_j$,

$$
 \phi_j(x)=(2\pi)^{-1/4}e^{-x^2/4}\,\mathrm{He}_j(x)/\sqrt{j!}.
$$

`density(x)` evaluates the joint density on the real line in each dimension.
`sample` truncates each successive conditional to `bounds` (default
`(-5, 5)`) and interpolates the conditional density linearly on a regular
grid. Increase the interval and grid resolution for higher-order features.
Truncating each conditional can give a different distribution from truncating
the entire joint density at once.

The default `inverse_cdf` integrates each linear segment by the trapezoid
rule and solves the resulting quadratic for the point containing the draw.
It stays inside the chosen interval. An all-zero conditional on the grid
raises an error. `legacy=True` mirrors the cumulative sums, index convention,
and additive epsilon in TNEQ `716ddf5` for a given density and uniform draw.
That convention can extrapolate beyond the supplied grid. For example, with
grid `[0, 1, 2]`, density `[1, 2, 1]`, and draw `0.1`, it returns about
`-0.3`. The piecewise-linear density gives about `0.26491`. Random number
streams and density scaling may differ between NumPy and TNEQ. The pinned
TNEQ `EngineCommon.sample` retains its own interpolation behavior.

## Training and checkpoints

Run these commands from the project root after installation.

```bash
python examples/03_born_machine/train_mps.py trained.npz
python examples/03_born_machine/probability.py trained.npz
python examples/03_born_machine/discrete_sampling.py trained.npz
```

The training example enumerates the 16 outcomes of a synthetic four-bit
dataset and minimizes cross-entropy with analytic classical gradients.
This enumeration grows exponentially with the number of sites. Optical
inference has no backward pass.

`model.save(path)` writes a NumPy archive with integer version 1 and the
original arrays `core_0`, `core_1`, and so on. `MPSBorn.load(path, engine=optical)`
loads the arrays with pickling disabled and recomputes the QR sweep.
A running model keeps its own snapshot when a checkpoint changes.

For a native TNEQ checkpoint, use the matching TNEQ graph and its
`load_cores` method. For standard PyTorch `BornMachine` models with product
inputs and the TNEQ MPS graph, call `tneq_mqc.strategy.as_mps(model)` after
loading the weights. Repeat that conversion after updating the native
model. The fast sampler normalizes the state, so comparisons against raw
TNEQ contractions must include the state norm.

## Hardware batches

A calibrated graph with enough capacity can place all physical outcomes of one discrete prefix step side by side. Each slice retains an independent scale. If the requested copies leave too few slots, the engine runs separate products. Later sites consume their predecessors' estimates, so site errors can accumulate. Local normalization, Gram matrices and random draws run on the host. See the [device evaluation](qpu.md) for the measured cases.
