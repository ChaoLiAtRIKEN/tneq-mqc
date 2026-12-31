# Changelog

## Unreleased

- Complete eight handwritten digits with four draws each using `born_digit_generation.py --complete`. [Compare the 32 results](docs/experiments.md#conditional-digit-completion) and replay the recorded MQC3 sampling decisions offline.

- Add [parallel Ising chains](docs/experiments.md#ising-correlations) to the application gallery. Preview nine chains in one graph and score three recorded MQC3 runs offline.

- Organize [examples](examples/README.md) by topic. Split the chain and image demos into separate commands, add offline plots and make live submission an explicit opt-in. The [migration guide](examples/README.md#moving-from-the-flat-layout) maps old paths to their replacements.
- Add `tneq_mqc.tneq` for matrix chains, importing MPS weights into TNEQ and sampling batches of discrete or continuous outcomes from TNEQ Born machines.
- Train and evaluate handwritten digit examples with TNEQ. Install the optional `applications` extra for the local scikit-learn dataset.
- Fuse matrix chains across broadcast batches. Apply `max_circuits` to each fused segment across its batch. Calibrated hardware users can opt into packing independent four-matrix chains with `pack_four_matrix_chains=True`.

- Fuse open matrix chains from TNEQ and explicit einsum equations even when operands or axes are reordered. Preserve the requested output order.
- Use the available mode budget as the default fusion limit. Set `fusion_depth=8` to retain the earlier limit. Recheck calibration and shot budgets when the physical layout changes.
- Add an offline TNEQ example for an orthogonal matrix chain and the endpoint correlation of an open Ising chain.

## 0.3.0

The 0.3.0 source distribution includes optical tensor contractions, MPS Born inference, the optional TNEQ strategy, calibrated QPU graphs and a [hardware evaluation](docs/qpu.md).

### Standalone repository

- Install the external MQC3 1.0.0 SDK from a pinned public revision with [requirements.txt](requirements.txt).
- Run simulation, TNEQ integration, package builds and release checks without hardware credentials.
- Include contributor, citation and private reporting guidance. Limit packaged benchmark data to the published files.

The repository preparation preserves the original 0.3.0 Python package, examples, benchmark records and MIT license. Build tools regenerate distribution metadata.
