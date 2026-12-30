# Changelog

## Unreleased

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
