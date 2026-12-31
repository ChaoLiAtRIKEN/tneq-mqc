"""Compare two TNEQ strategies on one ASCII graph, or try Born inference with --born."""

import argparse
from pathlib import Path

import torch
from tneq_qc import QCTN, BackendFactory, EngineCommon

from tneq_mqc import OpticalEngine, use_engine


def compare_strategies():
    """Use the MNIST network geometry with random weights and no dataset."""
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

    assert run.stats.circuits == 1 and run.stats.peak_modes == 73
    assert run.stats.classical_fallbacks == 0
    print(graph)
    print("Output shape", tuple(pixels.shape), "matches the classical contraction")
    print("Optical work", run.stats)


def born_inference(sites, bond, checkpoint):
    """Load optional TNEQ weights, measure a marginal and draw eight strings."""
    from tneq_qc import BornMachine, QCTNHelper, TNTensor

    from tneq_mqc.tneq import preserve_measurements, sample_discrete

    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="complex128")
    graph = QCTNHelper.mps(sites, bond_dim=bond, phys_dim=2)
    model = BornMachine(graph, 2, backend=backend).auto_init(orthogonal=True)
    if checkpoint:
        model._submodules["tn"].load_cores(checkpoint)
    qctn = model.build()
    engine = EngineCommon(backend=backend, strategy="mqc")
    projector = TNTensor(torch.diag(torch.tensor([1, 0], dtype=torch.complex128)))
    evidence = {model.mx_core_names[0]: projector}

    with torch.no_grad(), use_engine(OpticalEngine()) as optical:
        result = engine.contract(qctn)
        norm = (result.tensor * result.scale).real.item()
        with preserve_measurements(qctn):
            marginal = engine.marginal_probability(qctn, evidence)
        print("Squared norm", norm)
        print("P(first site = 0)", marginal / norm)
        print("Batched draws", sample_discrete(model, 8, seed=17), sep="\n")
        print("Optical work", optical.stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--born", action="store_true", help="Run the MPS Born example")
    parser.add_argument("--checkpoint", type=Path, help="TNEQ tn.save_cores file (implies --born)")
    parser.add_argument("--sites", type=int, help="Born model sites (default 3, implies --born)")
    parser.add_argument("--bond", type=int, help="Born bond dimension (default 2, implies --born)")
    args = parser.parse_args()
    torch.manual_seed(17)
    if args.born or args.checkpoint or args.sites is not None or args.bond is not None:
        if any(n is not None and n < 1 for n in (args.sites, args.bond)):
            parser.error("--sites and --bond must be positive")
        born_inference(args.sites or 3, args.bond or 2, args.checkpoint)
    else:
        compare_strategies()


if __name__ == "__main__":
    main()
