"""Use the pinned PyTorch TNEQ backend and optionally load a tn checkpoint."""

import argparse
from pathlib import Path

import torch
from tneq_qc import BackendFactory, BornMachine, EngineCommon, QCTNHelper, TNTensor

import tneq_mqc
from tneq_mqc.strategy import as_mps, preserve_measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="TNEQ tn.save_cores safetensors file")
    parser.add_argument("--sites", type=int, default=3)
    parser.add_argument("--bond", type=int, default=2)
    args = parser.parse_args()
    torch.manual_seed(17)
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="complex128")
    graph = QCTNHelper.mps(args.sites, bond_dim=args.bond, phys_dim=2)
    model = BornMachine(graph, 2, backend=backend).auto_init(orthogonal=True)
    if args.checkpoint:
        model._submodules["tn"].load_cores(args.checkpoint)
    qctn = model.build()
    engine = EngineCommon(backend=backend, strategy="mqc")
    projector = TNTensor(torch.diag(torch.tensor([1, 0], dtype=torch.complex128)))
    evidence = {model.mx_core_names[0]: projector}

    with torch.no_grad(), tneq_mqc.use_engine(tneq_mqc.OpticalEngine()) as optical:
        result = engine.contract(qctn)
        norm = (result.tensor * result.scale).real.item()
        with preserve_measurements(qctn):
            marginal = engine.marginal_probability(qctn, evidence)
        print("Squared norm", norm)
        print("P(first site = 0)", marginal / norm)
        fast = as_mps(model)
        print("Batched draws", fast.sample_discrete(8, seed=17), sep="\n")
        print("Optical work", optical.stats)


if __name__ == "__main__":
    main()
