"""Preview a calibrated 3x3 matrix product offline or explicitly submit one QPU job.

For a live run, supply a trusted transport factory from your deployment. The
transport must associate the response with the job and verify the executed graph.
See docs/hardware.md for the adapter contract and calibration assumptions.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tneq_mqc.hardware import Transport


def load_transport(spec: str) -> Transport:
    """Call a deployment's zero-argument factory only after explicit opt-in."""
    module, _, factory = spec.partition(":")
    if not factory.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise SystemExit("Expected --transport MODULE:FACTORY")
    try:
        transport = getattr(import_module(module), factory)()
    except Exception:  # noqa: BLE001 - adapter errors can contain private deployment details.
        raise SystemExit("Could not initialize the trusted transport.") from None
    if not callable(transport):
        raise SystemExit("The factory must return a callable Transport.")
    return transport


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--shots", type=int, default=1024, help="Shots for one graph (default 1024)"
    )
    parser.add_argument("--submit", action="store_true", help="Submit one job using --transport")
    parser.add_argument(
        "--transport", metavar="MODULE:FACTORY", help="Trusted zero-argument transport factory"
    )
    args = parser.parse_args(argv)
    if args.submit != (args.transport is not None):
        parser.error("--submit and --transport must be supplied together")
    if not 2 <= args.shots < 2**31:
        parser.error("--shots must be between 2 and 2147483647")

    import numpy as np

    from tneq_mqc import HardwareExecutor, PathCalibration, compile_calibrated, decode_calibrated

    a = np.array([[1.0, -0.5, 0.0], [0.25, 1.0, 0.5], [-0.5, 0.25, 1.0]])
    b = np.array([[0.5, 0.25, 1.0], [0.25, 1.0, -0.5], [1.0, 0.5, 0.0]])
    # The bundled profile is a static snapshot. Check it against your device before use.
    profile = PathCalibration()
    plan = compile_calibrated([a, b], profile)
    offline = HardwareExecutor(shots=args.shots, calibration=profile)
    offline.prepare_graph(plan.graph)
    print(f"Preflight complete for one graph with {plan.modes} modes and {args.shots} shots.")
    print("Topology SHA-256", plan.topology_sha256)
    print("Full graph SHA-256", plan.graph_sha256)
    if not args.submit:
        print("Offline preview only. No job submitted.")
        return

    device = replace(offline, enabled=True, transport=load_transport(args.transport))
    samples = device.sample_graph(plan.graph)
    estimate = decode_calibrated(plan, samples)
    reference = a @ b
    print("QPU estimate\n", estimate)
    print("NumPy reference\n", reference)
    error = np.linalg.norm(estimate - reference) / np.linalg.norm(reference)
    print(f"Relative L2 error {error:.3%}")


if __name__ == "__main__":
    main()
