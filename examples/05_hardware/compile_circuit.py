"""Prepare a calibrated graph and a legacy circuit offline without submitting either job."""

import argparse
from dataclasses import replace


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    import numpy as np
    from mqc3.pb.mqc3_cloud.scheduler.v1.job_pb2 import Job

    from tneq_mqc import HardwareExecutor, PathCalibration
    from tneq_mqc.calibration import compile_batch
    from tneq_mqc.compiler import compile_chain
    from tneq_mqc.hardware import lower_to_machinery

    a = np.array([[1.0, -0.5], [0.25, 0.0]])
    b = np.array([[0.5, 0.25], [0.25, 1.0]])
    pairs = [[a, b], [a, b[:, ::-1] * 2]]
    profile = PathCalibration(copies=2)
    preview = compile_batch(pairs, profile, max_modes=100)

    # Demonstrate pinning. In deployment take the pin from a trusted calibration record.
    pinned = replace(profile, topology_sha256=preview.topology_sha256)
    plan = compile_batch(pairs, pinned, max_modes=100)
    offline = HardwareExecutor(shots=1024, calibration=pinned)
    job = Job.FromString(offline.prepare_graph(plan.graph))
    if job.program.graph != plan.graph.proto():
        raise ValueError("The serialized graph differs from the calibrated plan")
    print(
        f"Graph template for {plan.batch_size} products with {plan.copies} copies each, "
        f"{plan.modes} modes and {job.settings.n_shots} shots in one job."
    )
    print("Reference hops in the first copy", plan.reference_steps[: plan.rows])
    print("Topology SHA-256", plan.topology_sha256)
    print("Full graph SHA-256", plan.graph_sha256)

    # Historical circuit jobs use the vacuum compiler and a separate decoder.
    circuit = compile_chain([a, b]).circuit
    legacy = Job.FromString(HardwareExecutor(shots=1024).prepare(circuit))
    routing = lower_to_machinery(circuit)
    print(
        f"Circuit template with {legacy.program.circuit.n_modes} modes, "
        f"{len(routing.readout_macronode_indices)} readouts and {routing.n_steps} steps."
    )
    print("Both jobs were prepared locally. No job submitted.")


if __name__ == "__main__":
    main()
