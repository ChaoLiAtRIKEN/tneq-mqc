"""Offline physics check across held-out input seeds and 100-mode layouts.

Invoke from the source distribution with development dependencies installed.
This is an exact-moment test of the assumed independent path-noise law.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from mqc3.graph import GraphRepr
from qpu_cases import cases, references, stress_cases, stress_references

from tneq_mqc import HardwareExecutor, OpticalEngine, PathCalibration
from tneq_mqc.calibration import compile_batch, decode_batch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_calibrated_physics import graph_samples


class PathModel(OpticalEngine):
    def __init__(self, name, serialized):
        self.serialized = serialized
        self.profile = PathCalibration(copies=2 if name == "batch" else 12)
        super().__init__(
            HardwareExecutor(calibration=self.profile), max_modes=12 if name == "tiled" else 100
        )

    def _calibrated_batch(self, chains):
        plan = compile_batch(chains, self.profile, max_modes=self.max_modes)
        if self.serialized:
            graph = GraphRepr.construct_from_proto(plan.graph.proto())
            plan = replace(plan, graph=graph)
        return decode_batch(plan, graph_samples(plan, self.profile))


def sweep(seeds=20):
    errors = []
    for seed in range(seeds):
        tasks = cases(70000 + seed) | stress_cases(70000 + seed)
        targets = references(70000 + seed) | stress_references(70000 + seed)
        for name, task in tasks.items():
            target = targets[name]
            values = []
            for wire in (False, True):
                engine = PathModel(name, wire)
                result = task(engine)
                if not np.isfinite(result).all() or engine.stats.classical_fallbacks:
                    raise RuntimeError("Invalid model run")
                values.append(float(np.linalg.norm(result - target) / np.linalg.norm(target)))
            errors.append(values)
    return np.array(errors)


if __name__ == "__main__":
    errors = sweep()
    print("Input cases", len(errors))
    for i, label in enumerate(("ideal path model", "serialized graph")):
        print(label, "median", np.median(errors[:, i]), "max", errors[:, i].max())
    if errors[:, 0].max() > 1.0e-8 or errors[:, 1].max() > 1.0e-5:
        raise RuntimeError("Unexpected numerical error")
