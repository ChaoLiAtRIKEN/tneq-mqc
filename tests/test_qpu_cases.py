"""Offline checks for the public optical workload definitions."""

from pathlib import Path

import numpy as np
import pytest

from tneq_mqc import FiniteShotSimulator, OpticalEngine

SHAPES = {
    "original": (2, 2),
    "dense4": (4, 4),
    "dense8": (8, 8),
    "dense16": (16, 16),
    "rect": (6, 4),
    "tensor": (5, 2),
    "complex": (3, 3),
    "batch": (4, 3, 3),
    "fusion": (4, 4),
    "sparse": (4, 4),
    "born": (8, 2, 2),
    "mps": (),
    "tiled": (5, 4),
}


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import qpu_cases

    return qpu_cases


@pytest.mark.parametrize("seed", [20261230, 17])
def test_gaussian_reconstruction(suite, seed):
    tasks = suite.cases(seed)
    targets = suite.references(seed)
    assert tasks.keys() == targets.keys() == SHAPES.keys()
    for name, evaluate in tasks.items():
        engine = OpticalEngine()
        actual = evaluate(engine)
        assert isinstance(actual, np.ndarray) and isinstance(targets[name], np.ndarray)
        assert actual.shape == targets[name].shape == SHAPES[name]
        assert np.iscomplexobj(actual) == (name == "complex")
        np.testing.assert_allclose(actual, targets[name], atol=1e-12, rtol=1e-12, err_msg=name)
        stats = engine.stats
        assert stats.coverage == 1 and stats.total_shots == 0
        assert stats.circuits == (4 if name == "batch" else 1)
        assert stats.max_fused_products == (2 if name in ("fusion", "mps") else 1)


def test_fixed_and_seeded_controls(suite, monkeypatch):
    # References must be independent of model construction and the optical path.
    monkeypatch.setattr(suite, "MPSBorn", None)
    default = suite.references()
    repeat = suite.references(20261230)
    other = suite.references(13)
    np.testing.assert_array_equal(default["original"], [[0.625, -0.75], [0.625, 0.875]])
    perm = default["sparse"]
    np.testing.assert_array_equal(perm.T @ perm, np.eye(4))
    assert perm.min() == -1 and perm.max() == 1
    assert np.unique(default["born"], axis=0).shape[0] == 8
    assert default["mps"] > 0
    for name, target in default.items():
        np.testing.assert_array_equal(target, repeat[name])
        assert np.array_equal(target, other[name]) == (name in ("original", "sparse"))


def test_finite_shots_and_tiling(suite):
    targets = suite.references()
    for name, evaluate in suite.cases().items():
        limit = 12 if name == "tiled" else 100
        engine = OpticalEngine(FiniteShotSimulator(shots=512, seed=7), max_modes=limit)
        noisy = evaluate(engine)
        assert noisy.shape == SHAPES[name] and np.isfinite(noisy).all()
        assert not np.allclose(noisy, targets[name])
        stats = engine.stats
        assert stats.circuits == (4 if name in ("batch", "tiled") else 1)
        assert stats.total_shots == stats.circuits * 512
        assert stats.peak_modes <= limit and stats.classical_fallbacks == 0


def test_every_result_depends_on_measured_statistics(suite):
    class SilentReadout:
        shots = 0

        def run(self, circuit):
            return np.zeros((circuit.n_modes, circuit.n_modes))

    targets = suite.references()
    for name, evaluate in suite.cases().items():
        engine = OpticalEngine(SilentReadout())
        assert np.any(targets[name])
        np.testing.assert_array_equal(evaluate(engine), np.zeros_like(targets[name]))


def test_capacity_stress(suite):
    refs = suite.stress_references()
    for name, case in suite.stress_cases().items():
        engine = OpticalEngine(max_circuits=1)
        np.testing.assert_allclose(case(engine), refs[name], rtol=1.0e-12, atol=1.0e-12)
        assert engine.stats.peak_modes == (99 if name == "dense33" else 94)
