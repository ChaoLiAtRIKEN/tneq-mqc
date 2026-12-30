"""Verify TNEQ MPS import and site-wise sampling with the pinned checkout."""

from importlib import import_module
from itertools import pairwise, product

import numpy as np
import pytest

import tneq_mqc as mqc

tq = pytest.importorskip("tneq_qc")
torch = pytest.importorskip("torch")
tb = import_module("tneq_mqc.tneq_born")


def random_cores(n, k, bond, complex_input=False):
    rng = np.random.default_rng(27)
    widths = [1] + [bond] * (n - 1) + [1]
    cores = []
    for left, right in pairwise(widths):
        x = rng.normal(size=(left, k, right))
        if complex_input:
            x = x + 1j * rng.normal(size=x.shape)
        cores.append(x)
    return cores


@pytest.mark.parametrize("sites", [1, 2, 4])
def test_import_preserves_native_probabilities_and_basis(sites):
    cores = random_cores(sites, 2, 3, complex_input=True)
    model = tb.born_machine_from_mps(cores)
    assert isinstance(model, tq.BornMachine)
    restored = mqc.strategy.as_mps(model)
    for a, b in zip(restored.cores, cores, strict=True):
        np.testing.assert_array_equal(a, b)

    # Test the actual Born graph, independently of the fast sampler's conversion.
    net = model.build()
    engine = tq.EngineCommon(backend=model.backend, strategy="einsum_default")
    for sequence in product(range(2), repeat=sites):
        amplitude = np.ones((1, 1))
        for a, i in zip(cores, sequence, strict=True):
            amplitude = amplitude @ a[:, i, :]
        mx = {
            name: model.backend.convert_to_tensor(np.diag(np.eye(2)[i]))
            for name, i in zip(model.mx_core_names, sequence, strict=True)
        }
        with mqc.strategy.preserve_measurements(net):
            actual = engine.full_probability(net, mx)
        assert actual == pytest.approx(abs(amplitude.item()) ** 2, rel=1e-12)


@pytest.mark.parametrize("finite", [False, True])
def test_paired_digit_layout_matches_seeded_prefix_sampling(finite):
    # Each of 32 sites represents two binary pixels, with bond dimension eight.
    cores = random_cores(32, 4, 8)
    model = tb.born_machine_from_mps(cores)

    def executor():
        return mqc.FiniteShotSimulator(256, seed=1042) if finite else None

    equations = []

    class Trace(mqc.OpticalEngine):
        def einsum(self, equation, *operands):
            equations.append(equation)
            return super().einsum(equation, *operands)

    direct = mqc.OpticalEngine(executor())
    expected = mqc.MPSBorn(cores, engine=direct).sample_discrete(32, seed=42)
    optical = Trace(executor())
    with mqc.use_engine(optical):
        actual = tb.sample_discrete(model, 32, seed=42)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (32, 32)
    assert len(equations) == 32
    assert optical.stats == direct.stats
    assert optical.stats.peak_modes == 72
    assert optical.stats.circuits == 32 and optical.stats.classical_fallbacks == 0


def test_standard_model_uses_explicit_engine_and_live_weights():
    backend = tq.BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    graph = tq.QCTNHelper.mps(3, bond_dim=2, phys_dim=2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = tq.BornMachine(graph, 2, backend=backend).auto_init()
    outer = mqc.OpticalEngine()
    optical = mqc.OpticalEngine()
    with mqc.use_engine(outer):
        for i in range(2):
            gate = torch.zeros((2, 2, 2, 2), dtype=torch.float64)
            gate[0, 0, i, 0] = 1
            tn = model._submodules["tn"]
            tn[tn.cores[0]] = tq.TNTensor(gate)
            actual = tb.sample_discrete(model, 6, seed=2, engine=optical)
            np.testing.assert_array_equal(actual[:, 0], i)
            assert mqc.current_engine() is outer
    assert optical.stats.circuits == 6 and outer.stats.circuits == 0


def test_import_rejects_unequal_internal_bonds():
    with pytest.raises(ValueError, match="uniform internal bond"):
        tb.born_machine_from_mps([np.ones((1, 2, 3)), np.ones((3, 2, 2)), np.ones((2, 2, 1))])


@pytest.mark.parametrize("legacy", [False, True])
def test_continuous_samples_match_batched_mps(legacy):
    original = mqc.MPSBorn(random_cores(4, 3, 2, complex_input=True))
    model = tb.born_machine_from_mps(original)
    settings = {"num_samples": 8, "seed": 23, "bounds": (-3, 3), "grid_size": 101, "legacy": legacy}
    expected = original.sample(**settings)
    optical = mqc.OpticalEngine()
    with mqc.use_engine(optical):
        actual = tb.sample(model, **settings)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert optical.stats.circuits == 4 and optical.stats.classical_fallbacks == 0
