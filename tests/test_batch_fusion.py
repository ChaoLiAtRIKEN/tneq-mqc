"""Matrix-chain fusion under broadcasting, optical packing and TNEQ dispatch."""

import numpy as np
import pytest

from tneq_mqc import (
    FiniteShotSimulator,
    HardwareExecutor,
    OpticalEngine,
    PathCalibration,
    use_engine,
)


def inputs(*shapes):
    rng = np.random.default_rng(351)
    return [rng.standard_normal(shape) for shape in shapes]


@pytest.mark.parametrize(
    "equation,shapes,size",
    [
        ("bij,bjk,bkl->bil", [(3, 2, 3), (3, 3, 4), (3, 4, 5)], 3),
        ("bkl,bij,bkj->lbi", [(3, 4, 5), (3, 2, 3), (3, 4, 3)], 3),
        ("bij,jk,bkl->bli", [(3, 2, 3), (3, 4), (1, 4, 5)], 3),
        ("ij,bjk,kl->bli", [(2, 3), (3, 3, 4), (4, 5)], 3),
        ("abij,bajk,akl->bila", [(2, 1, 2, 3), (3, 2, 3, 4), (2, 4, 5)], 6),
        ("...ij,...jk,...kl->...il", [(2, 1, 2, 3), (3, 3, 4), (4, 5)], 6),
    ],
)
def test_reordered_broadcast_batches(equation, shapes, size):
    operands = [a + 1j * a[::-1] for a in inputs(*shapes)]
    engine = OpticalEngine()
    actual = engine.einsum(equation, *operands)
    np.testing.assert_allclose(actual, np.einsum(equation, *operands), atol=1e-12)
    assert engine.stats.circuits == size
    assert engine.stats.optical_products == 2 * size
    assert engine.stats.max_fused_products == 2
    assert engine.stats.classical_fallbacks == 0


def test_classifier_seeded_readouts_match_individual_chains():
    matrices = inputs((5, 1, 4), (5, 4, 4), (5, 4, 4), (5, 4, 1))
    engine = OpticalEngine(FiniteShotSimulator(128, seed=8))
    direct = OpticalEngine(FiniteShotSimulator(128, seed=8))
    actual = engine.einsum("abc,acd,ade,aef->afb", *matrices)
    expected = np.stack([direct.chain(row).T for row in zip(*matrices)])
    np.testing.assert_array_equal(actual, expected)
    assert engine.stats == direct.stats
    assert engine.stats.circuits == 5 and engine.stats.peak_modes == 14
    assert engine.stats.total_shots == 640


@pytest.mark.parametrize("options", [{"max_modes": 8}, {"fusion_depth": 2}])
def test_batched_chain_split(options):
    a, b, c, d = inputs((3, 2, 2), (2, 2), (2, 2), (1, 2, 2))
    engine = OpticalEngine(**options)
    value = engine.chain([a, b, c, d])
    np.testing.assert_allclose(value, a @ b @ c @ d, atol=1e-12)
    assert engine.stats.circuits == 6 and engine.stats.max_fused_products == 2
    assert engine.stats.optical_products == 9
    assert engine.stats.peak_modes == 8


@pytest.mark.parametrize("packed,expected", [(True, 3), (False, 5)])
def test_three_matrix_calibrated_packing(monkeypatch, packed, expected):
    # 32 modes fit two eight-mode products with two copies of each.
    from test_calibrated_physics import graph_samples

    from tneq_mqc import engine as module

    profile = PathCalibration(copies=2, pack_batch=packed)
    captured = []
    original_compile = module.compile_batch

    def compile_and_keep(*args, **kwargs):
        plan = original_compile(*args, **kwargs)
        captured.append(plan)
        return plan

    def acquire(self, graph):
        assert graph is captured[-1].graph
        return graph_samples(captured[-1], self.calibration)

    monkeypatch.setattr(module, "compile_batch", compile_and_keep)
    monkeypatch.setattr(HardwareExecutor, "sample_graph", acquire)
    engine = OpticalEngine(HardwareExecutor(calibration=profile, shots=512), max_modes=32)
    a, b, c = inputs((5, 2, 2), (2, 2), (5, 2, 2))
    actual = engine.einsum("bij,jk,bkl->bil", a, b, c)
    np.testing.assert_allclose(actual, a @ b @ c, atol=1e-12)
    assert engine.stats.circuits == len(captured) == expected
    assert engine.stats.total_shots == 512 * expected
    assert engine.stats.optical_blocks == engine.stats.optical_products == 10
    assert engine.stats.peak_modes == (32 if packed else 16)


def test_batched_fusion_preflights_budget():
    a, b, c = inputs((5, 2, 2), (2, 2), (5, 2, 2))
    executor = HardwareExecutor(calibration=PathCalibration(copies=2))
    engine = OpticalEngine(executor, max_modes=32, max_circuits=2)
    with pytest.raises(RuntimeError, match="3 circuits"):
        engine.chain([a, b, c])
    assert engine.stats.circuits == engine.stats.classical_fallbacks == 0
    fallback = OpticalEngine(executor, max_modes=32, max_circuits=2, allow_fallback=True)
    np.testing.assert_allclose(fallback.chain([a, b, c]), a @ b @ c)
    assert fallback.stats.classical_fallbacks == 10 and fallback.stats.circuits == 0


def test_tneq_classifier_batch():
    tq = pytest.importorskip("tneq_qc")
    torch = pytest.importorskip("torch")
    backend = tq.BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    network = tq.QCTN("-1-A-4-B-4-C-4-D-1-", backend=backend)
    engine = tq.EngineCommon(backend=backend, strategy="mqc")
    for count in (3, 5):
        matrices = inputs((count, 1, 4), (count, 4, 4), (count, 4, 4), (count, 4, 1))
        for name, matrix in zip("ABCD", matrices):
            network.cores_weights[name] = tq.TNTensor(torch.tensor(matrix), has_batch=True)
        optical = OpticalEngine()
        with torch.no_grad(), use_engine(optical):
            value = engine.contract(network)
        a, b, c, d = matrices
        assert value.has_batch
        np.testing.assert_allclose((value.tensor * value.scale).numpy(), a @ b @ c @ d, atol=1e-12)
        assert optical.stats.circuits == count and optical.stats.peak_modes == 14
        assert optical.stats.max_fused_products == 3
        assert (
            optical.stats.optical_products == 3 * count and optical.stats.classical_fallbacks == 0
        )


def test_fusion_rejects_batch_label_missing_from_every_input():
    with pytest.raises(ValueError):
        OpticalEngine().einsum("ij,jk,kl->bil", *[np.eye(2)] * 3)
