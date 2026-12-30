"""Exercise the public TNEQ interface, including TNEQ's lexical index ordering."""

from itertools import pairwise

import numpy as np
import pytest

from tneq_mqc import FiniteShotSimulator, OpticalEngine, current_engine, use_engine

pytest.importorskip("tneq_qc")
torch = pytest.importorskip("torch")
contract_chain = pytest.importorskip("tneq_mqc.tneq").contract_chain


@pytest.mark.parametrize("length", [2, 3, 13, 24, 49])
def test_chain_output_orientation_and_rng(length):
    rng = np.random.default_rng(19)
    matrices = [np.linalg.qr(rng.normal(size=(2, 2)))[0] for _ in range(length)]
    matrices[0] = np.array([[1.0, -0.8], [0.2, 0.5]])
    optical = OpticalEngine()
    before = torch.random.get_rng_state()
    with use_engine(optical):
        actual = contract_chain(matrices)
        cpu = contract_chain(matrices, strategy="einsum_default")
    assert torch.equal(before, torch.random.get_rng_state())
    reference = np.linalg.multi_dot(matrices)
    np.testing.assert_allclose(actual, reference, atol=1e-12)
    np.testing.assert_allclose(cpu, reference, atol=1e-12)
    assert optical.stats.circuits == 1
    assert optical.stats.max_fused_products == length - 1


@pytest.mark.parametrize("batch_sizes", [(3, None, 1, 3), (None, 3, None, None), (1, 1, 1, 1)])
def test_mixed_batch_and_complex(batch_sizes):
    rng = np.random.default_rng(334)
    matrices = []
    expected = np.eye(2)
    for (m, n), batch in zip(pairwise((2, 3, 4, 2, 5)), batch_sizes, strict=True):
        shape = (m, n) if batch is None else (batch, m, n)
        matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        matrices.append(matrix)
        expected = expected @ matrix
    optical = OpticalEngine()
    actual = contract_chain(matrices, engine=optical)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-11)
    assert optical.stats.max_fused_products == 3
    assert optical.stats.circuits == len(expected)


def test_finite_two_matrix_order_and_active_engine():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(4, 3)), rng.normal(size=(3, 2))
    outer = OpticalEngine()
    explicit = OpticalEngine(FiniteShotSimulator(100, seed=42))
    original = OpticalEngine(FiniteShotSimulator(100, seed=42))
    with use_engine(outer):
        actual = contract_chain([a, b], engine=explicit)
        assert current_engine() is outer
    np.testing.assert_array_equal(actual, original.matmul(a, b))
    assert explicit.stats == original.stats
    assert outer.stats.circuits == 0


@pytest.mark.parametrize(
    "shapes", [[(1, 2)], [(3,), (3, 1)], [(2, 0), (0, 1)], [(1, 2), (3, 4)], [(2, 3, 4), (3, 4, 1)]]
)
def test_invalid_inputs_rejected_before_scheduling(shapes):
    engine = OpticalEngine()
    with pytest.raises(ValueError):
        contract_chain([np.ones(s) for s in shapes], engine=engine)
    assert engine.stats.circuits == 0
