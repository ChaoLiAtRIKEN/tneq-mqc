from itertools import product

import numpy as np
import pytest
from mqc3.circuit import BosonicState, CircuitRepr
from mqc3.circuit.ops import intrinsic as ops

from tneq_mqc import (
    FiniteShotSimulator,
    GaussianSimulator,
    OpticalEngine,
    current_engine,
    use_engine,
)
from tneq_mqc.compiler import compile_chain
from tneq_mqc.decoder import decode
from tneq_mqc.executors import homodyne_map
from tneq_mqc.hardware import lower_to_machinery


def matrices(shapes, dtype):
    rng = np.random.default_rng(921)
    arrays = []
    for shape in shapes:
        x = rng.normal(size=shape)
        if np.issubdtype(dtype, np.complexfloating):
            x = x + 1j * rng.normal(size=shape)
        arrays.append(x.astype(dtype))
    return arrays


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.complex64, np.complex128])
def test_tiled_broadcast_and_conjugation(dtype):
    a, b = matrices([(2, 1, 5, 7), (3, 7, 4)], dtype)
    engine = OpticalEngine(max_modes=10)
    value = engine.matmul(a.conj(), b)
    assert value.dtype == dtype
    np.testing.assert_allclose(
        value,
        a.conj() @ b,
        rtol=1e-5 if dtype in (np.float32, np.complex64) else 1e-12,
        atol=1e-6 if dtype in (np.float32, np.complex64) else 1e-12,
    )
    assert engine.stats.optical_products == 6
    assert engine.stats.circuits > 6
    assert engine.stats.peak_modes <= 10
    assert engine.stats.coverage == 1


@pytest.mark.parametrize(
    "equation,shapes",
    [
        ("ab,bc", [(3, 2), (2, 5)]),
        ("abc,cde->edba", [(2, 3, 2), (2, 2, 4)]),
        ("aa,b->ab", [(3, 3), (2,)]),
        ("ijj,jk->k", [(2, 3, 3), (3, 4)]),
        ("...ij,...jk->...ki", [(2, 1, 2, 3), (4, 3, 2)]),
        ("ab,bc,bd->cda", [(3, 2), (2, 4), (2, 5)]),
        ("ab,b->a", [(3, 2), (1,)]),
        ("ab,cd->ad", [(2, 3), (2, 4)]),
        ("a,b->", [(2,), (3,)]),
        ("a,a->a", [(3,), (3,)]),
        (",->", [(), ()]),
        ("aa->", [(3, 3)]),
        ("ab,bc->ac", [(2, 0), (0, 2)]),
        ("ab,bc->ac", [(0, 2), (2, 3)]),
    ],
)
def test_einsum(equation, shapes):
    arrays = matrices(shapes, np.complex128)
    engine = OpticalEngine()
    result = engine.einsum(equation, *arrays)
    np.testing.assert_allclose(result, np.einsum(equation, *arrays), atol=1e-12)
    if all(a.size for a in arrays) and len(arrays) > 1:
        assert engine.stats.circuits > 0


def test_unicode_and_hyperedges():
    a, b, c = matrices([(2, 2, 2), (2, 2), (2, 2)], np.float64)
    expected = np.einsum("iij,jk,jl->lk", a, b, c)
    np.testing.assert_allclose(OpticalEngine().einsum("ααβ,βγ,βδ->δγ", a, b, c), expected)


@pytest.mark.parametrize(
    "depth,mode_limit,dtype", list(product([1, 2, 8], [7, 100], [np.float64, np.complex128]))
)
def test_chain_and_fusion(depth, mode_limit, dtype):
    matrices_ = matrices([(2, 2)] * 6, dtype)
    engine = OpticalEngine(max_modes=mode_limit, fusion_depth=depth)
    value = engine.einsum("ab,bc,cd,de,ef,fg->ag", *matrices_)
    np.testing.assert_allclose(value, np.linalg.multi_dot(matrices_), rtol=1e-11)
    assert engine.stats.max_fused_products <= depth
    assert engine.stats.optical_products == 5
    if mode_limit == 100:
        assert engine.stats.circuits == (5 + depth - 1) // depth


def test_scale_extremes_and_near_zero():
    engine = OpticalEngine()
    for power in (-1000, 1000):
        a = np.ldexp(np.array([[1.0, 1.0]]), power)
        b = np.ldexp(np.array([[1.0, 1.0], [-1.0, 2.0]]), -power)
        np.testing.assert_allclose(engine.matmul(a, b), [[0, 3]], atol=1e-12)
    x = engine.matmul(np.eye(2), np.diag([1e-200, 1.0]))
    np.testing.assert_allclose(x, np.diag([1e-200, 1.0]), rtol=1e-12, atol=0)


def test_beamsplitter_physics_and_homodyne_order():
    c = CircuitRepr("test")
    c.Q(0, 1) | ops.BeamSplitter(0.6, 0.0)
    for i in range(2):
        c.set_initial_state(i, BosonicState.vacuum())
    c.Q(1) | ops.Measurement(np.pi / 2)
    c.Q(0) | ops.Measurement(0.0)
    np.testing.assert_allclose(homodyne_map(c), [[0, 0.6, 0.8, 0], [0, -0.8, 0.6, 0]])
    np.testing.assert_allclose(GaussianSimulator().run(c), 0.5 * np.eye(2), atol=1e-15)


def test_native_chain_covariance_and_routing():
    p = compile_chain([np.array([[2.0]]), np.array([[3.0]])])
    assert p.circuit.n_modes == 3
    assert p.exponent == 2
    assert {type(g) for g in p.circuit} == {
        ops.PhaseRotation,
        ops.BeamSplitter,
        ops.ControlledZ,
        ops.Measurement,
    }
    machinery = lower_to_machinery(p.circuit)
    assert len(machinery.readout_macronode_indices) == 3
    measured = GaussianSimulator().run(p.circuit)
    np.testing.assert_allclose(measured[0], [0.5, 0.75 / np.sqrt(2), 0.75 / np.sqrt(2)])
    assert decode(p, measured).item() == pytest.approx(6)
    p.circuit.get_operation(0).g = 0.0
    assert decode(p, GaussianSimulator().run(p.circuit)).item() == 0


def test_executor_is_decisive():
    class SuppressReadout(GaussianSimulator):
        def run(self, circuit):
            return np.zeros((circuit.n_modes, circuit.n_modes))

    original = current_engine()
    with use_engine(OpticalEngine(SuppressReadout())) as engine:
        assert current_engine() is engine
        np.testing.assert_array_equal(engine.matmul(np.eye(3), np.eye(3)), 0)
    assert current_engine() is original


def test_seeded_covariance():
    a, b = matrices([(4, 2), (2, 3)], np.float64)

    def measure(shots):
        engine = OpticalEngine(FiniteShotSimulator(shots, 41))
        result = engine.matmul(a, b)
        assert engine.stats.total_shots == shots
        return result

    noisy = measure(256)
    np.testing.assert_array_equal(noisy, measure(256))
    assert np.linalg.norm(measure(8192) - a @ b) < np.linalg.norm(noisy - a @ b)


def test_fallback_is_explicit_and_counted():
    a, b = matrices([(2, 3), (3, 4)], np.float64)
    with pytest.raises(RuntimeError, match="budget"):
        OpticalEngine(max_modes=5, max_circuits=1).matmul(a, b)
    engine = OpticalEngine(max_modes=5, max_circuits=1, allow_fallback=True)
    np.testing.assert_allclose(engine.matmul(a, b), a @ b)
    assert engine.stats.circuits == 0 and engine.stats.classical_fallbacks == 1
    engine.matmul([[1.0]], [[2.0]])
    assert engine.stats.coverage == 0.5

    class Failed(GaussianSimulator):
        def run(self, circuit):
            raise RuntimeError("device error")

    with pytest.raises(RuntimeError, match="device error"):
        OpticalEngine(Failed(), allow_fallback=True).matmul(a, b)


def test_validation():
    for option in ({"max_modes": 101}, {"max_modes": 2}, {"fusion_depth": 0}, {"max_circuits": 0}):
        with pytest.raises(ValueError):
            OpticalEngine(**option)
    for bad in (
        [np.eye(2)],
        [np.ones((89, 5)), np.ones((5, 7))],
        [np.ones((3, 3)), np.eye(2)],
        [np.eye(2, dtype=complex), np.eye(2)],
        [np.array([[np.inf]]), np.ones((1, 1))],
    ):
        with pytest.raises(ValueError):
            compile_chain(bad)
    with pytest.raises(ValueError):
        FiniteShotSimulator(1)
    with pytest.raises(ValueError):
        homodyne_map(CircuitRepr("empty"))
    with pytest.raises(ValueError):
        decode(compile_chain([np.eye(2)] * 2), np.zeros((2, 2)))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "equation,permutation,transposes",
    [
        ("ab,bc,cd->da", (0, 1, 2), (False, False, False)),
        ("cd,ab,bc->ad", (2, 0, 1), (False, False, False)),
        ("cb,dc,ab->da", (1, 2, 0), (True, True, False)),
        ("ba,dc,cb->ad", (0, 2, 1), (True, True, True)),
    ],
)
def test_chain_views_and_output_order(dtype, equation, permutation, transposes):
    # Rectangular complex inputs distinguish transpose from conjugate transpose
    # and expose accidental reversal of the output axes.
    base = matrices([(2, 3), (3, 4), (4, 5)], dtype)
    inputs = [base[i].T if trans else base[i] for i, trans in zip(permutation, transposes)]
    engine = OpticalEngine()
    actual = engine.einsum(equation, *inputs)
    np.testing.assert_allclose(actual, np.einsum(equation, *inputs), atol=1e-12)
    assert engine.stats.circuits == 1
    assert engine.stats.max_fused_products == 2


@pytest.mark.parametrize(
    "equation,shapes",
    [
        ("ab,bc,ca->", [(2, 2)] * 3),  # closed loop
        ("ab,cd,dc->ab", [(2, 2)] * 3),  # disconnected loop
        ("ab,bc,bd->ad", [(2, 2)] * 3),  # hyperedge and reduction
        ("aa,ab,bc->ac", [(2, 2)] * 3),  # diagonal
        ("ab,bc,cd->ad", [(2, 1), (3, 2), (2, 2)]),  # broadcast bond
        ("bij,bjk,bjl->bil", [(2, 2, 2)] * 3),  # batched branch
    ],
)
def test_non_chain_uses_general_planner(equation, shapes):
    from tneq_mqc.planner import plan_chain

    arrays = matrices(shapes, np.float64)
    assert plan_chain(equation, arrays) is None
    result = OpticalEngine().einsum(equation, *arrays)
    np.testing.assert_allclose(result, np.einsum(equation, *arrays), atol=1e-12)
