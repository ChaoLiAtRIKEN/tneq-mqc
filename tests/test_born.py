from itertools import product

import numpy as np
import pytest

from tneq_mqc import FiniteShotSimulator, GaussianSimulator, MPSBorn, OpticalEngine
from tneq_mqc.born import example_cores, hermite_features, inverse_cdf


def test_complex_amplitudes_probabilities_and_marginal():
    rng = np.random.default_rng(431)
    cores = [
        rng.normal(size=shape) + 1j * rng.normal(size=shape)
        for shape in ((1, 2, 2), (2, 2, 3), (3, 2, 1))
    ]
    model = MPSBorn(cores)
    wave = np.einsum("air,rjs,skb->ijk", *cores)
    weights = np.abs(wave) ** 2
    weights /= weights.sum()
    probabilities = np.empty_like(weights)
    for seq in product(range(2), repeat=3):
        np.testing.assert_allclose(model.forward(seq), wave[seq], rtol=1e-11)
        probabilities[seq] = model.full_probability(seq)
    np.testing.assert_allclose(probabilities, weights, rtol=1e-10)
    assert probabilities.sum() == pytest.approx(1)
    assert model.marginal_probability({}) == 1
    assert model.marginal_probability({0: 1, 2: 0}) == pytest.approx(weights[1, :, 0].sum())
    x = np.array([0.4, -1.3, 0.1])
    phi = hermite_features(x, 2)
    expected = np.einsum("ijk,i,j,k->", wave, *phi)
    assert model.density(x) == pytest.approx(abs(expected) ** 2 / np.linalg.norm(wave) ** 2)


@pytest.mark.parametrize("dtype, modes", [(np.float64, 94), (np.complex128, 100)])
def test_grid_reuses_one_optical_batch(dtype, modes):
    model = MPSBorn([x.astype(dtype) for x in example_cores()])
    grid = np.linspace(-7, 7, 2049)
    prefix = np.random.default_rng(744).normal(size=(88, 2)).astype(dtype)
    if np.iscomplexobj(prefix):
        prefix += 1j * prefix[:, ::-1]
    y = model.conditional_grid(prefix, 1, grid)
    assert model.engine.stats.circuits == 1
    assert model.engine.stats.peak_modes == modes
    assert model.engine.stats.coverage == 1
    features = hermite_features(grid, 2)
    amp = np.einsum("sl,lkr,gk->sgr", prefix, model.canonical[1], features)
    reference = np.sum(abs(amp) ** 2, axis=2) / np.sum(abs(prefix) ** 2, axis=1)[:, None]
    np.testing.assert_allclose(y, reference, atol=1e-12)
    np.testing.assert_allclose(np.trapezoid(y, grid, axis=1), 1, atol=1e-9)


def test_batch_tiling_and_trace_normalization():
    model = MPSBorn(example_cores())
    rho = model.conditional_matrix(np.ones((128, 2)), 1)
    assert model.engine.stats.circuits > 1
    np.testing.assert_allclose(np.trace(rho, axis1=1, axis2=2), 1)
    assert np.min(np.linalg.eigvalsh(rho)) >= -1e-14


def test_rare_event_and_impossible_event():
    tiny = np.array([1e-120, 1.0]).reshape(1, 2, 1)
    model = MPSBorn([tiny, tiny])
    assert model.marginal_probability({0: 0}) == pytest.approx(1e-240, abs=0, rel=1e-11)
    assert model.full_probability([0, 1]) == pytest.approx(1e-240, abs=0, rel=1e-11)
    assert model.log_probability([0, 0]) == pytest.approx(-480 * np.log(10))
    assert model.full_probability([0, 0]) == 0  # Below float64 range.
    zero = MPSBorn([np.array([0.0, 1.0]).reshape(1, 2, 1)])
    assert zero.full_probability([0]) == 0
    assert zero.log_probability([0]) == -np.inf
    np.testing.assert_equal(zero.sample_discrete(12), 1)


def test_checkpoint_snapshot_and_replacement(tmp_path):
    cores = list(example_cores())
    model = MPSBorn(cores)
    path = tmp_path / "weights.npz"
    model.save(path)
    loaded = MPSBorn.load(path)
    cores[0][0, 0, 0] = 0.0
    assert model.marginal_probability({0: 0}) == pytest.approx(0.5)
    assert loaded.marginal_probability({0: 0}) == pytest.approx(0.5)
    MPSBorn(cores).save(path)
    updated = MPSBorn.load(path)
    assert updated.marginal_probability({0: 0}) == 0
    assert loaded.marginal_probability({0: 0}) == pytest.approx(0.5)
    np.savez(path, version=2)
    with pytest.raises(ValueError, match="version"):
        MPSBorn.load(path)


def test_hermite_orthonormality():
    grid = np.linspace(-12, 12, 4001)
    phi = hermite_features(grid, 8)
    gram = np.trapezoid(phi[:, :, None] * phi[:, None, :], grid, axis=0)
    np.testing.assert_allclose(gram, np.eye(8), atol=1e-11)


def test_inverse_cdf_linear_and_constant_segments():
    u = np.array([0, 0.03, 0.37, 0.9, 1])
    x = np.array([0, 0.2, 0.5, 1.0])
    for density, quantile in [
        (x, np.sqrt(u)),
        (1 - x, 1 - np.sqrt(1 - u)),
        (np.ones_like(x), u),
    ]:
        y = np.tile(density * 1e-210, (u.size, 1))
        np.testing.assert_allclose(inverse_cdf(x, y, u), quantile, atol=1e-14)
    np.testing.assert_allclose(
        inverse_cdf(x, np.tile([0, 0, 0, 1], (2, 1)), [0.25, 0.64]), [0.75, 0.90]
    )
    with pytest.raises(ValueError, match="zero density"):
        inverse_cdf([0, 1], [[0, 0]], [0.4])


def test_legacy_interpolation_can_extrapolate():
    grid, y, u = [0, 1, 2], [[1, 2, 1]], [0.1]
    assert inverse_cdf(grid, y, u, legacy=True).item() == pytest.approx(-0.3)
    assert inverse_cdf(grid, y, u).item() == pytest.approx(np.sqrt(1.6) - 1)


def test_seeded_autoregressive_draws():
    model = MPSBorn(example_cores())
    draws = model.sample_discrete(1024, seed=931)
    assert draws.shape == (1024, 4)
    assert np.mean(draws[:, 0]) == pytest.approx(0.5, abs=0.055)
    assert np.mean(draws[:, :-1] != draws[:, 1:]) == pytest.approx(0.15, abs=0.03)
    vacuum = MPSBorn([np.ones((1, 1, 1))])
    samples = vacuum.sample(1024, seed=79, grid_size=201)
    assert abs(samples.mean()) < 0.1
    assert samples.std() == pytest.approx(1, abs=0.1)
    assert np.max(abs(samples)) <= 5
    a = model.sample(8, seed=43)
    np.testing.assert_array_equal(a, model.sample(8, seed=43))


def test_noisy_prefix_and_perturbed_readout():
    class Perturbed(GaussianSimulator):
        def run(self, circuit):
            cov = super().run(circuit)
            cov[0, -1] += 0.1
            cov[-1, 0] += 0.1
            return cov

    def read(executor):
        engine = OpticalEngine(executor)
        result = MPSBorn(example_cores(), engine).conditional_matrix(np.ones((8, 2)), 1)
        np.testing.assert_allclose(np.trace(result, axis1=1, axis2=2), 1)
        return result

    assert not np.allclose(read(GaussianSimulator()), read(Perturbed()))
    noisy = read(FiniteShotSimulator(256, seed=99))
    np.testing.assert_array_equal(noisy, read(FiniteShotSimulator(256, seed=99)))
    assert not np.allclose(noisy, read(GaussianSimulator()))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        MPSBorn([])
    with pytest.raises(ValueError):
        MPSBorn([np.zeros((1, 2, 1))])
    with pytest.raises(ValueError):
        MPSBorn([np.ones((1, 2, 2)), np.ones((3, 2, 1))])
    model = MPSBorn(example_cores())
    with pytest.raises(ValueError):
        model.full_probability([-1] * 4)
    with pytest.raises(ValueError):
        model.marginal_probability({4: 1})
    with pytest.raises(ValueError):
        model.sample(8, bounds=(1, 1))
    with pytest.raises(ValueError):
        model.sample_discrete(0)
    with pytest.raises(ValueError):
        model.prefix_step(np.ones((4, 3)), 1)


def test_amplitude_skips_qr_and_probability_caches_it(monkeypatch):
    from tneq_mqc import born

    gauge = born._right_gauge
    calls = []

    def record(cores):
        calls.append(1)
        return gauge(cores)

    monkeypatch.setattr(born, "_right_gauge", record)
    model = MPSBorn(example_cores())
    sequence = [0, 0, 1, 1]
    amplitude = model.forward(sequence)
    assert calls == []
    assert model.full_probability(sequence) == pytest.approx(abs(amplitude) ** 2)
    assert model.full_probability(sequence) == pytest.approx(abs(amplitude) ** 2)
    assert calls == [1]
    assert all(not a.flags.writeable for a in model.canonical)
