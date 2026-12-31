"""Exercise the TNEQ applications offline without downloads or device access."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from tneq_mqc import OpticalEngine

pytest.importorskip("tneq_qc")
torch = pytest.importorskip("torch")


@pytest.fixture
def application(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples" / "04_applications")
    )
    return import_module


def test_image_reconstruction_order_and_autograd(application):
    images = application("mnist_reconstruction")
    target = np.eye(28, k=1)
    a, b = images.fit_image(target, steps=4)
    optical = OpticalEngine()
    result = images.reconstruct(a, b, engine=optical)
    expected = np.einsum("ijax,axuv->iujv", a, b).reshape(28, 28)
    np.testing.assert_allclose(result, expected, atol=1e-12)
    assert optical.stats.circuits == 1 and optical.stats.peak_modes == 73
    assert np.isfinite(result).all()


def test_classifier_matches_per_image_reference(application):
    images = application("digit_classification")
    batch = np.random.default_rng(0).integers(0, 17, size=(5, 8, 8))
    labels = [3, 5, 5, 3, 5]
    state = torch.random.get_rng_state()
    weights = images.fit_classifier(batch, labels, steps=4)
    assert torch.equal(torch.random.get_rng_state(), state)
    optical = OpticalEngine()
    scores = images.classify(batch, weights, engine=optical)
    expected = []
    for image in batch:
        patches = [image[i : i + 4, j : j + 4] for i in (0, 4) for j in (0, 4)]
        matrices = [
            np.einsum("i,lir->lr", np.r_[1, patch.flatten() / 16], w)
            for patch, w in zip(patches, weights, strict=True)
        ]
        expected.append(np.linalg.multi_dot(matrices).item())
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    assert optical.stats.circuits == len(batch)
    assert optical.stats.max_fused_products == 3
    assert optical.stats.classical_fallbacks == 0


def test_born_output_and_checkpoint_validation(application):
    demo = application("born_digit_generation")
    cores = [np.eye(4)[i % 4].reshape(1, 4, 1) for i in range(32)]
    with pytest.raises(ValueError, match="32 four-level"):
        demo.generate(cores[:-1])
    optical = OpticalEngine()
    pixels = demo.generate(cores, count=3, engine=optical)
    row = [0, 0, 0, 1, 1, 0, 1, 1]
    np.testing.assert_array_equal(pixels, np.tile(row, (3, 8, 1)))
    assert optical.stats.circuits == 32


def test_born_completion_conditions_on_the_top_half(application):
    demo = application("born_digit_generation")
    # This MPS has only two strings in its support, all zeros and all ones.
    core = np.zeros((2, 4, 2))
    core[0, 0, 0] = core[1, 3, 1] = 1
    cores = [core.sum(axis=0, keepdims=True)] + [core] * 30 + [core.sum(axis=2, keepdims=True)]
    tops = np.broadcast_to((np.arange(8) % 2)[:, None, None], (8, 4, 8))
    optical = OpticalEngine(max_circuits=1)
    images = demo.complete(cores, tops, engine=optical)
    expected = np.repeat(np.concatenate([tops, tops], axis=1), 4, axis=0)
    np.testing.assert_array_equal(images, expected)
    assert optical.stats.circuits == 16 and optical.stats.classical_fallbacks == 0
    with pytest.raises(ValueError, match="top halves"):
        demo.complete(cores, expected[::4])


@pytest.mark.parametrize("distance, modes", [(3, 72), (4, 90)])
def test_parallel_ising_matches_packed_graph(application, monkeypatch, distance, modes):
    from test_calibrated_physics import graph_samples

    from tneq_mqc import HardwareExecutor, PathCalibration
    from tneq_mqc.calibration import graph_digest
    from tneq_mqc.tneq import contract_chain

    demo = application("ising_1d")
    layers = demo.parallel_chain(distance)
    expected = np.tanh(np.linspace(-2, 2, 9)) ** distance

    optical = OpticalEngine()
    endpoints = contract_chain(layers, engine=optical)
    np.testing.assert_allclose(demo.correlation(endpoints), expected, atol=1e-12)
    assert optical.stats.circuits == 9

    # Compare the explicit preview with the graph chosen by the calibrated TNEQ path.
    plan = demo.packed_plan(layers)
    assert (plan.batch_size, plan.modes, plan.copies) == (9, modes, 1)

    def offline_samples(self, graph):
        assert graph_digest(graph) == plan.graph_sha256
        return graph_samples(plan, self.calibration)

    monkeypatch.setattr(HardwareExecutor, "sample_graph", offline_samples)
    packed = OpticalEngine(
        HardwareExecutor(calibration=PathCalibration()),
        max_circuits=1,
        pack_four_matrix_chains=True,
    )
    actual = contract_chain(layers, engine=packed)
    np.testing.assert_allclose(actual, endpoints, atol=1e-12)
    assert packed.stats.circuits == 1 and packed.stats.peak_modes == modes
    assert packed.stats.optical_products == 9 * (distance - 1)
    assert packed.stats.classical_fallbacks == 0


def test_ising_recorded_scores(application):
    demo = application("ising_1d")
    series = list(demo.recorded_series())
    assert [len(rows) for _, rows in series] == [9, 9, 9, 9, 17]
    scores = []
    for index, (_, rows) in enumerate(series):
        if index < 3:
            np.testing.assert_array_equal(rows["betaJ"], demo.COUPLINGS)
            assert np.all(rows["distance"] == index + 1)
        else:
            np.testing.assert_array_equal(rows["distance"], np.arange(1, len(rows) + 1))
        assert np.all(rows["ci_low"] <= rows["estimate"])
        assert np.all(rows["estimate"] <= rows["ci_high"])
        exact = np.tanh(rows["betaJ"]) ** rows["distance"]
        scores.append(np.mean(np.abs(rows["estimate"] - exact)))
    np.testing.assert_allclose(
        scores, [0.016189, 0.016064, 0.020218, 0.031402, 0.095688], atol=5e-7
    )
