"""Test image training and inference without downloading data or using a device."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from tneq_mqc import OpticalEngine

pytest.importorskip("tneq_qc")
torch = pytest.importorskip("torch")


@pytest.fixture
def images(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    return import_module("tneq_images")


def test_image_reconstruction_order_and_autograd(images):
    target = np.eye(28, k=1)
    a, b = images.fit_image(target, steps=4)
    optical = OpticalEngine()
    result = images.reconstruct(a, b, engine=optical)
    expected = np.einsum("ijax,axuv->iujv", a, b).reshape(28, 28)
    np.testing.assert_allclose(result, expected, atol=1e-12)
    assert optical.stats.circuits == 1 and optical.stats.peak_modes == 73
    assert np.isfinite(result).all()


def test_classifier_matches_per_image_reference(images):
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


def test_born_output_and_checkpoint_validation(images):
    demo = import_module("tneq_born_digits")
    cores = [np.eye(4)[i % 4].reshape(1, 4, 1) for i in range(32)]
    with pytest.raises(ValueError, match="32 four-level"):
        demo.generate(cores[:-1])
    optical = OpticalEngine()
    pixels = demo.generate(cores, count=3, engine=optical)
    row = [0, 0, 0, 1, 1, 0, 1, 1]
    np.testing.assert_array_equal(pixels, np.tile(row, (3, 8, 1)))
    assert optical.stats.circuits == 32
