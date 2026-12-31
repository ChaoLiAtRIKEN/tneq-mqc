"""Recompute the gallery scores from the published Born measurements."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def records(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import verify_born

    return verify_born


def test_fixed_prefix_scores(records):
    means, matches = records.conditionals(records.read("born_conditionals.csv"))
    np.testing.assert_allclose(means, [0.029988, 0.024195, 0.028206], atol=5e-7)
    assert matches == 92


def test_completion_scores_and_replay(records):
    images = records.read("born_completions.csv")
    steps = records.read("born_steps.csv")
    tv, unique, scores = records.completions(images, steps)
    np.testing.assert_allclose(tv, [0, 0.017283, 0.049943], atol=5e-7)
    assert unique["qpu"] == [4, 4, 4, 4, 4, 3, 4, 4]
    assert scores == {
        "finite_vs_classic": (17, 24),
        "qpu_vs_classic": (48, 15),
        "qpu_vs_finite": (53, 13),
    }
    steps[0]["drawn_pair"] = "11"
    with pytest.raises(AssertionError):
        records.completions(images, steps)
