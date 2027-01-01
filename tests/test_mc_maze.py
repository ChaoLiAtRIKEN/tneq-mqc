"""Check the public MC_Maze measurement record and replay without a live device."""

import csv
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def source_checkout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def app():
    return import_module("examples.04_applications.mc_maze")


@pytest.fixture
def records(app):
    return app.records


def test_rebuild_all_496_pairs(records):
    units, real = records.reference()
    data = records.read_samples(records.SAMPLES)
    assert len(set(units)) == 32
    assert all(a.shape == (128, 8, 32) for a in data.values())
    profiles = {m: records.profile(x.transpose(1, 0, 2)) for m, x in data.items()}
    metrics = records.compare(real, profiles["qpu"])
    assert metrics == pytest.approx(
        {"modulation": 0.548425, "pairs": 0.241866, "count_tv": 0.158667}, abs=5e-7
    )
    with (records.DATA / "mc_maze_pairs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {unit: i for i, unit in enumerate(units)}
    ij = [(index[int(r["unit_i"])], index[int(r["unit_j"])]) for r in rows]
    assert len(rows) == 496 and set(ij) == set(zip(*records.PAIRS))
    for column, profile in zip(
        ["recorded", "classical", "finite_shot", "mqc3"],
        [real, profiles["cpu"], profiles["sim"], profiles["qpu"]],
        strict=True,
    ):
        values = [profile["within"][i, j] for i, j in ij]
        np.testing.assert_allclose(values, [float(r[column]) for r in rows], atol=5.1e-9, rtol=0)
        i, j = ij[np.argmax(values)]
        assert (units[i], units[j]) == (106, 72)


def test_default_uses_no_transport_or_tneq(app, records, monkeypatch, capsys):
    def unexpected(*args):
        pytest.fail("offline replay should not load a transport or a model")

    monkeypatch.setattr(app, "live_executor", unexpected)
    monkeypatch.setattr(records, "load_model", unexpected)
    app.main([])
    assert "Pair agreement r 0.241866" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["--submit"],
        ["--transport", "some:factory"],
        ["--recorded", "--shots", "8192"],
        ["--sub", "--transport", "some:factory"],
        ["--simulate", "--per-state", "0"],
        ["--simulate", "--transport", "some:factory"],
        ["--simulate", "--shots", "1"],
        ["--submit", "--transport", "some:factory", "--recorded"],
    ],
)
def test_reject_mixed_modes(app, args):
    with pytest.raises(SystemExit) as error:
        app.options(args)
    assert error.value.code == 2


def test_undefined_correlations_and_incomplete_data(records, tmp_path):
    profile = records.profile(np.zeros((8, 1, 32), dtype=np.uint8))
    assert records.compare(profile, profile) == {"modulation": None, "pairs": None, "count_tv": 0}
    path = tmp_path / "bad.csv"
    lines = records.SAMPLES.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="complete groups"):
        records.read_samples(path)
    path.write_text("\n".join(lines[:3] + lines[4:]))
    with pytest.raises(ValueError, match="unordered"):
        records.read_samples(path)


def test_training_layout_and_asset_check(tmp_path):
    training = import_module("examples.04_applications.maze.training")
    states = np.arange(8)
    x = np.random.default_rng(42).integers(2, size=(8, 32))
    patterns = training._patterns(x, states)
    np.testing.assert_array_equal(patterns[:, 16:19] @ [4, 2, 1], states)
    np.testing.assert_array_equal(np.hstack([patterns[:, :16], patterns[:, 19:]]), x)
    bad = tmp_path / "test.nwb"
    bad.write_bytes(b"not the Jenkins training file")
    with pytest.raises(ValueError, match="Jenkins"):
        training.train(bad, tmp_path)


def test_frozen_model_and_partial_batch(app, records, tmp_path, monkeypatch):
    pytest.importorskip("tneq_qc")
    pytest.importorskip("torch")
    from tneq_mqc import HardwareExecutor

    monkeypatch.setattr(HardwareExecutor, "sample_graph", lambda *args: pytest.fail("live call"))
    out = tmp_path / "results.csv"
    args = ["--simulate", "--per-state", "6", "--output", str(out)]
    app.main(args)
    replay = records.read_samples(out)
    assert set(replay) == {"cpu", "sim"}
    assert replay["sim"].shape == (6, 8, 32)
    # The first full batch uses the original uniform stream. The last one is shorter.
    expected = records.read_samples(records.SAMPLES)
    np.testing.assert_array_equal(replay["cpu"][:5], expected["cpu"][:5])
    app.main(["--recorded", str(out)])
    with pytest.raises(SystemExit):
        app.main(args)


def test_explicit_device_path_with_mock_contractions(app, records, tmp_path, monkeypatch):
    pytest.importorskip("tneq_qc")
    pytest.importorskip("torch")
    from tneq_mqc import HardwareExecutor

    sampling = import_module("examples.04_applications.maze.sampling")
    adapter = import_module("examples.05_hardware.run_qpu")
    monkeypatch.setattr(adapter, "load_transport", lambda spec: pytest.fail)
    original = sampling._contract
    widths = []

    def offline(chain, executor):
        if isinstance(executor, HardwareExecutor):
            assert executor.enabled and executor.shots == 8192
            widths.append(len(chain[0]) + sum(a.shape[1] for a in chain))
            return np.linalg.multi_dot(chain)
        return original(chain, executor)

    monkeypatch.setattr(sampling, "_contract", offline)
    out = tmp_path / "mock.csv"
    app.main(["--submit", "--transport", "fake:create", "--output", str(out)])
    assert widths == [60] + [100] * 10
    draws = records.read_samples(out)
    np.testing.assert_array_equal(draws["cpu"], draws["qpu"])


def test_tiny_training_run():
    pytest.importorskip("tneq_qc")
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    training = import_module("examples.04_applications.maze.training")
    x = np.random.default_rng(12).integers(2, size=(96, 35), dtype=np.uint8)
    model, _, score = training._fit(x[:72], 1, x[72:])
    assert len(model.cores) == 35 and np.isfinite(score)
