"""Check the QPU example's CLI boundary without a deployment or device."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from tneq_mqc import HardwareExecutor


@pytest.fixture
def preview(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "examples" / "05_hardware"
    monkeypatch.syspath_prepend(str(directory))
    import run_qpu

    load = Mock()
    sample = Mock(side_effect=RuntimeError("simulated failure"))
    monkeypatch.setattr(run_qpu, "import_module", load)
    monkeypatch.setattr(HardwareExecutor, "sample_graph", sample)
    return run_qpu.main, load, sample


def test_default_preview_is_offline(preview, capsys):
    main, load, sample = preview
    main([])
    assert "No job submitted" in capsys.readouterr().out
    load.assert_not_called()
    sample.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--submit"],
        ["--transport", "example:factory"],
        ["--sub", "--transport", "example:factory"],
        ["--submit", "--transport", "example:factory", "--shots", "1"],
        ["--submit", "--transport", "missing_factory"],
    ],
)
def test_reject_before_import(preview, args):
    main, load, sample = preview
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code != 0
    load.assert_not_called()
    sample.assert_not_called()


def test_explicit_submission_does_not_retry(preview):
    main, load, sample = preview
    with pytest.raises(RuntimeError, match="simulated failure"):
        main(["--submit", "--transport", "example:factory"])
    load.assert_called_once_with("example")
    load.return_value.factory.assert_called_once_with()
    sample.assert_called_once()
