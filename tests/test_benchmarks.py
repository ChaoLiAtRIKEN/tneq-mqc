from pathlib import Path

import pytest


def test_published_results_are_complete_and_regenerate(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from report import load, report

    dataset = root / "benchmarks" / "results"
    records = load(dataset)
    assert report(records) == (root / "docs" / "benchmark.md").read_text(encoding="utf-8")
    sample = (dataset / "core.jsonl").read_text().splitlines()
    (tmp_path / "core.jsonl").write_text("\n".join([*sample[:-1], sample[0]]))
    with pytest.raises(ValueError, match="duplicate"):
        load(tmp_path)
