# Release checklist

## First public release

1. Confirm the publishing account, author credit in [CITATION.cff](../CITATION.cff) and [LICENSE](../LICENSE), and permission to publish the code and aggregate benchmark records. MQC3 and TNEQ remain separate dependencies.
2. Review the tracked tree and commit history. Keep personal SDK checkouts, host settings, tokens, transport implementations for private deployments, receipts and raw readings outside the repository.
3. On GitHub, enable private vulnerability reporting and check the [security guidance](../SECURITY.md). Verify the CI jobs on the target commit before marking a release.
4. Once the public URL is known, add it to the Python project metadata and citation file. Check that any new tag and distribution version are unused. Keep the version in `pyproject.toml`, `CITATION.cff` and the [changelog](../CHANGELOG.md) in sync.

## Check a candidate

Use a clean Git checkout with full history and a fresh [development environment](../CONTRIBUTING.md). Start with an empty `dist/` directory. Run these commands from the root.

```bash
python -m ruff check .
python -m pytest -q
for script in examples/0*.py; do python "$script" || exit 1; done
python benchmarks/qpu_verify.py
python -m build
python tools/audit_release.py dist
git status --short
```

Repeat the tests with the [optional TNEQ integration](tneq.md). Install the resulting wheel in a separate virtual environment with `python -m pip install -r requirements.txt dist/*.whl`. Run `python -m pip check` and `python examples/01_matrix_multiplication.py`.

The audit scans tracked files, reachable Git history and the contents of both distribution formats for common secret patterns and private paths. Review the files manually as well. For a source archive without Git metadata, `python tools/audit_release.py dist --artifacts-only` checks only the built distributions.

## Publish

After review, tag the tested commit and create a GitHub release. Record the commit, dependency revisions and checksums for any attached distributions. State the measurement conditions and limitations when reporting [QPU results](qpu.md). CI runs offline calculations and package checks only. It has no publishing step.
