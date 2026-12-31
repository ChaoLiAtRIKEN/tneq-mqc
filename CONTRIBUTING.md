# Contributing to TNEQ-MQC

Start with a clean checkout and Python 3.10 or newer. From the repository root on macOS or Linux, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[dev]'
python -m pip check
python -m ruff check .
python -m pytest -q
python benchmarks/qpu_verify.py
```

The base suite skips the optional native strategy if TNEQ is unavailable. Follow the [TNEQ guide](docs/tneq.md) to install its extra dependencies and pinned source. Then run `python examples/01_getting_started/tneq_quickstart.py` and repeat the full test suite.

## Propose a change

- Give a small reproducible example with synthetic inputs. Include the Python and dependency versions, expected output and observed behavior.
- For changes to contraction or decoding, test against an independent reference. For sampling results, include seeds, shot counts per graph, error metric, circuit count and any fallback.
- Keep hardware access opt-in. Use test transports for automated checks. Follow the [security guide](SECURITY.md) for sensitive reports.
- Write local benchmark results under `runs/`. When changing published observations, explain the measurement protocol and regenerate the [report](benchmarks/README.md).
- In your pull request, describe the change, the tests run and any remaining limitations. See the [release checklist](docs/releasing.md) for packaging changes.
