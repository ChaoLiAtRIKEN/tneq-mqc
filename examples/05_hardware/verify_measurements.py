"""Check saved benchmark outputs and graph digests offline.

This checks scores and layouts in benchmarks/qpu_results.jsonl. Raw shots and
hardware job receipts are unavailable, so this cannot authenticate a device run.
"""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    benchmarks = Path(__file__).resolve().parents[2] / "benchmarks"
    # The verifier imports qpu_cases from the same directory.
    sys.path.insert(0, str(benchmarks))
    try:
        from qpu_verify import main as verify

        verify()
    finally:
        sys.path.pop(0)


if __name__ == "__main__":
    main()
