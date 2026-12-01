from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = [
    "tests/tests",
    "tests/tests_v2",
    "tests/tests_v3",
    "tests/tests_v4",
    "tests/tests_v5",
    "tests/tests_v6",
    "tests/tests_v7",
    "tests/tests_v8",
    "tests/tests_v9",
    "tests/tests_v10",
    "tests/tests_v11",
    "tests/tests_v12",
    "tests/tests_v13",
]
EXPECTED_TESTS = 241


def main() -> int:
    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")

    env.setdefault("PHT_ABC_V12_RESULTS", str(ROOT / "selected_results/v12"))

    total = 0
    for relative in SUITES:
        command = [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(ROOT / relative),
            "-v",
        ]
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        match = re.search(r"Ran (\d+) tests?", result.stdout + result.stderr)
        if result.returncode != 0 or match is None:
            return result.returncode or 2
        total += int(match.group(1))

    if total != EXPECTED_TESTS:
        print(f"Expected {EXPECTED_TESTS} tests, ran {total}.", file=sys.stderr)
        return 2

    print(f"Cumulative verification passed: {total} tests across {len(SUITES)} suites.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
