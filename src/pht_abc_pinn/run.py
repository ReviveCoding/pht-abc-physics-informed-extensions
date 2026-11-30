"""Sequential, reproducible entry point for the six exploratory pilots."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter


BRANCHES = ("pht", "clock", "pde", "uq", "vision", "integration")


def source_hashes(root: Path) -> dict[str, str]:
    paths = sorted((root / "pht_abc_pinn").glob("*.py"))
    paths += sorted((root / "tests").glob("test_*.py"))
    paths += [root / "requirements.txt", root / "protocol.json"]
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths if path.is_file()
    }


def run(output_dir: Path, seeds: list[int], branches: list[str]) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    if not branches or len(set(branches)) != len(branches) or set(branches)-set(BRANCHES):
        raise ValueError("Select distinct known experiment branches")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent.parent
    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "packages": {
            name: importlib.metadata.version(name) for name in ("numpy", "scipy")
        },
        "thread_environment": {
            key: os.environ.get(key) for key in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "execution_order": branches,
        "seeds": seeds,
        "environment": environment,
        "source_sha256": source_hashes(root),
        "timing_scope": "Sequential local CPU run; timings are exploratory, not statistically controlled speed benchmarks.",
        "study_scope": "Synthetic mechanism validation with fixed train/validation/test separation. No clinical, field, fleet, or benchmark-data validation.",
        "protocol_status": "Exploratory pilot; this release repeats the implementation-stage pilot configurations, not a preregistered confirmatory study.",
    }
    results = {"metadata": metadata, "experiments": {}}
    start = perf_counter()
    for branch in branches:
        print(f"Starting {branch}, seeds={seeds}", flush=True)
        module = importlib.import_module(f"pht_abc_pinn.{branch}")
        branch_start = perf_counter()
        result = module.run_experiment(output_dir, seeds)
        # Reject NaN and Infinity before a result is recorded as completed.
        json.dumps(result, allow_nan=False)
        results["experiments"][branch] = result
        metadata.setdefault("branch_wall_seconds", {})[branch] = perf_counter()-branch_start
        (output_dir / "all_results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        print(f"Completed {branch} in {metadata['branch_wall_seconds'][branch]:.3f} s", flush=True)
    metadata["total_wall_seconds"] = perf_counter()-start
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["source_unchanged_during_run"] = metadata["source_sha256"] == source_hashes(root)
    if not metadata["source_unchanged_during_run"]:
        raise RuntimeError("Source changed during the experiment; rerun after edits finish")
    (output_dir / "all_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(f"All {len(branches)} branches completed in {metadata['total_wall_seconds']:.3f} s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/reproduced"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    parser.add_argument("--branches", nargs="+", choices=BRANCHES, default=list(BRANCHES))
    args = parser.parse_args()
    run(args.out, args.seeds, args.branches)


if __name__ == "__main__":
    main()
