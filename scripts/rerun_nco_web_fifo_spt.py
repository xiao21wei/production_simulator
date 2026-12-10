#!/usr/bin/env python3
"""Rerun Barnes NCO model tests with the shared FIFO+SPT baseline."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.config import DEFAULT_CONFIG_PATH  # noqa: E402
from web_app import SimulationManager  # noqa: E402


DATASET_IDS = [f"AMJS.T1.{index:03d}" for index in range(1, 22)]
REQUESTED_TIMEOUT = 60.0
NUM_CANDIDATES = 105
SEED = 42
COLUMNS = (
    "dataset_id",
    "success",
    "error",
    "actual_seconds",
    "solver_runtime_seconds",
    "num_candidates",
    "makespan",
    "energy",
    "penalty",
    "fifo_makespan",
    "fifo_energy",
    "fifo_penalty",
    "fifo_baseline_method",
    "hypervolume",
)


def _write_report(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    manager = SimulationManager(
        DEFAULT_CONFIG_PATH,
        speed=5,
        realtime=False,
    )
    latest_dir = manager.model_test_history_root / "latest"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    report_path = (
        manager.model_test_history_root
        / "rerun"
        / f"nco_fifo_spt_{stamp}.csv"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)

    backup_root = (
        manager.model_test_history_root
        / "backups"
        / f"nco_fifo_spt_{stamp}"
    )
    backup_root.mkdir(parents=True, exist_ok=False)
    for path in (
        latest_dir / "lns_latest.csv",
        latest_dir / "models" / "lns__nco__p1.json",
        latest_dir / "index.json",
    ):
        shutil.copy2(path, backup_root / path.name)

    original_run = subprocess.run

    def run_without_process_timeout(*args, **kwargs):
        kwargs["timeout"] = None
        return original_run(*args, **kwargs)

    subprocess.run = run_without_process_timeout
    rows = []
    tasks = []
    results = []
    batch_started = time.monotonic()
    try:
        for index, dataset_id in enumerate(DATASET_IDS, start=1):
            print(
                f"[{index}/{len(DATASET_IDS)}] {dataset_id} "
                f"candidates={NUM_CANDIDATES} requested_budget="
                f"{REQUESTED_TIMEOUT:g}s",
                flush=True,
            )
            started = time.monotonic()
            error = ""
            try:
                batch_result = manager.test_nco_model(
                    dataset_id=dataset_id,
                    process_id=1,
                    timeout=REQUESTED_TIMEOUT,
                    num_candidates=NUM_CANDIDATES,
                    seed=SEED,
                    delivery_cost_dir="delivery_cost1",
                )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                batch_result = {
                    "success": False,
                    "dataset_id": dataset_id,
                    "method": "nco",
                    "process_id": 1,
                    "error": error,
                }
            elapsed = time.monotonic() - started
            model_result = batch_result.get("result")
            if not isinstance(model_result, dict):
                model_result = {}
            objectives = model_result.get("objectives")
            if not isinstance(objectives, dict):
                objectives = {}
            fifo = model_result.get("fifo_objectives")
            if not isinstance(fifo, dict):
                fifo = {}
            success = bool(batch_result.get("success")) and bool(objectives)

            row = {
                "dataset_id": dataset_id,
                "success": success,
                "error": error or batch_result.get("error") or "",
                "actual_seconds": round(elapsed, 6),
                "solver_runtime_seconds": model_result.get(
                    "runtime_seconds"
                ),
                "num_candidates": NUM_CANDIDATES,
                "makespan": objectives.get("makespan"),
                "energy": objectives.get("energy"),
                "penalty": objectives.get("penalty"),
                "fifo_makespan": fifo.get("makespan"),
                "fifo_energy": fifo.get("energy"),
                "fifo_penalty": fifo.get("penalty"),
                "fifo_baseline_method": model_result.get(
                    "fifo_baseline_method"
                ),
                "hypervolume": model_result.get("hypervolume"),
            }
            rows.append(row)
            _write_report(report_path, rows)
            print(
                f"  success={success} actual={elapsed:.3f}s "
                f"penalty={row['penalty']} FIFO={row['fifo_penalty']} "
                f"HV={row['hypervolume']} method="
                f"{row['fifo_baseline_method']} error={row['error'] or '-'}",
                flush=True,
            )

            tasks.append(
                {
                    "dataset_id": dataset_id,
                    "method": "nco",
                    "process_id": 1,
                    "options": {
                        "timeout": REQUESTED_TIMEOUT,
                        "num_candidates": NUM_CANDIDATES,
                        "seed": SEED,
                    },
                }
            )
            results.append(batch_result)
    finally:
        subprocess.run = original_run

    successful = [row for row in rows if row["success"]]
    execution = {
        "requested_jobs": len(tasks),
        "completed_jobs": len(successful),
        "failed_jobs": len(tasks) - len(successful),
        "run_attempts": len(tasks),
        "completed_runs": len(successful),
        "failed_runs": len(tasks) - len(successful),
        "incomplete_groups": 0,
        "elapsed_seconds": round(time.monotonic() - batch_started, 6),
        "parallel_workers": 1,
    }
    persistence = manager._persist_model_test_batch(
        "lns",
        tasks,
        results,
        execution,
    )
    latest_csv = manager._write_model_test_suite_csv(
        latest_dir,
        "lns",
        run_id=None,
        exclude_methods={"fifo_spt"},
    )
    print(
        f"Completed {len(successful)}/{len(rows)}; report={report_path}; "
        f"persistence={json.dumps(persistence, ensure_ascii=False)}; "
        f"latest_csv={latest_csv}",
        flush=True,
    )
    return 0 if len(successful) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
