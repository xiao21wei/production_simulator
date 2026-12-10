#!/usr/bin/env python3
"""Rerun all LNS-test datasets with NCO using 105 candidates."""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.config import DEFAULT_CONFIG_PATH  # noqa: E402
from simulator.objective_metrics import drl_hv_single_norm01  # noqa: E402
from web_app import SimulationManager  # noqa: E402


NUM_CANDIDATES = 105
REQUESTED_TIMEOUT = 60.0
SEED = 42
COLUMNS = (
    "started_at",
    "finished_at",
    "dataset_id",
    "method",
    "process_id",
    "requested_timeout_sec",
    "num_candidates",
    "elapsed_seconds",
    "success",
    "error",
    "makespan",
    "energy",
    "penalty",
    "fifo_makespan",
    "fifo_energy",
    "fifo_penalty",
    "hypervolume",
)


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _merge_all_successful(manager):
    script_path = Path(__file__).with_name("rerun_missing_lns_tests.py")
    spec = importlib.util.spec_from_file_location(
        "rerun_missing_lns_tests",
        script_path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._merge_all_successful_results(manager)


def main():
    manager = SimulationManager(
        DEFAULT_CONFIG_PATH,
        speed=5,
        realtime=False,
    )
    csv_path = manager.model_test_history_root / "latest" / "lns_latest.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        dataset_ids = sorted(
            {
                row["dataset_id"]
                for row in csv.DictReader(stream)
                if row.get("dataset_id")
            }
        )
    if not dataset_ids:
        raise RuntimeError("No LNS model-test datasets found.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    report_path = (
        manager.model_test_history_root
        / "rerun"
        / f"nco_105_{stamp}.csv"
    )
    print(
        f"Rerunning NCO on {len(dataset_ids)} datasets; report={report_path}",
        flush=True,
    )

    original_run = subprocess.run

    def run_without_timeout(*args, **kwargs):
        kwargs["timeout"] = None
        return original_run(*args, **kwargs)

    subprocess.run = run_without_timeout
    rows = []
    tasks = []
    results = []
    for index, dataset_id in enumerate(dataset_ids, start=1):
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        print(
            f"[{index}/{len(dataset_ids)}] {dataset_id} "
            f"NCO candidates={NUM_CANDIDATES} timeout={REQUESTED_TIMEOUT:g}",
            flush=True,
        )
        try:
            result = manager.test_nco_model(
                dataset_id=dataset_id,
                process_id=1,
                timeout=REQUESTED_TIMEOUT,
                num_candidates=NUM_CANDIDATES,
                seed=SEED,
            )
            error = result.get("error")
        except Exception as exc:
            result = {
                "success": False,
                "dataset_id": dataset_id,
                "method": "nco",
                "error": str(exc),
            }
            error = str(exc)
        elapsed = time.monotonic() - started
        model_result = result.get("result")
        if not isinstance(model_result, dict):
            model_result = {}
        objectives = model_result.get("objectives")
        if not isinstance(objectives, dict):
            objectives = {}
        fifo = model_result.get("fifo_objectives")
        if not isinstance(fifo, dict):
            fifo = {}
        success = bool(result.get("success")) and bool(objectives)
        if success and fifo:
            model_result["hypervolume"] = drl_hv_single_norm01(
                objectives,
                fifo,
            )
            model_result["hypervolume_method"] = "hv_single_norm01"
            model_result["hypervolume_normalization"] = "fifo_spt_ratio"
            model_result["hypervolume_reference"] = "fifo_spt"
            model_result["hypervolume_reference_ratio"] = 2.0
        row = {
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "dataset_id": dataset_id,
            "method": "nco",
            "process_id": 1,
            "requested_timeout_sec": REQUESTED_TIMEOUT,
            "num_candidates": NUM_CANDIDATES,
            "elapsed_seconds": round(elapsed, 6),
            "success": success,
            "error": error,
            "makespan": objectives.get("makespan"),
            "energy": objectives.get("energy"),
            "penalty": objectives.get("penalty"),
            "fifo_makespan": fifo.get("makespan"),
            "fifo_energy": fifo.get("energy"),
            "fifo_penalty": fifo.get("penalty"),
            "hypervolume": model_result.get("hypervolume"),
        }
        rows.append(row)
        _write_rows(report_path, rows)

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
        results.append(result)
        manager._persist_model_test_batch(
            "lns",
            tasks,
            results,
            {
                "requested_jobs": len(tasks),
                "completed_jobs": sum(
                    bool(item.get("success")) for item in results
                ),
                "failed_jobs": sum(
                    not bool(item.get("success")) for item in results
                ),
                "run_attempts": len(results),
                "completed_runs": sum(
                    bool(item.get("success")) for item in results
                ),
                "failed_runs": sum(
                    not bool(item.get("success")) for item in results
                ),
                "incomplete_groups": 0,
                "elapsed_seconds": round(
                    sum(item["elapsed_seconds"] for item in rows),
                    6,
                ),
                "parallel_workers": 1,
            },
        )
        print(
            f"  -> success={success} elapsed={elapsed:.3f}s "
            f"error={error}",
            flush=True,
        )

    merged_count = _merge_all_successful(manager)
    print(
        f"NCO rerun complete; report={report_path}; "
        f"merged_history={merged_count}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
