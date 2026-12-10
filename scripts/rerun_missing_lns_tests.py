#!/usr/bin/env python3
"""Serially rerun missing LNS comparison groups without outer timeouts."""

from __future__ import annotations

import csv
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


METHODS = ("lns", "drl", "nco", "nsga2", "nsga3")
RECOVERY_NUM_SAMPLES = {
    "lns": 20,
    "drl": 20,
}
COLUMNS = (
    "started_at",
    "finished_at",
    "dataset_id",
    "method",
    "process_id",
    "requested_timeout_sec",
    "num_samples",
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


def _load_missing(manager):
    models_dir = manager.model_test_history_root / "latest" / "models"
    latest = {}
    datasets = set()
    for method in METHODS:
        file_key = (
            f"lns__{manager._model_test_file_key(method)}"
            f"__p1.json"
        )
        path = models_dir / file_key
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        latest_run = document.get("latest_run", {})
        results = {
            item.get("dataset_id"): item
            for item in latest_run.get("results", [])
            if isinstance(item, dict)
        }
        tasks = {
            item.get("dataset_id"): item
            for item in latest_run.get("tasks", [])
            if isinstance(item, dict)
        }
        latest[method] = (results, tasks)
        datasets.update(results)
        datasets.update(tasks)

    missing = []
    for dataset_id in sorted(datasets):
        for method in METHODS:
            results, tasks = latest.get(method, ({}, {}))
            result = results.get(dataset_id)
            model_result = (
                result.get("result", {})
                if isinstance(result, dict)
                else {}
            )
            if (
                isinstance(result, dict)
                and result.get("success", False)
                and isinstance(model_result, dict)
                and model_result.get("objectives") is not None
            ):
                continue
            task = tasks.get(dataset_id, {})
            options = dict(task.get("options") or {})
            missing.append(
                {
                    "dataset_id": dataset_id,
                    "method": method,
                    "process_id": int(task.get("process_id", 1)),
                    "options": options,
                }
            )
    return missing


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _persist_progress(manager, tasks, results, elapsed_seconds):
    if not tasks:
        return
    execution = {
        "requested_jobs": len(tasks),
        "completed_jobs": sum(
            bool(result.get("success")) for result in results
        ),
        "failed_jobs": sum(
            not bool(result.get("success")) for result in results
        ),
        "run_attempts": len(results),
        "completed_runs": sum(
            bool(result.get("success")) for result in results
        ),
        "failed_runs": sum(
            not bool(result.get("success")) for result in results
        ),
        "incomplete_groups": 0,
        "elapsed_seconds": elapsed_seconds,
        "parallel_workers": 1,
    }
    manager._persist_model_test_batch(
        "lns",
        tasks,
        results,
        execution,
    )


def _merge_all_successful_results(manager):
    models_dir = manager.model_test_history_root / "latest" / "models"
    tasks = []
    results = []
    for method in METHODS:
        path = (
            models_dir
            / f"lns__{manager._model_test_file_key(method)}__p1.json"
        )
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        for dataset_id, entry in sorted(
            document.get("datasets", {}).items()
        ):
            task_result = entry.get("result")
            task = entry.get("task")
            model_result = (
                task_result.get("result", {})
                if isinstance(task_result, dict)
                else {}
            )
            if (
                not isinstance(task, dict)
                or not isinstance(task_result, dict)
                or not task_result.get("success")
                or not isinstance(model_result, dict)
                or model_result.get("objectives") is None
            ):
                continue
            tasks.append(
                {
                    **task,
                    "dataset_id": dataset_id,
                    "method": method,
                }
            )
            results.append(task_result)
    if tasks:
        _persist_progress(manager, tasks, results, 0.0)
    return len(tasks)


def main():
    manager = SimulationManager(
        DEFAULT_CONFIG_PATH,
        speed=5,
        realtime=False,
    )
    missing = _load_missing(manager)
    if not missing:
        print("No missing LNS comparison groups.", flush=True)
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    report_path = (
        manager.model_test_history_root
        / "rerun"
        / f"missing_lns_{stamp}.csv"
    )
    print(
        f"Rerunning {len(missing)} groups; report={report_path}",
        flush=True,
    )

    # Recovery runs intentionally have no outer subprocess timeout. The solver's
    # own time limit still returns its first available result.
    original_run = subprocess.run

    def run_without_timeout(*args, **kwargs):
        kwargs["timeout"] = None
        return original_run(*args, **kwargs)

    subprocess.run = run_without_timeout
    rows = []
    recovered_tasks = []
    recovered_results = []
    for index, item in enumerate(missing, start=1):
        options = dict(item["options"])
        options["timeout"] = float(options.get("timeout", 60.0))
        if item["method"] in RECOVERY_NUM_SAMPLES:
            options["num_samples"] = RECOVERY_NUM_SAMPLES[item["method"]]
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        print(
            f"[{index}/{len(missing)}] {item['dataset_id']} "
            f"{item['method']} timeout={options['timeout']:g} "
            f"samples={options.get('num_samples', 'default')}",
            flush=True,
        )
        try:
            result = manager.test_lns_suite_model(
                dataset_id=item["dataset_id"],
                process_id=item["process_id"],
                method=item["method"],
                **options,
            )
            error = result.get("error")
        except Exception as exc:
            result = {
                "success": False,
                "dataset_id": item["dataset_id"],
                "method": item["method"],
                "error": str(exc),
            }
            error = str(exc)
        elapsed = time.monotonic() - started
        finished_at = datetime.now(timezone.utc).isoformat()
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
        if success and objectives and fifo:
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
            "finished_at": finished_at,
            "dataset_id": item["dataset_id"],
            "method": item["method"],
            "process_id": item["process_id"],
            "requested_timeout_sec": options["timeout"],
            "num_samples": options.get("num_samples"),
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
        task = {
            "dataset_id": item["dataset_id"],
            "method": item["method"],
            "process_id": item["process_id"],
            "options": {
                key: value for key, value in options.items()
                if key != "timeout"
            },
        }
        recovered_tasks.append(task)
        recovered_results.append(result)
        _persist_progress(
            manager,
            recovered_tasks,
            recovered_results,
            round(sum(row["elapsed_seconds"] for row in rows), 6),
        )
        print(
            f"  -> success={success} elapsed={elapsed:.3f}s "
            f"error={error}",
            flush=True,
        )

    print(f"Recovery complete; report={report_path}", flush=True)
    merged_count = _merge_all_successful_results(manager)
    print(
        f"Merged successful history groups={merged_count}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
