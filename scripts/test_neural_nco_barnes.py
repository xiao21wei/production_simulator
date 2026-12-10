#!/usr/bin/env python3
"""Run the Neural multi-objective NCO method on all Barnes instances.

The solver implementation is the raw/add-aware NCO package under
``DRL-LNS-code/NCO``. The requested 60-second budget is recorded for every
instance, but no process-level timeout is applied: if the first solution has
not arrived by 60 seconds, inference continues until it does.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOLVER_ROOT = PROJECT_ROOT / "DRL-LNS-code"
NCO_ROOT = SOLVER_ROOT / "NCO"
RAW_ROOT = SOLVER_ROOT / "datasets" / "raw" / "Barnes"
ADD_ROOT = SOLVER_ROOT / "datasets" / "add" / "Barnes"

NUM_CANDIDATES = 105
REQUESTED_TIMEOUT_SECONDS = 60.0
SEED = 42

SUMMARY_COLUMNS = (
    "instance_name",
    "raw_path",
    "add_path",
    "num_jobs",
    "num_machines",
    "num_operations",
    "requested_timeout_seconds",
    "actual_seconds",
    "first_result_elapsed_seconds",
    "exceeded_requested_timeout",
    "success",
    "error",
    "num_candidates",
    "pareto_size",
    "makespan",
    "earliness_tardiness_cost",
    "energy_consumption",
    "hypervolume",
    "hypervolume_method",
    "hypervolume_reference_ratio",
    "fifo_makespan",
    "fifo_earliness_tardiness_cost",
    "fifo_energy_consumption",
)


def _load_inference_module():
    inference_path = NCO_ROOT / "inference.py"
    spec = importlib.util.spec_from_file_location(
        "neural_nco_inference",
        inference_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load NCO inference module: {inference_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_hv_function():
    if str(SOLVER_ROOT) not in sys.path:
        sys.path.insert(0, str(SOLVER_ROOT))
    from eval.moo_metrics import hv_single_norm01

    return hv_single_norm01


def _load_instance_metadata(raw_path: Path, add_path: Path) -> dict:
    """Read dimensions through the repository's raw/add loader."""
    if str(SOLVER_ROOT) not in sys.path:
        sys.path.insert(0, str(SOLVER_ROOT))
    from common.instance import load_instance

    instance = load_instance(str(raw_path), str(add_path))
    return {
        "num_jobs": instance.num_jobs,
        "num_machines": instance.num_mas,
        "num_operations": instance.num_opes,
    }


def _write_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_details(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2)


def _normalized_hypervolume(result: dict) -> float | None:
    selected = result.get("selected_solution") or {}
    fifo = result.get("fifo_baseline") or {}
    required = (
        selected.get("makespan"),
        selected.get("earliness_tardiness_cost"),
        selected.get("energy_consumption"),
        fifo.get("makespan"),
        fifo.get("earliness_tardiness_cost"),
        fifo.get("energy_consumption"),
    )
    if any(value is None for value in required):
        return None
    objective = required[:3]
    fifo_objective = required[3:]
    return float(_load_hv_function()(objective, fifo_objective, ref_ratio=2.0))


def _recalculate_existing(output_root: Path) -> int:
    summary_path = output_root / "barnes_nco_summary.csv"
    details_path = output_root / "barnes_nco_details.json"
    progress_path = output_root / "progress.json"
    details = json.loads(details_path.read_text(encoding="utf-8"))

    for detail in details:
        result = detail.get("result") or {}
        hv_value = _normalized_hypervolume(result)
        result["solver_selected_hypervolume"] = result.get(
            "selected_hypervolume"
        )
        result["hypervolume"] = hv_value
        result["hypervolume_method"] = "hv_single_norm01"
        result["hypervolume_reference_ratio"] = 2.0

        row = detail["summary"]
        row["hypervolume"] = hv_value
        row["hypervolume_method"] = "hv_single_norm01"
        row["hypervolume_reference_ratio"] = 2.0

    _write_summary(summary_path, [detail["summary"] for detail in details])
    _write_details(details_path, details)
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress["hypervolume_method"] = "hv_single_norm01"
    progress["hypervolume_reference_ratio"] = 2.0
    progress_path.write_text(
        json.dumps(progress, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Recalculated {len(details)} HV values with hv_single_norm01: "
        f"{summary_path}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test Neural NCO on Barnes or recalculate existing HV."
    )
    parser.add_argument(
        "--recalculate-existing",
        type=Path,
        default=None,
        help="Existing result directory whose HV values should be recalculated.",
    )
    args = parser.parse_args()
    if args.recalculate_existing is not None:
        return _recalculate_existing(args.recalculate_existing.resolve())

    if not NCO_ROOT.is_dir():
        raise FileNotFoundError(f"NCO implementation not found: {NCO_ROOT}")

    raw_files = sorted(RAW_ROOT.rglob("*.fjs"))
    add_files = sorted(ADD_ROOT.rglob("*.fjs"))
    raw_names = {path.relative_to(RAW_ROOT) for path in raw_files}
    add_names = {path.relative_to(ADD_ROOT) for path in add_files}
    if raw_names != add_names:
        missing_add = sorted(raw_names - add_names)
        missing_raw = sorted(add_names - raw_names)
        raise RuntimeError(
            "Barnes raw/add pairs do not match: "
            f"missing add={missing_add}, missing raw={missing_raw}"
        )
    if len(raw_files) != 21:
        raise RuntimeError(
            f"Expected 21 Barnes instances, found {len(raw_files)} under {RAW_ROOT}"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = SOLVER_ROOT / "results" / f"neural_nco_barnes_{stamp}"
    output_root.mkdir(parents=True, exist_ok=False)
    summary_path = output_root / "barnes_nco_summary.csv"
    details_path = output_root / "barnes_nco_details.json"
    progress_path = output_root / "progress.json"

    os.environ["NCO_DEVICE"] = "cpu"
    inference = _load_inference_module()
    _load_hv_function()
    solver = inference.NCOSolver(
        device="cpu",
        data_source="BenchData",
        num_candidates=NUM_CANDIDATES,
        seed=SEED,
    )

    rows: list[dict] = []
    details: list[dict] = []
    total = len(raw_files)
    batch_started_at = datetime.now(timezone.utc).isoformat()
    batch_started = time.monotonic()
    print(
        f"Testing {total} Barnes raw/add pairs with Neural NCO on CPU; "
        f"requested budget={REQUESTED_TIMEOUT_SECONDS:g}s; output={output_root}",
        flush=True,
    )

    for index, raw_relative in enumerate(
        sorted(path.relative_to(RAW_ROOT) for path in raw_files),
        start=1,
    ):
        raw_path = RAW_ROOT / raw_relative
        add_path = ADD_ROOT / raw_relative
        instance_name = raw_path.stem
        print(
            f"[{index}/{total}] {instance_name}",
            flush=True,
        )

        metadata = _load_instance_metadata(raw_path, add_path)
        raw_text = raw_path.read_text(encoding="utf-8")
        add_text = add_path.read_text(encoding="utf-8")
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        error = ""
        result = None
        try:
            # No process timeout: inference continues until its first result.
            result = solver.solve(raw_text, add_data_text=add_text, seed=SEED)
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        finished_at = datetime.now(timezone.utc).isoformat()

        selected = (result or {}).get("selected_solution") or {}
        fifo = (result or {}).get("fifo_baseline") or {}
        pareto_front = (result or {}).get("pareto_front") or []
        success = not error and bool(selected)
        hypervolume = (
            _normalized_hypervolume(result)
            if success and result is not None
            else None
        )
        if result is not None:
            result["solver_selected_hypervolume"] = result.get(
                "selected_hypervolume"
            )
            result["hypervolume"] = hypervolume
            result["hypervolume_method"] = "hv_single_norm01"
            result["hypervolume_reference_ratio"] = 2.0
        row = {
            "instance_name": instance_name,
            "raw_path": str(raw_path),
            "add_path": str(add_path),
            **metadata,
            "requested_timeout_seconds": REQUESTED_TIMEOUT_SECONDS,
            "actual_seconds": round(elapsed, 6),
            "first_result_elapsed_seconds": round(elapsed, 6) if success else None,
            "exceeded_requested_timeout": elapsed > REQUESTED_TIMEOUT_SECONDS,
            "success": success,
            "error": error,
            "num_candidates": NUM_CANDIDATES,
            "pareto_size": len(pareto_front),
            "makespan": selected.get("makespan"),
            "earliness_tardiness_cost": selected.get(
                "earliness_tardiness_cost"
            ),
            "energy_consumption": selected.get("energy_consumption"),
            "hypervolume": hypervolume,
            "hypervolume_method": "hv_single_norm01",
            "hypervolume_reference_ratio": 2.0,
            "fifo_makespan": fifo.get("makespan"),
            "fifo_earliness_tardiness_cost": fifo.get(
                "earliness_tardiness_cost"
            ),
            "fifo_energy_consumption": fifo.get("energy_consumption"),
        }
        rows.append(row)
        details.append(
            {
                "summary": row,
                "started_at": started_at,
                "finished_at": finished_at,
                "result": result,
            }
        )
        _write_summary(summary_path, rows)
        _write_details(details_path, details)
        progress = {
            "batch_started_at": batch_started_at,
            "updated_at": finished_at,
            "completed": len(rows),
            "total": total,
            "successful": sum(bool(item["success"]) for item in rows),
            "failed": sum(not bool(item["success"]) for item in rows),
            "exceeded_60_seconds": sum(
                bool(item["exceeded_requested_timeout"]) for item in rows
            ),
            "elapsed_seconds": round(time.monotonic() - batch_started, 6),
            "current_instance": instance_name,
        }
        progress_path.write_text(
            json.dumps(progress, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"  success={success} actual={elapsed:.3f}s "
            f"over_60={elapsed > REQUESTED_TIMEOUT_SECONDS} "
            f"HV={row['hypervolume']} error={error or '-'}",
            flush=True,
        )

    failed = [row["instance_name"] for row in rows if not row["success"]]
    print(
        f"Completed {len(rows)}/{total}; failed={failed}; "
        f"summary={summary_path}; details={details_path}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
