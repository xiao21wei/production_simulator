#!/usr/bin/env python3
"""Sync retested Neural NCO Barnes results into the model-test web history."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from web_app import SimulationManager  # noqa: E402


DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "DRL-LNS-code" / "results"
WEB_ROOT = PROJECT_ROOT / "log" / "model_test" / "latest"
MAPPING_PATH = PROJECT_ROOT / "datasets" / "AMJS.mapping.json"
NCO_HISTORY_PATH = WEB_ROOT / "models" / "lns__nco__p1.json"
CSV_PATH = WEB_ROOT / "lns_latest.csv"
INDEX_PATH = WEB_ROOT / "index.json"


def _latest_source_root() -> Path:
    candidates = sorted(
        path
        for path in DEFAULT_SOURCE_ROOT.glob("neural_nco_barnes_*")
        if (
            (path / "barnes_nco_summary.csv").is_file()
            and (path / "barnes_nco_details.json").is_file()
        )
    )
    if not candidates:
        raise FileNotFoundError("No Neural NCO Barnes result directory found.")
    return candidates[-1]


def _barnes_name_to_dataset_id() -> dict[str, str]:
    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    result = {}
    pattern = re.compile(r"^fjsp\.barnes\.(.+?)\.m\d+j\d+c\d+\.fjs$")
    for item in mapping.get("instances", []):
        if item.get("family_code") != "T1":
            continue
        match = pattern.fullmatch(str(item.get("old_name") or ""))
        if match is None:
            raise ValueError(
                f"Unexpected Barnes mapping name: {item.get('old_name')}"
            )
        result[match.group(1)] = Path(item["new_name"]).stem
    if len(result) != 21:
        raise ValueError(f"Expected 21 Barnes mappings, found {len(result)}.")
    return result


def _read_external_results(source_root: Path):
    summary_path = source_root / "barnes_nco_summary.csv"
    details_path = source_root / "barnes_nco_details.json"
    with summary_path.open(encoding="utf-8-sig", newline="") as stream:
        summary = {
            row["instance_name"]: row
            for row in csv.DictReader(stream)
        }
    details = {
        item["summary"]["instance_name"]: item
        for item in json.loads(details_path.read_text(encoding="utf-8"))
    }
    if summary.keys() != details.keys():
        raise ValueError("Barnes summary and details instances do not match.")
    if len(summary) != 21:
        raise ValueError(f"Expected 21 Barnes results, found {len(summary)}.")
    return summary, details


def _mapped_objective(values: dict) -> dict:
    return {
        "makespan": float(values["makespan"]),
        "energy": float(values["energy_consumption"]),
        "penalty": float(values["earliness_tardiness_cost"]),
    }


def _web_result(
    dataset_id: str,
    summary: dict,
    detail: dict,
) -> dict:
    external_result = detail["result"]
    selected = _mapped_objective(external_result["selected_solution"])
    fifo = _mapped_objective(external_result["fifo_baseline"])
    schedule = []
    for row in external_result.get("schedule", []):
        schedule.append(
            {
                **row,
                "job_id": int(row["job_id"]) + 1,
            }
        )
    return {
        "success": True,
        "method": "NCO",
        "method_key": "nco",
        "instance_name": dataset_id,
        "num_samples": int(summary["num_candidates"]),
        "seed": 42,
        "n_jobs": int(summary["num_jobs"]),
        "n_machines": int(summary["num_machines"]),
        "n_operations": int(summary["num_operations"]),
        "objectives": selected,
        "pareto_front": [
            _mapped_objective(point)
            for point in external_result.get("pareto_front", [])
        ],
        "delivery_cost": selected["penalty"],
        "initial_objectives": fifo,
        "fifo_objectives": fifo,
        "runtime_seconds": float(summary["actual_seconds"]),
        "process_runtime_seconds": float(summary["actual_seconds"]),
        "hypervolume": float(summary["hypervolume"]),
        "hypervolume_method": "hv_single_norm01",
        "hypervolume_normalization": "fifo_spt_ratio",
        "hypervolume_reference": "fifo_spt",
        "hypervolume_reference_ratio": 2.0,
        "additional_data_used": True,
        "delivery_cost_used": False,
        "feasible": True,
        "dataset": {
            "instance": f"{dataset_id}.fjs",
            "raw_file": summary["raw_path"],
            "additional_file": summary["add_path"],
        },
        "config": {
            "device": "cpu",
            "num_candidates": 105,
            "seed": 42,
            "model_path": str(
                PROJECT_ROOT
                / "DRL-LNS-code"
                / "NCO"
                / "models"
                / (
                    "10x5_mo_daniel_conditional_op_and_mch_"
                    "mak_ear_tar_cos_ene_con_MO.pth"
                )
            ),
            "requested_timeout_seconds": 60.0,
            "exceeded_requested_timeout": bool(
                summary["exceeded_requested_timeout"]
            ),
        },
        "schedule": schedule,
        "sequence": [],
    }


def _atomic_json_write(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.sync.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def sync(source_root: Path) -> Path:
    mapping = _barnes_name_to_dataset_id()
    summary, details = _read_external_results(source_root)
    if set(mapping) != set(summary):
        raise ValueError(
            "Barnes external instances do not match AMJS mapping: "
            f"external={sorted(set(summary) - set(mapping))}, "
            f"mapping={sorted(set(mapping) - set(summary))}"
        )

    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S_%fZ")
    updated_at = now.isoformat()
    backup_root = (
        PROJECT_ROOT
        / "log"
        / "model_test"
        / "backups"
        / f"barnes_nco_sync_{run_id}"
    )
    backup_root.mkdir(parents=True, exist_ok=False)
    for path in (CSV_PATH, NCO_HISTORY_PATH, INDEX_PATH):
        shutil.copy2(path, backup_root / path.name)

    document = json.loads(NCO_HISTORY_PATH.read_text(encoding="utf-8"))
    tasks = []
    results = []
    for instance_name in sorted(summary):
        dataset_id = mapping[instance_name]
        model_result = _web_result(
            dataset_id,
            summary[instance_name],
            details[instance_name],
        )
        task = {
            "dataset_id": dataset_id,
            "method": "nco",
            "process_id": 1,
            "options": {
                "timeout": 60,
                "num_candidates": 105,
                "seed": 42,
            },
        }
        batch_result = {
            "success": True,
            "test_type": "nco",
            "dataset_id": dataset_id,
            "process_id": 1,
            "method": "nco",
            "runs_requested": 1,
            "runs_completed": 1,
            "parameters": {
                "device": "cpu",
                "num_candidates": 105,
                "seed": 42,
                "timeout": 60.0,
            },
            "result": model_result,
        }
        tasks.append(task)
        results.append(batch_result)
        document.setdefault("datasets", {})[dataset_id] = {
            "dataset_id": dataset_id,
            "method": "nco",
            "suite": "lns",
            "process_id": 1,
            "updated_at": updated_at,
            "run_id": run_id,
            "success": True,
            "error": None,
            "task": task,
            "result": batch_result,
        }

    elapsed = sum(
        float(item["actual_seconds"]) for item in summary.values()
    )
    document.update(
        {
            "updated_at": updated_at,
            "latest_run_id": run_id,
            "execution": {
                "requested_jobs": 21,
                "completed_jobs": 21,
                "failed_jobs": 0,
                "run_attempts": 21,
                "completed_runs": 21,
                "failed_runs": 0,
                "incomplete_groups": 0,
                "elapsed_seconds": round(elapsed, 6),
                "parallel_workers": 1,
                "source_result_root": str(source_root),
            },
            "latest_run": {
                "run_id": run_id,
                "updated_at": updated_at,
                "tasks": tasks,
                "results": results,
            },
        }
    )
    _atomic_json_write(NCO_HISTORY_PATH, document)

    latest_csv = SimulationManager._write_model_test_suite_csv(
        WEB_ROOT,
        "lns",
        run_id=None,
        exclude_methods={"fifo_spt"},
    )
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    nco_entry = index.setdefault("models", {}).get("lns__nco__p1")
    if not isinstance(nco_entry, dict):
        raise ValueError("Web index does not contain lns__nco__p1.")
    nco_entry.update(
        {
            "updated_at": updated_at,
            "latest_run_id": run_id,
            "dataset_count": 21,
        }
    )
    index["latest_csv"] = str(latest_csv)
    _atomic_json_write(INDEX_PATH, index)
    return latest_csv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Directory containing barnes_nco_summary.csv and details JSON.",
    )
    args = parser.parse_args()
    source_root = (
        args.source.resolve()
        if args.source is not None
        else _latest_source_root()
    )
    latest_csv = sync(source_root)
    print(f"Synced Barnes NCO results from {source_root}")
    print(f"Updated web CSV: {latest_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
