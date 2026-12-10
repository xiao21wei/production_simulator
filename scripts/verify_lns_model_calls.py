#!/usr/bin/env python3
"""Verify the Web LNS comparison calls against a saved result snapshot."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.config import DEFAULT_CONFIG_PATH  # noqa: E402
from web_app import SimulationManager  # noqa: E402


METHODS = ("lns", "drl", "nco", "nsga2", "nsga3")
DATASET_IDS = ("AMJS.T1.001", "AMJS.T1.008", "AMJS.T1.015")
METRICS = ("makespan", "energy", "penalty", "hypervolume")


def _load_snapshot(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {
        (row["dataset_id"], row["method"]): row
        for row in rows
    }
    ranges = {}
    for method in METHODS:
        method_rows = [
            row for row in rows if row["method"] == method
        ]
        ranges[method] = {
            metric: (
                min(float(row[metric]) for row in method_rows),
                max(float(row[metric]) for row in method_rows),
            )
            for metric in METRICS
        }
    return indexed, ranges


def _options(method: str) -> dict:
    options = {
        "timeout": 60,
        "allow_first_feasible_overrun": True,
    }
    if method == "drl":
        options.update({"num_samples": 20, "seed": 42})
    elif method == "nco":
        options.update({"num_candidates": 105, "seed": 42})
    elif method in {"nsga2", "nsga3"}:
        options["seed"] = 42
    return options


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--dataset-id",
        action="append",
        default=None,
    )
    args = parser.parse_args()
    snapshot_path = args.snapshot.resolve()
    dataset_ids = tuple(args.dataset_id or DATASET_IDS)
    snapshot_rows, snapshot_ranges = _load_snapshot(snapshot_path)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_root = (
        PROJECT_ROOT
        / "log"
        / "model_test"
        / "verification"
        / f"lns_call_sync_{stamp}"
    )
    output_root.mkdir(parents=True, exist_ok=False)
    manager = SimulationManager(
        DEFAULT_CONFIG_PATH,
        speed=5,
        realtime=False,
    )
    # Verification calls must actually execute; do not alter Web history.
    manager._persist_model_test_batch = lambda *args, **kwargs: None

    results = []
    rows = []
    total = len(dataset_ids) * len(METHODS)
    index = 0
    for dataset_id in dataset_ids:
        for method in METHODS:
            index += 1
            print(
                f"[{index}/{total}] {dataset_id} {method}",
                flush=True,
            )
            started = time.monotonic()
            try:
                payload = manager.test_lns_suite_model(
                    dataset_id=dataset_id,
                    process_id=1,
                    method=method,
                    **_options(method),
                )
                error = ""
            except Exception as exc:  # noqa: BLE001
                payload = {
                    "success": False,
                    "dataset_id": dataset_id,
                    "method": method,
                    "error": str(exc),
                }
                error = f"{type(exc).__name__}: {exc}"
            elapsed = time.monotonic() - started
            result = (payload.get("result") or {})
            objectives = result.get("objectives") or {}
            row = {
                "dataset_id": dataset_id,
                "method": method,
                "success": bool(payload.get("success")),
                "error": error,
                "elapsed_seconds": round(elapsed, 6),
                "makespan": objectives.get("makespan"),
                "energy": objectives.get("energy"),
                "penalty": objectives.get("penalty"),
                "hypervolume": result.get("hypervolume"),
            }
            rows.append(row)
            results.append(
                {
                    "dataset_id": dataset_id,
                    "method": method,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": round(elapsed, 6),
                    "payload": payload,
                }
            )
            (output_root / "results.json").write_text(
                json.dumps(results, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"  success={row['success']} elapsed={elapsed:.3f}s "
                f"MK={row['makespan']} EN={row['energy']} "
                f"PEN={row['penalty']} HV={row['hypervolume']} "
                f"error={error or '-'}",
                flush=True,
            )

    with (output_root / "results.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "dataset_id",
                "method",
                "success",
                "error",
                "elapsed_seconds",
                "makespan",
                "energy",
                "penalty",
                "hypervolume",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)

    comparisons = []
    for row in rows:
        method_ranges = snapshot_ranges[row["method"]]
        metric_checks = {}
        for metric in METRICS:
            value = row.get(metric)
            lower, upper = method_ranges[metric]
            metric_checks[metric] = {
                "value": value,
                "snapshot_min": lower,
                "snapshot_max": upper,
                "within_snapshot_range": (
                    value is not None
                    and lower <= float(value) <= upper
                ),
            }
        historical = snapshot_rows.get(
            (row["dataset_id"], row["method"]),
            {},
        )
        comparisons.append(
            {
                "dataset_id": row["dataset_id"],
                "method": row["method"],
                "checks": metric_checks,
                "snapshot_values": {
                    metric: historical.get(metric)
                    for metric in METRICS
                },
            }
        )
    (output_root / "comparison.json").write_text(
        json.dumps(
            {
                "snapshot": str(snapshot_path),
                "snapshot_ranges": snapshot_ranges,
                "comparisons": comparisons,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Verification output={output_root}", flush=True)
    return 0 if all(row["success"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
