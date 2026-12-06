"""HCPGA deployment engine mirroring the HLS ``predict`` API."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

from HLS_test.nsga2_engine import NSGA2DeploymentEngine


PACKAGE_ROOT = Path(__file__).resolve().parent
HCPGA_ROOT = PACKAGE_ROOT / "hcpga"


def _load_hcpga_inference():
    """Load HCPGA inference without relying on the shared ``inference`` name."""
    path = HCPGA_ROOT / "inference.py"
    spec = importlib.util.spec_from_file_location(
        "hcpga_inference_module",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load HCPGA inference module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HCPGADeploymentEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def predict(self, request: dict[str, Any] | None) -> dict[str, Any]:
        request = request or {}
        raw_lines = request.get("raw_lines")
        if not isinstance(raw_lines, str) or not raw_lines.strip():
            raise ValueError("raw_lines must be a non-empty string")
        instance_name = NSGA2DeploymentEngine._safe_instance_name(
            request.get("instance_name")
        )
        total_time_seconds = int(
            request.get(
                "total_time_seconds",
                self.config.get("inference", {}).get(
                    "default_total_time_seconds",
                    60,
                ),
            )
        )
        if total_time_seconds < 1:
            raise ValueError("total_time_seconds must be positive")
        jobs, dimensions = NSGA2DeploymentEngine._parse_raw(raw_lines)

        sys.path.insert(0, str(HCPGA_ROOT))
        sys.path.insert(0, str(HCPGA_ROOT / "code"))
        sys.modules.pop("code", None)
        try:
            HCPGASolver = _load_hcpga_inference().HCPGASolver
            started_at = time.monotonic()
            solver = HCPGASolver(time_budget=total_time_seconds)
            result = solver.solve(
                raw_lines,
                seed=int(request.get("seed", 42)),
                time_budget=total_time_seconds,
            )
            elapsed = time.monotonic() - started_at
        finally:
            sys.path.pop(0)
            sys.path.pop(0)

        schedule = []
        for row in result.get("schedule", []):
            start_time = float(row["start"])
            end_time = float(row["end"])
            schedule.append(
                {
                    "job_id": int(row["job"]),
                    "operation_index": int(row["operation_in_job"]),
                    "operation_id": len(schedule),
                    "machine_id": int(row["machine"]),
                    "start_time": start_time,
                    "end_time": end_time,
                    "processing_time": end_time - start_time,
                }
            )
        schedule.sort(
            key=lambda item: (
                item["start_time"],
                item["machine_id"],
                item["job_id"],
                item["operation_index"],
            )
        )
        self._validate_schedule(schedule, jobs)
        return {
            "success": bool(result.get("solved", True)),
            "instance_name": instance_name,
            "model": "HCPGA",
            "device": "cpu",
            "n_jobs": dimensions["num_jobs"],
            "n_machines": dimensions["num_machines"],
            "n_operations": dimensions["num_operations"],
            "objectives": {"makespan": int(result.get("makespan", 0))},
            "runtime_seconds": round(elapsed, 3),
            "seed": int(request.get("seed", 42)),
            "copt_enabled": False,
            "additional_data_used": False,
            "additional_data_valid": False,
            "feasible": bool(result.get("solved", True)),
            "schedule": schedule,
        }

    @staticmethod
    def _validate_schedule(schedule, jobs):
        expected = {
            (job_id, operation_id)
            for job_id, job in enumerate(jobs)
            for operation_id in range(len(job))
        }
        actual = {
            (int(row["job_id"]), int(row["operation_index"]))
            for row in schedule
        }
        if (
            len(actual) != len(schedule)
            or actual != expected
        ):
            raise RuntimeError(
                "HCPGA returned duplicate or missing operations"
            )

        by_job = {}
        by_machine = {}
        for row in schedule:
            job_id = int(row["job_id"])
            operation_id = int(row["operation_index"])
            machine_id = int(row["machine_id"])
            options = dict(jobs[job_id][operation_id])
            if machine_id + 1 not in options:
                raise RuntimeError(
                    "HCPGA selected an ineligible machine"
                )
            expected_duration = options[machine_id + 1]
            actual_duration = (
                float(row["end_time"]) - float(row["start_time"])
            )
            if actual_duration != expected_duration:
                raise RuntimeError(
                    "HCPGA returned an invalid processing duration"
                )
            by_job.setdefault(job_id, []).append(row)
            by_machine.setdefault(machine_id, []).append(row)

        for rows in by_machine.values():
            rows.sort(key=lambda row: float(row["start_time"]))
            if any(
                float(left["end_time"]) > float(right["start_time"])
                for left, right in zip(rows, rows[1:])
            ):
                raise RuntimeError(
                    "HCPGA schedule contains overlapping machine work"
                )
        for rows in by_job.values():
            rows.sort(key=lambda row: int(row["operation_index"]))
            if any(
                float(left["end_time"]) > float(right["start_time"])
                for left, right in zip(rows, rows[1:])
            ):
                raise RuntimeError(
                    "HCPGA schedule violates job precedence"
                )
