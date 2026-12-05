"""Deployment engine for the six priority dispatching rules."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from HLS_test.nsga2_engine import NSGA2DeploymentEngine


PACKAGE_ROOT = Path(__file__).resolve().parent
RULE_ROOT = PACKAGE_ROOT / "rule"


class RuleDeploymentEngine:
    def __init__(self, config: dict[str, Any], rule: str) -> None:
        self.config = config
        self.rule = rule

    def predict(self, request: dict[str, Any] | None) -> dict[str, Any]:
        request = request or {}
        raw_lines = request.get("raw_lines")
        if not isinstance(raw_lines, str) or not raw_lines.strip():
            raise ValueError("raw_lines must be a non-empty string")
        instance_name = NSGA2DeploymentEngine._safe_instance_name(
            request.get("instance_name")
        )

        sys.path.insert(0, str(RULE_ROOT))
        try:
            from rule_solver import solve
        finally:
            sys.path.pop(0)

        started_at = time.monotonic()
        result = solve(raw_lines, self.rule)
        elapsed = time.monotonic() - started_at
        schedule = []
        for row in result.get("schedule", []):
            start_time = float(row["start"])
            end_time = float(row["end"])
            schedule.append(
                {
                    "job_id": int(row["job"]),
                    "operation_index": int(row["operation_in_job"]),
                    "operation_id": int(row["operation"]),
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
        return {
            "success": True,
            "instance_name": instance_name,
            "model": self.rule,
            "device": "cpu",
            "n_jobs": int(result.get("num_jobs", 0)),
            "n_machines": int(result.get("num_machines", 0)),
            "n_operations": int(result.get("num_operations", 0)),
            "objectives": {"makespan": int(result.get("makespan", 0))},
            "runtime_seconds": round(elapsed, 3),
            "seed": int(request.get("seed", 0)),
            "copt_enabled": False,
            "additional_data_used": False,
            "additional_data_valid": False,
            "feasible": True,
            "schedule": schedule,
        }
