"""DRL deployment engine mirroring the HLS ``predict`` API."""

from __future__ import annotations

import importlib.util
import sys
import time
import warnings
import contextlib
import io
from pathlib import Path
from typing import Any

from HLS_test.nsga2_engine import NSGA2DeploymentEngine


PACKAGE_ROOT = Path(__file__).resolve().parent
DRL_ROOT = PACKAGE_ROOT / "drl"

warnings.filterwarnings("ignore")


def _load_drl_inference():
    """Load DRL inference without relying on the shared ``inference`` name."""
    path = DRL_ROOT / "inference.py"
    spec = importlib.util.spec_from_file_location(
        "hls_drl_inference_module",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load DRL inference module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job_ops_index(jobs, job_id, operation_index):
    """Return the job-major operation index used by Gantt data."""
    return sum(len(jobs[index]) for index in range(job_id)) + int(
        operation_index
    )


class DRLDeploymentEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def predict(self, request: dict[str, Any] | None) -> dict[str, Any]:
        request = request or {}
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")
        raw_lines = request.get("raw_lines")
        if not isinstance(raw_lines, str) or not raw_lines.strip():
            raise ValueError("raw_lines must be a non-empty string")

        jobs, dimensions = NSGA2DeploymentEngine._parse_raw(raw_lines)
        instance_name = NSGA2DeploymentEngine._safe_instance_name(
            request.get("instance_name")
        )
        sample = bool(request.get("sample", True))
        num_samples = int(request.get("num_samples", 20))
        if num_samples < 1:
            raise ValueError("num_samples must be positive")

        sys.path.insert(0, str(DRL_ROOT))
        sys.path.insert(0, str(DRL_ROOT / "lib"))
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                DRLSolver = _load_drl_inference().DRLSolver
            started_at = time.monotonic()
            solver = DRLSolver(
                device="cpu",
                sample=sample,
                num_samples=num_samples,
            )
            raw_result = solver.solve(raw_lines, sample=sample)
            elapsed = time.monotonic() - started_at
        finally:
            sys.path.pop(0)
            sys.path.pop(0)

        schedule = []
        for row in raw_result.get("schedule", []):
            job_id = int(row["job"])
            operation_in_job = int(row["operation_in_job"])
            machine_id = int(row["machine"])
            start_time = float(row["start"])
            end_time = float(row["end"])
            operation_id = job_ops_index(jobs, job_id, operation_in_job)
            schedule.append(
                {
                    "job_id": job_id,
                    "operation_index": operation_in_job,
                    "operation_id": operation_id,
                    "machine_id": machine_id,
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
            "model": "DRL",
            "device": "cpu",
            "n_jobs": dimensions["num_jobs"],
            "n_machines": dimensions["num_machines"],
            "n_operations": dimensions["num_operations"],
            "objectives": {"makespan": int(raw_result.get("makespan", 0))},
            "runtime_seconds": round(elapsed, 3),
            "seed": int(request.get("seed", 0)),
            "copt_enabled": False,
            "additional_data_used": False,
            "additional_data_valid": False,
            "feasible": bool(raw_result.get("feasible", True)),
            "schedule": schedule,
        }
