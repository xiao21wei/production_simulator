"""Client wrapper for FIFO+SPT and DRL-construction baselines."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from simulator.construction import resolve_construction_paths
from simulator.dataset import load_model_additional_text
from simulator.drl_lns import (
    DRLLNSError,
    _absolute_path,
    resolve_python_executable,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOLVER_ROOT = PROJECT_ROOT / "DRL-LNS-code"
DEFAULT_CONFIG_PATH = DEFAULT_SOLVER_ROOT / "config_lns_benchmark.json"


def _load_json_object(path, label):
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return payload


def solve_baseline(
    raw_file,
    additional_file=None,
    delivery_cost_file=None,
    *,
    method="fifo_spt",
    dataset_root=None,
    process_id=1,
    solver_root=None,
    config_path=None,
    python_executable=None,
    timeout=120,
    allow_first_feasible_overrun=False,
    num_samples=1,
    seed=42,
    model_path=None,
):
    """Run FIFO+SPT or DRL-construction for one MO-FJSP instance."""
    method = str(method).strip().lower()
    if method not in {"fifo_spt", "drl"}:
        raise ValueError("method must be 'fifo_spt' or 'drl'.")

    paths = resolve_construction_paths(
        dataset_root=dataset_root,
        raw_file=raw_file,
        additional_file=additional_file,
        delivery_cost_file=delivery_cost_file,
        process_id=process_id,
    )
    solver_root_path = _absolute_path(solver_root or DEFAULT_SOLVER_ROOT)
    runner_config_path = (
        Path(config_path).expanduser()
        if config_path is not None
        else DEFAULT_CONFIG_PATH.resolve()
    )
    if not runner_config_path.is_absolute():
        runner_config_path = (PROJECT_ROOT / runner_config_path).resolve()
    runner_config = _load_json_object(
        runner_config_path,
        "baseline runner config",
    )
    base_config_path = _absolute_path(
        runner_config.get("config_path", "config.json"),
        base=solver_root_path,
    )
    resolved_model = _absolute_path(
        model_path or runner_config.get("model_path", ""),
        base=solver_root_path,
    )
    if method == "drl" and not resolved_model.is_file():
        raise FileNotFoundError(f"DRL model checkpoint not found: {resolved_model}")

    # The DRL baseline does not expose an internal iteration deadline. The
    # requested timeout remains the reported search budget, while the process
    # allowance also covers model loading, serialization, and parallel CPU
    # contention.
    process_timeout = (
        None
        if allow_first_feasible_overrun
        else max(float(timeout) + 10.0, 30.0)
    )
    python_path = resolve_python_executable(python_executable)
    raw_path = Path(paths["raw_file"])
    additional_path = Path(paths["additional_file"])
    delivery_path = (
        Path(paths["delivery_cost_file"])
        if paths["delivery_cost_file"]
        else None
    )

    with tempfile.TemporaryDirectory(prefix="baseline_") as temp_dir:
        root = Path(temp_dir)
        raw_dir = root / "raw"
        add_dir = root / "add"
        output_dir = root / "output"
        raw_dir.mkdir()
        add_dir.mkdir()
        output_dir.mkdir()

        raw_text = raw_path.read_text(encoding="utf-8")
        merged_additional = load_model_additional_text(
            raw_path,
            additional_path,
            delivery_path,
        )
        (raw_dir / raw_path.name).write_text(
            raw_text,
            encoding="utf-8",
        )
        (add_dir / raw_path.name).write_text(
            merged_additional,
            encoding="utf-8",
        )
        temporary_config = root / "baseline_config.json"
        temporary_config.write_text(
            json.dumps(runner_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        command = [
            python_path,
            str(solver_root_path / "run_baseline.py"),
            "--config",
            str(temporary_config),
            "--base_config",
            str(base_config_path),
            "--raw_dir",
            str(raw_dir),
            "--add_dir",
            str(add_dir),
            "--output_dir",
            str(output_dir),
            "--method",
            method,
            "--only_rel_files",
            raw_path.name,
            "--num_sample",
            str(num_samples),
        ]
        if method == "drl":
            command.extend(
                [
                    "--model_path",
                    str(resolved_model),
                ]
            )
        environment = os.environ.copy()
        environment.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
        environment["OMP_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["NUMEXPR_NUM_THREADS"] = "1"
        environment["PYTHONHASHSEED"] = str(seed)
        import subprocess
        started_at = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=solver_root_path,
                check=False,
                capture_output=True,
                text=True,
                timeout=process_timeout,
                env=environment,
            )
        except subprocess.TimeoutExpired as exc:
            raise DRLLNSError(
                f"baseline solver exceeded the {timeout:g}s budget."
            ) from exc
        except OSError as exc:
            raise DRLLNSError(f"Could not start baseline solver: {exc}") from exc
        if completed.returncode != 0:
            detail = (
                completed.stderr.strip()
                or completed.stdout.strip()
                or "unknown solver error"
            )
            raise DRLLNSError(
                f"baseline solver exited with status {completed.returncode}: "
                f"{detail[-3000:]}"
            )
        result_document = _load_json_object(
            output_dir / "baseline_result.json",
            "baseline result",
        )
        results = result_document.get("results", [])
        if not results:
            raise DRLLNSError("baseline solver returned no results.")
        row = results[0]
        schedule = row.get("schedule")
        if not isinstance(schedule, list) or not schedule:
            raise DRLLNSError("baseline solver returned no schedule.")

    objectives = row["objectives"]
    return {
        "success": True,
        "method": row.get("method", method.upper()),
        "method_key": method,
        "instance_name": raw_path.stem,
        "num_samples": num_samples,
        "seed": seed,
        "n_jobs": int(row["num_jobs"]),
        "n_machines": int(row["num_mas"]),
        "n_operations": len(schedule),
        "objectives": objectives,
        "pareto_front": row.get("pareto_front", []),
        "delivery_cost": objectives.get("penalty"),
        "initial_objectives": row.get("initial_objectives"),
        "fifo_objectives": row.get("fifo_objectives"),
        "runtime_seconds": row.get("runtime_seconds"),
        "hypervolume": row.get("hypervolume"),
        "process_runtime_seconds": round(
            time.monotonic() - started_at,
            3,
        ),
        "additional_data_used": True,
        "delivery_cost_used": delivery_path is not None,
        "feasible": True,
        "dataset": paths,
        "config": {
            "runner_config": str(runner_config_path),
            "python_executable": python_path,
            "method": method,
            "timeout": timeout,
            "allow_first_feasible_overrun": bool(
                allow_first_feasible_overrun
            ),
        },
        "schedule": schedule,
        "sequence": [],
    }
