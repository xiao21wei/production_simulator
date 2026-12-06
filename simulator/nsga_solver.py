"""Client wrapper for the NSGA-II / NSGA-III MO-FJSP solvers."""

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
DEFAULT_CONFIG_PATH = DEFAULT_SOLVER_ROOT / "config_nsga.json"

NSGA_CONFIG_FIELDS = {
    "pop_size",
    "max_iters",
    "time_limit_sec",
    "crossover_rate",
    "mutation_rate",
    "weights",
    "elite_size",
    "ref_partitions",
    "polish",
    "seed",
}


def _load_json_object(path, label):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {label} JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return payload


def _normalize_nsga_options(options):
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("nsga_options must be a JSON object.")
    unknown = sorted(set(options) - NSGA_CONFIG_FIELDS)
    if unknown:
        raise ValueError(
            "Unsupported NSGA config fields: " + ", ".join(unknown)
        )
    normalized = dict(options)
    weights = normalized.get("weights")
    if weights is not None:
        if isinstance(weights, (list, tuple)):
            if len(weights) != 3:
                raise ValueError(
                    "NSGA weights must contain makespan, energy, penalty."
                )
            normalized["weights"] = {
                "makespan": float(weights[0]),
                "energy": float(weights[1]),
                "penalty": float(weights[2]),
            }
        elif not isinstance(weights, dict):
            raise ValueError(
                "NSGA weights must be a JSON object or three values."
            )
    return normalized


def solve_nsga(
    raw_file,
    additional_file=None,
    delivery_cost_file=None,
    *,
    method="nsga2",
    dataset_root=None,
    process_id=1,
    solver_root=None,
    config_path=None,
    python_executable=None,
    timeout=None,
    nsga_options=None,
):
    """Solve one MO-FJSP instance with NSGA-II or NSGA-III."""
    method = str(method).strip().lower()
    if method not in {"nsga2", "nsga3"}:
        raise ValueError("method must be 'nsga2' or 'nsga3'.")

    paths = resolve_construction_paths(
        dataset_root=dataset_root,
        raw_file=raw_file,
        additional_file=additional_file,
        delivery_cost_file=delivery_cost_file,
        process_id=process_id,
    )
    solver_root_path = _absolute_path(
        solver_root or DEFAULT_SOLVER_ROOT
    )
    runner_config_path = (
        Path(config_path).expanduser()
        if config_path is not None
        else DEFAULT_CONFIG_PATH.resolve()
    )
    if not runner_config_path.is_absolute():
        runner_config_path = (
            PROJECT_ROOT / runner_config_path
        ).resolve()
    runner_config = _load_json_object(
        runner_config_path,
        "NSGA runner config",
    )

    parsed_options = _normalize_nsga_options(nsga_options)
    runner_config.update(parsed_options)
    if timeout is not None:
        timeout = float(timeout)
        if timeout <= 0:
            raise ValueError("timeout must be positive.")
        runner_config["time_limit_sec"] = timeout
    process_timeout = float(runner_config.get("time_limit_sec", 60.0)) + 20.0

    python_path = resolve_python_executable(python_executable)
    raw_path = Path(paths["raw_file"])
    additional_path = Path(paths["additional_file"])
    delivery_path = (
        Path(paths["delivery_cost_file"])
        if paths["delivery_cost_file"]
        else None
    )

    with tempfile.TemporaryDirectory(prefix="nsga_") as temp_dir:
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
        temporary_config = root / "config_nsga.json"
        temporary_config.write_text(
            json.dumps(runner_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        command = [
            python_path,
            str(solver_root_path / "run_nsga.py"),
            "--config",
            str(temporary_config),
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
        ]
        environment = os.environ.copy()
        environment.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
        started_at = time.monotonic()
        completed = subprocess_run(command, solver_root_path, process_timeout, environment)
        if completed.returncode != 0:
            detail = (
                completed.stderr.strip()
                or completed.stdout.strip()
                or "unknown solver error"
            )
            raise DRLLNSError(
                f"NSGA solver exited with status {completed.returncode}: "
                f"{detail[-3000:]}"
            )

        result_document = _load_json_object(
            output_dir / "nsga_result.json",
            "NSGA result",
        )
        results = result_document.get("results", [])
        if not results:
            raise DRLLNSError("NSGA solver returned no results.")
        row = results[0]
        schedule = row.get("schedule")
        if not isinstance(schedule, list) or not schedule:
            raise DRLLNSError("NSGA solver returned no schedule.")

    objectives = row["objectives"]
    return {
        "success": True,
        "method": row.get("method", method.upper()),
        "method_key": method,
        "instance_name": raw_path.stem,
        "num_samples": 1,
        "seed": runner_config.get("seed", 42),
        "n_jobs": int(row["num_jobs"]),
        "n_machines": int(row["num_mas"]),
        "n_operations": len(schedule),
        "objectives": objectives,
        "delivery_cost": objectives.get("penalty"),
        "initial_objectives": row.get("initial_objectives"),
        "fifo_objectives": row.get("fifo_objectives"),
        "runtime_seconds": row.get("runtime_seconds"),
        "process_runtime_seconds": round(
            time.monotonic() - started_at,
            3,
        ),
        "iterations": row.get("iterations"),
        "pareto_size": row.get("pareto_size"),
        "hypervolume": row.get("hypervolume"),
        "additional_data_used": True,
        "delivery_cost_used": delivery_path is not None,
        "feasible": True,
        "dataset": paths,
        "config": {
            "runner_config": str(runner_config_path),
            "python_executable": python_path,
            "method": method,
            "timeout": process_timeout - 20.0,
            "nsga_options": parsed_options,
        },
        "schedule": schedule,
        "sequence": [],
    }


def subprocess_run(command, cwd, timeout, environment):
    import subprocess
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=environment,
        )
    except subprocess.TimeoutExpired as exc:
        raise DRLLNSError(
            f"NSGA solver exceeded the {timeout:g}s budget."
        ) from exc
    except OSError as exc:
        raise DRLLNSError(f"Could not start NSGA solver: {exc}") from exc
