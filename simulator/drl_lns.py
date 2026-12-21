"""Client wrapper for the DRL-LNS multi-objective FJSP solver."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from simulator.construction import resolve_construction_paths
from simulator.dataset import load_model_additional_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "datasets"
DEFAULT_SOLVER_ROOT = PROJECT_ROOT / "DRL-LNS-code"
DEFAULT_CONFIG_PATH = DEFAULT_SOLVER_ROOT / "config_lns_benchmark.json"
METHOD_NAME = "DRL-LNS"

LNS_OPTION_FIELDS = {
    "max_iters",
    "destroy_fraction",
    "destroy_fraction_boost",
    "weights",
    "accept_mode",
    "use_simulated_annealing",
    "initial_temperature",
    "cooling_rate",
    "elite_size",
    "no_improve_restart",
    "restart_mode",
    "destroy_operators",
    "destroy_operator_weights",
    "polish",
    "seed",
    "repair_mode",
    "drl_repair_sample",
    "drl_repair_every",
    "drl_accept_sample",
    "use_drl_accept",
    "accept_fastpath_eps",
    "intensification_passes",
    "intensification_max_targets",
    "selection_mode",
}
DRL_LNS_CONFIG_FIELDS = {
    "num_samples",
    "seed",
    "allow_cross_scale",
    "allow_first_feasible_overrun",
    "timeout",
    "solver_root",
    "config_path",
    "python_executable",
    "model_path",
    "lns_policy_path",
    "portfolio_seeds",
    "portfolio_weight_sets",
    "portfolio_num_samples",
    "lns_options",
    *LNS_OPTION_FIELDS,
}

_PYTHON_RUNTIME_CACHE = {}


class DRLLNSError(RuntimeError):
    """Raised when the DRL-LNS solver cannot produce a schedule."""


def _absolute_path(path, base=PROJECT_ROOT):
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (Path(base) / candidate).resolve()


def _runtime_available(python_executable):
    completed = subprocess.run(
        [
            python_executable,
            "-c",
            "import gym, openpyxl, pandas, torch",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=20,
    )
    return completed.returncode == 0


def resolve_python_executable(python_executable=None):
    """Return a Python interpreter with all DRL-LNS runtime dependencies."""
    configured = (
        python_executable
        or os.environ.get("DRL_LNS_PYTHON")
        or ""
    )
    candidates = []
    if configured:
        expanded = Path(str(configured)).expanduser()
        candidates.append(
            shutil.which(str(expanded))
            or str(expanded)
        )
    candidates.extend(
        [
            sys.executable,
            str(
                PROJECT_ROOT.parent
                / "miniconda3"
                / "envs"
                / "python310"
                / "bin"
                / "python"
            ),
            shutil.which("python3") or "",
        ]
    )

    seen = set()
    for candidate in candidates:
        if not candidate:
            continue
        resolved = str(Path(candidate).expanduser().resolve())
        if resolved in seen or not Path(resolved).is_file():
            continue
        seen.add(resolved)
        cached = _PYTHON_RUNTIME_CACHE.get(resolved)
        if cached is None:
            try:
                cached = _runtime_available(resolved)
            except (OSError, subprocess.TimeoutExpired):
                cached = False
            _PYTHON_RUNTIME_CACHE[resolved] = cached
        if cached:
            return resolved

    raise DRLLNSError(
        "No compatible Python interpreter was found for DRL-LNS. "
        "Set DRL_LNS_PYTHON or drl_lns.python_executable to an interpreter "
        "that can import gym, openpyxl, pandas, and torch."
    )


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


def _resolve_runner_config_path(config_path, solver_root):
    if config_path is None:
        return DEFAULT_CONFIG_PATH.resolve()
    candidate = Path(config_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    project_candidate = (PROJECT_ROOT / candidate).resolve()
    if project_candidate.is_file():
        return project_candidate
    return (Path(solver_root) / candidate).resolve()


def _normalize_lns_options(options):
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("lns_options must be a JSON object.")
    unknown = sorted(set(options) - LNS_OPTION_FIELDS)
    if unknown:
        raise ValueError(
            "Unsupported DRL-LNS config fields: " + ", ".join(unknown)
        )
    normalized = dict(options)
    weights = normalized.get("weights")
    if weights is not None:
        if isinstance(weights, (list, tuple)):
            if len(weights) != 3:
                raise ValueError(
                    "DRL-LNS weights must contain makespan, energy, penalty."
                )
            normalized["weights"] = {
                "makespan": float(weights[0]),
                "energy": float(weights[1]),
                "penalty": float(weights[2]),
            }
        elif not isinstance(weights, dict):
            raise ValueError(
                "DRL-LNS weights must be a JSON object or three values."
            )
    return normalized


def load_lns_runner_settings(config_path=None, solver_root=None):
    """Load the DRL-LNS runner config and return its resolved path."""
    solver_root_path = _absolute_path(solver_root or DEFAULT_SOLVER_ROOT)
    runner_config_path = _resolve_runner_config_path(
        config_path,
        solver_root_path,
    )
    runner_config = _load_json_object(
        runner_config_path,
        "DRL-LNS runner config",
    )
    return runner_config_path, runner_config


def _parse_solution_file(path):
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise DRLLNSError("DRL-LNS solution file is empty.")
    try:
        num_machines = int(lines[0])
    except ValueError as exc:
        raise DRLLNSError(
            "DRL-LNS solution file has an invalid machine count."
        ) from exc
    if num_machines <= 0:
        raise DRLLNSError("DRL-LNS solution has no machines.")

    schedule = []
    sequence = None
    for line_number, line in enumerate(lines[1:], start=1):
        if line == "SEQUENCE":
            sequence = []
            continue
        if sequence is not None:
            sequence.extend(int(value) for value in line.split())
            continue
        if line_number > num_machines:
            raise DRLLNSError(
                "DRL-LNS solution contains more machine rows than declared."
            )
        values = line.split()
        if not values:
            continue
        try:
            operation_count = int(values[0])
            pairs = [int(value) for value in values[1:]]
        except ValueError as exc:
            raise DRLLNSError(
                "DRL-LNS solution contains a non-integer row."
            ) from exc
        if len(pairs) != operation_count * 2:
            raise DRLLNSError(
                "DRL-LNS solution machine row has an invalid operation count."
            )
        machine_id = line_number - 1
        for index in range(operation_count):
            schedule.append(
                {
                    "job_id": pairs[index * 2],
                    "operation_index": pairs[index * 2 + 1],
                    "machine_id": machine_id,
                }
            )
    if not schedule:
        raise DRLLNSError("DRL-LNS returned no machine assignments.")
    return schedule, sequence or []


def _read_result_row(
    output_dir,
    schedule_document=None,
    fallback_runtime=None,
):
    csv_paths = sorted(
        Path(output_dir).glob("ml_lns_*.csv"),
        key=lambda path: path.stat().st_mtime,
    )
    if csv_paths:
        with csv_paths[-1].open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream), None)
        if row is not None:
            return row
    if not isinstance(schedule_document, dict):
        raise DRLLNSError("DRL-LNS did not produce a metrics CSV file.")

    schedule = schedule_document.get("schedule", [])
    objectives = schedule_document.get("objectives", {})
    if not isinstance(schedule, list) or not schedule:
        raise DRLLNSError(
            "DRL-LNS fallback result contains no assignments."
        )
    makespan = float(objectives.get("makespan", 0.0))
    energy = float(objectives.get("energy", 0.0))
    penalty = float(objectives.get("penalty", 0.0))
    runtime = float(fallback_runtime or 0.0)
    return {
        "num_jobs": len({row.get("job_id") for row in schedule}),
        "num_mas": (
            max(int(row.get("machine_id", -1)) for row in schedule) + 1
        ),
        "lns_mk": makespan,
        "lns_ene": energy,
        "lns_pen": penalty,
        "init_mk": makespan,
        "init_ene": energy,
        "init_pen": penalty,
        "fifo_mk": makespan,
        "fifo_ene": energy,
        "fifo_pen": penalty,
        "total_time_sec": runtime,
        "lns_time_sec": runtime,
        "lns_iters": schedule_document.get("lns_iterations", 0),
        "lns_improvements": schedule_document.get(
            "lns_improvements",
            0,
        ),
        "hv_final": 0.0,
        "time_limit_reached": schedule_document.get(
            "time_limit_reached",
            True,
        ),
    }


def _number(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise DRLLNSError(
            f"DRL-LNS result is missing numeric field '{key}'."
        ) from exc


def _objective_front(row):
    raw = row.get("pareto_objectives_json")
    if not raw:
        return []
    try:
        values = json.loads(raw)
    except (TypeError, ValueError):
        return []
    front = []
    for item in values:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue
        try:
            front.append(
                {
                    "makespan": float(item[0]),
                    "energy": float(item[1]),
                    "penalty": float(item[2]),
                }
            )
        except (TypeError, ValueError):
            continue
    return front


def solve_drl_lns(
    raw_file,
    additional_file=None,
    delivery_cost_file=None,
    *,
    dataset_root=None,
    process_id=1,
    solver_root=None,
    config_path=None,
    python_executable=None,
    num_samples=1,
    seed=42,
    allow_cross_scale=True,
    allow_first_feasible_overrun=False,
    model_path=None,
    lns_policy_path=None,
    timeout=None,
    lns_options=None,
):
    """Solve one multi-objective FJSP instance with DRL construction and LNS.

    ``raw_file`` identifies the test instance. When omitted, ``additional_file``
    and ``delivery_cost_file`` are inferred from the dataset's raw/add/
    delivery_cost layout. ``lns_options`` accepts every field defined by
    :data:`LNS_OPTION_FIELDS`.
    """
    paths = resolve_construction_paths(
        dataset_root=dataset_root,
        raw_file=raw_file,
        additional_file=additional_file,
        delivery_cost_file=delivery_cost_file,
        process_id=process_id,
    )
    solver_root_path = _absolute_path(solver_root or DEFAULT_SOLVER_ROOT)
    runner_config_path, runner_config = load_lns_runner_settings(
        config_path=config_path,
        solver_root=solver_root_path,
    )
    base_config_path = _absolute_path(
        runner_config.get("config_path", "config.json"),
        base=solver_root_path,
    )
    if not base_config_path.is_file():
        raise FileNotFoundError(
            f"DRL-LNS model config not found: {base_config_path}"
        )

    resolved_model = _absolute_path(
        model_path or runner_config.get("model_path", ""),
        base=solver_root_path,
    )
    resolved_lns_policy = _absolute_path(
        lns_policy_path or runner_config.get("lns_policy_path", ""),
        base=solver_root_path,
    )
    for label, path in (
        ("DRL construction checkpoint", resolved_model),
        ("LNS policy checkpoint", resolved_lns_policy),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    try:
        num_samples = int(num_samples)
        seed = int(seed)
        process_id = int(process_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "num_samples, seed, and process_id must be integers."
        ) from exc
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    if not isinstance(allow_cross_scale, bool):
        raise ValueError("allow_cross_scale must be a boolean.")

    parsed_lns_options = _normalize_lns_options(lns_options)
    configured_lns_options = dict(runner_config.get("lns_paras", {}))
    configured_lns_options.update(parsed_lns_options)
    configured_lns_options["time_limit_sec"] = 0
    if timeout is None:
        timeout = float(
            runner_config.get("total_time_limit_sec", 60.0)
        )
    timeout = float(timeout)
    if timeout <= 0:
        raise ValueError("timeout must be positive.")
    # Keep the requested timeout as the search budget while allowing enough
    # time to serialize and return the incumbent solution.
    process_timeout = (
        None
        if allow_first_feasible_overrun
        else max(timeout + 10.0, 30.0)
    )

    python_path = resolve_python_executable(python_executable)
    runner_config.update(
        {
            "config_path": str(base_config_path),
            "model_path": str(resolved_model),
            "lns_policy_path": str(resolved_lns_policy),
            "num_sample": num_samples,
            "global_seed": seed,
            "allow_cross_scale": allow_cross_scale,
            "total_time_limit_sec": timeout,
            "method_label": METHOD_NAME,
            "lns_paras": configured_lns_options,
        }
    )

    raw_path = Path(paths["raw_file"])
    additional_path = Path(paths["additional_file"])
    delivery_path = (
        Path(paths["delivery_cost_file"])
        if paths["delivery_cost_file"]
        else None
    )
    with tempfile.TemporaryDirectory(prefix="drl_lns_") as temp_dir:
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
        temporary_config = root / "config_lns.json"
        temporary_config.write_text(
            json.dumps(runner_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        command = [
            python_path,
            str(solver_root_path / "run_ml_lns.py"),
            "--config",
            str(temporary_config),
            "--raw_dir",
            str(raw_dir),
            "--add_dir",
            str(add_dir),
            "--output_dir",
            str(output_dir),
            "--num_sample",
            str(num_samples),
            "--only_rel_files",
            raw_path.name,
            "--method_label",
            METHOD_NAME,
        ]
        environment = os.environ.copy()
        environment.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        environment.setdefault("OPENBLAS_NUM_THREADS", "1")
        environment["PYTHONHASHSEED"] = str(seed)
        solver_started_at = time.monotonic()
        solution_path = (
            output_dir
            / "solution"
            / f"{raw_path.stem}_lns.txt"
        )
        schedule_path = solution_path.with_name(
            solution_path.stem + "_schedule.json"
        )
        timed_out = False
        completed = None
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
            if not (
                solution_path.is_file()
                and schedule_path.is_file()
            ):
                raise DRLLNSError(
                    f"DRL-LNS exceeded the {timeout:g}s total budget."
                ) from exc
            timed_out = True
        except OSError as exc:
            raise DRLLNSError(
                f"Could not start DRL-LNS: {exc}"
            ) from exc
        if completed is not None and completed.returncode != 0:
            detail = (
                completed.stderr.strip()
                or completed.stdout.strip()
                or "unknown solver error"
            )
            raise DRLLNSError(
                f"DRL-LNS exited with status {completed.returncode}: "
                f"{detail[-3000:]}"
            )

        if not solution_path.is_file():
            raise DRLLNSError(
                f"DRL-LNS solution file not found: {solution_path.name}"
            )
        schedule_document = None
        if schedule_path.is_file():
            schedule_document = _load_json_object(
                schedule_path,
                "DRL-LNS schedule",
            )
            schedule = schedule_document.get("schedule")
            if not isinstance(schedule, list) or not schedule:
                raise DRLLNSError(
                    "DRL-LNS schedule file contains no assignments."
                )
            sequence = []
        else:
            schedule, sequence = _parse_solution_file(solution_path)
        result_row = _read_result_row(
            output_dir,
            schedule_document=schedule_document,
            fallback_runtime=(
                time.monotonic() - solver_started_at
                if timed_out
                else None
            ),
        )
        solver_wall_seconds = time.monotonic() - solver_started_at

    final_objectives = {
        "makespan": _number(result_row, "lns_mk"),
        "energy": _number(result_row, "lns_ene"),
        "penalty": _number(result_row, "lns_pen"),
    }
    return {
        "success": True,
        "method": METHOD_NAME,
        "instance_name": raw_path.stem,
        "model": resolved_model.name,
        "lns_policy": resolved_lns_policy.name,
        "device": "cpu",
        "num_samples": num_samples,
        "seed": seed,
        "n_jobs": int(_number(result_row, "num_jobs")),
        "n_machines": int(_number(result_row, "num_mas")),
        "n_operations": len(schedule),
        "objectives": final_objectives,
        "pareto_front": _objective_front(result_row),
        "delivery_cost": final_objectives["penalty"],
        "initial_objectives": {
            "makespan": _number(result_row, "init_mk"),
            "energy": _number(result_row, "init_ene"),
            "penalty": _number(result_row, "init_pen"),
        },
        "fifo_objectives": {
            "makespan": _number(result_row, "fifo_mk"),
            "energy": _number(result_row, "fifo_ene"),
            "penalty": _number(result_row, "fifo_pen"),
        },
        "runtime_seconds": _number(result_row, "total_time_sec"),
        "solver_runtime_seconds": _number(result_row, "total_time_sec"),
        "process_runtime_seconds": round(
            solver_wall_seconds,
            3,
        ),
        "lns_runtime_seconds": _number(result_row, "lns_time_sec"),
        "lns_iterations": int(_number(result_row, "lns_iters")),
        "lns_improvements": int(
            _number(result_row, "lns_improvements")
        ),
        "time_limit_reached": (
            timed_out
            or str(result_row.get("time_limit_reached", "")).lower()
            in {"1", "true", "yes"}
        ),
        "hypervolume": _number(result_row, "hv_final"),
        "additional_data_used": True,
        "delivery_cost_used": delivery_path is not None,
        "feasible": True,
        "dataset": paths,
        "config": {
            "runner_config": str(runner_config_path),
            "python_executable": python_path,
            "num_samples": num_samples,
            "seed": seed,
            "allow_cross_scale": allow_cross_scale,
            "timeout": timeout,
            "allow_first_feasible_overrun": bool(
                allow_first_feasible_overrun
            ),
            "lns_options": configured_lns_options,
        },
        "schedule": schedule,
        "sequence": sequence,
    }
