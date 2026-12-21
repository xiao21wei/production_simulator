"""Client wrapper for the packaged NCO multi-objective FJSP solver."""

from __future__ import annotations

import json
import os
import subprocess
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
DEFAULT_NCO_ROOT = DEFAULT_SOLVER_ROOT / "NCO"
DEFAULT_MODEL_PATH = (
    DEFAULT_NCO_ROOT
    / "models"
    / "10x5_mo_daniel_conditional_op_and_mch_mak_ear_tar_cos_ene_con_MO.pth"
)


def _map_objectives(values):
    return {
        "makespan": float(values.get("makespan", 0.0)),
        "energy": float(values.get("energy_consumption", 0.0)),
        "penalty": float(values.get("earliness_tardiness_cost", 0.0)),
    }


def solve_nco(
    raw_file,
    additional_file=None,
    delivery_cost_file=None,
    *,
    dataset_root=None,
    process_id=1,
    solver_root=None,
    model_path=None,
    device="cpu",
    num_candidates=105,
    seed=50,
    python_executable=None,
    timeout=300,
    allow_first_feasible_overrun=False,
):
    """Run the NCO model for one MO-FJSP instance."""
    paths = resolve_construction_paths(
        dataset_root=dataset_root,
        raw_file=raw_file,
        additional_file=additional_file,
        delivery_cost_file=delivery_cost_file,
        process_id=process_id,
    )
    solver_root_path = _absolute_path(solver_root or DEFAULT_SOLVER_ROOT)
    nco_root = solver_root_path / "NCO"
    if not nco_root.is_dir():
        raise FileNotFoundError(f"NCO package not found: {nco_root}")
    resolved_model = _absolute_path(
        model_path or DEFAULT_MODEL_PATH,
        base=solver_root_path,
    )
    if not resolved_model.is_file():
        raise FileNotFoundError(f"NCO model checkpoint not found: {resolved_model}")

    python_path = resolve_python_executable(python_executable)
    raw_path = Path(paths["raw_file"])
    additional_path = Path(paths["additional_file"])
    delivery_path = (
        Path(paths["delivery_cost_file"])
        if paths["delivery_cost_file"]
        else None
    )

    with tempfile.TemporaryDirectory(prefix="nco_") as temp_dir:
        root = Path(temp_dir)
        raw_tmp = root / raw_path.name
        add_tmp = root / (raw_path.stem + ".add.fjs")
        merged_additional = load_model_additional_text(
            raw_path,
            additional_path,
            delivery_path,
        )
        raw_tmp.write_text(
            raw_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        add_tmp.write_text(merged_additional, encoding="utf-8")

        command = [
            python_path,
            str(nco_root / "inference.py"),
            str(raw_tmp),
            "--add-data",
            str(add_tmp),
            "--model",
            str(resolved_model),
            "--device",
            str(device),
            "--num-candidates",
            str(num_candidates),
            "--seed",
            str(seed),
        ]
        environment = os.environ.copy()
        environment.setdefault("MPLCONFIGDIR", str(root / "matplotlib"))
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        environment.setdefault("OPENBLAS_NUM_THREADS", "1")
        environment.setdefault("NUMEXPR_NUM_THREADS", "1")
        environment["PYTHONHASHSEED"] = str(seed)
        started_at = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                cwd=nco_root,
                check=False,
                capture_output=True,
                text=True,
                timeout=(
                    None
                    if allow_first_feasible_overrun
                    else max(float(timeout) + 10.0, 30.0)
                ),
                env=environment,
            )
        except subprocess.TimeoutExpired as exc:
            raise DRLLNSError(
                f"NCO solver exceeded the {timeout:g}s budget."
            ) from exc
        except OSError as exc:
            raise DRLLNSError(f"Could not start NCO solver: {exc}") from exc
        if completed.returncode != 0:
            detail = (
                completed.stderr.strip()
                or completed.stdout.strip()
                or "unknown solver error"
            )
            raise DRLLNSError(
                f"NCO solver exited with status {completed.returncode}: "
                f"{detail[-3000:]}"
            )
        try:
            result = json.loads(completed.stdout.strip())
        except json.JSONDecodeError as exc:
            raise DRLLNSError(
                "NCO solver returned invalid JSON output."
            ) from exc

    selected = _map_objectives(result.get("selected_solution", {}))
    fifo = _map_objectives(result.get("fifo_baseline", {}))
    return {
        "success": True,
        "method": "NCO",
        "method_key": "nco",
        "instance_name": raw_path.stem,
        "num_samples": num_candidates,
        "seed": seed,
        "n_jobs": max(
            int(item["job_id"]) for item in result.get("schedule", [])
        ) + 1 if result.get("schedule") else 0,
        "n_machines": max(
            int(item["machine_id"]) for item in result.get("schedule", [])
        ) + 1 if result.get("schedule") else 0,
        "n_operations": len(result.get("schedule", [])),
        "objectives": selected,
        "pareto_front": [
            _map_objectives(item)
            for item in result.get("pareto_front", [])
        ],
        "delivery_cost": selected.get("penalty"),
        "initial_objectives": fifo,
        "fifo_objectives": fifo,
        "fifo_baseline_method": result.get(
            "fifo_baseline_method",
            "unknown",
        ),
        "fifo_baseline_error": result.get("fifo_baseline_error"),
        "runtime_seconds": round(time.monotonic() - started_at, 3),
        "process_runtime_seconds": round(time.monotonic() - started_at, 3),
        "hypervolume": result.get("selected_hypervolume"),
        "additional_data_used": True,
        "delivery_cost_used": delivery_path is not None,
        "feasible": True,
        "dataset": paths,
        "config": {
            "device": device,
            "num_candidates": num_candidates,
            "seed": seed,
            "model_path": str(resolved_model),
            "allow_first_feasible_overrun": bool(
                allow_first_feasible_overrun
            ),
        },
        "schedule": result.get("schedule", []),
        "sequence": [],
    }
