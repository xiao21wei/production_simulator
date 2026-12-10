#!/usr/bin/env python3
"""Run standalone NSGA-II or NSGA-III on one or more FJSP instances."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from NSGA.common.instance import FJSPInstance, load_instance
from NSGA.eval.fast_scheduler import FastScheduleEvaluator
from NSGA.eval.moo_metrics import hv_single
from NSGA.eval.schedule_solution import ScheduleSolution, build_fifo_solution
from NSGA.nsga import NSGAConfig, run_nsga2, run_nsga3


NSGA_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = NSGA_ROOT.parent
DEFAULT_CONFIG = NSGA_ROOT / "config_nsga.json"
DEFAULT_RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
DEFAULT_ADD_DIR = PROJECT_ROOT / "datasets" / "add"
DEFAULT_OUTPUT_DIR = NSGA_ROOT / "results"


def _list_raw_files(raw_dir: Path) -> List[Path]:
    return sorted(path for path in raw_dir.rglob("*.fjs") if path.is_file())


def _build_schedule(
    instance: FJSPInstance,
    solution: ScheduleSolution,
    evaluator: FastScheduleEvaluator,
) -> List[dict]:
    sim = evaluator.simulate(solution)
    rows = []
    for operation in range(instance.num_opes):
        end_time = float(sim.ope_end[operation])
        machine_id = int(sim.ope_machine[operation])
        if end_time < 0 or machine_id < 0:
            continue
        rows.append(
            {
                "job_id": int(instance.job_id(operation)),
                "operation_index": int(instance.ope_index_in_job(operation)),
                "operation_id": int(operation),
                "machine_id": machine_id,
                "start_time": float(sim.ope_start[operation]),
                "end_time": end_time,
                "processing_time": end_time - float(sim.ope_start[operation]),
            }
        )
    rows.sort(
        key=lambda row: (
            row["start_time"],
            row["machine_id"],
            row["job_id"],
            row["operation_index"],
        )
    )
    return rows


def run_one(
    raw_path: Path,
    add_path: Path,
    method: str,
    config: NSGAConfig,
) -> dict:
    instance = load_instance(str(raw_path), str(add_path))
    evaluator = FastScheduleEvaluator(instance)
    fifo_solution = build_fifo_solution(instance)
    fifo_objectives = fifo_solution.objectives

    process_start = time.time()
    solver = run_nsga2 if method == "nsga2" else run_nsga3
    result = solver(
        instance,
        evaluator,
        config=config,
        init_sol=fifo_solution,
    )
    process_elapsed = time.time() - process_start

    best = result.best
    best_objectives = result.best_objectives
    schedule = _build_schedule(instance, best, evaluator)
    if len(schedule) != instance.num_opes:
        raise RuntimeError(
            f"{method} returned an incomplete schedule for {raw_path}: "
            f"{len(schedule)}/{instance.num_opes} operations"
        )

    return {
        "success": True,
        "method": method.upper(),
        "method_key": method,
        "instance_name": raw_path.stem,
        "raw_path": str(raw_path),
        "add_path": str(add_path),
        "num_jobs": instance.num_jobs,
        "num_mas": instance.num_mas,
        "num_operations": len(schedule),
        "objectives": {
            "makespan": best_objectives[0],
            "energy": best_objectives[1],
            "penalty": best_objectives[2],
        },
        "initial_objectives": {
            "makespan": result.init_objectives[0],
            "energy": result.init_objectives[1],
            "penalty": result.init_objectives[2],
        },
        "fifo_objectives": {
            "makespan": fifo_objectives[0],
            "energy": fifo_objectives[1],
            "penalty": fifo_objectives[2],
        },
        "runtime_seconds": result.elapsed_sec,
        "process_runtime_seconds": process_elapsed,
        "iterations": result.iterations,
        "pareto_size": len(result.elites),
        "pareto_front": [
            {
                "makespan": float(objective[0]),
                "energy": float(objective[1]),
                "penalty": float(objective[2]),
            }
            for objective in result.elite_objectives
        ],
        "hypervolume": hv_single(best_objectives, fifo_objectives),
        "schedule": schedule,
        "config": {
            "pop_size": config.pop_size,
            "max_iters": config.max_iters,
            "time_limit_sec": config.time_limit_sec,
            "crossover_rate": config.crossover_rate,
            "mutation_rate": config.mutation_rate,
            "weights": {
                "makespan": config.weights[0],
                "energy": config.weights[1],
                "penalty": config.weights[2],
            },
            "elite_size": config.elite_size,
            "ref_partitions": config.ref_partitions,
            "polish": config.polish,
            "seed": config.seed,
        },
    }


def _resolve_jobs(args: argparse.Namespace) -> List[Tuple[Path, Path]]:
    if args.raw_file:
        raw_path = Path(args.raw_file).resolve()
        if args.add_file:
            add_path = Path(args.add_file).resolve()
        else:
            try:
                relative = raw_path.relative_to(DEFAULT_RAW_DIR)
            except ValueError:
                relative = Path(raw_path.name)
            add_path = (DEFAULT_ADD_DIR / relative).resolve()
        return [(raw_path, add_path)]

    raw_dir = Path(args.raw_dir).resolve()
    add_dir = Path(args.add_dir).resolve()
    files = _list_raw_files(raw_dir)
    if args.only_rel_files:
        allowed = {
            item.strip()
            for item in args.only_rel_files.split(",")
            if item.strip()
        }
        files = [
            path
            for path in files
            if str(path.relative_to(raw_dir)) in allowed or path.name in allowed
        ]
    if args.max_instances > 0:
        files = files[: args.max_instances]

    pairs = []
    for raw_path in files:
        add_path = (add_dir / raw_path.relative_to(raw_dir)).resolve()
        if not add_path.is_file():
            add_path = (add_dir / raw_path.name).resolve()
        pairs.append((raw_path, add_path))
    return pairs


def _apply_cli_overrides(config: NSGAConfig, args: argparse.Namespace) -> NSGAConfig:
    for name in (
        "pop_size",
        "max_iters",
        "time_limit_sec",
        "crossover_rate",
        "mutation_rate",
        "elite_size",
        "ref_partitions",
        "seed",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run standalone NSGA-II/NSGA-III on MO-FJSP instances."
    )
    parser.add_argument("--method", choices=["nsga2", "nsga3"], required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--raw_dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--add_dir", default=str(DEFAULT_ADD_DIR))
    parser.add_argument("--raw_file", default=None)
    parser.add_argument("--add_file", default=None)
    parser.add_argument("--only_rel_files", default=None)
    parser.add_argument("--max_instances", type=int, default=0)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--output", default=None)

    parser.add_argument("--pop_size", type=int, default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--time_limit_sec", type=float, default=None)
    parser.add_argument("--crossover_rate", type=float, default=None)
    parser.add_argument("--mutation_rate", type=float, default=None)
    parser.add_argument("--elite_size", type=int, default=None)
    parser.add_argument("--ref_partitions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = Path(args.config).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        runner_config = json.load(handle)
    config = _apply_cli_overrides(NSGAConfig.from_dict(runner_config), args)

    jobs = _resolve_jobs(args)
    if not jobs:
        raise SystemExit("No matching .fjs files found")
    missing = [str(add_path) for _, add_path in jobs if not add_path.is_file()]
    if missing:
        raise SystemExit("Missing add files:\n" + "\n".join(missing))

    results = []
    for raw_path, add_path in jobs:
        result = run_one(raw_path, add_path, args.method, config)
        try:
            result["file_name"] = str(raw_path.relative_to(Path(args.raw_dir).resolve()))
        except ValueError:
            result["file_name"] = raw_path.name
        results.append(result)
        objectives = result["objectives"]
        print(
            f"{result['method']} {raw_path.name}: "
            f"makespan={objectives['makespan']:.3f}, "
            f"energy={objectives['energy']:.3f}, "
            f"penalty={objectives['penalty']:.3f}, "
            f"iterations={result['iterations']}, "
            f"elapsed={result['process_runtime_seconds']:.2f}s"
        )

    if args.output:
        output_path = Path(args.output).resolve()
    else:
        output_path = (
            Path(args.output_dir).resolve() / f"{args.method}_result.json"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "method": args.method,
                "config_path": str(config_path),
                "results": results,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(f"NSGA results written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
