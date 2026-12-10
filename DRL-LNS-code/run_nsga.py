#!/usr/bin/env python3
"""Single or batch runner for NSGA-II / NSGA-III on the MO-FJSP problem."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List

from common.instance import load_instance
from eval.fast_scheduler import FastScheduleEvaluator
from eval.moo_metrics import hv_single
from eval.schedule_solution import build_fifo_solution
from nsga_old import NSGAConfig, run_nsga2, run_nsga3


def _list_raw_files(raw_dir: str) -> List[str]:
    files: List[str] = []
    for root, _, names in os.walk(raw_dir):
        for name in sorted(names):
            if name.endswith(".fjs"):
                files.append(os.path.relpath(os.path.join(root, name), raw_dir))
    return sorted(files)


def _build_schedule(instance, solution, evaluator):
    sim = evaluator.simulate(solution)
    rows = []
    for op in range(instance.num_opes):
        end_time = float(sim.ope_end[op])
        machine_id = int(sim.ope_machine[op])
        if end_time < 0 or machine_id < 0:
            continue
        rows.append(
            {
                "job_id": int(instance.job_id(op)),
                "operation_index": int(instance.ope_index_in_job(op)),
                "operation_id": int(op),
                "machine_id": machine_id,
                "start_time": float(sim.ope_start[op]),
                "end_time": end_time,
                "processing_time": end_time - float(sim.ope_start[op]),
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
    raw_path: str,
    add_path: str,
    method: str,
    config: NSGAConfig,
) -> dict:
    instance = load_instance(raw_path, add_path)
    evaluator = FastScheduleEvaluator(instance)
    fifo_sol = build_fifo_solution(instance)
    fifo_obj = fifo_sol.objectives

    start = time.time()
    solver = run_nsga2 if method == "nsga2" else run_nsga3
    result = solver(
        instance,
        evaluator,
        config=config,
        init_sol=fifo_sol,
    )
    elapsed = time.time() - start
    best = result.best
    best_obj = result.best_objectives
    schedule = _build_schedule(instance, best, evaluator)

    return {
        "success": True,
        "method": "NSGA2" if method == "nsga2" else "NSGA3",
        "method_key": method,
        "instance_name": Path(raw_path).stem,
        "num_jobs": instance.num_jobs,
        "num_mas": instance.num_mas,
        "num_operations": len(schedule),
        "objectives": {
            "makespan": best_obj[0],
            "energy": best_obj[1],
            "penalty": best_obj[2],
        },
        "initial_objectives": {
            "makespan": result.init_objectives[0],
            "energy": result.init_objectives[1],
            "penalty": result.init_objectives[2],
        },
        "fifo_objectives": {
            "makespan": fifo_obj[0],
            "energy": fifo_obj[1],
            "penalty": fifo_obj[2],
        },
        "runtime_seconds": result.elapsed_sec,
        "process_runtime_seconds": elapsed,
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
        "hypervolume": hv_single(best_obj, fifo_obj),
        "schedule": schedule,
        "config": {
            "pop_size": config.pop_size,
            "max_iters": config.max_iters,
            "time_limit_sec": config.time_limit_sec,
            "seed": config.seed,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config_nsga.json")
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--add_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", choices=["nsga2", "nsga3"], required=True)
    parser.add_argument("--only_rel_files", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        runner_cfg = json.load(fh)
    nsga_config = NSGAConfig.from_dict(runner_cfg)
    files = _list_raw_files(args.raw_dir)
    if args.only_rel_files:
        allowed = {
            item.strip()
            for item in args.only_rel_files.split(",")
            if item.strip()
        }
        files = [rel for rel in files if rel in allowed]

    os.makedirs(args.output_dir, exist_ok=True)
    results = []
    for rel_file in files:
        raw_path = os.path.join(args.raw_dir, rel_file)
        add_path = os.path.join(args.add_dir, rel_file)
        if not os.path.isfile(add_path):
            add_path = os.path.join(
                args.add_dir,
                os.path.basename(rel_file),
            )
        result = run_one(
            raw_path,
            add_path,
            args.method,
            nsga_config,
        )
        result["file_name"] = rel_file
        results.append(result)

    output_path = os.path.join(args.output_dir, "nsga_result.json")
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "method": args.method,
                "results": results,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    print(f"NSGA results written to {output_path}")


if __name__ == "__main__":
    main()
