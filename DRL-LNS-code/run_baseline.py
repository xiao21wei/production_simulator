#!/usr/bin/env python3
"""Run FIFO+SPT or DRL-construction as a standalone baseline."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import List

import PPO_model

from common.instance import load_instance
from drl_construct import get_drl_initial_solution, setup_seed
from eval.env_evaluator import EnvScheduleEvaluator
from eval.fast_scheduler import FastScheduleEvaluator
from eval.moo_metrics import hv_single
from eval.schedule_solution import ScheduleSolution, build_fifo_solution
from run_ml_lns import _instance_seed, _load_model, _make_env


def _list_raw_files(raw_dir: str) -> List[str]:
    files: List[str] = []
    for root, _, names in os.walk(raw_dir):
        for name in sorted(names):
            if name.endswith(".fjs"):
                files.append(os.path.relpath(os.path.join(root, name), raw_dir))
    return sorted(files)


def _schedule_rows(instance, solution, evaluator):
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


def _result_from_solution(
    method: str,
    raw_path: str,
    instance,
    solution: ScheduleSolution,
    evaluator,
    runtime_seconds: float,
):
    sim = evaluator.simulate(solution)
    objectives = {
        "makespan": float(sim.makespan),
        "energy": float(sim.energy),
        "penalty": float(sim.penalty),
    }
    schedule = _schedule_rows(instance, solution, evaluator)
    return {
        "success": True,
        "method": method,
        "method_key": "fifo_spt" if method == "FIFO+SPT" else "drl",
        "instance_name": Path(raw_path).stem,
        "num_jobs": instance.num_jobs,
        "num_mas": instance.num_mas,
        "num_operations": len(schedule),
        "objectives": objectives,
        "initial_objectives": objectives,
        "fifo_objectives": objectives if method == "FIFO+SPT" else None,
        "runtime_seconds": runtime_seconds,
        "schedule": schedule,
    }


def run_fifo(raw_path, add_path):
    instance = load_instance(raw_path, add_path)
    evaluator = FastScheduleEvaluator(instance)
    start = time.time()
    solution = build_fifo_solution(instance)
    result = _result_from_solution(
        "FIFO+SPT",
        raw_path,
        instance,
        solution,
        evaluator,
        time.time() - start,
    )
    fifo_obj = (
        solution.objectives
        if solution.objectives is not None
        else (0.0, 0.0, 0.0)
    )
    result["fifo_objectives"] = {
        "makespan": fifo_obj[0],
        "energy": fifo_obj[1],
        "penalty": fifo_obj[2],
    }
    result["hypervolume"] = hv_single(fifo_obj, fifo_obj)
    return result


def run_drl(
    raw_path,
    add_path,
    env_paras,
    model_paras,
    train_paras,
    model_path,
    num_sample,
    global_seed,
):
    instance = load_instance(raw_path, add_path)
    evaluator = FastScheduleEvaluator(instance)
    fifo_solution = build_fifo_solution(instance)
    fifo_obj = (
        fifo_solution.objectives
        if fifo_solution.objectives is not None
        else (0.0, 0.0, 0.0)
    )
    setup_seed(_instance_seed(raw_path, global_seed))
    env_paras = copy.deepcopy(env_paras)
    env_paras["device"] = "cpu"
    env = _make_env(raw_path, env_paras, batch_size=num_sample, num_copies=num_sample)
    model = _load_model(model_path, model_paras, train_paras, "cpu")
    memories = PPO_model.Memory()
    start = time.time()
    solution, candidates = get_drl_initial_solution(
        env,
        model,
        memories,
        return_candidates=True,
    )
    result = _result_from_solution(
        "DRL",
        raw_path,
        instance,
        solution,
        evaluator,
        time.time() - start,
    )
    result["num_samples"] = num_sample
    result["pareto_front"] = [
        {
            "makespan": float(objective[0]),
            "energy": float(objective[1]),
            "penalty": float(objective[2]),
        }
        for objective in candidates
    ]
    result["fifo_objectives"] = {
        "makespan": fifo_obj[0],
        "energy": fifo_obj[1],
        "penalty": fifo_obj[2],
    }
    result["hypervolume"] = hv_single(
        (
            result["objectives"]["makespan"],
            result["objectives"]["energy"],
            result["objectives"]["penalty"],
        ),
        fifo_obj,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--base_config", default=None)
    parser.add_argument("--raw_dir", required=True)
    parser.add_argument("--add_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--method",
        choices=["fifo_spt", "drl"],
        required=True,
    )
    parser.add_argument("--only_rel_files", default=None)
    parser.add_argument("--num_sample", type=int, default=1)
    parser.add_argument("--model_path", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        runner_cfg = json.load(fh)
    base_cfg = {}
    base_config_path = args.base_config or runner_cfg.get("config_path")
    if base_config_path and os.path.isfile(base_config_path):
        with open(base_config_path, "r", encoding="utf-8") as fh:
            base_cfg = json.load(fh)
    env_paras = base_cfg.get("env_paras", {})
    model_paras = base_cfg.get("model_paras", {})
    train_paras = base_cfg.get("train_paras", {})
    model_path = args.model_path or runner_cfg.get("model_path")
    if args.method == "drl" and (not model_path or not os.path.isfile(model_path)):
        parser.error(f"DRL model checkpoint not found: {model_path}")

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
        if args.method == "fifo_spt":
            result = run_fifo(raw_path, add_path)
        else:
            result = run_drl(
                raw_path,
                add_path,
                copy.deepcopy(env_paras),
                copy.deepcopy(model_paras),
                copy.deepcopy(train_paras),
                model_path,
                args.num_sample,
                int(runner_cfg.get("global_seed", 42)),
            )
        result["file_name"] = rel_file
        results.append(result)

    output_path = os.path.join(args.output_dir, "baseline_result.json")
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
    print(f"Baseline results written to {output_path}")


if __name__ == "__main__":
    main()
