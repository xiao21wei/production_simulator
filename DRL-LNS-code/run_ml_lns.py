#!/usr/bin/env python3
"""DRL initial solution + LNS improvement pipeline."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import gym
import pandas as pd
import torch

import PPO_model
from common.instance import load_instance, resolve_add_path
from env.load_data import nums_detec
from eval.env_evaluator import EnvScheduleEvaluator
from eval.fast_scheduler import FastScheduleEvaluator
from eval.moo_metrics import (
    fifo_ratio_distance,
    hv_3d_min,
    hv_single,
    pick_by_hypervolume,
    scalarized_score,
    weighted_relative_reward,
    weighted_relative_total,
)
from lns.drl_policies import load_lns_policy
from eval.schedule_solution import ScheduleSolution, build_fifo_solution
from lns.lns_solver import LNSConfig, run_lns
from drl_construct import get_drl_initial_solution, setup_seed

def _load_configs(config_path: str, lns_config_path: str):
    with open(config_path, "r") as f:
        base = json.load(f)
    with open(lns_config_path, "r") as f:
        lns_cfg = json.load(f)
    return base, lns_cfg


def _instance_seed(rel_file: str, global_seed: int) -> int:
    digest = hashlib.md5(rel_file.encode("utf-8")).hexdigest()
    return (global_seed + int(digest[:8], 16)) % (2 ** 31)


def _history_slug(rel_file: str) -> str:
    """Unique history filename from relative path (avoids basename collisions)."""
    stem = rel_file.replace("\\", "/").replace("/", "__")
    if stem.endswith(".fjs"):
        stem = stem[:-4]
    return f"{stem}.json"


def _solution_slug(rel_file: str, suffix: str) -> str:
    stem = rel_file.replace("\\", "/").replace("/", "__")
    if stem.endswith(".fjs"):
        stem = stem[:-4]
    return f"{stem}_{suffix}.txt"


def _list_raw_files(raw_dir: str) -> List[str]:
    files: List[str] = []
    for root, _, names in os.walk(raw_dir):
        for name in names:
            if name.endswith(".fjs"):
                files.append(os.path.relpath(os.path.join(root, name), raw_dir))
    return sorted(files)


def _subset_key(rel_file: str) -> str:
    return rel_file.replace("\\", "/").split("/")[0]


def _sample_files_by_subset(
    files: List[str],
    per_subset: int,
    seed: int = 42,
) -> List[str]:
    """Pick up to per_subset instances from each top-level subdataset (deterministic)."""
    from collections import defaultdict
    import random

    by_subset: Dict[str, List[str]] = defaultdict(list)
    for rel in files:
        by_subset[_subset_key(rel)].append(rel)

    rng = random.Random(seed)
    picked: List[str] = []
    for subset in sorted(by_subset):
        subset_files = sorted(by_subset[subset])
        n = min(per_subset, len(subset_files))
        if n == len(subset_files):
            picked.extend(subset_files)
        else:
            picked.extend(rng.sample(subset_files, n))
    return sorted(picked)


def _make_env(raw_path: str, env_paras: dict, batch_size: int = 1, num_copies: int = 1):
    with open(raw_path) as f:
        lines = f.readlines()
    nj, nm, _ = nums_detec(lines)
    ep = copy.deepcopy(env_paras)
    ep["num_jobs"] = nj
    ep["num_mas"] = nm
    ep["batch_size"] = batch_size
    case = [raw_path] * num_copies if num_copies > 1 else [raw_path]
    try:
        env = gym.make(
            "fjsp-v0", case=case, env_paras=ep, data_source="file",
            disable_env_checker=True,
        )
    except TypeError:
        env = gym.make("fjsp-v0", case=case, env_paras=ep, data_source="file")
    return env


def _load_model(model_path: str, model_paras: dict, train_paras: dict, device):
    model_paras = copy.deepcopy(model_paras)
    train_paras = copy.deepcopy(train_paras)
    model_paras["device"] = device
    model_paras["actor_in_dim"] = model_paras["out_size_ma"] * 2 + model_paras["out_size_ope"] * 2
    model_paras["critic_in_dim"] = model_paras["out_size_ma"] + model_paras["out_size_ope"]
    model = PPO_model.PPO(model_paras, train_paras)
    ckpt = torch.load(model_path, map_location=device)
    model.policy.load_state_dict(ckpt)
    model.policy_old.load_state_dict(ckpt)
    return model


def _trusted_pick(
    init_sol: ScheduleSolution,
    init_obj: Tuple[float, float, float],
    candidates: List[ScheduleSolution],
    env_eval: EnvScheduleEvaluator,
    fast_eval: FastScheduleEvaluator,
    fifo_obj: Tuple[float, float, float],
    selection_mode: str = "hypervolume",
) -> Tuple[ScheduleSolution, Tuple[float, float, float], str]:
    """Pick the best known candidate by FIFO-normalized 3D hypervolume."""
    pool: List[Tuple[ScheduleSolution, Tuple[float, float, float], bool]] = [
        (init_sol.copy(), init_obj, True),
    ]

    seen = {(tuple(init_sol.machines), tuple(init_sol.sequence))}
    for sol in candidates:
        key = (tuple(sol.machines), tuple(sol.sequence))
        if key in seen:
            continue
        seen.add(key)
        sim = fast_eval.simulate(sol)
        sol.dispatch_order = sim.dispatch_order
        if len(sim.dispatch_order) < len(sol.machines):
            continue
        objective = sol.objectives or (
            sim.makespan,
            sim.energy,
            sim.penalty,
        )
        pool.append((sol.copy(), objective, False))

    objs = [obj for _, obj, _ in pool]
    if selection_mode == "makespan":
        best_i = min(
            range(len(pool)),
            key=lambda index: (
                pool[index][1][0],
                pool[index][1][1],
                pool[index][1][2],
            ),
        )
    else:
        best_i = pick_by_hypervolume(objs, fifo_obj)
    best_sol, best_obj, is_init = pool[best_i]
    sim = fast_eval.simulate(best_sol)
    best_sol.dispatch_order = sim.dispatch_order
    trusted = env_eval.evaluate(best_sol, sim.dispatch_order)
    if trusted[0] == float("inf"):
        trusted = (sim.makespan, sim.energy, sim.penalty)
    best_obj = trusted
    best_sol.objectives = best_obj
    label = (
        "makespan_pick_init"
        if selection_mode == "makespan" and is_init
        else "makespan_pick_lns"
        if selection_mode == "makespan"
        else "hv_pick_init"
        if is_init
        else "hv_pick_lns"
    )
    return best_sol, best_obj, label


def run_single_instance(
    raw_path: str,
    add_path: str,
    env_paras: dict,
    model,
    memories,
    lns_config: LNSConfig,
    num_sample: int,
    output_sol_dir: str,
    rel_file: str,
    global_seed: int = 42,
    model_num_jobs: Optional[int] = None,
    model_num_mas: Optional[int] = None,
    allow_cross_scale: bool = True,
    lns_policy=None,
    method_label: str = "",
    due_factor: Optional[float] = None,
    total_time_limit_sec: Optional[float] = None,
) -> Dict:
    setup_seed(_instance_seed(rel_file, global_seed))

    inst = load_instance(raw_path, add_path)

    t0 = time.time()
    fifo_sol = build_fifo_solution(inst)
    fifo_obj = fifo_sol.objectives
    fifo_time = time.time() - t0

    if not allow_cross_scale and (inst.num_jobs, inst.num_mas) != (model_num_jobs, model_num_mas):
        raise ValueError(f"Instance scale does not match the checkpoint configuration: {rel_file}")
    budget_started_at = time.time()
    budget_deadline = (
        budget_started_at + float(total_time_limit_sec)
        if total_time_limit_sec is not None
        else None
    )
    start = budget_started_at
    sample_env = _make_env(raw_path, env_paras, batch_size=num_sample, num_copies=num_sample)
    init_sol = get_drl_initial_solution(sample_env, model, memories)
    init_time = time.time() - start

    fast_eval = FastScheduleEvaluator(inst)
    env_eval = EnvScheduleEvaluator(_make_env(raw_path, env_paras))
    sim_init = fast_eval.simulate(init_sol)
    init_sol.dispatch_order = sim_init.dispatch_order
    init_obj = env_eval.evaluate(init_sol, init_sol.dispatch_order)
    if init_obj[0] == float("inf"):
        init_obj = (sim_init.makespan, sim_init.energy, sim_init.penalty)
    init_sol.objectives = init_obj
    lns_config_inst = copy.deepcopy(lns_config)
    lns_config_inst.seed = _instance_seed(rel_file, global_seed)
    if total_time_limit_sec is not None:
        elapsed_total = time.time() - budget_started_at
        lns_config_inst.time_limit_sec = max(
            0.1,
            float(total_time_limit_sec)
            - elapsed_total,
        )

    lns_result = run_lns(
        inst,
        init_sol,
        fast_eval,
        lns_config_inst,
        lns_policy=lns_policy,
        reference_objectives=fifo_obj,
    )
    time_limit_reached = bool(lns_result.time_limit_reached)
    if budget_deadline is not None:
        time_limit_reached = (
            time_limit_reached
            or time.time() >= budget_deadline - 0.5
        )
    candidates = [lns_result.best] + lns_result.elites
    final_sol, final_obj, pick_label = _trusted_pick(
        init_sol,
        init_obj,
        candidates,
        env_eval,
        fast_eval,
        fifo_obj,
        selection_mode=lns_config.selection_mode,
    )
    lns_elapsed = lns_result.elapsed_sec
    search_history = [{**item, "phase": "lns"} for item in lns_result.history]

    sim_final = fast_eval.simulate(final_sol)
    final_sol.dispatch_order = sim_final.dispatch_order
    final_sol._starts = sim_final.ope_start
    final_sol._job_ids = [inst.job_id(o) for o in range(inst.num_opes)]
    final_sol._ope_idxs = [inst.ope_index_in_job(o) for o in range(inst.num_opes)]
    from eval.fast_scheduler import delivery_timing_counts

    jobs_before, jobs_on_due, jobs_after, num_jobs_inst = delivery_timing_counts(
        inst, sim_final.job_completion
    )

    wall_limit_sec = float(lns_config.time_limit_sec)
    total_time_sec = float(init_time) + float(lns_elapsed)

    base = os.path.splitext(os.path.basename(raw_path))[0]
    os.makedirs(output_sol_dir, exist_ok=True)
    final_schedule = []
    for ope in range(inst.num_opes):
        end_time = float(sim_final.ope_end[ope])
        machine_id = int(sim_final.ope_machine[ope])
        if end_time < 0 or machine_id < 0:
            continue
        start_time = float(sim_final.ope_start[ope])
        final_schedule.append({
            "job_id": int(inst.job_id(ope)),
            "operation_index": int(inst.ope_index_in_job(ope)),
            "operation_id": int(ope),
            "machine_id": machine_id,
            "start_time": start_time,
            "end_time": end_time,
            "processing_time": end_time - start_time,
        })
    final_schedule.sort(
        key=lambda row: (
            row["start_time"],
            row["machine_id"],
            row["job_id"],
            row["operation_index"],
        )
    )
    schedule_path = os.path.join(
        output_sol_dir,
        os.path.splitext(_solution_slug(rel_file, "lns"))[0] + "_schedule.json",
    )
    with open(schedule_path, "w", encoding="utf-8") as schedule_file:
        json.dump(
            {
                "file_name": rel_file,
                "objectives": {
                    "makespan": final_obj[0],
                    "energy": final_obj[1],
                    "penalty": final_obj[2],
                },
                "time_limit_reached": time_limit_reached,
                "lns_iterations": lns_result.iterations,
                "lns_improvements": lns_result.improvements,
                "schedule": final_schedule,
            },
            schedule_file,
            ensure_ascii=False,
            indent=2,
        )
    if search_history:
        hist_dir = os.path.join(os.path.dirname(output_sol_dir), "history")
        os.makedirs(hist_dir, exist_ok=True)
        with open(os.path.join(hist_dir, _history_slug(rel_file)), "w", encoding="utf-8") as hf:
            json.dump(
                {
                    "file_name": rel_file,
                    "method": method_label,
                    "due_factor": due_factor,
                    "wall_limit_sec": wall_limit_sec,
                    "init": {"mk": init_obj[0], "en": init_obj[1], "pen": init_obj[2]},
                    "final": {"mk": final_obj[0], "en": final_obj[1], "pen": final_obj[2]},
                    "fifo": {"mk": fifo_obj[0], "en": fifo_obj[1], "pen": fifo_obj[2]},
                    "jobs_before_due": jobs_before,
                    "jobs_on_due": jobs_on_due,
                    "jobs_after_due": jobs_after,
                    "history": search_history,
                },
                hf,
                indent=2,
            )
    init_sol.save_to_file(
        os.path.join(output_sol_dir, _solution_slug(rel_file, "init")),
        inst.num_mas,
        init_sol.dispatch_order,
    )
    final_sol.save_to_file(
        os.path.join(output_sol_dir, _solution_slug(rel_file, "lns")),
        inst.num_mas,
        final_sol.dispatch_order,
    )
    # legacy basename paths (last writer wins on duplicate names)
    init_sol.save_to_file(
        os.path.join(output_sol_dir, f"{base}_init.txt"),
        inst.num_mas,
        init_sol.dispatch_order,
    )
    final_sol.save_to_file(
        os.path.join(output_sol_dir, f"{base}_lns.txt"),
        inst.num_mas,
        final_sol.dispatch_order,
    )

    ref = fifo_obj
    ref_point = tuple(v + 1.0 for v in ref)
    hv_init = hv_3d_min(
        __import__("numpy").array([init_obj], dtype=float), ref_point
    )
    hv_lns = hv_3d_min(
        __import__("numpy").array([final_obj], dtype=float), ref_point
    )
    hv_final = hv_single(final_obj, fifo_obj)
    fifo_ratio_final = fifo_ratio_distance(final_obj, fifo_obj)

    mo_reward = weighted_relative_reward(init_obj, final_obj, lns_config.weights)
    mo_total_init = weighted_relative_total(init_obj, init_obj, lns_config.weights)
    mo_total_lns = weighted_relative_total(final_obj, init_obj, lns_config.weights)
    w_sum_init = scalarized_score(init_obj, lns_config.weights)
    w_sum_lns = scalarized_score(final_obj, lns_config.weights)

    def imp_pct(old, new):
        return 100.0 * (old - new) / (old + 1e-9)

    pareto_objectives = []
    seen_pareto = set()
    for objective in [final_obj, *lns_result.elite_objectives]:
        objective = tuple(float(value) for value in objective)
        if objective in seen_pareto:
            continue
        seen_pareto.add(objective)
        pareto_objectives.append(objective)

    return {
        "file_name": rel_file,
        "raw_path": raw_path,
        "num_jobs": inst.num_jobs,
        "num_mas": inst.num_mas,
        "init_source": "DRL",
        "fifo_mk": fifo_obj[0],
        "fifo_ene": fifo_obj[1],
        "fifo_pen": fifo_obj[2],
        "fifo_time_sec": fifo_time,
        "init_mk": init_obj[0],
        "init_ene": init_obj[1],
        "init_pen": init_obj[2],
        "init_time_sec": init_time,
        "lns_mk": final_obj[0],
        "lns_ene": final_obj[1],
        "lns_pen": final_obj[2],
        "pareto_objectives_json": json.dumps(
            pareto_objectives,
            ensure_ascii=False,
        ),
        "lns_time_sec": lns_elapsed,
        "hv_init": hv_init,
        "hv_lns": hv_lns,
        "hv_final": hv_final,
        "hv_delta": hv_lns - hv_init,
        "fifo_ratio_final": fifo_ratio_final,
        "mo_reward_vs_init": mo_reward,
        "mo_pairwise_vs_init": mo_reward,
        "mo_total_vs_init": mo_total_lns,
        "mo_total_init": mo_total_init,
        "weighted_sum_init": w_sum_init,
        "weighted_sum_lns": w_sum_lns,
        "mk_improve_pct": imp_pct(init_obj[0], final_obj[0]),
        "ene_improve_pct": imp_pct(init_obj[1], final_obj[1]),
        "pen_improve_pct": imp_pct(init_obj[2], final_obj[2]),
        "lns_iters": lns_result.iterations,
        "lns_improvements": lns_result.improvements,
        "lns_pick": pick_label,
        "time_limit_reached": time_limit_reached,
        "jobs_before_due": jobs_before,
        "jobs_on_due": jobs_on_due,
        "jobs_after_due": jobs_after,
        "num_jobs": num_jobs_inst,
        "total_time_sec": total_time_sec,
        "wall_limit_sec": wall_limit_sec,
        "due_factor": due_factor,
        "method_label": method_label,
    }


def _device_to_str(device) -> str:
    return str(device) if not isinstance(device, str) else device


def _run_instance_task(task: Dict) -> Tuple[int, Dict]:
    """Picklable worker entry for ProcessPoolExecutor."""
    torch.set_num_threads(1)
    device = torch.device(task["worker_device"])
    env_paras = copy.deepcopy(task["env_paras"])
    env_paras["device"] = device

    lns_config = LNSConfig.from_dict(task["lns_paras"])

    memories = PPO_model.Memory()
    model = _load_model(task["model_path"], task["model_paras"], task["train_paras"], device)
    lns_policy = load_lns_policy(
        task["lns_policy_path"],
        task["model_num_jobs"],
        task["model_num_mas"],
        device=_device_to_str(device),
    )

    row = run_single_instance(
        task["raw_path"],
        task["add_path"],
        env_paras,
        model,
        memories,
        lns_config,
        task["num_sample"],
        task["output_sol_dir"],
        task["rel_file"],
        global_seed=task.get("global_seed", 42),
        model_num_jobs=task.get("model_num_jobs"),
        model_num_mas=task.get("model_num_mas"),
        allow_cross_scale=task.get("allow_cross_scale", True),
        lns_policy=lns_policy,
        method_label=task.get("method_label", ""),
        due_factor=task.get("due_factor"),
        total_time_limit_sec=task.get("total_time_limit_sec"),
    )
    return task["idx"], row


def _print_row_progress(idx: int, total: int, fname: str, row: Dict) -> None:
    print(f"[{idx + 1}/{total}] {fname}", flush=True)
    print(
        "  FIFO({:.0f},{:.0f},{:.0f}) Init({:.0f},{:.0f},{:.0f}) LNS({:.0f},{:.0f},{:.0f}) mo_r={:.4f}".format(
            row["fifo_mk"], row["fifo_ene"], row["fifo_pen"],
            row["init_mk"], row["init_ene"], row["init_pen"],
            row["lns_mk"], row["lns_ene"], row["lns_pen"],
            row["mo_reward_vs_init"],
        ),
        flush=True,
    )


def _save_rows(rows: List[Dict], xlsx_path: str, csv_path: str) -> None:
    df = pd.DataFrame(rows)
    df.to_excel(xlsx_path, index=False)
    df.to_csv(csv_path, index=False)


def _run_instances_serial(
    files: List[str],
    raw_dir: str,
    add_dir: str,
    env_paras: dict,
    model,
    memories,
    lns_config: LNSConfig,
    num_sample: int,
    sol_dir: str,
    xlsx_path: str,
    csv_path: str,
    global_seed: int,
    model_num_jobs: Optional[int],
    model_num_mas: Optional[int],
    allow_cross_scale: bool,
    lns_policy=None,
    method_label: str = "",
    due_factor: Optional[float] = None,
    total_time_limit_sec: Optional[float] = None,
) -> List[Dict]:
    rows: List[Dict] = []
    for i, fname in enumerate(files):
        raw_path = os.path.join(raw_dir, fname)
        add_path = resolve_add_path(raw_path, add_dir, raw_root=raw_dir)
        row = run_single_instance(
            raw_path,
            add_path,
            env_paras,
            model,
            memories,
            lns_config,
            num_sample,
            sol_dir,
            fname,
            global_seed=global_seed,
            model_num_jobs=model_num_jobs,
            model_num_mas=model_num_mas,
            allow_cross_scale=allow_cross_scale,
            lns_policy=lns_policy,
            method_label=method_label,
            due_factor=due_factor,
            total_time_limit_sec=total_time_limit_sec,
        )
        rows.append(row)
        _print_row_progress(i, len(files), fname, row)
        _save_rows(rows, xlsx_path, csv_path)
    return rows


def _run_instances_parallel(
    files: List[str],
    raw_dir: str,
    add_dir: str,
    env_paras: dict,
    model_paras: dict,
    train_paras: dict,
    model_path: str,
    lns_paras: dict,
    num_sample: int,
    sol_dir: str,
    worker_device: str,
    parallel_workers: int,
    xlsx_path: str,
    csv_path: str,
    global_seed: int,
    model_num_jobs: Optional[int],
    model_num_mas: Optional[int],
    allow_cross_scale: bool,
    lns_policy_path: Optional[str] = None,
    method_label: str = "",
    due_factor: Optional[float] = None,
    total_time_limit_sec: Optional[float] = None,
) -> List[Dict]:
    env_paras_payload = copy.deepcopy(env_paras)
    env_paras_payload["device"] = _device_to_str(env_paras_payload.get("device", worker_device))

    tasks = []
    for i, fname in enumerate(files):
        raw_path = os.path.join(raw_dir, fname)
        add_path = resolve_add_path(raw_path, add_dir, raw_root=raw_dir)
        tasks.append({
            "idx": i,
            "fname": fname,
            "rel_file": fname,
            "raw_path": raw_path,
            "add_path": add_path,
            "env_paras": env_paras_payload,
            "model_paras": copy.deepcopy(model_paras),
            "train_paras": copy.deepcopy(train_paras),
            "model_path": model_path,
            "lns_paras": copy.deepcopy(lns_paras),
            "num_sample": num_sample,
            "output_sol_dir": sol_dir,
            "worker_device": worker_device,
            "global_seed": global_seed,
            "model_num_jobs": model_num_jobs,
            "model_num_mas": model_num_mas,
            "allow_cross_scale": allow_cross_scale,
            "lns_policy_path": lns_policy_path,
            "method_label": method_label,
            "due_factor": due_factor,
            "total_time_limit_sec": total_time_limit_sec,
        })

    results: Dict[int, Dict] = {}
    print(f"Parallel mode: {parallel_workers} workers on {worker_device}", flush=True)

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=parallel_workers, mp_context=mp_ctx) as executor:
        futures = [executor.submit(_run_instance_task, task) for task in tasks]
        for future in as_completed(futures):
            idx, row = future.result()
            results[idx] = row
            _print_row_progress(idx, len(files), files[idx], row)
            ordered = [results[j] for j in sorted(results)]
            _save_rows(ordered, xlsx_path, csv_path)

    return [results[j] for j in sorted(results)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config_lns.json")
    parser.add_argument("--raw_dir", default=None)
    parser.add_argument("--add_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--num_sample", type=int, help="Number of initial DRL samples")
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument(
        "--per_subset_instances",
        type=int,
        default=None,
        help="Sample up to N instances per top-level subdataset (e.g. Barnes, Hurink_edata)",
    )
    parser.add_argument(
        "--only_rel_files",
        default=None,
        help="Comma-separated relative paths under raw_dir (e.g. Hurink_edata/orb7.fjs)",
    )
    parser.add_argument(
        "--include_subsets",
        default=None,
        help="Comma-separated top-level subdatasets to include (e.g. Barnes,Brandimarete)",
    )
    parser.add_argument(
        "--parallel_workers",
        type=int,
        default=None,
        help="Process pool size (e.g. 20). Overrides config parallel_workers.",
    )
    parser.add_argument(
        "--time_limit_sec",
        type=float,
        default=None,
        help="Override lns_paras.time_limit_sec (e.g. 300)",
    )
    parser.add_argument("--method_label", default=None, help="Method name stored in history/results")
    parser.add_argument("--due_factor", type=float, default=None, help="Due-time multiplier for this run")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        lns_cfg = json.load(f)
    base_cfg, _ = _load_configs(lns_cfg.get("config_path", "./config.json"), args.config)

    env_paras = base_cfg["env_paras"]
    model_paras = base_cfg["model_paras"]
    train_paras = base_cfg["train_paras"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env_paras["device"] = device

    raw_dir = args.raw_dir or lns_cfg["raw_dir"]
    add_dir = args.add_dir or lns_cfg["add_dir"]
    output_dir = args.output_dir or lns_cfg["output_dir"]
    model_path = args.model_path or lns_cfg.get("model_path")
    max_instances = args.max_instances if args.max_instances is not None else int(lns_cfg.get("max_instances", 0))
    per_subset_instances = (
        args.per_subset_instances
        if args.per_subset_instances is not None
        else int(lns_cfg.get("per_subset_instances", 0))
    )
    num_sample = args.num_sample if args.num_sample is not None else int(lns_cfg.get("num_sample", 100))
    if num_sample < 1:
        parser.error("--num_sample must be positive")
    global_seed = int(lns_cfg.get("global_seed", 42))
    model_num_jobs = lns_cfg.get("model_num_jobs", base_cfg["env_paras"].get("num_jobs"))
    model_num_mas = lns_cfg.get("model_num_mas", base_cfg["env_paras"].get("num_mas"))
    allow_cross_scale = bool(lns_cfg.get("allow_cross_scale", True))
    parallel_workers = (
        args.parallel_workers
        if args.parallel_workers is not None
        else int(lns_cfg.get("parallel_workers", 1))
    )
    lns_policy_path = lns_cfg.get("lns_policy_path")
    lns_paras = lns_cfg.get("lns_paras", {})
    total_time_limit_sec = lns_cfg.get("total_time_limit_sec")
    if total_time_limit_sec is not None:
        total_time_limit_sec = float(total_time_limit_sec)
    if args.time_limit_sec is not None:
        lns_paras["time_limit_sec"] = args.time_limit_sec
    worker_device = lns_cfg.get("worker_device", "cpu")
    method_label = args.method_label if args.method_label is not None else lns_cfg.get("method_label", "")
    due_factor = args.due_factor if args.due_factor is not None else lns_cfg.get("due_factor")
    if parallel_workers <= 1:
        worker_device = _device_to_str(device)
    else:
        worker_device = str(worker_device)

    os.makedirs(output_dir, exist_ok=True)
    sol_dir = os.path.join(output_dir, "solution")

    for label, checkpoint in (("DRL construction", model_path), ("LNS policy", lns_policy_path)):
        if not checkpoint or not os.path.isfile(checkpoint):
            parser.error(f"{label} checkpoint not found: {checkpoint}")

    model = None
    lns_policy = None
    memories = PPO_model.Memory()
    if parallel_workers <= 1:
        model = _load_model(model_path, model_paras, train_paras, device)
        lns_policy = load_lns_policy(lns_policy_path, model_num_jobs, model_num_mas, device=str(device))
        print("Loaded checkpoints:", model_path, lns_policy_path)

    files = _list_raw_files(raw_dir)
    if args.only_rel_files:
        allow = {s.strip() for s in args.only_rel_files.split(",") if s.strip()}
        files = [f for f in files if f in allow]
        print(f"Filtered to {len(files)} instances: {files}", flush=True)
    if args.include_subsets:
        allow_subsets = {s.strip() for s in args.include_subsets.split(",") if s.strip()}
        files = [f for f in files if _subset_key(f) in allow_subsets]
        subset_counts: Dict[str, int] = {}
        for rel in files:
            subset_counts[_subset_key(rel)] = subset_counts.get(_subset_key(rel), 0) + 1
        print(
            f"Include subsets {sorted(allow_subsets)}: {len(files)} instances",
            flush=True,
        )
        for subset in sorted(subset_counts):
            print(f"  {subset}: {subset_counts[subset]}", flush=True)
    if per_subset_instances > 0:
        files = _sample_files_by_subset(files, per_subset_instances, global_seed)
        subset_counts: Dict[str, int] = {}
        for rel in files:
            subset_counts[_subset_key(rel)] = subset_counts.get(_subset_key(rel), 0) + 1
        print(
            f"Stratified sample: {len(files)} instances "
            f"({per_subset_instances} per subset, seed={global_seed})",
            flush=True,
        )
        for subset in sorted(subset_counts):
            print(f"  {subset}: {subset_counts[subset]}", flush=True)
    elif max_instances > 0:
        files = files[:max_instances]
        print(
            f"Warning: max_instances takes first {max_instances} sorted files "
            f"(often one subdataset only). Prefer --per_subset_instances for smoke.",
            flush=True,
        )
    print(f"Found {len(files)} instances under {raw_dir}")
    print(
        f"global_seed={global_seed}, model_scale={model_num_jobs}x{model_num_mas}, "
        f"allow_cross_scale={allow_cross_scale}",
        flush=True,
    )

    lns_config = LNSConfig.from_dict(lns_paras)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = os.path.join(output_dir, f"ml_lns_{stamp}.xlsx")
    csv_path = os.path.join(output_dir, f"ml_lns_{stamp}.csv")

    total_start = time.time()

    if parallel_workers > 1:
        rows = _run_instances_parallel(
            files,
            raw_dir,
            add_dir,
            env_paras,
            model_paras,
            train_paras,
            model_path,
            lns_paras,
            num_sample,
            sol_dir,
            worker_device,
            parallel_workers,
            xlsx_path,
            csv_path,
            global_seed,
            model_num_jobs,
            model_num_mas,
            allow_cross_scale,
            lns_policy_path,
            method_label,
            due_factor,
            total_time_limit_sec,
        )
    else:
        rows = _run_instances_serial(
            files,
            raw_dir,
            add_dir,
            env_paras,
            model,
            memories,
            lns_config,
            num_sample,
            sol_dir,
            xlsx_path,
            csv_path,
            global_seed,
            model_num_jobs,
            model_num_mas,
            allow_cross_scale,
            lns_policy,
            method_label,
            due_factor,
            total_time_limit_sec,
        )

    df = pd.DataFrame(rows)
    summary_lines = [
        "=== LNS EFFECT SUMMARY ===",
        f"instances: {len(df)}",
        f"avg init mk/en/pen: {df['init_mk'].mean():.2f} / {df['init_ene'].mean():.2f} / {df['init_pen'].mean():.2f}",
        f"avg lns  mk/en/pen: {df['lns_mk'].mean():.2f} / {df['lns_ene'].mean():.2f} / {df['lns_pen'].mean():.2f}",
        f"mk improved ratio: {(df['mk_improve_pct'] > 0).mean() * 100:.1f}%",
        f"ene improved ratio: {(df['ene_improve_pct'] > 0).mean() * 100:.1f}%",
        f"pen improved ratio: {(df['pen_improve_pct'] > 0).mean() * 100:.1f}%",
        f"avg mo_reward_vs_init: {df['mo_reward_vs_init'].mean():.4f}",
        f"avg mo_total_vs_init: {df['mo_total_vs_init'].mean():.4f}",
        f"avg weighted_sum init/lns: {df['weighted_sum_init'].mean():.2f} / {df['weighted_sum_lns'].mean():.2f}",
        f"avg hv_final: {df['hv_final'].mean():.2f}",
        f"parallel_workers: {parallel_workers}",
        f"global_seed: {global_seed}",
        f"drl_instances: {(df['init_source'] == 'DRL').sum()}",
        f"total_time_sec: {time.time() - total_start:.1f}",
        f"results: {xlsx_path}",
    ]
    summary = "\n".join(summary_lines)
    print(summary)
    with open(os.path.join(output_dir, f"ml_lns_{stamp}.summary.txt"), "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
