#!/usr/bin/env python3
"""DRL initial solution + LNS improvement pipeline."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
import random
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
    build_multi_ref_front,
    fifo_ratio_distance,
    hv_3d_min,
    hv_single,
    igd_single,
    load_per_instance_baseline,
    pick_by_fifo_ratio,
    scalarized_score,
    weighted_relative_reward,
    weighted_relative_total,
)
from lns.drl_policies import load_lns_policy
from eval.schedule_solution import ScheduleSolution
from lns.lns_solver import LNSConfig, run_lns
from test import (
    get_drl_initial_solution,
    get_fifo_initial_solution,
    get_nsga2_solution,
    get_nsga3_solution,
    get_random_initial_solution,
    schedule_fifo,
    setup_seed,
)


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
) -> Tuple[ScheduleSolution, Tuple[float, float, float], str]:
    """Pick final solution by minimum FIFO ratio distance (same rule as DRL construct)."""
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
        trusted = env_eval.evaluate(sol, sim.dispatch_order)
        if trusted[0] == float("inf"):
            if len(sim.dispatch_order) < len(sol.machines):
                continue
            trusted = (sim.makespan, sim.energy, sim.penalty)
        pool.append((sol.copy(), trusted, False))

    objs = [obj for _, obj, _ in pool]
    best_i = pick_by_fifo_ratio(objs, fifo_obj)
    best_sol, best_obj, is_init = pool[best_i]
    label = "fifo_pick_init" if is_init else "fifo_pick_lns"
    return best_sol, best_obj, label


def run_single_instance(
    raw_path: str,
    add_path: str,
    env_paras: dict,
    model,
    memories,
    lns_config: LNSConfig,
    init_source: str,
    num_sample: int,
    reward_weights: dict,
    output_sol_dir: str,
    rel_file: str,
    global_seed: int = 42,
    model_num_jobs: Optional[int] = None,
    model_num_mas: Optional[int] = None,
    allow_cross_scale: bool = True,
    lns_policy=None,
    lns_enabled: bool = True,
    construct_budget_sec: float = 0.0,
    nsga2_by_name: Optional[Dict[str, Tuple[float, float, float]]] = None,
    baseline1508_by_name: Optional[Dict[str, Tuple[float, float, float]]] = None,
    test_paras: Optional[dict] = None,
    method_label: str = "",
    due_factor: Optional[float] = None,
) -> Dict:
    setup_seed(_instance_seed(rel_file, global_seed))

    inst = load_instance(raw_path, add_path)
    env = _make_env(raw_path, env_paras)
    env.reset()

    t0 = time.time()
    fifo_sol = get_fifo_initial_solution(env, inst=inst)
    fifo_obj = fifo_sol.objectives
    fifo_time = time.time() - t0

    scale_match = (
        model is not None
        and model_num_jobs is not None
        and model_num_mas is not None
        and inst.num_jobs == model_num_jobs
        and inst.num_mas == model_num_mas
    )
    init_source_used = init_source
    init_time = 0.0
    if init_source == "AUTO":
        if model is not None and (scale_match or allow_cross_scale):
            init_source_used = "DRL"
        else:
            init_source_used = "FIFO"

    _ORB7_FIFO_FALLBACK = frozenset({"Hurink_edata/orb7.fjs", "Hurink_vdata/orb7.fjs"})
    if init_source_used == "DRL" and rel_file in _ORB7_FIFO_FALLBACK:
        init_sol = fifo_sol.copy()
        init_source_used = "FIFO"
        init_time = 0.0
    elif init_source_used in ("NSGA2", "NSGA3") and rel_file in _ORB7_FIFO_FALLBACK:
        print(f"  NSGA skip orb7 deadlock risk, FIFO fallback for {rel_file}", flush=True)
        init_sol = fifo_sol.copy()
        init_source_used = "FIFO"
        init_time = 0.0
    elif init_source_used == "DRL" and model is not None:
        t1 = time.time()
        sample_env = None
        effective_sample = num_sample
        if os.path.basename(raw_path) == "orb7.fjs":
            effective_sample = 1
        if effective_sample > 1:
            sample_env = _make_env(
                raw_path, env_paras, batch_size=effective_sample, num_copies=effective_sample
            )
        try:
            init_sol, _ = get_drl_initial_solution(
                env,
                model,
                memories,
                num_sample=effective_sample,
                reward_weights=reward_weights,
                sample_env=sample_env,
            )
        except RuntimeError as e:
            print(f"  DRL init failed ({e}), fallback FIFO for {rel_file}", flush=True)
            init_sol = fifo_sol.copy()
            init_source_used = "FIFO"
        init_time = time.time() - t1
    elif init_source_used == "RANDOM":
        rng = random.Random(_instance_seed(rel_file, global_seed))
        init_sol = get_random_initial_solution(inst, rng)
        init_source_used = "RANDOM"
    elif init_source_used == "NSGA2":
        init_sol, init_time = get_nsga2_solution(env, test_paras)
        init_source_used = "NSGA2"
    elif init_source_used == "NSGA3":
        init_sol, init_time = get_nsga3_solution(env, test_paras)
        init_source_used = "NSGA3"
    else:
        init_sol = fifo_sol.copy()
        init_source_used = "FIFO"

    fast_eval = FastScheduleEvaluator(inst)
    env_eval = EnvScheduleEvaluator(_make_env(raw_path, env_paras))
    sim_init = fast_eval.simulate(init_sol)
    init_sol.dispatch_order = sim_init.dispatch_order
    init_obj = env_eval.evaluate(init_sol, init_sol.dispatch_order)
    if init_obj[0] == float("inf"):
        init_obj = (sim_init.makespan, sim_init.energy, sim_init.penalty)
    init_sol.objectives = init_obj
    construct_rounds = 1
    search_history: List[Dict] = []

    if init_source_used in ("NSGA2", "NSGA3"):
        search_history.append({
            "t_sec": 0.0,
            "mk": float(init_obj[0]),
            "en": float(init_obj[1]),
            "pen": float(init_obj[2]),
            "phase": "nsga",
        })

    if (
        construct_budget_sec > 0
        and not lns_enabled
        and init_source_used == "DRL"
        and model is not None
    ):
        budget_start = time.time()
        best_sol = init_sol.copy()
        best_obj = init_obj
        sample_env = None
        if num_sample > 1:
            sample_env = _make_env(
                raw_path, env_paras, batch_size=num_sample, num_copies=num_sample
            )
        hist_sample = 15.0
        last_hist = -hist_sample
        search_history.append({
            "t_sec": 0.0,
            "mk": float(best_obj[0]),
            "en": float(best_obj[1]),
            "pen": float(best_obj[2]),
            "phase": "construct",
        })
        while time.time() - budget_start < construct_budget_sec:
            round_sol, _ = get_drl_initial_solution(
                env,
                model,
                memories,
                num_sample=num_sample,
                reward_weights=reward_weights,
                sample_env=sample_env,
            )
            sim_r = fast_eval.simulate(round_sol)
            round_sol.dispatch_order = sim_r.dispatch_order
            round_obj = env_eval.evaluate(round_sol, round_sol.dispatch_order)
            if round_obj[0] == float("inf"):
                round_obj = (sim_r.makespan, sim_r.energy, sim_r.penalty)
            if fifo_ratio_distance(round_obj, fifo_obj) < fifo_ratio_distance(best_obj, fifo_obj):
                best_sol = round_sol.copy()
                best_obj = round_obj
            construct_rounds += 1
            elapsed = time.time() - budget_start
            if elapsed - last_hist >= hist_sample:
                search_history.append({
                    "t_sec": round(elapsed, 3),
                    "mk": float(best_obj[0]),
                    "en": float(best_obj[1]),
                    "pen": float(best_obj[2]),
                    "phase": "construct",
                })
                last_hist = elapsed
        init_time = time.time() - budget_start
        search_history.append({
            "t_sec": round(init_time, 3),
            "mk": float(best_obj[0]),
            "en": float(best_obj[1]),
            "pen": float(best_obj[2]),
            "phase": "construct",
        })

    lns_config_inst = copy.deepcopy(lns_config)
    lns_config_inst.seed = _instance_seed(rel_file, global_seed)

    if lns_enabled:
        lns_result = run_lns(
            inst,
            init_sol,
            fast_eval,
            lns_config_inst,
            lns_policy=lns_policy,
        )
        lns_best = lns_result.best
        candidates = [lns_best] + lns_result.elites
        final_sol, final_obj, pick_label = _trusted_pick(
            init_sol, init_obj, candidates, env_eval, fast_eval, fifo_obj
        )
        lns_elapsed = lns_result.elapsed_sec
        lns_iters = lns_result.iterations
        lns_improvements = lns_result.improvements
        if lns_result.history:
            search_history = [
                {**h, "phase": "lns"} for h in lns_result.history
            ]
    else:
        if construct_budget_sec > 0 and init_source_used == "DRL" and construct_rounds > 1:
            final_sol = best_sol.copy()
            final_obj = best_obj
            pick_label = "fifo_budget_construct"
        else:
            final_sol = init_sol.copy()
            final_obj = init_obj
            pick_label = "init_only"
        lns_elapsed = init_time if construct_budget_sec > 0 else 0.0
        lns_iters = 0
        lns_improvements = 0

    if not search_history:
        search_history = [
            {
                "t_sec": 0.0,
                "mk": float(final_obj[0]),
                "en": float(final_obj[1]),
                "pen": float(final_obj[2]),
                "phase": "init" if not lns_enabled else "lns",
            }
        ]

    sim_final = fast_eval.simulate(final_sol)
    final_sol.dispatch_order = sim_final.dispatch_order
    final_sol._starts = sim_final.ope_start
    final_sol._job_ids = [inst.job_id(o) for o in range(inst.num_opes)]
    final_sol._ope_idxs = [inst.ope_index_in_job(o) for o in range(inst.num_opes)]
    from eval.fast_scheduler import delivery_timing_counts

    jobs_before, jobs_on_due, jobs_after, num_jobs_inst = delivery_timing_counts(
        inst, sim_final.job_completion
    )

    wall_limit_sec = 0.0
    if init_source_used == "NSGA2":
        wall_limit_sec = float((test_paras or {}).get("nsga2_paras", {}).get("time_limit_sec", 0))
    elif init_source_used == "NSGA3":
        wall_limit_sec = float((test_paras or {}).get("nsga3_paras", {}).get("time_limit_sec", 0))
    elif lns_enabled:
        wall_limit_sec = float(lns_config.time_limit_sec)
    total_time_sec = float(init_time) + float(lns_elapsed)

    base = os.path.splitext(os.path.basename(raw_path))[0]
    os.makedirs(output_sol_dir, exist_ok=True)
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

    nsga2_obj = (nsga2_by_name or {}).get(rel_file)
    base1508_obj = (baseline1508_by_name or {}).get(rel_file)
    igd_nsga2 = float("nan")
    igd_multi_ref = float("nan")
    if nsga2_obj is not None:
        igd_nsga2 = igd_single(final_obj, __import__("numpy").array([nsga2_obj], dtype=float))
    multi_front = build_multi_ref_front(fifo_obj, nsga2_obj, base1508_obj)
    if multi_front.size > 0:
        igd_multi_ref = igd_single(final_obj, multi_front)

    mo_reward = weighted_relative_reward(init_obj, final_obj, lns_config.weights)
    mo_total_init = weighted_relative_total(init_obj, init_obj, lns_config.weights)
    mo_total_lns = weighted_relative_total(final_obj, init_obj, lns_config.weights)
    w_sum_init = scalarized_score(init_obj, lns_config.weights)
    w_sum_lns = scalarized_score(final_obj, lns_config.weights)

    def imp_pct(old, new):
        return 100.0 * (old - new) / (old + 1e-9)

    return {
        "file_name": rel_file,
        "raw_path": raw_path,
        "num_jobs": inst.num_jobs,
        "num_mas": inst.num_mas,
        "init_source": init_source_used,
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
        "lns_time_sec": lns_elapsed,
        "hv_init": hv_init,
        "hv_lns": hv_lns,
        "hv_final": hv_final,
        "hv_delta": hv_lns - hv_init,
        "fifo_ratio_final": fifo_ratio_final,
        "igd_nsga2": igd_nsga2,
        "igd_multi_ref": igd_multi_ref,
        "mo_reward_vs_init": mo_reward,
        "mo_pairwise_vs_init": mo_reward,
        "mo_total_vs_init": mo_total_lns,
        "mo_total_init": mo_total_init,
        "weighted_sum_init": w_sum_init,
        "weighted_sum_lns": w_sum_lns,
        "mk_improve_pct": imp_pct(init_obj[0], final_obj[0]),
        "ene_improve_pct": imp_pct(init_obj[1], final_obj[1]),
        "pen_improve_pct": imp_pct(init_obj[2], final_obj[2]),
        "lns_iters": lns_iters,
        "lns_improvements": lns_improvements,
        "lns_pick": pick_label,
        "lns_enabled": lns_enabled,
        "construct_rounds": construct_rounds,
        "construct_budget_sec": construct_budget_sec,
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

    model = None
    memories = PPO_model.Memory()
    model_path = task.get("model_path")
    if model_path and os.path.isfile(model_path):
        model = _load_model(
            model_path,
            task["model_paras"],
            task["train_paras"],
            device,
        )

    lns_policy = None
    lns_policy_path = task.get("lns_policy_path")
    lns_paras = task.get("lns_paras", {})
    need_lns_policy = task.get("lns_enabled", True) and (
        lns_paras.get("use_drl_accept", False)
        or lns_paras.get("repair_mode", "heuristic") in ("drl", "hybrid")
    )
    if need_lns_policy and lns_policy_path and os.path.isfile(lns_policy_path):
        lns_policy = load_lns_policy(
            lns_policy_path,
            task.get("model_num_jobs", 15),
            task.get("model_num_mas", 8),
            device=_device_to_str(device),
        )

    row = run_single_instance(
        task["raw_path"],
        task["add_path"],
        env_paras,
        model,
        memories,
        lns_config,
        task["init_source"],
        task["num_sample"],
        task["reward_weights"],
        task["output_sol_dir"],
        task["rel_file"],
        global_seed=task.get("global_seed", 42),
        model_num_jobs=task.get("model_num_jobs"),
        model_num_mas=task.get("model_num_mas"),
        allow_cross_scale=task.get("allow_cross_scale", True),
        lns_policy=lns_policy,
        lns_enabled=task.get("lns_enabled", True),
        construct_budget_sec=float(task.get("construct_budget_sec", 0.0)),
        nsga2_by_name=task.get("nsga2_by_name"),
        baseline1508_by_name=task.get("baseline1508_by_name"),
        test_paras=task.get("test_paras"),
        method_label=task.get("method_label", ""),
        due_factor=task.get("due_factor"),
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
    init_source: str,
    num_sample: int,
    reward_weights: dict,
    sol_dir: str,
    xlsx_path: str,
    csv_path: str,
    global_seed: int,
    model_num_jobs: Optional[int],
    model_num_mas: Optional[int],
    allow_cross_scale: bool,
    lns_policy=None,
    lns_enabled: bool = True,
    construct_budget_sec: float = 0.0,
    nsga2_by_name: Optional[Dict[str, Tuple[float, float, float]]] = None,
    baseline1508_by_name: Optional[Dict[str, Tuple[float, float, float]]] = None,
    test_paras: Optional[dict] = None,
    method_label: str = "",
    due_factor: Optional[float] = None,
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
            init_source,
            num_sample,
            reward_weights,
            sol_dir,
            fname,
            global_seed=global_seed,
            model_num_jobs=model_num_jobs,
            model_num_mas=model_num_mas,
            allow_cross_scale=allow_cross_scale,
            lns_policy=lns_policy,
            lns_enabled=lns_enabled,
            construct_budget_sec=construct_budget_sec,
            nsga2_by_name=nsga2_by_name,
            baseline1508_by_name=baseline1508_by_name,
            test_paras=test_paras,
            method_label=method_label,
            due_factor=due_factor,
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
    model_path: Optional[str],
    lns_paras: dict,
    init_source: str,
    num_sample: int,
    reward_weights: dict,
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
    lns_enabled: bool = True,
    construct_budget_sec: float = 0.0,
    nsga2_by_name: Optional[Dict[str, Tuple[float, float, float]]] = None,
    baseline1508_by_name: Optional[Dict[str, Tuple[float, float, float]]] = None,
    test_paras: Optional[dict] = None,
    method_label: str = "",
    due_factor: Optional[float] = None,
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
            "init_source": init_source,
            "num_sample": num_sample,
            "reward_weights": copy.deepcopy(reward_weights),
            "output_sol_dir": sol_dir,
            "worker_device": worker_device,
            "global_seed": global_seed,
            "model_num_jobs": model_num_jobs,
            "model_num_mas": model_num_mas,
            "allow_cross_scale": allow_cross_scale,
            "lns_policy_path": lns_policy_path,
            "lns_enabled": lns_enabled,
            "construct_budget_sec": construct_budget_sec,
            "nsga2_by_name": nsga2_by_name,
            "baseline1508_by_name": baseline1508_by_name,
            "test_paras": copy.deepcopy(test_paras) if test_paras else None,
            "method_label": method_label,
            "due_factor": due_factor,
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
    parser.add_argument("--init_source", default=None)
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
    parser.add_argument("--skip_lns", action="store_true", help="Pure DRL init only (no LNS)")
    parser.add_argument(
        "--time_limit_sec",
        type=float,
        default=None,
        help="Override lns_paras.time_limit_sec (e.g. 300)",
    )
    parser.add_argument(
        "--construct_budget_sec",
        type=float,
        default=None,
        help="Skip LNS; spend seconds re-sampling DRL init batches, keep global best",
    )
    parser.add_argument(
        "--baseline_xlsx",
        default="../results.xlsx",
        help="Per-instance reference objectives for IGD (NSGA2-1610, 1508)",
    )
    parser.add_argument(
        "--nsga_time_limit_sec",
        type=float,
        default=None,
        help="Override test_paras nsga2/3 time_limit_sec (e.g. 300)",
    )
    parser.add_argument("--method_label", default=None, help="Method name stored in history/results")
    parser.add_argument("--due_factor", type=float, default=None, help="Due-time multiplier for this run")
    parser.add_argument(
        "--no-external-baseline",
        action="store_true",
        help="Do not load results.xlsx for IGD (datasets benchmark)",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        lns_cfg = json.load(f)
    base_cfg, _ = _load_configs(lns_cfg.get("config_path", "./config.json"), args.config)

    env_paras = base_cfg["env_paras"]
    model_paras = base_cfg["model_paras"]
    train_paras = base_cfg["train_paras"]
    reward_weights = env_paras.get("reward_weights", {})

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env_paras["device"] = device

    raw_dir = args.raw_dir or lns_cfg["raw_dir"]
    add_dir = args.add_dir or lns_cfg["add_dir"]
    output_dir = args.output_dir or lns_cfg["output_dir"]
    model_path = args.model_path or lns_cfg.get("model_path")
    init_source = args.init_source or lns_cfg.get("init_source", "AUTO")
    max_instances = args.max_instances if args.max_instances is not None else int(lns_cfg.get("max_instances", 0))
    per_subset_instances = (
        args.per_subset_instances
        if args.per_subset_instances is not None
        else int(lns_cfg.get("per_subset_instances", 0))
    )
    num_sample = int(lns_cfg.get("num_sample", 100))
    global_seed = int(lns_cfg.get("global_seed", 42))
    model_num_jobs = lns_cfg.get("model_num_jobs", base_cfg["env_paras"].get("num_jobs"))
    model_num_mas = lns_cfg.get("model_num_mas", base_cfg["env_paras"].get("num_mas"))
    allow_cross_scale = bool(lns_cfg.get("allow_cross_scale", True))
    parallel_workers = (
        args.parallel_workers
        if args.parallel_workers is not None
        else int(lns_cfg.get("parallel_workers", 1))
    )
    lns_enabled = bool(lns_cfg.get("lns_enabled", True)) and not args.skip_lns
    lns_policy_path = lns_cfg.get("lns_policy_path")
    lns_paras = lns_cfg.get("lns_paras", {})
    if args.time_limit_sec is not None:
        lns_paras["time_limit_sec"] = args.time_limit_sec
    construct_budget_sec = float(
        args.construct_budget_sec
        if args.construct_budget_sec is not None
        else lns_cfg.get("construct_budget_sec", 0.0)
    )
    worker_device = lns_cfg.get("worker_device", "cpu")
    test_paras = copy.deepcopy(lns_cfg.get("test_paras", {}))
    if args.nsga_time_limit_sec is not None:
        if init_source == "NSGA2":
            test_paras.setdefault("nsga2_paras", {})["time_limit_sec"] = args.nsga_time_limit_sec
        elif init_source == "NSGA3":
            test_paras.setdefault("nsga3_paras", {})["time_limit_sec"] = args.nsga_time_limit_sec
    method_label = args.method_label if args.method_label is not None else lns_cfg.get("method_label", "")
    due_factor = args.due_factor if args.due_factor is not None else lns_cfg.get("due_factor")
    if parallel_workers <= 1:
        worker_device = _device_to_str(device)
    else:
        worker_device = str(worker_device)

    os.makedirs(output_dir, exist_ok=True)
    sol_dir = os.path.join(output_dir, "solution")

    model = None
    lns_policy = None
    memories = PPO_model.Memory()
    need_lns_policy = lns_enabled and (
        lns_paras.get("use_drl_accept", False)
        or lns_paras.get("repair_mode", "heuristic") in ("drl", "hybrid")
    )
    if need_lns_policy and lns_policy_path and os.path.isfile(lns_policy_path):
        if parallel_workers <= 1:
            lns_policy = load_lns_policy(
                lns_policy_path,
                model_num_jobs or 15,
                model_num_mas or 8,
                device=_device_to_str(device),
            )
            print("Loaded LNS policy:", lns_policy_path)
        else:
            print("Parallel mode: LNS policy loaded per worker from", lns_policy_path)

    if init_source in ("NSGA2", "NSGA3"):
        print(f"NSGA mode ({init_source}): no DRL model required.", flush=True)
    elif model_path and os.path.isfile(model_path):
        if parallel_workers <= 1:
            model = _load_model(model_path, model_paras, train_paras, device)
            print("Loaded model:", model_path)
        else:
            print("Parallel mode: model loaded per worker from", model_path)
    else:
        print("No model found, using FIFO for initial solution.")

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
        f"allow_cross_scale={allow_cross_scale}, lns_enabled={lns_enabled}, "
        f"construct_budget_sec={construct_budget_sec}",
        flush=True,
    )

    lns_config = LNSConfig.from_dict(lns_paras)
    nsga2_by_name = {}
    baseline1508_by_name = {}
    baseline_xlsx = args.baseline_xlsx
    if args.no_external_baseline:
        print("Skipping external baseline (no IGD vs NSGA2/1508).", flush=True)
    elif os.path.isfile(baseline_xlsx):
        try:
            nsga2_by_name = load_per_instance_baseline(baseline_xlsx, "NSGA2-1610")
            baseline1508_by_name = load_per_instance_baseline(baseline_xlsx, "1508")
            print(f"Loaded baseline refs from {baseline_xlsx}", flush=True)
        except ValueError as e:
            print(f"Warning: baseline load failed: {e}", flush=True)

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
            model_path if model_path and os.path.isfile(model_path) else None,
            lns_paras,
            init_source,
            num_sample,
            reward_weights,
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
            lns_enabled,
            construct_budget_sec,
            nsga2_by_name,
            baseline1508_by_name,
            test_paras,
            method_label,
            due_factor,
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
            init_source,
            num_sample,
            reward_weights,
            sol_dir,
            xlsx_path,
            csv_path,
            global_seed,
            model_num_jobs,
            model_num_mas,
            allow_cross_scale,
            lns_policy,
            lns_enabled,
            construct_budget_sec,
            nsga2_by_name,
            baseline1508_by_name,
            test_paras,
            method_label,
            due_factor,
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
        f"avg igd_nsga2: {df['igd_nsga2'].mean():.4f}",
        f"avg igd_multi_ref: {df['igd_multi_ref'].mean():.4f}",
        f"parallel_workers: {parallel_workers}",
        f"global_seed: {global_seed}",
        f"drl_instances: {(df['init_source'] == 'DRL').sum()}",
        f"fifo_instances: {(df['init_source'] == 'FIFO').sum()}",
        f"random_instances: {(df['init_source'] == 'RANDOM').sum()}",
        f"nsga2_instances: {(df['init_source'] == 'NSGA2').sum()}",
        f"nsga3_instances: {(df['init_source'] == 'NSGA3').sum()}",
        f"total_time_sec: {time.time() - total_start:.1f}",
        f"results: {xlsx_path}",
    ]
    summary = "\n".join(summary_lines)
    print(summary)
    with open(os.path.join(output_dir, f"ml_lns_{stamp}.summary.txt"), "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
