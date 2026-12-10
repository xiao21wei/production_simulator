#!/usr/bin/env python3
"""Train LNS repair (BC) + accept (BC/PPO-lite) policies."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import optim

from common.instance import load_instance, resolve_add_path
from env.lns_repair_env import LNSRepairEnv, LNSGraphState
from eval.fast_scheduler import FastScheduleEvaluator
from eval.moo_metrics import weighted_relative_reward, weighted_relative_total
from eval.schedule_solution import ScheduleSolution
from lns.destroy import apply_destroy, sample_destroy_operator
from lns.drl_policies import LNSPolicyConfig, LNSPolicyNetwork, save_lns_policy
from lns.repair import repair_solution_heuristic


def _list_instances(raw_dir: str, add_dir: str, max_n: int) -> List[Tuple[str, str]]:
    files = []
    for root, _, names in os.walk(raw_dir):
        for name in names:
            if name.endswith(".fjs"):
                rel = os.path.relpath(os.path.join(root, name), raw_dir)
                files.append(rel)
    files = sorted(files)
    if max_n > 0:
        files = files[:max_n]
    return [(os.path.join(raw_dir, f), resolve_add_path(os.path.join(raw_dir, f), add_dir, raw_root=raw_dir)) for f in files]


def _heuristic_rollout_steps(
    env: LNSRepairEnv,
    partial: ScheduleSolution,
    destroyed: set,
    init_baseline: Tuple[float, float, float],
    inst,
    evaluator: FastScheduleEvaluator,
    weights,
    rng: random.Random,
) -> List[Tuple[LNSGraphState, List[Tuple[int, int, int]], Tuple[int, int, int]]]:
    """Record (graph, eligible, chosen) per repair step using heuristic completion."""
    repaired = repair_solution_heuristic(partial, destroyed, inst, evaluator, weights, rng=rng, polish=False)
    rep_sim = evaluator.simulate(repaired)
    repaired.dispatch_order = rep_sim.dispatch_order
    partial_sim = evaluator.simulate(partial)
    env.resume_state(partial, partial_sim, destroyed, init_baseline=init_baseline)
    records = []
    rank = {o: i for i, o in enumerate(repaired.sequence)}
    max_steps = inst.num_opes * 4
    for _ in range(max_steps):
        if env.is_done():
            break
        eligible = env.eligible_actions()
        if not eligible:
            if not env._advance_time():
                break
            continue
        chosen = None
        for ope in repaired.dispatch_order:
            m_target = repaired.machines[ope]
            if m_target is None:
                continue
            for o, m, j in eligible:
                if o == ope and m == int(m_target):
                    chosen = (o, m, j)
                    break
            if chosen:
                break
        if chosen is None:
            chosen = min(eligible, key=lambda x: (rank.get(x[0], inst.num_opes), inst.proc_times[x[0], x[1]]))
        graph = env.build_graph_state()
        records.append((graph, list(eligible), chosen))
        env.step(chosen[0], chosen[1])
    return records


def _fifo_init(inst, evaluator: FastScheduleEvaluator) -> Tuple[ScheduleSolution, Tuple[float, float, float]]:
    fifo = ScheduleSolution(machines=[None] * inst.num_opes, sequence=list(range(inst.num_opes)))
    sim = evaluator.simulate(fifo)
    init_obj = (sim.makespan, sim.energy, sim.penalty)
    init_sol = ScheduleSolution(
        machines=[int(sim.ope_machine[o]) for o in range(inst.num_opes)],
        sequence=list(range(inst.num_opes)),
        dispatch_order=sim.dispatch_order,
        objectives=init_obj,
    )
    return init_sol, init_obj


def _run_heuristic_lns_trace(
    inst,
    evaluator: FastScheduleEvaluator,
    env: LNSRepairEnv,
    start_sol: ScheduleSolution,
    start_obj: Tuple[float, float, float],
    weights: Tuple[float, float, float],
    cfg: dict,
    rng: random.Random,
) -> Tuple[List, List]:
    """Simulate heuristic LNS for trace_time_sec; collect repair BC + accept samples."""
    trace_sec = float(cfg.get("trace_time_sec", 30))
    destroy_ops = cfg.get("destroy_operators", ["random_ops_ma", "critical_path_seq"])
    op_weights = cfg.get("destroy_operator_weights", {})
    destroy_fraction = float(cfg.get("destroy_fraction", 0.25))
    init_obj = start_obj

    bc_records = []
    accept_records = []
    current = start_sol.copy()
    current_obj = start_obj
    t0 = time.time()

    while time.time() - t0 < trace_sec:
        op = sample_destroy_operator(destroy_ops, rng, op_weights or None)
        partial, destroyed = apply_destroy(op, current, inst, evaluator, destroy_fraction, rng)
        steps = _heuristic_rollout_steps(env, partial, destroyed, init_obj, inst, evaluator, weights, rng)
        bc_records.extend(steps)

        cand = repair_solution_heuristic(partial, destroyed, inst, evaluator, weights, rng=rng)
        cand_obj = evaluator.evaluate(cand)
        mo_total_ok = weighted_relative_total(cand_obj, init_obj, weights) < weighted_relative_total(current_obj, init_obj, weights)
        pairwise_ok = weighted_relative_reward(current_obj, cand_obj, weights) > 0
        label = 1 if (mo_total_ok or pairwise_ok) else 0

        sim_c = evaluator.simulate(current)
        env.resume_state(current, sim_c, set(), init_baseline=init_obj)
        g_cur = env.build_graph_state()
        sim_n = evaluator.simulate(cand)
        env.resume_state(cand, sim_n, set(), init_baseline=init_obj)
        g_cand = env.build_graph_state(candidate_obj=cand_obj)
        delta = (
            (cand_obj[0] - current_obj[0]) / (current_obj[0] + 1e-9),
            (cand_obj[1] - current_obj[1]) / (current_obj[1] + 1e-9),
            (cand_obj[2] - current_obj[2]) / (current_obj[2] + 1e-9),
        )
        accept_records.append((g_cur, g_cand, delta, label))

        if label:
            current = cand
            current_obj = cand_obj

    return bc_records, accept_records


def collect_bc_data(paths: List[Tuple[str, str]], cfg: dict) -> List:
    weights = (
        float(cfg["weights"]["makespan"]),
        float(cfg["weights"]["energy"]),
        float(cfg["weights"]["penalty"]),
    )
    rng = random.Random(cfg.get("seed", 42))
    all_records = []
    for i, (raw_path, add_path) in enumerate(paths):
        print(f"[BC] instance {i + 1}/{len(paths)}: {os.path.basename(raw_path)}", flush=True)
        inst = load_instance(raw_path, add_path)
        evaluator = FastScheduleEvaluator(inst)
        env = LNSRepairEnv(inst, weights=weights)
        init_sol, init_obj = _fifo_init(inst, evaluator)
        for _ in range(cfg.get("episodes_per_instance", 8)):
            bc, _ = _run_heuristic_lns_trace(inst, evaluator, env, init_sol, init_obj, weights, cfg, rng)
            all_records.extend(bc)
    return all_records


def train_repair_bc(model: LNSPolicyNetwork, records: List, epochs: int, lr: float, device: str):
    opt = optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        n = 0
        rng = random.Random(ep)
        order = list(range(len(records)))
        rng.shuffle(order)
        for idx in order:
            graph, eligible, chosen = records[idx]
            if not eligible:
                continue
            g = LNSGraphState(
                feat_opes=graph.feat_opes.to(device),
                feat_mas=graph.feat_mas.to(device),
                ope_ma_adj=graph.ope_ma_adj.to(device),
                ope_pre_adj=graph.ope_pre_adj.to(device),
                eligible_mask=graph.eligible_mask,
                context=graph.context.to(device),
            )
            job_of_ope = list(range(graph.feat_opes.size(0)))
            logits = model.repair_logits(g, eligible, job_of_ope)
            target = eligible.index(chosen)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n += 1
        if (ep + 1) % max(1, epochs // 5) == 0:
            print(f"BC epoch {ep + 1}/{epochs} loss={total_loss / max(n, 1):.4f}")


def collect_accept_data(paths: List[Tuple[str, str]], cfg: dict) -> List:
    weights = (
        float(cfg["weights"]["makespan"]),
        float(cfg["weights"]["energy"]),
        float(cfg["weights"]["penalty"]),
    )
    rng = random.Random(cfg.get("seed", 42) + 1)
    records = []
    max_per_inst = int(cfg.get("accept_samples_per_instance", 40))
    for i, (raw_path, add_path) in enumerate(paths):
        print(f"[Accept] instance {i + 1}/{len(paths)}: {os.path.basename(raw_path)}", flush=True)
        inst = load_instance(raw_path, add_path)
        evaluator = FastScheduleEvaluator(inst)
        env = LNSRepairEnv(inst, weights=weights)
        init_sol, init_obj = _fifo_init(inst, evaluator)
        inst_records = []
        for _ in range(cfg.get("episodes_per_instance", 8)):
            _, acc = _run_heuristic_lns_trace(inst, evaluator, env, init_sol, init_obj, weights, cfg, rng)
            inst_records.extend(acc)
            if len(inst_records) >= max_per_inst:
                break
        records.extend(inst_records[:max_per_inst])
    return records


def train_accept_bc(model: LNSPolicyNetwork, records: List, epochs: int, lr: float, device: str):
    opt = optim.Adam(model.accept_head.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        rng = random.Random(ep)
        order = list(range(len(records)))
        rng.shuffle(order)
        for idx in order:
            g_cur, g_cand, delta, label = records[idx]
            gc = LNSGraphState(
                feat_opes=g_cur.feat_opes.to(device),
                feat_mas=g_cur.feat_mas.to(device),
                ope_ma_adj=g_cur.ope_ma_adj.to(device),
                ope_pre_adj=g_cur.ope_pre_adj.to(device),
                eligible_mask=g_cur.eligible_mask,
                context=g_cur.context.to(device),
            )
            gn = LNSGraphState(
                feat_opes=g_cand.feat_opes.to(device),
                feat_mas=g_cand.feat_mas.to(device),
                ope_ma_adj=g_cand.ope_ma_adj.to(device),
                ope_pre_adj=g_cand.ope_pre_adj.to(device),
                eligible_mask=g_cand.eligible_mask,
                context=g_cand.context.to(device),
            )
            logits = model.accept_logits(gc, gn, delta)
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([label], device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if (ep + 1) % max(1, epochs // 5) == 0:
            print(f"Accept BC epoch {ep + 1}/{epochs} loss={total_loss / max(len(records), 1):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config_lns_train.json")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    device = "cuda:0" if torch.cuda.is_available() and cfg.get("use_gpu", True) else "cpu"
    nj = int(cfg.get("num_jobs", 15))
    nm = int(cfg.get("num_mas", 8))
    hidden = int(cfg.get("lns_hidden", 128))
    model = LNSPolicyNetwork(nj, nm, LNSPolicyConfig(device=device, hidden=hidden))
    model.to(device)

    paths = _list_instances(cfg["raw_dir"], cfg["add_dir"], int(cfg.get("max_instances", 50)))
    print(f"Training on {len(paths)} instances, device={device}")

    bc_records = collect_bc_data(paths, cfg)
    print(f"Collected {len(bc_records)} repair BC steps")
    train_repair_bc(model, bc_records, int(cfg.get("bc_epochs", 30)), float(cfg.get("lr", 1e-3)), device)

    accept_records = collect_accept_data(paths, cfg)
    print(f"Collected {len(accept_records)} accept samples")
    train_accept_bc(model, accept_records, int(cfg.get("accept_epochs", 25)), float(cfg.get("lr", 1e-3)), device)

    os.makedirs(cfg.get("model_dir", "./model"), exist_ok=True)
    tag = cfg.get("model_tag", "15_8")
    repair_path = os.path.join(cfg["model_dir"], f"lns_repair_{tag}.pt")
    accept_path = os.path.join(cfg["model_dir"], f"lns_accept_{tag}.pt")
    combined_path = os.path.join(cfg["model_dir"], f"lns_policy_{tag}.pt")
    save_lns_policy(model, repair_path, {"stage": "repair_bc"})
    save_lns_policy(model, accept_path, {"stage": "accept_bc"})
    save_lns_policy(model, combined_path, {"stage": "combined"})
    print(f"Saved: {combined_path}")


if __name__ == "__main__":
    main()
