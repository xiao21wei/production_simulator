#!/usr/bin/env python3
"""Smoke test: LNSRepairEnv internal consistency vs FastScheduleEvaluator."""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random

from common.instance import load_instance, resolve_add_path
from env.lns_repair_env import LNSRepairEnv
from eval.fast_scheduler import FastScheduleEvaluator
from eval.schedule_solution import ScheduleSolution
from lns.destroy import apply_destroy
from lns.repair import repair_solution_heuristic


def list_scheduling_pick(env: LNSRepairEnv, eligible):
    rank = {o: i for i, o in enumerate(env.state.sequence)}
    return min(eligible, key=lambda x: (rank.get(x[0], env.inst.num_opes), x[0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default="./data_test1/1508/raw")
    parser.add_argument("--add_dir", default="./data_test1/1508/add")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw_dir, "**/*.fjs"), recursive=True))
    if not files:
        print("No instances found")
        return 1
    raw_path = files[0]
    add_path = resolve_add_path(raw_path, args.add_dir, raw_root=args.raw_dir)
    inst = load_instance(raw_path, add_path)
    evaluator = FastScheduleEvaluator(inst)
    env = LNSRepairEnv(inst)

    init = ScheduleSolution(machines=[None] * inst.num_opes, sequence=list(range(inst.num_opes)))
    sim = evaluator.simulate(init)
    init_sol = ScheduleSolution(
        machines=[int(sim.ope_machine[o]) if sim.ope_end[o] >= 0 else None for o in range(inst.num_opes)],
        sequence=list(range(inst.num_opes)),
        dispatch_order=sim.dispatch_order,
    )
    init_obj = (sim.makespan, sim.energy, sim.penalty)
    rng = random.Random(0)
    partial, destroyed = apply_destroy("random_ops_ma", init_sol, inst, evaluator, 0.2, rng)
    repaired = repair_solution_heuristic(partial, destroyed, inst, evaluator, (1, 1, 1), rng=rng)

    partial_sim = evaluator.simulate(partial)
    env.resume_state(partial, partial_sim, destroyed, init_baseline=init_obj)

    ok = env.step_until_done(lambda elig: list_scheduling_pick(env, elig))
    sol = env.to_solution()
    sim = evaluator.simulate(sol)
    fast_obj = (sim.makespan, sim.energy, sim.penalty)
    env_obj = env.get_objectives()
    complete = len(sim.dispatch_order) >= inst.num_opes and fast_obj[0] < float("inf")

    print(f"step_until_done ok={ok} done={env.is_done()} complete={complete}")
    print(f"simulate(sol):       mk={fast_obj[0]:.4f} en={fast_obj[1]:.4f} pen={fast_obj[2]:.4f}")
    print(f"env.get_objectives(): mk={env_obj[0]:.4f} en={env_obj[1]:.4f} pen={env_obj[2]:.4f}")
    tol = 1e-2
    match = ok and complete and all(abs(a - b) < tol * max(abs(b), 1) for a, b in zip(env_obj, fast_obj))
    print("PASS" if match else "FAIL")
    return 0 if match else 1


if __name__ == "__main__":
    raise SystemExit(main())
