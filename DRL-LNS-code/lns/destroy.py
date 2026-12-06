"""LNS destroy operators."""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from common.instance import FJSPInstance
from eval.fast_scheduler import FastScheduleEvaluator, SimulationResult
from eval.schedule_solution import ScheduleSolution


def _num_destroy(n: int, fraction: float, min_k: int = 1) -> int:
    return max(min_k, int(round(n * fraction)))


def sample_destroy_operator(
    operators: List[str],
    rng: random.Random,
    operator_weights: Optional[Dict[str, float]] = None,
) -> str:
    """Weighted random choice of destroy operator."""
    if not operators:
        raise ValueError("destroy_operators is empty")
    if not operator_weights:
        return rng.choice(operators)
    weights = [float(operator_weights.get(op, 1.0)) for op in operators]
    return rng.choices(operators, weights=weights, k=1)[0]


def _critical_path_ops(sim: SimulationResult, inst: FJSPInstance) -> List[int]:
    """Ops on makespan-critical path (backward from max end op)."""
    if sim.dispatch_order:
        end_times = {o: sim.ope_end[o] for o in sim.dispatch_order}
        if not end_times:
            return []
        start_op = max(end_times, key=lambda o: end_times[o])
    else:
        start_op = int(np.argmax(sim.ope_end))

    path = [start_op]
    cur_end = sim.ope_start[start_op]
    visited = {start_op}

    for _ in range(inst.num_opes):
        found = False
        best = None
        best_start = -1.0
        for o in range(inst.num_opes):
            if o in visited or sim.ope_end[o] < 0:
                continue
            if abs(sim.ope_end[o] - cur_end) < 1e-6:
                if sim.ope_start[o] > best_start:
                    best_start = sim.ope_start[o]
                    best = o
            elif sim.ope_end[o] <= cur_end + 1e-6 and sim.ope_start[o] >= 0:
                if sim.ope_start[o] > best_start:
                    best_start = sim.ope_start[o]
                    best = o
        if best is None:
            break
        if best == start_op:
            break
        path.append(best)
        visited.add(best)
        cur_end = sim.ope_start[best]
        found = True
        if cur_end <= 0:
            break
        if not found:
            break
    return path


def _high_penalty_ops(sim: SimulationResult, inst: FJSPInstance, k: int) -> List[int]:
    scores = []
    for j in range(inst.num_jobs):
        completion = sim.job_completion[j]
        due = inst.job_feat[j, 2]
        w = inst.job_feat[j, 0]
        early_c = inst.job_feat[j, 3]
        tardy_c = inst.job_feat[j, 4]
        earliness = max(0.0, due - completion)
        tardy = max(0.0, completion - due)
        penalty = w * (
            earliness * early_c + tardy * tardy_c
        )
        scores.append(
            (
                penalty,
                int(inst.end_ope_biases[j]),
                j,
            )
        )
    scores.sort(reverse=True)
    ops = []
    for _, _, job in scores:
        first = int(inst.num_ope_biases[job])
        last = int(inst.end_ope_biases[job])
        job_ops = list(range(first, last + 1))
        for ope in reversed(job_ops):
            ops.append(ope)
            if len(ops) >= k:
                return ops
    return ops[:k]


def destroy_random_ops(sol: ScheduleSolution, k: int, rng: random.Random) -> Tuple[ScheduleSolution, Set[int]]:
    assigned = sol.get_assigned_ops()
    if not assigned:
        return sol.copy(), set()
    k = min(k, len(assigned))
    removed = set(rng.sample(assigned, k))
    new = sol.copy()
    for o in removed:
        new.machines[o] = None
    new.sequence = [o for o in new.sequence if o not in removed] + list(removed)
    return new, removed


def destroy_random_ma(sol: ScheduleSolution, k: int, inst: FJSPInstance, rng: random.Random) -> Tuple[ScheduleSolution, Set[int]]:
    assigned = sol.get_assigned_ops()
    if not assigned:
        return sol.copy(), set()
    k = min(k, len(assigned))
    targets = set(rng.sample(assigned, k))
    new = sol.copy()
    for o in targets:
        feas = inst.feasible_machines[o]
        cur = new.machines[o]
        alt = [m for m in feas if m != cur]
        if alt:
            new.machines[o] = rng.choice(alt)
        else:
            new.machines[o] = None
    return new, targets


def destroy_critical_path_seq(
    sol: ScheduleSolution, sim: SimulationResult, inst: FJSPInstance, k: int, rng: random.Random
) -> Tuple[ScheduleSolution, Set[int]]:
    path = _critical_path_ops(sim, inst)
    if not path:
        return destroy_random_ops(sol, k, rng)
    k = min(k, len(path))
    removed = set(rng.sample(path, k))
    new = sol.copy()
    for o in removed:
        new.machines[o] = None
    new.sequence = [o for o in new.sequence if o not in removed] + list(removed)
    return new, removed


def destroy_high_penalty(
    sol: ScheduleSolution, sim: SimulationResult, inst: FJSPInstance, k: int, rng: random.Random
) -> Tuple[ScheduleSolution, Set[int]]:
    ops = _high_penalty_ops(sim, inst, k)
    if not ops:
        return destroy_random_ops(sol, k, rng)
    removed = set(ops)
    new = sol.copy()
    for o in removed:
        new.machines[o] = None
    new.sequence = [o for o in new.sequence if o not in removed] + list(removed)
    return new, removed


def destroy_critical_ma(
    sol: ScheduleSolution, sim: SimulationResult, inst: FJSPInstance, k: int, rng: random.Random
) -> Tuple[ScheduleSolution, Set[int]]:
    path = _critical_path_ops(sim, inst)
    if not path:
        return destroy_random_ma(sol, k, inst, rng)
    k = min(k, len(path))
    targets = set(rng.sample(path, k))
    new = sol.copy()
    for o in targets:
        feas = inst.feasible_machines[o]
        cur = new.machines[o]
        alt = [m for m in feas if m != cur]
        new.machines[o] = rng.choice(alt) if alt else None
    return new, targets


def destroy_random_jobs_ma(
    sol: ScheduleSolution, inst: FJSPInstance, rng: random.Random, max_jobs: int = 3
) -> Tuple[ScheduleSolution, Set[int]]:
    n_jobs = min(max_jobs, max(1, rng.randint(1, max_jobs)))
    jobs = rng.sample(range(inst.num_jobs), n_jobs)
    targets: Set[int] = set()
    new = sol.copy()
    for j in jobs:
        first = int(inst.num_ope_biases[j])
        last = int(inst.end_ope_biases[j])
        for o in range(first, last + 1):
            if new.machines[o] is None:
                continue
            feas = inst.feasible_machines[o]
            cur = new.machines[o]
            alt = [m for m in feas if m != cur]
            if alt:
                new.machines[o] = rng.choice(alt)
                targets.add(o)
    return new, targets


def apply_destroy(
    name: str,
    sol: ScheduleSolution,
    inst: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    fraction: float,
    rng: random.Random,
) -> Tuple[ScheduleSolution, Set[int]]:
    sim = evaluator.simulate(sol)
    n = max(1, sol.num_opes)
    k = _num_destroy(n, fraction)

    if name == "random_ops_seq":
        return destroy_random_ops(sol, k, rng)
    if name == "random_ops_ma":
        return destroy_random_ma(sol, k, inst, rng)
    if name == "critical_path_seq":
        return destroy_critical_path_seq(sol, sim, inst, k, rng)
    if name == "critical_path_ma":
        return destroy_critical_ma(sol, sim, inst, k, rng)
    if name == "high_penalty_seq":
        return destroy_high_penalty(sol, sim, inst, k, rng)
    if name == "random_jobs_ma":
        return destroy_random_jobs_ma(sol, inst, rng)
    return destroy_random_ops(sol, k, rng)
