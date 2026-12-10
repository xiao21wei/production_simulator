"""LNS repair operators."""
from __future__ import annotations

import random
from typing import List, Optional, Set, Tuple

from ..common.instance import FJSPInstance
from ..eval.fast_scheduler import FastScheduleEvaluator
from ..eval.moo_metrics import scalarized_score
from ..eval.schedule_solution import ScheduleSolution, complete_machines_spt


def _eval_score(evaluator: FastScheduleEvaluator, sol: ScheduleSolution, weights) -> Tuple[float, Tuple[float, float, float]]:
    obj = evaluator.evaluate(sol)
    sol.objectives = obj
    return scalarized_score(obj, weights), obj


def repair_greedy_completion(
    partial: ScheduleSolution,
    inst: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    weights=(1.0, 1.0, 1.0),
) -> ScheduleSolution:
    """Assign missing machines via SPT and keep sequence."""
    sol = partial.copy()
    sol.machines = complete_machines_spt(inst, sol.machines)
    unassigned = [o for o in range(sol.num_opes) if o not in sol.sequence]
    sol.sequence = sol.sequence + unassigned
    _eval_score(evaluator, sol, weights)
    return sol


def repair_best_insertion(
    partial: ScheduleSolution,
    inst: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    weights=(1.0, 1.0, 1.0),
    max_positions: int = 2,
    max_machines: int = 1,
    rng: Optional[random.Random] = None,
    max_ops: int = 8,
) -> ScheduleSolution:
    rng = rng or random.Random()
    sol = partial.copy()
    missing = [o for o in range(sol.num_opes) if sol.machines[o] is None]
    if not missing:
        _eval_score(evaluator, sol, weights)
        return sol

    rng.shuffle(missing)
    for o in missing[:max_ops]:
        feas = inst.feasible_machines[o]
        if not feas:
            sol.machines[o] = 0
            continue
        proc = [(m, inst.proc_times[o, m]) for m in feas]
        proc.sort(key=lambda x: x[1])
        ma_cands = [m for m, _ in proc[:max_machines]]

        seq = [x for x in sol.sequence if x != o]
        positions = [0, len(seq)] if seq else [0]
        if len(seq) > 2 and max_positions > 2:
            positions.append(len(seq) // 2)

        best_sol = None
        best_score = float("inf")
        for m in ma_cands:
            for pos in positions[:max_positions]:
                trial = sol.copy()
                trial.machines[o] = int(m)
                trial.sequence = seq[:pos] + [o] + seq[pos:]
                score, _ = _eval_score(evaluator, trial, weights)
                if score < best_score:
                    best_score = score
                    best_sol = trial
        if best_sol is not None:
            sol = best_sol

    sol.machines = complete_machines_spt(inst, sol.machines)
    unassigned = [o for o in range(sol.num_opes) if o not in sol.sequence]
    sol.sequence = sol.sequence + unassigned
    _eval_score(evaluator, sol, weights)
    return sol


def repair_ma_local_search(
    sol: ScheduleSolution,
    inst: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    targets: Set[int],
    weights=(1.0, 1.0, 1.0),
    passes: int = 1,
    max_targets: int = 6,
) -> ScheduleSolution:
    best = sol.copy()
    best_score, best_obj = _eval_score(evaluator, best, weights)
    if not targets:
        targets = set(range(sol.num_opes))
    targets = set(list(targets)[:max_targets])

    for _ in range(passes):
        improved = False
        for o in list(targets):
            cur_m = best.machines[o]
            for m in inst.feasible_machines[o]:
                if m == cur_m:
                    continue
                trial = best.copy()
                trial.machines[o] = int(m)
                score, obj = _eval_score(evaluator, trial, weights)
                if score < best_score:
                    best = trial
                    best_score = score
                    best_obj = obj
                    improved = True
        if not improved:
            break
    best.objectives = best_obj
    return best


def polish_sequence_swaps(
    sol: ScheduleSolution,
    evaluator: FastScheduleEvaluator,
    weights=(1.0, 1.0, 1.0),
    max_swaps: int = 3,
    rng: Optional[random.Random] = None,
) -> ScheduleSolution:
    rng = rng or random.Random()
    best = sol.copy()
    best_score, _ = _eval_score(evaluator, best, weights)
    n = len(best.sequence)
    if n < 2:
        return best

    for _ in range(max_swaps):
        i = rng.randrange(n - 1)
        trial = best.copy()
        seq = list(trial.sequence)
        seq[i], seq[i + 1] = seq[i + 1], seq[i]
        trial.sequence = seq
        score, obj = _eval_score(evaluator, trial, weights)
        if score < best_score:
            best = trial
            best_score = score
            best.objectives = obj
    return best


def intensify_ma(
    sol: ScheduleSolution,
    inst: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    weights=(1.0, 1.0, 1.0),
) -> ScheduleSolution:
    return repair_ma_local_search(sol, inst, evaluator, set(range(sol.num_opes)), weights, passes=1)


def repair_solution_heuristic(
    partial: ScheduleSolution,
    destroyed: Set[int],
    inst: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    weights=(1.0, 1.0, 1.0),
    rng: Optional[random.Random] = None,
    polish: bool = True,
) -> ScheduleSolution:
    rng = rng or random.Random()
    sol = repair_best_insertion(partial, inst, evaluator, weights, rng=rng)
    sol = repair_ma_local_search(sol, inst, evaluator, destroyed, weights, passes=1)
    if polish:
        sol = polish_sequence_swaps(sol, evaluator, weights, rng=rng)
    sim = evaluator.simulate(sol)
    sol.dispatch_order = sim.dispatch_order
    sol.objectives = (sim.makespan, sim.energy, sim.penalty)
    if len(sim.dispatch_order) < sol.num_opes:
        return partial
    return sol


def repair_solution(
    partial: ScheduleSolution,
    destroyed: Set[int],
    inst: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    weights=(1.0, 1.0, 1.0),
    rng: Optional[random.Random] = None,
    polish: bool = True,
    repair_mode: str = "heuristic",
    drl_env=None,
    drl_model=None,
    lns_policy=None,
    init_baseline=None,
    drl_flag_sample: bool = False,
) -> ScheduleSolution:
    """Repair partial solution; ``drl`` / ``hybrid`` use LNSRepairEnv + LNS policy."""
    if repair_mode in ("drl", "hybrid") and lns_policy is not None:
        from .drl_repair import repair_drl_guided

        drl_sol = repair_drl_guided(
            partial,
            destroyed,
            inst,
            lns_policy,
            flag_sample=drl_flag_sample,
            evaluator=evaluator,
            init_baseline=init_baseline,
            weights=weights,
        )
        if drl_sol is not None:
            sim = evaluator.simulate(drl_sol)
            drl_sol.dispatch_order = sim.dispatch_order
            drl_sol.objectives = (sim.makespan, sim.energy, sim.penalty)
            if len(sim.dispatch_order) >= drl_sol.num_opes:
                if polish:
                    drl_sol = polish_sequence_swaps(drl_sol, evaluator, weights, rng=rng)
                    sim = evaluator.simulate(drl_sol)
                    drl_sol.dispatch_order = sim.dispatch_order
                    drl_sol.objectives = (sim.makespan, sim.energy, sim.penalty)
                return drl_sol
        if repair_mode == "drl":
            return partial

    return repair_solution_heuristic(
        partial, destroyed, inst, evaluator, weights, rng=rng, polish=polish
    )
