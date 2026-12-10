"""DRL-guided LNS repair via LNSRepairEnv (no fjsp_env replay)."""
from __future__ import annotations

from typing import Optional, Set, Tuple

from common.instance import FJSPInstance
from env.lns_repair_env import LNSRepairEnv
from eval.fast_scheduler import FastScheduleEvaluator
from eval.schedule_solution import ScheduleSolution
from lns.drl_policies import LNSPolicyNetwork, repair_rollout


def repair_drl_guided(
    partial: ScheduleSolution,
    destroyed: Set[int],
    inst: FJSPInstance,
    policy: LNSPolicyNetwork,
    flag_sample: bool = False,
    evaluator: Optional[FastScheduleEvaluator] = None,
    init_baseline: Optional[Tuple[float, float, float]] = None,
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Optional[ScheduleSolution]:
    """Resume partial state in LNSRepairEnv and rollout repair policy."""
    if policy is None:
        return None

    evaluator = evaluator or FastScheduleEvaluator(inst)
    env = LNSRepairEnv(inst, weights=weights)
    baseline = init_baseline or (0.0, 0.0, 0.0)
    sol = repair_rollout(env, policy, partial, destroyed, baseline, sample=flag_sample)
    if sol is None:
        return None
    sim = evaluator.simulate(sol)
    sol.dispatch_order = sim.dispatch_order
    sol.objectives = (sim.makespan, sim.energy, sim.penalty)
    if len(sim.dispatch_order) < sol.num_opes:
        return None
    return sol
