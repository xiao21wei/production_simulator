"""Trusted evaluation by replaying solution through fjsp_env."""
from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import torch

from eval.schedule_solution import ScheduleSolution


class EnvScheduleEvaluator:
    """Replay dispatch order on gym env for trusted objectives."""

    def __init__(self, env):
        self.template_env = env
        self.batch_idx = 0

    def evaluate(self, solution: ScheduleSolution, dispatch_order: Optional[List[int]] = None) -> Tuple[float, float, float]:
        env = copy.deepcopy(self.template_env)
        env.reset()
        b = self.batch_idx

        machines = solution.machines
        order = list(dispatch_order or solution.dispatch_order or [])
        if not order:
            order = [o for o in range(len(machines)) if machines[o] is not None]

        scheduled = set()
        max_steps = len(order) * 4
        steps = 0

        while len(scheduled) < len(order) and steps < max_steps:
            steps += 1
            progressed = False
            for ope in order:
                if ope in scheduled:
                    continue
                m = machines[ope]
                if m is None:
                    scheduled.add(ope)
                    continue
                job = int(env.opes_appertain_batch[b, ope].item())
                cur_ope = int(env.ope_step_batch[b, job].item())
                if ope != cur_ope:
                    continue
                if bool(env.mask_job_procing_batch[b, job].item()):
                    continue
                if bool(env.mask_ma_procing_batch[b, int(m)].item()):
                    continue
                actions = torch.tensor(
                    [[ope], [int(m)], [job]], dtype=torch.long, device=env.proc_times_batch.device
                )
                env.step(actions)
                scheduled.add(ope)
                progressed = True
                break

            if progressed:
                continue

            flag = env.if_no_eligible()
            if int(flag[b].item()) == 0:
                env.next_time(flag)
            else:
                break

        if not bool(env.validate_gantt()[0]):
            return float("inf"), float("inf"), float("inf")

        mk = float(env.makespan_batch[b].item())
        en = float(env.energy_batch[b].item())
        pe = float(env.penalty_batch[b].item())
        return mk, en, pe
