"""Sample an initial schedule from the trained HGNN-PPO policy."""

import random

import numpy as np
import torch

from eval.moo_metrics import pick_by_fifo_ratio
from eval.schedule_solution import build_solution_from_env


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def get_drl_initial_solution(
    env,
    model,
    memories,
    return_candidates=False,
):
    env.reset()
    state = env.state
    dones = env.done_batch
    flag_sample = env.batch_size > 1
    max_steps = int(env.num_opes) * max(int(env.num_jobs), 1) * 8
    with torch.no_grad():
        for _ in range(max_steps):
            if bool(dones.all()):
                break
            actions = model.policy_old.act(
                state, memories, dones, flag_sample=flag_sample, flag_train=False
            )
            state, _, dones = env.step(actions)
    if not bool(dones.all()):
        raise RuntimeError("DRL construction exceeded the dispatch step limit")

    if not env.validate_gantt()[0]:
        print("Warning: DRL construction failed the schedule validation check")

    best_idx = 0
    candidates = [
        tuple(float(value) for value in env.objectives(best_idx))
    ] if hasattr(env, "objectives") else []
    if flag_sample:
        objectives = torch.stack(
            (env.makespan_batch, env.energy_batch, env.penalty_batch), dim=1
        ).detach().cpu().to(torch.float32)
        candidates = [tuple(row) for row in objectives.tolist()]
        sample_minima = tuple(objectives.min(dim=0).values.tolist())
        best_idx = pick_by_fifo_ratio(candidates, sample_minima)
    solution = build_solution_from_env(env, best_idx)
    if not candidates and solution.objectives is not None:
        candidates = [
            tuple(float(value) for value in solution.objectives)
        ]
    if return_candidates:
        return solution, candidates
    return solution
