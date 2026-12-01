"""Schedule solution encoding for LNS."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class ScheduleSolution:
    """Complete or partial schedule: machine assignment + dispatch priority."""

    machines: List[Optional[int]]   # machine per operation, None = unassigned
    sequence: List[int]             # global priority permutation over op ids
    objectives: Optional[Tuple[float, float, float]] = None
    dispatch_order: Optional[List[int]] = field(default=None, repr=False)

    def copy(self) -> "ScheduleSolution":
        return ScheduleSolution(
            machines=list(self.machines),
            sequence=list(self.sequence),
            objectives=self.objectives,
            dispatch_order=list(self.dispatch_order) if self.dispatch_order else None,
        )

    @property
    def num_opes(self) -> int:
        return len(self.machines)

    def get_unassigned_ops(self) -> List[int]:
        return [i for i, m in enumerate(self.machines) if m is None]

    def get_assigned_ops(self) -> List[int]:
        return [i for i, m in enumerate(self.machines) if m is not None]

    def sequence_rank(self) -> np.ndarray:
        rank = np.empty(self.num_opes, dtype=np.int64)
        for r, ope in enumerate(self.sequence):
            rank[ope] = r
        return rank

    def save_to_file(self, path: str, num_mas: int, dispatch_order: Optional[List[int]] = None):
        """Write machine-based schedule text (compatible with env.save_solution_to_file)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        order = dispatch_order or self.dispatch_order or []
        if not order:
            raise ValueError("dispatch_order required to save solution file")

        starts = getattr(self, "_starts", None)
        machine_ops: List[List[Tuple[int, int, float]]] = [[] for _ in range(num_mas)]
        for ope in order:
            m = self.machines[ope]
            if m is None:
                continue
            start = float(starts[ope]) if starts is not None else 0.0
            job_id = int(getattr(self, "_job_ids", [0] * self.num_opes)[ope])
            ope_idx = int(getattr(self, "_ope_idxs", [0] * self.num_opes)[ope])
            machine_ops[m].append((job_id, ope_idx, start))

        with open(path, "w") as f:
            f.write(f"{num_mas}\n")
            for ops in machine_ops:
                ops.sort(key=lambda x: x[2])
                f.write(f"{len(ops)} ")
                f.write(" ".join(f"{j} {k}" for j, k, _ in ops))
                f.write("\n")
            f.write("SEQUENCE\n")
            f.write(" ".join(str(o) for o in self.sequence))
            f.write("\n")

    @staticmethod
    def load_from_file(path: str, num_opes: int, num_mas: int) -> "ScheduleSolution":
        """Load machines + sequence from solution text."""
        machines: List[Optional[int]] = [None] * num_opes
        sequence: List[int] = list(range(num_opes))
        ope_map = {}  # (job, ope_idx) -> global ope id — filled by caller if needed

        with open(path, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        ma_count = int(lines[0])
        seq_start = None
        for i, line in enumerate(lines[1:], 1):
            if line.startswith("SEQUENCE"):
                seq_start = i + 1
                break
            parts = line.split()
            if len(parts) < 1:
                continue
            ma_id = i - 1
            count = int(parts[0])
            pairs = parts[1:]
            for k in range(count):
                if 2 * k + 1 >= len(pairs):
                    break
                job_id = int(pairs[2 * k])
                ope_idx = int(pairs[2 * k + 1])
                key = (job_id, ope_idx)
                if key in ope_map:
                    machines[ope_map[key]] = ma_id

        if seq_start and seq_start < len(lines):
            sequence = [int(x) for x in lines[seq_start].split()]

        return ScheduleSolution(machines=machines, sequence=sequence)


def load_solution_for_instance(inst, path: str) -> ScheduleSolution:
    """Load schedule text and map (job, ope_idx) pairs to global operation ids."""
    machines: List[Optional[int]] = [None] * inst.num_opes
    sequence: List[int] = list(range(inst.num_opes))
    ope_map = {
        (inst.job_id(o), inst.ope_index_in_job(o)): o
        for o in range(inst.num_opes)
    }

    with open(path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    seq_start = None
    for i, line in enumerate(lines[1:], 1):
        if line.startswith("SEQUENCE"):
            seq_start = i + 1
            break
        parts = line.split()
        if not parts:
            continue
        ma_id = i - 1
        count = int(parts[0])
        pairs = parts[1:]
        for k in range(count):
            if 2 * k + 1 >= len(pairs):
                break
            job_id = int(pairs[2 * k])
            ope_idx = int(pairs[2 * k + 1])
            key = (job_id, ope_idx)
            if key in ope_map:
                machines[ope_map[key]] = ma_id

    if seq_start and seq_start < len(lines):
        sequence = [int(x) for x in lines[seq_start].split()]

    return ScheduleSolution(machines=machines, sequence=sequence)


def build_solution_from_env(env, batch_idx: int = 0) -> ScheduleSolution:
    """Extract ScheduleSolution from a completed env state."""
    schedules = env.schedules_batch[batch_idx].detach().cpu()
    num_opes = int(env.nums_opes[batch_idx].item())

    machines: List[Optional[int]] = [None] * num_opes
    starts = np.zeros(num_opes, dtype=np.float64)
    job_ids = np.zeros(num_opes, dtype=np.int32)
    ope_idxs = np.zeros(num_opes, dtype=np.int32)

    for ope in range(num_opes):
        if schedules[ope, 0].item() > 0:
            machines[ope] = int(schedules[ope, 1].item())
            starts[ope] = float(schedules[ope, 2].item())
        job_id, ope_idx = env.get_idx(ope, batch_idx)
        job_ids[ope] = job_id
        ope_idxs[ope] = ope_idx

    dispatch_order = sorted(
        [o for o in range(num_opes) if machines[o] is not None],
        key=lambda o: starts[o],
    )
    rank = {o: i for i, o in enumerate(dispatch_order)}
    sequence = sorted(range(num_opes), key=lambda o: rank.get(o, num_opes + o))

    sol = ScheduleSolution(
        machines=machines,
        sequence=sequence,
        objectives=(
            float(env.makespan_batch[batch_idx].item()),
            float(env.energy_batch[batch_idx].item()),
            float(env.penalty_batch[batch_idx].item()),
        ),
        dispatch_order=dispatch_order,
    )
    sol._starts = starts
    sol._job_ids = job_ids
    sol._ope_idxs = ope_idxs
    return sol


def build_solution_from_lns_state(instance, state) -> ScheduleSolution:
    """Build ScheduleSolution from LNSRepairEnv state."""
    machines = list(state.machines)
    dispatch_order = list(state.dispatch_order)
    rank = {o: i for i, o in enumerate(dispatch_order)}
    num_opes = instance.num_opes
    sequence = sorted(range(num_opes), key=lambda o: rank.get(o, num_opes + o))
    return ScheduleSolution(
        machines=machines,
        sequence=sequence,
        dispatch_order=dispatch_order,
    )


def build_fifo_solution(instance) -> ScheduleSolution:
    """FIFO list scheduling via FastScheduleEvaluator (job order, SPT machine)."""
    from eval.fast_scheduler import FastScheduleEvaluator

    machines = complete_machines_spt(instance, [None] * instance.num_opes)
    sequence = sorted(range(instance.num_opes), key=lambda o: (instance.job_id(o), o))
    sol = ScheduleSolution(machines=machines, sequence=sequence)
    sim = FastScheduleEvaluator(instance).simulate(sol)
    sol.objectives = (sim.makespan, sim.energy, sim.penalty)
    sol.dispatch_order = sim.dispatch_order
    return sol


def complete_machines_spt(instance, partial: List[Optional[int]]) -> List[int]:
    """Fill None machines with shortest processing time among feasible machines."""
    machines = list(partial)
    for o in range(len(machines)):
        if machines[o] is not None:
            continue
        feas = instance.feasible_machines[o]
        if not feas:
            machines[o] = 0
            continue
        best = min(feas, key=lambda m: instance.proc_times[o, m])
        machines[o] = int(best)
    return machines
