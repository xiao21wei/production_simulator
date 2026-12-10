"""Lightweight schedule evaluator (no DRL env state updates)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from common.instance import FJSPInstance
from eval.schedule_solution import ScheduleSolution, complete_machines_spt


@dataclass
class SimulationResult:
    makespan: float
    energy: float
    penalty: float
    ope_start: np.ndarray
    ope_end: np.ndarray
    ope_machine: np.ndarray
    dispatch_order: List[int]
    job_completion: np.ndarray


def delivery_timing_counts(
    inst,
    job_completion: np.ndarray,
    eps: float = 1e-6,
) -> Tuple[int, int, int, int]:
    """
    Count jobs by completion vs due date.
    Returns (before_due, on_due, after_due, num_jobs).
    """
    n_before = n_on = n_after = 0
    for j in range(inst.num_jobs):
        completion = float(job_completion[j])
        due = float(inst.job_feat[j, 2])
        if completion < due - eps:
            n_before += 1
        elif completion > due + eps:
            n_after += 1
        else:
            n_on += 1
    return n_before, n_on, n_after, inst.num_jobs


class FastScheduleEvaluator:
    """Decode (machines, sequence/dispatch_order) and compute three objectives."""

    def __init__(self, instance: FJSPInstance, auto_complete_ma: bool = True):
        self.inst = instance
        self.auto_complete_ma = auto_complete_ma

    def evaluate(self, solution: ScheduleSolution) -> Tuple[float, float, float]:
        sim = self.simulate(solution)
        return sim.makespan, sim.energy, sim.penalty

    def simulate(self, solution: ScheduleSolution) -> SimulationResult:
        machines = list(solution.machines)
        if self.auto_complete_ma and any(m is None for m in machines):
            machines = complete_machines_spt(self.inst, machines)

        if solution.dispatch_order and all(m is not None for m in machines):
            sim = self._simulate_replay(machines, solution.dispatch_order)
            if sim.makespan < float("inf"):
                return sim

        return self._simulate_list(machines, solution.sequence)

    def _simulate_replay(self, machines: List[int], dispatch_order: List[int]) -> SimulationResult:
        """Replay a fixed dispatch order with env-compatible event semantics."""
        inst = self.inst
        n = inst.num_opes
        ope_start = np.full(n, -1.0, dtype=np.float64)
        ope_end = np.full(n, -1.0, dtype=np.float64)
        ope_machine = np.full(n, -1, dtype=np.int32)

        job_next = inst.num_ope_biases.copy()
        job_busy_until = np.zeros(inst.num_jobs, dtype=np.float64)
        ma_avail = np.zeros(inst.num_mas, dtype=np.float64)
        remaining = [o for o in dispatch_order if machines[o] is not None]
        scheduled_order: List[int] = []
        time = 0.0
        max_iter = n * n * 8
        iters = 0

        while remaining and iters < max_iter:
            iters += 1
            progressed = False
            for ope in list(remaining):
                j = inst.job_id(ope)
                o_next = int(job_next[j])
                if ope != o_next:
                    continue
                m = int(machines[ope])
                if job_busy_until[j] > time + 1e-9:
                    continue
                if ma_avail[m] > time + 1e-9:
                    continue
                if ope > int(inst.num_ope_biases[j]):
                    prev_end = ope_end[ope - 1]
                    if prev_end < 0:
                        continue
                    if prev_end > time + 1e-9:
                        continue

                dur = inst.proc_times[ope, m]
                start = time
                end = start + dur
                ope_start[ope] = start
                ope_end[ope] = end
                ope_machine[ope] = m
                ma_avail[m] = end
                job_busy_until[j] = end
                job_next[j] = ope + 1
                scheduled_order.append(ope)
                remaining.remove(ope)
                progressed = True

            if progressed:
                continue

            next_times = []
            for m in range(inst.num_mas):
                if ma_avail[m] > time + 1e-9:
                    next_times.append(ma_avail[m])
            for j in range(inst.num_jobs):
                if job_busy_until[j] > time + 1e-9:
                    next_times.append(job_busy_until[j])
                o = int(job_next[j])
                if o > int(inst.num_ope_biases[j]):
                    continue
                if o > int(inst.num_ope_biases[j]) and ope_end[o - 1] > time + 1e-9:
                    next_times.append(ope_end[o - 1])
            if not next_times:
                break
            time = min(next_times)

        return self._compute_objectives(machines, ope_start, ope_end, ope_machine, scheduled_order)

    def _simulate_list(self, machines: List[int], sequence: List[int]) -> SimulationResult:
        """List scheduling driven by sequence priority."""
        inst = self.inst
        n = inst.num_opes
        seq_rank = np.empty(n, dtype=np.int64)
        for r, ope in enumerate(sequence):
            seq_rank[ope] = r

        ope_start = np.full(n, -1.0, dtype=np.float64)
        ope_end = np.full(n, -1.0, dtype=np.float64)
        ope_machine = np.full(n, -1, dtype=np.int32)
        dispatch_order: List[int] = []

        job_next = inst.num_ope_biases.copy()
        job_busy_until = np.zeros(inst.num_jobs, dtype=np.float64)
        ma_avail = np.zeros(inst.num_mas, dtype=np.float64)
        scheduled = 0
        time = 0.0
        max_iter = n * n * 4
        iters = 0

        while scheduled < n and iters < max_iter:
            iters += 1
            eligible = []
            for j in range(inst.num_jobs):
                if job_busy_until[j] > time + 1e-9:
                    continue
                o = int(job_next[j])
                last = int(inst.end_ope_biases[j])
                if o > last:
                    continue
                m = machines[o]
                if m is None:
                    continue
                m = int(m)
                if ma_avail[m] > time + 1e-9:
                    continue
                if o > int(inst.num_ope_biases[j]):
                    prev_end = ope_end[o - 1]
                    if prev_end < 0:
                        continue
                    if prev_end > time + 1e-9:
                        continue
                eligible.append((seq_rank[o], o, m, j))

            if eligible:
                _, o, m, j = min(eligible)
                dur = inst.proc_times[o, m]
                start = time
                end = start + dur
                ope_start[o] = start
                ope_end[o] = end
                ope_machine[o] = m
                ma_avail[m] = end
                job_busy_until[j] = end
                job_next[j] = o + 1
                dispatch_order.append(o)
                scheduled += 1
                continue

            next_times = []
            for m in range(inst.num_mas):
                if ma_avail[m] > time + 1e-9:
                    next_times.append(ma_avail[m])
            for j in range(inst.num_jobs):
                if job_busy_until[j] > time + 1e-9:
                    next_times.append(job_busy_until[j])
                o = int(job_next[j])
                if o > int(inst.end_ope_biases[j]):
                    continue
                if o > int(inst.num_ope_biases[j]) and ope_end[o - 1] > time + 1e-9:
                    next_times.append(ope_end[o - 1])
            if not next_times:
                break
            time = min(next_times)

        return self._compute_objectives(machines, ope_start, ope_end, ope_machine, dispatch_order)

    def _compute_objectives(
        self,
        machines: List[int],
        ope_start: np.ndarray,
        ope_end: np.ndarray,
        ope_machine: np.ndarray,
        dispatch_order: List[int],
    ) -> SimulationResult:
        inst = self.inst
        n = inst.num_opes
        scheduled = sum(1 for o in range(n) if ope_end[o] >= 0)
        makespan = float(np.max(ope_end[ope_end >= 0])) if scheduled > 0 else float("inf")

        energy = 0.0
        penalty = 0.0
        job_completion = np.zeros(inst.num_jobs, dtype=np.float64)
        for j in range(inst.num_jobs):
            first = int(inst.num_ope_biases[j])
            last = int(inst.end_ope_biases[j])
            cum_e = 0.0
            prev_ma: Optional[int] = None
            for o in range(first, last + 1):
                if ope_end[o] < 0:
                    continue
                m = int(ope_machine[o])
                cum_e += inst.proc_energy[o, m]
                if prev_ma is not None and prev_ma != m:
                    cum_e += inst.transport_energy[prev_ma, m]
                prev_ma = m
            energy += cum_e
            completion = float(ope_end[last]) if ope_end[last] >= 0 else 0.0
            job_completion[j] = completion
            due = inst.job_feat[j, 2]
            w = inst.job_feat[j, 0]
            early_c = inst.job_feat[j, 3]
            tardy_c = inst.job_feat[j, 4]
            earliness = max(0.0, due - completion)
            tardiness = max(0.0, completion - due)
            penalty += w * (earliness * early_c + tardiness * tardy_c)

        return SimulationResult(
            makespan=makespan,
            energy=energy,
            penalty=penalty,
            ope_start=ope_start,
            ope_end=ope_end,
            ope_machine=ope_machine,
            dispatch_order=dispatch_order,
            job_completion=job_completion,
        )

    def scalarized(self, objectives: Tuple[float, float, float], weights=(1.0, 1.0, 1.0)) -> float:
        w1, w2, w3 = weights
        mk, en, pe = objectives
        return w1 * mk + w2 * en + w3 * pe
