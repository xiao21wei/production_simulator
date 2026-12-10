"""LNS partial-schedule environment (decoupled from fjsp_env)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from common.instance import FJSPInstance
from eval.fast_scheduler import FastScheduleEvaluator, SimulationResult
from eval.schedule_solution import ScheduleSolution, build_solution_from_lns_state


@dataclass
class LNSGraphState:
    """Tensor bundle for LNS-HGNN."""

    feat_opes: torch.Tensor
    feat_mas: torch.Tensor
    ope_ma_adj: torch.Tensor
    ope_pre_adj: torch.Tensor
    eligible_mask: torch.Tensor
    context: torch.Tensor


@dataclass
class LNSRepairState:
    machines: List[Optional[int]]
    sequence: List[int]
    destroyed: Set[int]
    ope_start: np.ndarray
    ope_end: np.ndarray
    ope_machine: np.ndarray
    job_next: np.ndarray
    job_busy_until: np.ndarray
    ma_avail: np.ndarray
    time: float
    dispatch_order: List[int] = field(default_factory=list)
    iter_idx: int = 0
    init_baseline: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class LNSRepairEnv:
    """Resume from partial solution and schedule remaining operations."""

    OPE_FEAT_DIM = 8
    MA_FEAT_DIM = 4

    def __init__(self, instance: FJSPInstance, weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.inst = instance
        self.weights = weights
        self.evaluator = FastScheduleEvaluator(instance)
        self.state: Optional[LNSRepairState] = None
        self._ope_pre_adj = self._build_pre_adj()

    def _build_pre_adj(self) -> np.ndarray:
        n = self.inst.num_opes
        adj = np.zeros((n, n), dtype=np.float32)
        for o in range(n):
            if o > 0 and self.inst.job_id(o) == self.inst.job_id(o - 1):
                adj[o - 1, o] = 1.0
        return adj

    def reset(self) -> None:
        self.state = None

    def resume_state(
        self,
        partial: ScheduleSolution,
        sim: Optional[SimulationResult] = None,
        destroyed: Optional[Set[int]] = None,
        init_baseline: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        destroyed = set(destroyed or [])
        sim = sim or self.evaluator.simulate(partial)
        machines = list(partial.machines)
        for o in destroyed:
            machines[o] = None

        job_next = self.inst.num_ope_biases.copy()
        job_busy_until = np.zeros(self.inst.num_jobs, dtype=np.float64)
        ma_avail = np.zeros(self.inst.num_mas, dtype=np.float64)
        ope_start = np.full(self.inst.num_opes, -1.0, dtype=np.float64)
        ope_end = np.full(self.inst.num_opes, -1.0, dtype=np.float64)
        ope_machine = np.full(self.inst.num_opes, -1, dtype=np.int32)

        for o in sim.dispatch_order:
            if o in destroyed or machines[o] is None:
                continue
            ope_start[o] = sim.ope_start[o]
            ope_end[o] = sim.ope_end[o]
            ope_machine[o] = sim.ope_machine[o]
            m = int(sim.ope_machine[o])
            ma_avail[m] = max(ma_avail[m], sim.ope_end[o])

        for j in range(self.inst.num_jobs):
            first = int(self.inst.num_ope_biases[j])
            last = int(self.inst.end_ope_biases[j])
            job_next[j] = last + 1
            for o in range(first, last + 1):
                if ope_end[o] < 0:
                    job_next[j] = o
                    break
            busy = 0.0
            for o in range(first, last + 1):
                if ope_end[o] < 0:
                    break
                busy = ope_end[o]
            job_busy_until[j] = busy

        time = 0.0

        self.state = LNSRepairState(
            machines=machines,
            sequence=list(partial.sequence),
            destroyed=destroyed,
            ope_start=ope_start,
            ope_end=ope_end,
            ope_machine=ope_machine,
            job_next=job_next,
            job_busy_until=job_busy_until,
            ma_avail=ma_avail,
            time=time,
            dispatch_order=[o for o in sim.dispatch_order if o not in destroyed and machines[o] is not None],
            init_baseline=init_baseline or (0.0, 0.0, 0.0),
        )

    def is_done(self) -> bool:
        assert self.state is not None
        for o in range(self.inst.num_opes):
            if self.state.ope_end[o] < 0:
                return False
        return True

    def _seq_rank(self) -> np.ndarray:
        rank = np.full(self.inst.num_opes, self.inst.num_opes, dtype=np.int64)
        for r, o in enumerate(self.state.sequence):
            rank[o] = r
        return rank

    def eligible_actions(self) -> List[Tuple[int, int, int]]:
        """Return list of (ope, machine, job) schedulable at current time."""
        assert self.state is not None
        st = self.state
        inst = self.inst
        seq_rank = self._seq_rank()
        time = st.time
        eligible: List[Tuple[int, int, int, int]] = []

        for j in range(inst.num_jobs):
            if st.job_busy_until[j] > time + 1e-9:
                continue
            o = int(st.job_next[j])
            if o > int(inst.end_ope_biases[j]):
                continue
            m = st.machines[o]
            if m is None:
                feas = inst.feasible_machines[o]
                if not feas:
                    continue
                for fm in feas:
                    if st.ma_avail[fm] > time + 1e-9:
                        continue
                    if o > int(inst.num_ope_biases[j]):
                        if st.ope_end[o - 1] < 0 or st.ope_end[o - 1] > time + 1e-9:
                            continue
                    eligible.append((seq_rank[o], o, int(fm), j))
            else:
                m = int(m)
                if st.ma_avail[m] > time + 1e-9:
                    continue
                if o > int(inst.num_ope_biases[j]):
                    if st.ope_end[o - 1] < 0 or st.ope_end[o - 1] > time + 1e-9:
                        continue
                eligible.append((seq_rank[o], o, m, j))

        eligible.sort(key=lambda x: x[0])
        return [(o, m, j) for _, o, m, j in eligible]

    def _advance_time(self) -> bool:
        st = self.state
        assert st is not None
        next_times = []
        for m in range(self.inst.num_mas):
            if st.ma_avail[m] > st.time + 1e-9:
                next_times.append(st.ma_avail[m])
        for j in range(self.inst.num_jobs):
            if st.job_busy_until[j] > st.time + 1e-9:
                next_times.append(st.job_busy_until[j])
            o = int(st.job_next[j])
            if o > int(self.inst.num_ope_biases[j]):
                if st.ope_end[o - 1] > st.time + 1e-9:
                    next_times.append(st.ope_end[o - 1])
        if not next_times:
            return False
        st.time = min(next_times)
        return True

    def step(self, ope: int, machine: int) -> bool:
        """Schedule one operation. Returns False if infeasible."""
        assert self.state is not None
        st = self.state
        eligible = {(o, m, j) for o, m, j in self.eligible_actions()}
        j = self.inst.job_id(ope)
        if (ope, machine, j) not in eligible:
            return False

        dur = self.inst.proc_times[ope, machine]
        start = st.time
        end = start + dur
        st.ope_start[ope] = start
        st.ope_end[ope] = end
        st.ope_machine[ope] = machine
        st.machines[ope] = machine
        st.ma_avail[machine] = end
        st.job_busy_until[j] = end
        st.job_next[j] = ope + 1
        st.dispatch_order.append(ope)
        return True

    def step_until_done(self, pick_fn) -> bool:
        """Run scheduling until complete using pick_fn(eligible) -> (ope, ma, job) or None."""
        max_steps = self.inst.num_opes * 4
        for _ in range(max_steps):
            if self.is_done():
                return True
            eligible = self.eligible_actions()
            if not eligible:
                if not self._advance_time():
                    return False
                eligible = self.eligible_actions()
                if not eligible:
                    continue
            action = pick_fn(eligible)
            if action is None:
                o, m, j = eligible[0]
            else:
                o, m, j = action
            if not self.step(o, m):
                return False
        return self.is_done()

    def get_objectives(self) -> Tuple[float, float, float]:
        """Align with FastScheduleEvaluator (same path as LNS pipeline)."""
        sol = self.to_solution()
        sim = self.evaluator.simulate(sol)
        return sim.makespan, sim.energy, sim.penalty

    def to_solution(self) -> ScheduleSolution:
        assert self.state is not None
        return build_solution_from_lns_state(self.inst, self.state)

    def build_graph_state(self, candidate_obj: Optional[Tuple[float, float, float]] = None) -> LNSGraphState:
        assert self.state is not None
        inst = self.inst
        st = self.state
        n_o = inst.num_opes
        n_m = inst.num_mas
        n_j = inst.num_jobs

        feat_opes = np.zeros((n_o, self.OPE_FEAT_DIM), dtype=np.float32)
        feat_mas = np.zeros((n_m, self.MA_FEAT_DIM), dtype=np.float32)
        ope_ma = inst.ope_ma_adj.astype(np.float32)

        makespan = float(np.max(st.ope_end[st.ope_end >= 0])) if np.any(st.ope_end >= 0) else 0.0
        eligible = self.eligible_actions()
        elig_ops = {o for o, _, _ in eligible}

        for o in range(n_o):
            j = inst.job_id(o)
            scheduled = 1.0 if st.ope_end[o] >= 0 else 0.0
            destroyed = 1.0 if o in st.destroyed else 0.0
            eligible_f = 1.0 if o in elig_ops else 0.0
            due = inst.job_feat[j, 2]
            slack = due - st.time if due > 0 else 0.0
            proc = float(np.mean(inst.proc_times[o, inst.feasible_machines[o]])) if inst.feasible_machines[o] else 0.0
            feat_opes[o] = [
                scheduled,
                destroyed,
                eligible_f,
                proc / (makespan + 1e-9),
                slack / (due + 1e-9),
                float(st.ope_start[o]) / (makespan + 1e-9) if st.ope_end[o] >= 0 else 0.0,
                float(j) / max(n_j, 1),
                float(inst.ope_index_in_job(o)) / max(inst.nums_ope[j], 1),
            ]

        for m in range(n_m):
            load = st.ma_avail[m]
            feat_mas[m] = [
                1.0 if load <= st.time + 1e-9 else 0.0,
                load / (makespan + 1e-9),
                float(np.sum(st.ope_machine == m)) / max(n_o, 1),
                float(np.mean(inst.transport_time[m])),
            ]

        eligible_mask = torch.zeros(n_j * n_m, dtype=torch.bool)
        for o, m, j in eligible:
            eligible_mask[j * n_m + m] = True

        cur_obj = self.get_objectives() if self.is_done() else (makespan, 0.0, 0.0)
        ib = st.init_baseline
        ctx = np.array([
            st.iter_idx / 2000.0,
            st.time / (makespan + 1e-9),
            len(st.destroyed) / max(n_o, 1),
            (cur_obj[0] - ib[0]) / (ib[0] + 1e-9),
            (cur_obj[1] - ib[1]) / (ib[1] + 1e-9),
            (cur_obj[2] - ib[2]) / (ib[2] + 1e-9),
        ], dtype=np.float32)
        if candidate_obj is not None:
            ctx = np.concatenate([ctx, np.array([
                (candidate_obj[0] - cur_obj[0]) / (cur_obj[0] + 1e-9),
                (candidate_obj[1] - cur_obj[1]) / (cur_obj[1] + 1e-9),
                (candidate_obj[2] - cur_obj[2]) / (cur_obj[2] + 1e-9),
            ], dtype=np.float32)])

        return LNSGraphState(
            feat_opes=torch.tensor(feat_opes, dtype=torch.float32),
            feat_mas=torch.tensor(feat_mas, dtype=torch.float32),
            ope_ma_adj=torch.tensor(ope_ma, dtype=torch.float32),
            ope_pre_adj=torch.tensor(self._ope_pre_adj, dtype=torch.float32),
            eligible_mask=eligible_mask,
            context=torch.tensor(ctx, dtype=torch.float32),
        )
