"""5-stage traditional manual control workflow state machine & resource calendar."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from simulator.anomaly import (
    MachineAnomalyDisposal,
    MachineAnomalyType,
    normalize_machine_anomaly_disposal,
)
from simulator.control_policy import (
    ControlCommand,
    ControlEpisode,
    ControlPolicy,
)
from simulator.event import (
    ControlCommandApplyEvent,
    ControlComputeCompleteEvent,
    ControlFeedbackEvent,
    ControlObservationEvent,
    HumanPhaseFinishEvent,
    HumanPhaseStartEvent,
)

DEFAULT_PHASE_BOUNDS: Dict[str, List[float]] = {
    "verify_sudden_fault": [2.0, 3.5, 6.0],
    "verify_hidden_or_order": [3.5, 7.0, 11.5],
    "assess_simple": [2.5, 4.5, 7.0],
    "assess_complex": [4.5, 8.0, 14.0],
    "coordinate": [5.0, 9.0, 16.0],
    "decide_release_local": [2.5, 4.5, 8.0],
    "decide_release_escalation": [7.0, 12.0, 18.0],
    "feedback": [2.0, 3.5, 5.5],
}


def sample_phase_duration(
    master_seed: int,
    scenario_id: str,
    replicate_id: int,
    cause_id: str,
    phase_name: str,
    tri_bounds: List[float],
    time_scale: float = 1.0,
    deterministic: bool = False,
) -> float:
    """Deterministically sample a bounded triangular human service duration."""
    scale = float(time_scale)
    if scale <= 0.0:
        return 0.0
    low, mode, high = (
        float(tri_bounds[0]),
        float(tri_bounds[1]),
        float(tri_bounds[2]),
    )
    if deterministic or high <= low:
        return ((low + mode + high) / 3.0) * scale
    seed_key = (
        f"{int(master_seed)}|{scenario_id}|{int(replicate_id)}|"
        f"{cause_id}|{phase_name}"
    )
    digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
    rng_seed = int.from_bytes(digest[:8], "big")
    rng = random.Random(rng_seed)
    return float(rng.triangular(low, high, mode)) * scale


class ResourceCalendar:
    """Non-preemptive finite-capacity calendar for planners & stage coordinators.

    Priority rules follow <<指标1.1测试方案.docx>> §5.2:
    production-blocking events (priority=1) < order changes (priority=2) <
    non-blocking feedback (priority=3), tie-broken by ready_time then episode_id.
    """

    def __init__(
        self,
        planner_count: int = 1,
        stage_coordinator_count: int = 1,
        num_stages: int = 4,
    ) -> None:
        self.planner_count = max(1, int(planner_count))
        self.stage_coordinator_count = max(1, int(stage_coordinator_count))
        self.num_stages = max(1, int(num_stages))
        # Tracks booked intervals [(start, end), ...] per resource key.
        self._bookings: Dict[str, List[Tuple[float, float]]] = {}
        self.reset()

    def reset(self) -> None:
        self._bookings.clear()
        for idx in range(self.planner_count):
            self._bookings[f"planner_{idx}"] = []
        for stage in range(1, self.num_stages + 1):
            for idx in range(self.stage_coordinator_count):
                self._bookings[f"coord_stage_{stage}_{idx}"] = []

    def _next_available_after(self, resource: str, earliest: float, duration: float) -> float:
        intervals = self._bookings.setdefault(resource, [])
        t = float(earliest)
        dur = max(0.0, float(duration))
        if dur <= 0.0:
            # Zero-duration point only needs resource not currently held strictly inside an interval
            for start, end in intervals:
                if start + 1e-9 < t < end - 1e-9:
                    t = end
            return t
        for start, end in intervals:
            if t + dur <= start + 1e-9:
                break
            if t < end - 1e-9:
                t = end
        return t

    def _add_booking(self, resource: str, start: float, end: float) -> None:
        if end <= start + 1e-12:
            return
        intervals = self._bookings.setdefault(resource, [])
        intervals.append((float(start), float(end)))
        intervals.sort(key=lambda item: (item[0], item[1]))

    def reserve(
        self,
        ready_time: float,
        duration: float,
        need_planner: bool = False,
        coordinator_stage: Optional[int] = None,
    ) -> Tuple[float, float, List[str]]:
        """Reserve the earliest valid time slot when all required roles are free."""
        earliest = float(ready_time)
        dur = max(0.0, float(duration))

        if need_planner and coordinator_stage is not None:
            stage = max(1, min(self.num_stages, int(coordinator_stage)))
            best: Optional[Tuple[float, str, str]] = None
            for p_idx in range(self.planner_count):
                p_name = f"planner_{p_idx}"
                for c_idx in range(self.stage_coordinator_count):
                    c_name = f"coord_stage_{stage}_{c_idx}"
                    candidate_t = earliest
                    # Fixed-point search for simultaneous idle slot of both roles
                    for _ in range(32):
                        t_p = self._next_available_after(p_name, candidate_t, dur)
                        t_c = self._next_available_after(c_name, candidate_t, dur)
                        nxt = max(t_p, t_c)
                        if abs(nxt - candidate_t) <= 1e-9:
                            candidate_t = nxt
                            break
                        candidate_t = nxt
                    key = (candidate_t, p_name, c_name)
                    if best is None or key < best:
                        best = key
            assert best is not None
            start_t, p_res, c_res = best
            end_t = start_t + dur
            self._add_booking(p_res, start_t, end_t)
            self._add_booking(c_res, start_t, end_t)
            return start_t, end_t, [p_res, c_res]

        pool: List[str] = []
        if need_planner:
            pool = [f"planner_{idx}" for idx in range(self.planner_count)]
        elif coordinator_stage is not None:
            stage = max(1, min(self.num_stages, int(coordinator_stage)))
            pool = [
                f"coord_stage_{stage}_{idx}"
                for idx in range(self.stage_coordinator_count)
            ]
        else:
            return earliest, earliest + dur, []

        best_single: Optional[Tuple[float, str]] = None
        for res in pool:
            t_slot = self._next_available_after(res, earliest, dur)
            if best_single is None or (t_slot, res) < best_single:
                best_single = (t_slot, res)
        assert best_single is not None
        start_t, chosen = best_single
        end_t = start_t + dur
        self._add_booking(chosen, start_t, end_t)
        return start_t, end_t, [chosen]


class ManualControlPolicy(ControlPolicy):
    """Discrete-event model of the 5-stage traditional manual control workflow.

    Stages strictly mirror <<指标1.1测试方案.docx>> §5.2:
      1. verify (获取信息与核实)
      2. assess (影响分析)
      3. coordinate (资源协调, conditional on machine swap / replenishment / order insert / escalation)
      4. decide_release (决策与发布 -> ControlCommandApplyEvent at t_apply)
      5. feedback (执行与反馈, non-blocking shop-floor check)
    """

    mode: str = "manual"

    def __init__(
        self,
        human_config: Optional[Dict[str, Any]] = None,
        control_config: Optional[Dict[str, Any]] = None,
        master_seed: int = 42,
        scenario_id: str = "default",
        replicate_id: int = 0,
        use_same_optimizer: bool = False,
        reoptimizer_fn: Optional[Callable[[Any, int, float], Dict[str, Any]]] = None,
    ) -> None:
        super().__init__(reoptimizer_fn=reoptimizer_fn)
        hcfg = dict(human_config or {})
        ccfg = dict(control_config or {})
        self.time_scale = float(hcfg.get("time_scale", 1.0))
        self.deterministic = bool(hcfg.get("deterministic", False))
        self.planner_count = int(hcfg.get("planner_count", 1))
        self.stage_coordinator_count = int(
            hcfg.get("stage_coordinator_count", 1)
        )
        self.escalation_tardiness_threshold = float(
            hcfg.get("escalation_tardiness_threshold", 30.0)
        )
        raw_bounds = hcfg.get("phase_durations") or {}
        self.phase_bounds: Dict[str, List[float]] = {
            name: list(raw_bounds.get(name, default_bounds))
            for name, default_bounds in DEFAULT_PHASE_BOUNDS.items()
        }
        self.rule_compute_time = max(0.0, float(ccfg.get("rule_compute_time", 0.1)))
        self.solve_compute_time = max(0.0, float(ccfg.get("solve_compute_time", 0.5)))
        self.master_seed = int(master_seed)
        self.scenario_id = str(scenario_id)
        self.replicate_id = int(replicate_id)
        self.use_same_optimizer = bool(use_same_optimizer)
        self.calendar = ResourceCalendar(
            planner_count=self.planner_count,
            stage_coordinator_count=self.stage_coordinator_count,
            num_stages=4,
        )

    def resolve_reoptimizer(
        self,
        sim: Any,
        now: float,
        stage_ids: Optional[Set[int]] = None,
    ) -> Dict[str, Any]:
        """Keep M1 on greedy baseline; align M2 ablation/zero-delay parity with closed-loop."""
        if (
            self.reoptimizer_fn is not None
            and stage_ids is not None
            and len(stage_ids) == 1
        ):
            process_id = next(iter(stage_ids))
            return self.reoptimizer_fn(sim, int(process_id), float(now))
        if self.use_same_optimizer:
            return sim._makespanGuardedRescheduleUnfinished(
                float(now),
                stage_ids=stage_ids,
            )
        return sim._greedyRescheduleUnfinished(
            float(now),
            stage_ids=stage_ids,
        )

    def _sample(self, ep: ControlEpisode, phase_key: str) -> float:
        return sample_phase_duration(
            master_seed=self.master_seed,
            scenario_id=self.scenario_id,
            replicate_id=self.replicate_id,
            cause_id=ep.cause_id,
            phase_name=phase_key,
            tri_bounds=self.phase_bounds[phase_key],
            time_scale=self.time_scale,
            deterministic=self.deterministic,
        )

    def _schedule_phase(
        self,
        sim: Any,
        ep: ControlEpisode,
        logical_name: str,
        duration_key: str,
        ready_time: float,
        need_planner: bool,
        coordinator_stage: Optional[int],
    ) -> float:
        dur = self._sample(ep, duration_key)
        start_t, end_t, resources = self.calendar.reserve(
            ready_time=ready_time,
            duration=dur,
            need_planner=need_planner,
            coordinator_stage=coordinator_stage,
        )
        ep.phases[logical_name] = {
            "ready": float(ready_time),
            "start": float(start_t),
            "end": float(end_t),
            "wait": max(0.0, float(start_t) - float(ready_time)),
            "duration": float(dur),
            "resources": list(resources),
        }
        sim.addEvent(
            HumanPhaseStartEvent(
                sim.newEventId(),
                float(start_t),
                ep.episode_id,
                logical_name,
                resources=resources,
            )
        )
        sim.addEvent(
            HumanPhaseFinishEvent(
                sim.newEventId(),
                float(end_t),
                ep.episode_id,
                logical_name,
                resources=resources,
            )
        )
        return float(end_t)

    def _schedule_feedback(
        self,
        sim: Any,
        ep: ControlEpisode,
        ready_time: float,
    ) -> None:
        dur = self._sample(ep, "feedback")
        start_t, end_t, resources = self.calendar.reserve(
            ready_time=ready_time,
            duration=dur,
            need_planner=False,
            coordinator_stage=ep.process_id,
        )
        ep.phases["feedback"] = {
            "ready": float(ready_time),
            "start": float(start_t),
            "end": float(end_t),
            "wait": max(0.0, float(start_t) - float(ready_time)),
            "duration": float(dur),
            "resources": list(resources),
        }
        sim.addEvent(
            ControlFeedbackEvent(
                sim.newEventId(),
                float(end_t),
                ep.episode_id,
                phase_duration=float(dur),
                resources=resources,
            )
        )

    def _begin_workflow(
        self,
        sim: Any,
        ep: ControlEpisode,
        verify_key: str,
        assess_key: str,
        needs_coordinate: bool,
    ) -> float:
        t_ready = float(ep.t_obs)
        t_after_verify = self._schedule_phase(
            sim,
            ep,
            "verify",
            verify_key,
            ready_time=t_ready,
            need_planner=False,
            coordinator_stage=ep.process_id,
        )
        t_after_assess = self._schedule_phase(
            sim,
            ep,
            "assess",
            assess_key,
            ready_time=t_after_verify,
            need_planner=True,
            coordinator_stage=None,
        )
        if needs_coordinate:
            return self._schedule_phase(
                sim,
                ep,
                "coordinate",
                "coordinate",
                ready_time=t_after_assess,
                need_planner=True,
                coordinator_stage=ep.process_id,
            )
        return t_after_assess

    def on_machine_anomaly_truth(
        self,
        sim: Any,
        info: Dict[str, Any],
    ) -> ControlEpisode:
        now = float(info["anomaly_started_at"])
        machine_id = int(info["machine_id"])
        process_id = int(sim.machines[machine_id].stage_id)
        anomaly_type = str(info["anomaly_type"])
        disposal = normalize_machine_anomaly_disposal(
            info.get("disposal_method"),
            anomaly_type,
        )
        cause_id = str(
            info.get("cause_id")
            or f"machine:{machine_id}@{now:.4f}:{anomaly_type}"
        )
        existing = self.get_open_episode_by_cause(cause_id)
        if existing is not None:
            existing.merged_count += 1
            return existing

        ep = ControlEpisode(
            episode_id=self._next_episode_id(),
            cause_id=cause_id,
            category="machine_anomaly",
            process_id=process_id,
            machine_id=machine_id,
            t_occ=now,
            t_obs=now,
            plan_revision_before=int(getattr(sim, "plan_revision", 0)),
            meta={
                "anomaly_type": anomaly_type,
                "disposal_method": disposal.value,
                "recovery_time": info.get("recovery_time"),
                "duration": info.get("duration"),
                "interrupted_tasks": list(info.get("interrupted_tasks", [])),
            },
        )
        self.register_episode(ep)
        sim.addEvent(
            ControlObservationEvent(
                sim.newEventId(),
                now,
                cause_id,
                "machine_anomaly",
                {"episode_id": ep.episode_id, "machine_id": machine_id, "anomaly_type": anomaly_type},
            )
        )

        is_sudden = disposal != MachineAnomalyDisposal.DEGRADED_CONTINUE
        needs_coord = disposal in {
            MachineAnomalyDisposal.MIGRATE,
            MachineAnomalyDisposal.REOPTIMIZE,
        }
        verify_key = (
            "verify_sudden_fault" if is_sudden else "verify_hidden_or_order"
        )
        assess_key = "assess_complex" if needs_coord else "assess_simple"
        t_after_prep = self._begin_workflow(
            sim,
            ep,
            verify_key=verify_key,
            assess_key=assess_key,
            needs_coordinate=needs_coord,
        )

        if disposal in {
            MachineAnomalyDisposal.NO_ACTION,
            MachineAnomalyDisposal.WAIT,
            MachineAnomalyDisposal.DEGRADED_CONTINUE,
        }:
            t_release = self._schedule_phase(
                sim,
                ep,
                "decide_release",
                "decide_release_local",
                ready_time=t_after_prep,
                need_planner=True,
                coordinator_stage=None,
            )
            cmd = ControlCommand(
                command_id=self._next_command_id(),
                episode_id=ep.episode_id,
                cause_id=cause_id,
                action_type=disposal.value,
                payload={"machine_id": machine_id},
            )
            sim.addEvent(
                ControlCommandApplyEvent(
                    sim.newEventId(),
                    t_release,
                    ep.episode_id,
                    command=cmd.to_dict(),
                )
            )
            self._schedule_feedback(sim, ep, t_release)
            return ep

        if disposal == MachineAnomalyDisposal.REOPTIMIZE:
            # Defer booking decide_release / escalation until coordinate completes
            ep.meta["pending_decision_eval"] = True
            return ep

        # MIGRATE (medium)
        t_decide_end = self._schedule_phase(
            sim,
            ep,
            "decide_release",
            "decide_release_local",
            ready_time=t_after_prep,
            need_planner=True,
            coordinator_stage=None,
        )
        t_apply = t_decide_end + self.rule_compute_time
        ep.software_compute_time += self.rule_compute_time
        cmd = ControlCommand(
            command_id=self._next_command_id(),
            episode_id=ep.episode_id,
            cause_id=cause_id,
            action_type="migrate_task",
            payload={
                "machine_id": machine_id,
                "recovery_time": info.get("recovery_time"),
                "task_keys": [
                    [item["job_id"], item["operation_id"]]
                    for item in info.get("interrupted_tasks", [])
                ],
            },
        )
        sim.addEvent(
            ControlCommandApplyEvent(
                sim.newEventId(),
                t_apply,
                ep.episode_id,
                command=cmd.to_dict(),
            )
        )
        self._schedule_feedback(sim, ep, t_apply)
        return ep

    def _should_escalate_long_failure(
        self,
        sim: Any,
        machine_id: int,
        now: float,
    ) -> Tuple[bool, str]:
        if self.use_same_optimizer:
            return True, "m2_same_optimizer"
        stage_id = sim.machines[machine_id].stage_id
        active_long = sum(
            1
            for m in sim.machines
            if m.stage_id == stage_id
            and m.machine_status == "failed"
        )
        if active_long >= 2:
            return True, "concurrent_stage_failures"

        affected = [
            task
            for job in sim.jobs
            if not job.is_canceled
            for task in job.tasks
            if (
                task.assigned_machine == machine_id
                and task.status in {"pending", "scheduled"}
            )
        ]
        unavailable = {
            m.machine_id
            for m in sim.machines
            if m.machine_status in {"failed", "repairing"}
        }
        max_est_tardiness = 0.0
        for task in affected:
            candidates = [
                cand
                for cand in task.eligible_machines
                if cand != machine_id and cand not in unavailable
            ]
            if not candidates:
                return True, "no_compatible_alternative_machine"
            job = sim.jobs[task.job_id]
            best_end = min(
                max(float(now), float(sim.machines[cand].ready_time))
                + float(task.processing_times[cand])
                for cand in candidates
            )
            if job.due_time is not None:
                max_est_tardiness = max(
                    max_est_tardiness,
                    best_end - float(job.due_time),
                )
        if max_est_tardiness > self.escalation_tardiness_threshold:
            return True, "estimated_tardiness_exceeded"
        return False, "local_repair_sufficient"

    def on_machine_recovery_truth(
        self,
        sim: Any,
        machine_id: int,
        recovery_time: float,
        anomaly_type: str,
    ) -> None:
        machine_id = int(machine_id)
        for eid in reversed(self.episode_order):
            ep = self.episodes[eid]
            if (
                ep.category == "machine_anomaly"
                and ep.machine_id == machine_id
                and ep.t_recover is None
            ):
                ep.t_recover = float(recovery_time)
                self.close_open_cause(ep.cause_id)
                break

        if (
            self.use_same_optimizer
            and anomaly_type == MachineAnomalyType.LONG_FAILURE.value
        ):
            process_id = int(sim.machines[machine_id].stage_id)
            rec_cause = f"machine_recovery:{machine_id}@{float(recovery_time):.4f}"
            rec_ep = ControlEpisode(
                episode_id=self._next_episode_id(),
                cause_id=rec_cause,
                category="machine_anomaly",
                process_id=process_id,
                machine_id=machine_id,
                t_occ=float(recovery_time),
                t_obs=float(recovery_time),
                t_recover=float(recovery_time),
                plan_revision_before=int(getattr(sim, "plan_revision", 0)),
                meta={"phase": "post_recovery_rebalance", "anomaly_type": anomaly_type},
            )
            self.register_episode(rec_ep)
            t_after_prep = self._begin_workflow(
                sim,
                rec_ep,
                verify_key="verify_sudden_fault",
                assess_key="assess_simple",
                needs_coordinate=False,
            )
            t_release = self._schedule_phase(
                sim,
                rec_ep,
                "decide_release",
                "decide_release_local",
                ready_time=t_after_prep,
                need_planner=True,
                coordinator_stage=None,
            )
            d_total = self.rule_compute_time + self.solve_compute_time
            rec_ep.software_compute_time += d_total
            t_apply = t_release + d_total
            sim.addEvent(
                ControlComputeCompleteEvent(
                    sim.newEventId(),
                    t_apply,
                    rec_ep.episode_id,
                    str(getattr(sim, "long_failure_reoptimization_method", "Greedy")),
                    compute_time=d_total,
                )
            )
            cmd = ControlCommand(
                command_id=self._next_command_id(),
                episode_id=rec_ep.episode_id,
                cause_id=rec_cause,
                action_type="reoptimize_stage",
                payload={
                    "machine_id": machine_id,
                    "process_id": process_id,
                    "excluded_machines": [],
                    "reason": "machine_recovery_rebalance",
                },
            )
            sim.addEvent(
                ControlCommandApplyEvent(
                    sim.newEventId(),
                    t_apply,
                    rec_ep.episode_id,
                    command=cmd.to_dict(),
                )
            )
            self._schedule_feedback(sim, rec_ep, t_apply)

    def on_material_shortage_truth(
        self,
        sim: Any,
        task: Any,
        machine: Any,
        requirements: Dict[str, float],
        shortages: Dict[str, float],
        now: float,
    ) -> ControlEpisode:
        cause_id = f"shortage:{task.job_id}:{task.operation_id}:{machine.machine_id}"
        existing = self.get_open_episode_by_cause(cause_id)
        if existing is not None:
            existing.merged_count += 1
            return existing

        ep = ControlEpisode(
            episode_id=self._next_episode_id(),
            cause_id=cause_id,
            category="material_shortage",
            process_id=int(machine.stage_id),
            machine_id=int(machine.machine_id),
            t_occ=float(now),
            t_obs=float(now),
            plan_revision_before=int(getattr(sim, "plan_revision", 0)),
            meta={
                "job_id": int(task.job_id),
                "operation_id": int(task.operation_id),
                "shortages": dict(shortages),
            },
        )
        self.register_episode(ep)
        sim.addEvent(
            ControlObservationEvent(
                sim.newEventId(),
                float(now),
                cause_id,
                "material_shortage",
                {"episode_id": ep.episode_id, "job_id": task.job_id, "operation_id": task.operation_id},
            )
        )
        t_after_prep = self._begin_workflow(
            sim,
            ep,
            verify_key="verify_hidden_or_order",
            assess_key="assess_complex",
            needs_coordinate=True,
        )
        t_release = self._schedule_phase(
            sim,
            ep,
            "decide_release",
            "decide_release_local",
            ready_time=t_after_prep,
            need_planner=True,
            coordinator_stage=None,
        )
        t_apply = t_release + self.rule_compute_time
        ep.software_compute_time += self.rule_compute_time
        cmd = ControlCommand(
            command_id=self._next_command_id(),
            episode_id=ep.episode_id,
            cause_id=cause_id,
            action_type="dispatch_material",
            payload={
                "job_id": int(task.job_id),
                "operation_id": int(task.operation_id),
                "machine_id": int(machine.machine_id),
                "requirements": dict(requirements),
            },
        )
        sim.addEvent(
            ControlCommandApplyEvent(
                sim.newEventId(),
                t_apply,
                ep.episode_id,
                command=cmd.to_dict(),
            )
        )
        self._schedule_feedback(sim, ep, t_apply)
        return ep

    def on_external_order_request(
        self,
        sim: Any,
        event: Any,
    ) -> ControlEpisode:
        now = float(event.timestamp)
        cause_id = str(event.cause_id)
        existing = self.get_open_episode_by_cause(cause_id)
        if existing is not None:
            existing.merged_count += 1
            return existing

        is_insert = event.request_kind == "insert"
        ep = ControlEpisode(
            episode_id=self._next_episode_id(),
            cause_id=cause_id,
            category="order_insert" if is_insert else "order_cancel",
            process_id=1,
            machine_id=None,
            t_occ=now,
            t_obs=now,
            plan_revision_before=int(getattr(sim, "plan_revision", 0)),
            meta={"request_kind": event.request_kind, "seed": event.seed},
        )
        self.register_episode(ep)
        t_after_prep = self._begin_workflow(
            sim,
            ep,
            verify_key="verify_hidden_or_order",
            assess_key="assess_complex" if is_insert else "assess_simple",
            needs_coordinate=is_insert,
        )
        t_release = self._schedule_phase(
            sim,
            ep,
            "decide_release",
            "decide_release_local",
            ready_time=t_after_prep,
            need_planner=True,
            coordinator_stage=None,
        )
        compute = self.rule_compute_time + (
            self.solve_compute_time if (is_insert and self.use_same_optimizer) else 0.0
        )
        ep.software_compute_time += compute
        t_apply = t_release + compute
        if is_insert:
            cmd = ControlCommand(
                command_id=self._next_command_id(),
                episode_id=ep.episode_id,
                cause_id=cause_id,
                action_type="insert_orders",
                payload={
                    "seed": int(event.seed),
                    "order_source": event.order_source,
                    "job_specs": list(event.job_specs),
                    "mode": "reoptimize" if self.use_same_optimizer else "fifo_append",
                },
            )
        else:
            cmd = ControlCommand(
                command_id=self._next_command_id(),
                episode_id=ep.episode_id,
                cause_id=cause_id,
                action_type="cancel_orders",
                payload={
                    "job_ids": list(event.job_ids),
                    "mode": "reoptimize" if self.use_same_optimizer else "local_compact",
                },
            )
        sim.addEvent(
            ControlCommandApplyEvent(
                sim.newEventId(),
                t_apply,
                ep.episode_id,
                command=cmd.to_dict(),
            )
        )
        self._schedule_feedback(sim, ep, t_apply)
        return ep

    def on_control_event(self, sim: Any, event: Any) -> bool:
        if isinstance(event, HumanPhaseFinishEvent):
            ep = self.episodes.get(event.episode_id)
            if (
                ep is not None
                and ep.meta.get("pending_decision_eval")
                and ep.meta.get("disposal_method") == MachineAnomalyDisposal.REOPTIMIZE.value
                and event.phase_name == "coordinate"
            ):
                # Evaluate escalation vs local migration right when coordinate finishes
                ep.meta["pending_decision_eval"] = False
                machine_id = int(ep.machine_id)
                now = float(event.timestamp)
                machine = sim.machines[machine_id]
                if machine.machine_status not in {"failed", "repairing"}:
                    ep.t_apply = now
                    ep.obsolete_reason = "machine_recovered_before_decision"
                    ep.decision_action = "obsolete_skip"
                    self.close_open_cause(ep.cause_id)
                    self._schedule_feedback(sim, ep, now)
                    return True

                escalate, reason = self._should_escalate_long_failure(
                    sim,
                    machine_id,
                    now,
                )
                ep.escalated = bool(escalate)
                ep.meta["escalation_reason"] = reason
                if escalate:
                    t_esc_end = self._schedule_phase(
                        sim,
                        ep,
                        "decide_release",
                        "decide_release_escalation",
                        ready_time=now,
                        need_planner=True,
                        coordinator_stage=None,
                    )
                    d_total = self.rule_compute_time + self.solve_compute_time
                    ep.software_compute_time += d_total
                    t_apply = t_esc_end + d_total
                    sim.addEvent(
                        ControlComputeCompleteEvent(
                            sim.newEventId(),
                            t_apply,
                            ep.episode_id,
                            str(getattr(sim, "long_failure_reoptimization_method", "Greedy")),
                            compute_time=d_total,
                        )
                    )
                    cmd = ControlCommand(
                        command_id=self._next_command_id(),
                        episode_id=ep.episode_id,
                        cause_id=ep.cause_id,
                        action_type="reoptimize_stage",
                        payload={
                            "machine_id": machine_id,
                            "process_id": int(ep.process_id),
                            "excluded_machines": [machine_id],
                            "reason": reason,
                        },
                    )
                else:
                    t_decide_end = self._schedule_phase(
                        sim,
                        ep,
                        "decide_release",
                        "decide_release_local",
                        ready_time=now,
                        need_planner=True,
                        coordinator_stage=None,
                    )
                    t_apply = t_decide_end + self.rule_compute_time
                    ep.software_compute_time += self.rule_compute_time
                    cmd = ControlCommand(
                        command_id=self._next_command_id(),
                        episode_id=ep.episode_id,
                        cause_id=ep.cause_id,
                        action_type="local_migrate_machine",
                        payload={
                            "machine_id": machine_id,
                            "process_id": int(ep.process_id),
                            "reason": reason,
                        },
                    )
                sim.addEvent(
                    ControlCommandApplyEvent(
                        sim.newEventId(),
                        t_apply,
                        ep.episode_id,
                        command=cmd.to_dict(),
                    )
                )
                self._schedule_feedback(sim, ep, t_apply)
            return True

        if isinstance(event, ControlCommandApplyEvent):
            ep = self.episodes.get(event.episode_id)
            cmd = ControlCommand.from_dict(event.command)
            result = sim.applyControlCommand(cmd, float(event.timestamp))
            if ep is not None:
                ep.t_apply = float(event.timestamp)
                ep.decision_action = cmd.action_type
                ep.plan_revision_after = int(getattr(sim, "plan_revision", 0))
                if result.get("applied"):
                    ep.t_effect = float(result.get("t_effect", event.timestamp))
                    ep.affected_operations = list(
                        result.get("affected_operations", [])
                    )
                else:
                    ep.obsolete_reason = result.get("obsolete_reason", "not_applied")
                self.close_open_cause(ep.cause_id)
            event.result = result
            return True

        if isinstance(event, ControlFeedbackEvent):
            ep = self.episodes.get(event.episode_id)
            if ep is not None:
                ep.t_closed = float(event.timestamp)
                self.close_open_cause(ep.cause_id)
            return True

        return True
