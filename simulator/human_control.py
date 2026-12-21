"""Five-stage traditional manual-control workflow and finite human resource pool."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from simulator.anomaly import (
    MachineAnomalyDisposal,
    MachineAnomalyType,
    normalize_machine_anomaly_disposal,
)
from simulator.event import (
    ManualCommandApplyEvent,
    ManualFeedbackFinishEvent,
    ManualPhaseFinishEvent,
    ManualPhaseStartEvent,
)

DEFAULT_MANUAL_PHASE_DURATIONS: Dict[str, float] = {
    "verify": 2.0,
    "assess": 5.0,
    "coordinate": 5.0,
    "decide_release": 2.0,
    "feedback": 3.0,
}
DEFAULT_PLANNER_COUNT = 1
DEFAULT_STAGE_COORDINATOR_COUNT = 1
DEFAULT_NUM_STAGES = 4

PRIORITY_BLOCKING = 1
PRIORITY_ORDER = 2
PRIORITY_FEEDBACK = 3


def default_manual_control_config() -> Dict[str, Any]:
    """Return a clean copy of default five-stage manual-control settings."""
    return {
        "enabled": True,
        "planner_count": DEFAULT_PLANNER_COUNT,
        "stage_coordinator_count": DEFAULT_STAGE_COORDINATOR_COUNT,
        "phase_durations": dict(DEFAULT_MANUAL_PHASE_DURATIONS),
    }


def validate_manual_control_config(raw: Any) -> Dict[str, Any]:
    """Validate manual-control configuration payload."""
    defaults = default_manual_control_config()
    if raw is None:
        return defaults
    if not isinstance(raw, dict):
        raise ValueError("manual_control must be an object.")

    enabled = raw.get("enabled", defaults["enabled"])
    if isinstance(enabled, str):
        lowered = enabled.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            enabled = True
        elif lowered in {"0", "false", "no", "off"}:
            enabled = False
        else:
            raise ValueError("manual_control.enabled must be a boolean.")
    elif not isinstance(enabled, bool):
        raise ValueError("manual_control.enabled must be a boolean.")

    def _positive_int(val: Any, name: str) -> int:
        if isinstance(val, bool):
            raise ValueError(f"{name} must be an integer.")
        try:
            parsed = int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer.") from exc
        if parsed < 1:
            raise ValueError(f"{name} must be >= 1.")
        return parsed

    planner_count = _positive_int(
        raw.get("planner_count", defaults["planner_count"]),
        "manual_control.planner_count",
    )
    stage_coordinator_count = _positive_int(
        raw.get("stage_coordinator_count", defaults["stage_coordinator_count"]),
        "manual_control.stage_coordinator_count",
    )

    raw_durations = raw.get("phase_durations", {})
    if raw_durations is None:
        raw_durations = {}
    if not isinstance(raw_durations, dict):
        raise ValueError("manual_control.phase_durations must be an object.")

    durations: Dict[str, float] = {}
    for phase, default_val in DEFAULT_MANUAL_PHASE_DURATIONS.items():
        val = raw_durations.get(phase, default_val)
        try:
            parsed = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"manual_control.phase_durations.{phase} must be a number."
            ) from exc
        if parsed < 0:
            raise ValueError(
                f"manual_control.phase_durations.{phase} must be non-negative."
            )
        durations[phase] = parsed

    return {
        "enabled": enabled,
        "planner_count": planner_count,
        "stage_coordinator_count": stage_coordinator_count,
        "phase_durations": durations,
    }


@dataclass
class ManualEpisode:
    """Lifecycle record for one anomaly/order handled by the manual workflow."""

    episode_id: str
    cause_id: str
    category: str
    action_type: str
    process_id: int
    machine_id: Optional[int]
    disposal_method: Optional[str]
    needs_coordinate: bool
    priority: int
    t_occ: float
    t_recover: Optional[float] = None
    t_apply: Optional[float] = None
    t_closed: Optional[float] = None
    obsolete_reason: Optional[str] = None
    merged_count: int = 0
    phases: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    payload: Dict[str, Any] = field(default_factory=dict)
    source_anomaly_id: Optional[str] = None
    t_detected: Optional[float] = None
    t_plan: Optional[float] = None
    t_action: Optional[float] = None
    t_verified: Optional[float] = None
    outcome: Optional[str] = None
    action_failed_reason: Optional[str] = None
    execution_receipt: Optional[Dict[str, Any]] = None
    preempted_by: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "cause_id": self.cause_id,
            "source_anomaly_id": self.source_anomaly_id,
            "category": self.category,
            "action_type": self.action_type,
            "process_id": int(self.process_id),
            "machine_id": None if self.machine_id is None else int(self.machine_id),
            "disposal_method": self.disposal_method,
            "needs_coordinate": bool(self.needs_coordinate),
            "priority": int(self.priority),
            "t_occ": float(self.t_occ),
            "t_detected": None if self.t_detected is None else float(self.t_detected),
            "t_plan": None if self.t_plan is None else float(self.t_plan),
            "t_action": None if self.t_action is None else float(self.t_action),
            "t_verified": None if self.t_verified is None else float(self.t_verified),
            "t_recover": None if self.t_recover is None else float(self.t_recover),
            "t_apply": None if self.t_apply is None else float(self.t_apply),
            "t_closed": None if self.t_closed is None else float(self.t_closed),
            "outcome": self.outcome,
            "preempted_by": self.preempted_by,
            "obsolete_reason": self.obsolete_reason,
            "action_failed_reason": self.action_failed_reason,
            "execution_receipt": (
                None
                if self.execution_receipt is None
                else dict(self.execution_receipt)
            ),
            "merged_count": int(self.merged_count),
            "phases": {k: dict(v) for k, v in self.phases.items()},
            "payload": dict(self.payload),
        }


@dataclass
class _PhaseRequest:
    priority: int
    ready_time: float
    episode_seq: int
    episode_id: str
    phase_name: str
    duration: float
    need_planner: bool
    coordinator_stage: Optional[int]


class HumanResourcePool:
    """Discrete-event non-preemptive priority dispatcher for manual roles."""

    def __init__(
        self,
        planner_count: int = DEFAULT_PLANNER_COUNT,
        stage_coordinator_count: int = DEFAULT_STAGE_COORDINATOR_COUNT,
        num_stages: int = DEFAULT_NUM_STAGES,
    ) -> None:
        self.planner_count = max(1, int(planner_count))
        self.stage_coordinator_count = max(1, int(stage_coordinator_count))
        self.num_stages = max(1, int(num_stages))
        self._busy_until: Dict[str, Optional[float]] = {}
        self._pending: List[_PhaseRequest] = []
        self._episodes: Dict[str, ManualEpisode] = {}
        self.reset()

    def reset(self) -> None:
        self._busy_until.clear()
        for idx in range(self.planner_count):
            self._busy_until[f"planner_{idx}"] = None
        for stage in range(1, self.num_stages + 1):
            for idx in range(self.stage_coordinator_count):
                self._busy_until[f"coord_stage_{stage}_{idx}"] = None
        self._pending.clear()
        self._episodes.clear()

    def bind_episodes(self, episodes: Dict[str, ManualEpisode]) -> None:
        self._episodes = episodes

    def _free_planner(self) -> Optional[str]:
        for idx in range(self.planner_count):
            name = f"planner_{idx}"
            if self._busy_until.get(name) is None:
                return name
        return None

    def _free_coordinator(self, stage: int) -> Optional[str]:
        bounded = max(1, min(self.num_stages, int(stage)))
        for idx in range(self.stage_coordinator_count):
            name = f"coord_stage_{bounded}_{idx}"
            if self._busy_until.get(name) is None:
                return name
        return None

    def _roles_for(self, req: _PhaseRequest) -> List[str]:
        roles: List[str] = []
        if req.need_planner:
            roles.append("planner")
        if req.coordinator_stage is not None:
            bounded = max(1, min(self.num_stages, int(req.coordinator_stage)))
            roles.append(f"coord_stage_{bounded}")
        return roles

    def enqueue(
        self,
        priority: int,
        ready_time: float,
        episode_seq: int,
        episode_id: str,
        phase_name: str,
        duration: float,
        need_planner: bool,
        coordinator_stage: Optional[int],
    ) -> None:
        self._pending.append(
            _PhaseRequest(
                priority=int(priority),
                ready_time=float(ready_time),
                episode_seq=int(episode_seq),
                episode_id=str(episode_id),
                phase_name=str(phase_name),
                duration=max(0.0, float(duration)),
                need_planner=bool(need_planner),
                coordinator_stage=coordinator_stage,
            )
        )

    def cancel_pending(self, episode_id: str) -> int:
        """Remove queued (not-yet-started) phase requests for an obsolete episode."""
        target = str(episode_id)
        before = len(self._pending)
        self._pending = [req for req in self._pending if req.episode_id != target]
        return before - len(self._pending)

    def dispatch_ready(self, sim: Any, now: float) -> None:
        """Start highest-priority ready requests while reserving roles fairly."""
        now = float(now)
        self._pending.sort(key=lambda r: (r.priority, r.episode_seq, r.ready_time))
        reserved_roles: set[str] = set()
        remaining: List[_PhaseRequest] = []

        for req in self._pending:
            if req.ready_time > now + 1e-9:
                remaining.append(req)
                continue

            role_keys = self._roles_for(req)
            if any(role in reserved_roles for role in role_keys):
                remaining.append(req)
                continue

            allocated: List[str] = []
            if req.need_planner:
                p_name = self._free_planner()
                if p_name is not None:
                    allocated.append(p_name)
            if req.coordinator_stage is not None:
                c_name = self._free_coordinator(req.coordinator_stage)
                if c_name is not None:
                    allocated.append(c_name)

            expected_count = int(req.need_planner) + int(req.coordinator_stage is not None)
            if len(allocated) < expected_count:
                # Reserve all required roles so lower-priority requests do not starve
                # joint resource bookings such as the coordinate phase.
                reserved_roles.update(role_keys)
                remaining.append(req)
                continue

            end_t = now + req.duration
            for res in allocated:
                self._busy_until[res] = end_t

            ep = self._episodes.get(req.episode_id)
            if ep is not None:
                ep.phases[req.phase_name] = {
                    "ready": float(req.ready_time),
                    "start": now,
                    "end": float(end_t),
                    "wait": max(0.0, now - float(req.ready_time)),
                    "duration": float(req.duration),
                    "resources": list(allocated),
                }

            if req.phase_name == "feedback":
                sim.addEvent(
                    ManualPhaseStartEvent(
                        sim.newEventId(),
                        now,
                        req.episode_id,
                        req.phase_name,
                        resources=allocated,
                    )
                )
                sim.addEvent(
                    ManualFeedbackFinishEvent(
                        sim.newEventId(),
                        end_t,
                        req.episode_id,
                        resources=allocated,
                    )
                )
            else:
                sim.addEvent(
                    ManualPhaseStartEvent(
                        sim.newEventId(),
                        now,
                        req.episode_id,
                        req.phase_name,
                        resources=allocated,
                    )
                )
                sim.addEvent(
                    ManualPhaseFinishEvent(
                        sim.newEventId(),
                        end_t,
                        req.episode_id,
                        req.phase_name,
                        resources=allocated,
                    )
                )

        self._pending = remaining
        if hasattr(sim, "updateEventQueue"):
            sim.updateEventQueue()

    def release_only(self, resources: List[str]) -> None:
        """Mark resources idle without dispatching yet (caller queues next phase first)."""
        for res in resources:
            if res in self._busy_until:
                self._busy_until[res] = None

    def release(self, resources: List[str], sim: Any, now: float) -> None:
        self.release_only(resources)
        self.dispatch_ready(sim, now)


class ManualControlWorkflow:
    """Discrete-event state machine for the five-stage manual-control workflow."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        action_executor: Optional[Callable[[Any, ManualEpisode, float], Dict[str, Any]]] = None,
    ) -> None:
        self.config = validate_manual_control_config(config)
        self.enabled: bool = bool(self.config["enabled"])
        self.phase_durations: Dict[str, float] = dict(self.config["phase_durations"])
        self.planner_count: int = int(self.config["planner_count"])
        self.stage_coordinator_count: int = int(self.config["stage_coordinator_count"])
        self.action_executor = action_executor

        self._episode_seq = 0
        self.episodes: Dict[str, ManualEpisode] = {}
        self.episode_order: List[str] = []
        self._episode_seq_by_id: Dict[str, int] = {}
        self._open_causes: Dict[str, str] = {}

        self.pool = HumanResourcePool(
            planner_count=self.planner_count,
            stage_coordinator_count=self.stage_coordinator_count,
            num_stages=DEFAULT_NUM_STAGES,
        )
        self.pool.bind_episodes(self.episodes)

    def _next_episode_id(self) -> Tuple[int, str]:
        self._episode_seq += 1
        return self._episode_seq, f"EP-{self._episode_seq:04d}"

    def _register_episode(self, seq: int, ep: ManualEpisode) -> ManualEpisode:
        self.episodes[ep.episode_id] = ep
        self.episode_order.append(ep.episode_id)
        self._episode_seq_by_id[ep.episode_id] = seq
        if ep.cause_id:
            self._open_causes[ep.cause_id] = ep.episode_id
        return ep

    def _release_open_cause(self, ep: ManualEpisode) -> None:
        if self._open_causes.get(ep.cause_id) == ep.episode_id:
            self._open_causes.pop(ep.cause_id, None)

    def _phase_requirements(
        self,
        ep: ManualEpisode,
        phase_name: str,
    ) -> Tuple[bool, Optional[int], int]:
        if phase_name == "verify":
            return False, ep.process_id, ep.priority
        if phase_name == "assess":
            return True, None, ep.priority
        if phase_name == "coordinate":
            return True, ep.process_id, ep.priority
        if phase_name == "decide_release":
            return True, None, ep.priority
        if phase_name == "feedback":
            return False, ep.process_id, PRIORITY_FEEDBACK
        raise ValueError(f"Unknown manual phase: {phase_name}")

    def _enqueue_phase(
        self,
        sim: Any,
        ep: ManualEpisode,
        phase_name: str,
        ready_time: float,
        dispatch: bool = True,
    ) -> None:
        need_planner, coord_stage, prio = self._phase_requirements(ep, phase_name)
        seq = self._episode_seq_by_id[ep.episode_id]
        self.pool.enqueue(
            priority=prio,
            ready_time=float(ready_time),
            episode_seq=seq,
            episode_id=ep.episode_id,
            phase_name=phase_name,
            duration=float(self.phase_durations[phase_name]),
            need_planner=need_planner,
            coordinator_stage=coord_stage,
        )
        if dispatch:
            self.pool.dispatch_ready(sim, ready_time)

    def has_pending_commands(self) -> bool:
        """Return True if any episode has not yet reached command application."""
        return any(
            ep.t_apply is None and ep.obsolete_reason is None
            for ep in self.episodes.values()
        )

    def cancel_source_anomaly(self, sim, old_source_id, new_source_id, now, machine_id=None):
        cancelled = []
        for ep in self.episodes.values():
            if (ep.source_anomaly_id != old_source_id or ep.t_apply is not None
                    or (machine_id is not None and ep.machine_id != int(machine_id))):
                continue
            ep.obsolete_reason = "preempted_by_new_anomaly"
            ep.outcome = "obsolete"
            ep.preempted_by = str(new_source_id)
            self.pool.cancel_pending(ep.episode_id)
            self._release_open_cause(ep)
            cancelled.append(ep.episode_id)
        # Running phases retain finish events so occupied labor is charged and released.
        sim.event_queue = [
            event for event in sim.event_queue
            if not (isinstance(event, (ManualCommandApplyEvent, ManualPhaseStartEvent))
                    and event.episode_id in cancelled)
        ]
        return cancelled

    def on_machine_anomaly(
        self,
        sim: Any,
        info: Dict[str, Any],
        now: float,
    ) -> Optional[ManualEpisode]:
        now = float(now)
        machine_id = int(info["machine_id"])
        anomaly = MachineAnomalyType.normalize(info["anomaly_type"])
        disposal = normalize_machine_anomaly_disposal(
            info.get("disposal_method"),
            anomaly,
        )
        if disposal == MachineAnomalyDisposal.NO_ACTION:
            return None
        started_at = info.get("anomaly_started_at")
        started_at_f = now if started_at is None else float(started_at)
        cause_id = f"machine:{machine_id}:{started_at_f:.6f}"
        existing_id = self._open_causes.get(cause_id)
        if existing_id is not None:
            existing = self.episodes[existing_id]
            if existing.t_apply is None and existing.obsolete_reason is None:
                existing.merged_count += 1
                return existing

        needs_coordinate = disposal in {
            MachineAnomalyDisposal.MIGRATE,
            MachineAnomalyDisposal.REOPTIMIZE,
        }
        action_map = {
            MachineAnomalyDisposal.NO_ACTION: "no_action",
            MachineAnomalyDisposal.WAIT: "wait",
            MachineAnomalyDisposal.DEGRADED_CONTINUE: "degraded_continue",
            MachineAnomalyDisposal.MIGRATE: "migrate",
            MachineAnomalyDisposal.REOPTIMIZE: "long_failure_reoptimize",
        }
        source_anomaly_id = info.get("source_anomaly_id")
        if source_anomaly_id is not None:
            source_anomaly_id = str(source_anomaly_id)
        t_occ_val = float(info.get("t_occ", now))
        t_detected_val = info.get("t_detected")
        t_detected_f = None if t_detected_val is None else float(t_detected_val)
        process_id = int(getattr(sim.machines[machine_id], "stage_id", 1))
        seq, eid = self._next_episode_id()
        ep = ManualEpisode(
            episode_id=eid,
            cause_id=cause_id,
            category="machine_anomaly",
            action_type=action_map[disposal],
            process_id=process_id,
            machine_id=machine_id,
            disposal_method=disposal.value,
            needs_coordinate=needs_coordinate,
            priority=PRIORITY_BLOCKING,
            t_occ=t_occ_val,
            source_anomaly_id=source_anomaly_id,
            t_detected=t_detected_f,
            payload={
                "machine_id": machine_id,
                "process_id": process_id,
                "source_anomaly_id": source_anomaly_id,
                "anomaly_type": anomaly.value,
                "disposal_method": disposal.value,
                "recovery_time": info.get("recovery_time"),
                "interrupted_task_keys": list(info.get("interrupted_task_keys", [])),
                "trigger_event_id": info.get("trigger_event_id"),
                "trigger_timestamp": info.get("trigger_timestamp", now),
                "is_fp": bool(info.get("is_fp", False)),
                "true_anomaly_type": info.get("true_anomaly_type"),
                "true_duration": info.get("true_duration"),
                "repair_duration": info.get("repair_duration"),
                "true_disposal_method": info.get("true_disposal_method"),
            },
        )
        self._register_episode(seq, ep)
        self._enqueue_phase(sim, ep, "verify", now)
        return ep

    def on_machine_recovery(
        self,
        sim: Any,
        machine_id: int,
        recovery_time: float,
        anomaly_type: str,
        disposal_method: Optional[str],
        trigger_event_id: Optional[int] = None,
        source_anomaly_id: Optional[str] = None,
    ) -> Optional[ManualEpisode]:
        machine_id = int(machine_id)
        recovery_time = float(recovery_time)
        target_source_id = (
            None if source_anomaly_id is None else str(source_anomaly_id)
        )
        cancelled_pending = False
        matched_ep: Optional[ManualEpisode] = None
        if target_source_id is not None:
            for eid in reversed(self.episode_order):
                ep = self.episodes[eid]
                if (
                    ep.category == "machine_anomaly"
                    and ep.machine_id == machine_id
                    and ep.source_anomaly_id == target_source_id
                    and ep.t_recover is None
                ):
                    matched_ep = ep
                    break
        else:
            for eid in reversed(self.episode_order):
                ep = self.episodes[eid]
                if (
                    ep.category == "machine_anomaly"
                    and ep.machine_id == machine_id
                    and ep.t_recover is None
                ):
                    matched_ep = ep
                    break
        if matched_ep is not None:
            matched_ep.t_recover = recovery_time
            if matched_ep.t_verified is None:
                matched_ep.t_verified = recovery_time
            self._release_open_cause(matched_ep)
            if matched_ep.t_apply is None and matched_ep.obsolete_reason is None:
                matched_ep.obsolete_reason = "machine_recovered_before_decision"
                if matched_ep.outcome is None:
                    matched_ep.outcome = "obsolete"
                if self.pool.cancel_pending(matched_ep.episode_id) > 0:
                    matched_ep.t_closed = recovery_time
                    cancelled_pending = True

        disposal_str = str(disposal_method or "")
        should_reoptimize = (
            disposal_str == MachineAnomalyDisposal.REOPTIMIZE.value
            or (
                not disposal_str
                and str(anomaly_type) == MachineAnomalyType.LONG_FAILURE.value
            )
        )
        if not should_reoptimize:
            if cancelled_pending:
                self.pool.dispatch_ready(sim, recovery_time)
            return None

        process_id = int(getattr(sim.machines[machine_id], "stage_id", 1))
        cause_id = f"recovery:{machine_id}:{recovery_time:.6f}"
        seq, eid = self._next_episode_id()
        rec_ep = ManualEpisode(
            episode_id=eid,
            cause_id=cause_id,
            category="machine_recovery",
            action_type="recovery_reoptimize",
            process_id=process_id,
            machine_id=machine_id,
            disposal_method=MachineAnomalyDisposal.REOPTIMIZE.value,
            needs_coordinate=True,
            priority=PRIORITY_BLOCKING,
            t_occ=recovery_time,
            t_recover=recovery_time,
            payload={
                "machine_id": machine_id,
                "process_id": process_id,
                "anomaly_type": str(anomaly_type),
                "recovery_time": recovery_time,
                "recovery_trigger_event_id": trigger_event_id,
                "trigger_timestamp": recovery_time,
            },
        )
        self._register_episode(seq, rec_ep)
        self._enqueue_phase(sim, rec_ep, "verify", recovery_time)
        return rec_ep

    def on_order_insert(
        self,
        sim: Any,
        order_info: Dict[str, Any],
        now: float,
    ) -> ManualEpisode:
        now = float(now)
        order_id = order_info.get("order_id") or f"time:{now:.6f}"
        cause_id = f"order_insert:{order_id}"
        seq, eid = self._next_episode_id()
        ep = ManualEpisode(
            episode_id=eid,
            cause_id=cause_id,
            category="order_insert",
            action_type="order_insert",
            process_id=1,
            machine_id=None,
            disposal_method=None,
            needs_coordinate=True,
            priority=PRIORITY_ORDER,
            t_occ=now,
            payload={
                "order_id": order_info.get("order_id"),
                "job_ids": list(order_info.get("job_ids", [])),
                "job_count": int(order_info.get("job_count", 0)),
                "trigger_event_id": order_info.get("trigger_event_id"),
                "trigger_timestamp": order_info.get("trigger_timestamp", now),
            },
        )
        self._register_episode(seq, ep)
        self._enqueue_phase(sim, ep, "verify", now)
        return ep

    def on_material_shortage(
        self,
        sim: Any,
        task: Any,
        machine: Any,
        requirements: Dict[str, float],
        shortages: Dict[str, float],
        now: float,
    ) -> ManualEpisode:
        now = float(now)
        machine_id = int(machine.machine_id)
        process_id = int(getattr(machine, "stage_id", 1))
        cause_id = f"material:{machine_id}"
        task_ref = {
            "job_id": int(task.job_id),
            "operation_id": int(task.operation_id),
            "machine_id": machine_id,
        }

        existing_id = self._open_causes.get(cause_id)
        if existing_id is not None:
            existing = self.episodes[existing_id]
            if existing.t_apply is None and existing.obsolete_reason is None:
                waiting = existing.payload.setdefault("waiting_tasks", [])
                if task_ref not in waiting:
                    waiting.append(task_ref)
                existing.merged_count += 1
                return existing

        seq, eid = self._next_episode_id()
        ep = ManualEpisode(
            episode_id=eid,
            cause_id=cause_id,
            category="material_shortage",
            action_type="material_replenishment",
            process_id=process_id,
            machine_id=machine_id,
            disposal_method=None,
            needs_coordinate=True,
            priority=PRIORITY_BLOCKING,
            t_occ=now,
            payload={
                "machine_id": machine_id,
                "process_id": process_id,
                "waiting_tasks": [task_ref],
                "requirements": dict(requirements),
                "shortages": dict(shortages),
            },
        )
        self._register_episode(seq, ep)
        self._enqueue_phase(sim, ep, "verify", now)
        return ep

    def handle_event(self, sim: Any, event: Any) -> bool:
        now = float(event.timestamp)
        if isinstance(event, ManualPhaseStartEvent):
            return True

        if isinstance(event, ManualPhaseFinishEvent):
            self.pool.release_only(event.resources)
            ep = self.episodes.get(event.episode_id)
            if ep is None:
                self.pool.dispatch_ready(sim, now)
                return True
            if ep.obsolete_reason is not None:
                ep.t_closed = now
                self.pool.dispatch_ready(sim, now)
                return True
            if event.phase_name == "verify":
                # In TP manual verification, operators learn true severity/duration
                # and update disposal strategy accordingly (conservative lower bound).
                if (
                    ep.category == "machine_anomaly"
                    and not ep.payload.get("is_fp", False)
                    and ep.payload.get("true_anomaly_type") is not None
                ):
                    true_anomaly = MachineAnomalyType.normalize(
                        ep.payload["true_anomaly_type"]
                    )
                    true_disposal = normalize_machine_anomaly_disposal(
                        ep.payload.get("true_disposal_method"),
                        true_anomaly,
                    )
                    action_map = {
                        MachineAnomalyDisposal.NO_ACTION: "no_action",
                        MachineAnomalyDisposal.WAIT: "wait",
                        MachineAnomalyDisposal.DEGRADED_CONTINUE: "degraded_continue",
                        MachineAnomalyDisposal.MIGRATE: "migrate",
                        MachineAnomalyDisposal.REOPTIMIZE: "long_failure_reoptimize",
                    }
                    ep.payload["anomaly_type"] = true_anomaly.value
                    ep.payload["disposal_method"] = true_disposal.value
                    if ep.payload.get("true_duration") is not None:
                        ep.payload["duration"] = float(
                            ep.payload.get("repair_duration") or ep.payload["true_duration"]
                        )
                    ep.disposal_method = true_disposal.value
                    ep.action_type = action_map[true_disposal]
                    ep.needs_coordinate = true_disposal in {
                        MachineAnomalyDisposal.MIGRATE,
                        MachineAnomalyDisposal.REOPTIMIZE,
                    }
                self._enqueue_phase(sim, ep, "assess", now, dispatch=False)
            elif event.phase_name == "assess":
                next_phase = "coordinate" if ep.needs_coordinate else "decide_release"
                self._enqueue_phase(sim, ep, next_phase, now, dispatch=False)
            elif event.phase_name == "coordinate":
                self._enqueue_phase(sim, ep, "decide_release", now, dispatch=False)
            elif event.phase_name == "decide_release":
                ep.t_plan = now
                sim.addEvent(
                    ManualCommandApplyEvent(
                        sim.newEventId(),
                        now,
                        ep.episode_id,
                        ep.action_type,
                        payload=dict(ep.payload),
                    )
                )
                # Post-release confirmation/feedback runs concurrently without
                # blocking command application or physical recovery.
                self._enqueue_phase(sim, ep, "feedback", now, dispatch=False)
            self.pool.dispatch_ready(sim, now)
            return True

        if isinstance(event, ManualCommandApplyEvent):
            ep = self.episodes.get(event.episode_id)
            if ep is None:
                return True
            if ep.obsolete_reason is not None:
                if ep.t_closed is None:
                    ep.t_closed = now
                if ep.outcome is None:
                    ep.outcome = "obsolete"
                self._release_open_cause(ep)
                event.result = {
                    "applied": False,
                    "obsolete_reason": ep.obsolete_reason,
                }
                return True
            try:
                active_source = None
                if ep.machine_id is not None:
                    machine = sim.machines[ep.machine_id]
                    active_source = getattr(machine, "_active_anomaly_id", None)
                    active_source = (getattr(machine, "unnoticed_anomaly_context", None) or {}).get(
                        "source_anomaly_id", active_source
                    )
                if ep.source_anomaly_id is not None and ep.source_anomaly_id != active_source:
                    result = {"applied": False, "obsolete_reason": "stale_source_anomaly_id"}
                elif self.action_executor is None:
                    result = {"applied": False, "action_failed_reason": "missing_action_executor"}
                else:
                    result = self.action_executor(sim, ep, now)
                if not isinstance(result, dict):
                    result = {"applied": False, "action_failed_reason": "invalid_execution_receipt"}
                applied = result.get("applied") is True
                if not applied and not (result.get("obsolete_reason") or result.get("action_failed_reason")):
                    result["action_failed_reason"] = "missing_explicit_applied_receipt"
                receipt = result.get("execution_receipt")
                if isinstance(receipt, dict):
                    ep.execution_receipt = dict(receipt)
                if applied:
                    ep.t_apply = now
                    ep.t_action = now
                    ep.outcome = result.get("outcome", "applied")
                else:
                    ep.t_apply = None
                    ep.t_action = None
                    obsolete_reason = result.get("obsolete_reason")
                    failed_reason = result.get("action_failed_reason")
                    if obsolete_reason:
                        ep.obsolete_reason = str(obsolete_reason)
                        if failed_reason:
                            ep.action_failed_reason = str(failed_reason)
                        ep.outcome = result.get("outcome", "obsolete")
                    else:
                        reason = str(failed_reason or "action_not_applied")
                        ep.obsolete_reason = reason
                        ep.action_failed_reason = reason
                        ep.outcome = result.get("outcome", "action_failed")
                event.result = result
            except Exception as exc:
                ep.t_apply = ep.t_action = None
                ep.action_failed_reason = str(exc)
                ep.obsolete_reason = "action_executor_error"
                ep.outcome = "action_failed"
                event.result = {"applied": False, "action_failed_reason": str(exc)}
            finally:
                self._release_open_cause(ep)
            return True

        if isinstance(event, ManualFeedbackFinishEvent):
            self.pool.release(event.resources, sim, now)
            ep = self.episodes.get(event.episode_id)
            if ep is not None:
                ep.t_closed = now
                self._release_open_cause(ep)
            return True

        return False

    def summary(self) -> Dict[str, Any]:
        episodes_list = [self.episodes[eid] for eid in self.episode_order]
        applied = [ep for ep in episodes_list if ep.t_apply is not None]
        decision_delays = [max(0.0, ep.t_apply - ep.t_occ) for ep in applied if ep.t_apply is not None]
        phase_waits = [
            float(phase_info["wait"])
            for ep in episodes_list
            for phase_name, phase_info in ep.phases.items()
            if phase_name != "feedback" and "wait" in phase_info
        ]
        category_counts: Dict[str, int] = {}
        for ep in episodes_list:
            category_counts[ep.category] = category_counts.get(ep.category, 0) + 1

        return {
            "enabled": self.enabled,
            "planner_count": self.planner_count,
            "stage_coordinator_count": self.stage_coordinator_count,
            "phase_durations": dict(self.phase_durations),
            "episode_count": len(episodes_list),
            "obsolete_count": sum(1 for ep in episodes_list if ep.obsolete_reason is not None),
            "merged_count": sum(ep.merged_count for ep in episodes_list),
            "category_counts": category_counts,
            "avg_decision_delay": (
                round(sum(decision_delays) / len(decision_delays), 3)
                if decision_delays
                else 0.0
            ),
            "max_decision_delay": (
                round(max(decision_delays), 3) if decision_delays else 0.0
            ),
            "avg_queue_wait": (
                round(sum(phase_waits) / len(phase_waits), 3)
                if phase_waits
                else 0.0
            ),
            "episodes": [ep.to_dict() for ep in episodes_list],
        }
