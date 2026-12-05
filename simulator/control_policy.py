"""Control policy abstractions and closed-loop control policy for paired evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from simulator.anomaly import (
    MachineAnomalyDisposal,
    MachineAnomalyType,
    normalize_machine_anomaly_disposal,
)
from simulator.event import (
    ControlCommandApplyEvent,
    ControlComputeCompleteEvent,
    ControlObservationEvent,
)


@dataclass
class ControlCommand:
    """Validated control command scheduled to take effect at ``t_apply``."""

    command_id: str
    episode_id: str
    cause_id: str
    action_type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    expected_plan_revision: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "command_id": self.command_id,
            "episode_id": self.episode_id,
            "cause_id": self.cause_id,
            "action_type": self.action_type,
            "payload": dict(self.payload),
            "expected_plan_revision": self.expected_plan_revision,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ControlCommand":
        return cls(
            command_id=str(data["command_id"]),
            episode_id=str(data["episode_id"]),
            cause_id=str(data["cause_id"]),
            action_type=str(data["action_type"]),
            payload=dict(data.get("payload") or {}),
            expected_plan_revision=data.get("expected_plan_revision"),
        )


@dataclass
class ControlEpisode:
    """Lifecycle and timing audit record for a single control episode."""

    episode_id: str
    cause_id: str
    category: str
    process_id: int
    machine_id: Optional[int]
    t_occ: float
    t_obs: float
    phases: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    t_apply: Optional[float] = None
    t_effect: Optional[float] = None
    t_recover: Optional[float] = None
    t_closed: Optional[float] = None
    decision_action: Optional[str] = None
    escalated: bool = False
    obsolete_reason: Optional[str] = None
    merged_count: int = 0
    plan_revision_before: int = 0
    plan_revision_after: int = 0
    affected_operations: List[Dict[str, Any]] = field(default_factory=list)
    software_compute_time: float = 0.0
    wall_compute_sec: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "cause_id": self.cause_id,
            "category": self.category,
            "process_id": int(self.process_id),
            "machine_id": (
                None if self.machine_id is None else int(self.machine_id)
            ),
            "t_occ": float(self.t_occ),
            "t_obs": float(self.t_obs),
            "phases": {
                k: dict(v) for k, v in self.phases.items()
            },
            "t_apply": (
                None if self.t_apply is None else float(self.t_apply)
            ),
            "t_effect": (
                None if self.t_effect is None else float(self.t_effect)
            ),
            "t_recover": (
                None if self.t_recover is None else float(self.t_recover)
            ),
            "t_closed": (
                None if self.t_closed is None else float(self.t_closed)
            ),
            "decision_action": self.decision_action,
            "escalated": bool(self.escalated),
            "obsolete_reason": self.obsolete_reason,
            "merged_count": int(self.merged_count),
            "plan_revision_before": int(self.plan_revision_before),
            "plan_revision_after": int(self.plan_revision_after),
            "affected_operations": list(self.affected_operations),
            "software_compute_time": float(self.software_compute_time),
            "wall_compute_sec": float(self.wall_compute_sec),
            "meta": dict(self.meta),
        }


class ControlPolicy:
    """Base protocol decoupling physical simulation events from control logic."""

    mode: str = "base"

    def __init__(
        self,
        reoptimizer_fn: Optional[Callable[[Any, int, float], Dict[str, Any]]] = None,
    ) -> None:
        self._episode_seq = 0
        self._command_seq = 0
        self.episodes: Dict[str, ControlEpisode] = {}
        self.episode_order: List[str] = []
        self._open_cause_to_episode: Dict[str, str] = {}
        self.reoptimizer_fn = reoptimizer_fn

    def _next_episode_id(self) -> str:
        self._episode_seq += 1
        return f"EP-{self._episode_seq:04d}"

    def _next_command_id(self) -> str:
        self._command_seq += 1
        return f"CMD-{self._command_seq:04d}"

    def register_episode(self, ep: ControlEpisode) -> ControlEpisode:
        self.episodes[ep.episode_id] = ep
        self.episode_order.append(ep.episode_id)
        if ep.cause_id:
            self._open_cause_to_episode[ep.cause_id] = ep.episode_id
        return ep

    def close_open_cause(self, cause_id: str) -> None:
        self._open_cause_to_episode.pop(cause_id, None)

    def get_open_episode_by_cause(self, cause_id: str) -> Optional[ControlEpisode]:
        ep_id = self._open_cause_to_episode.get(cause_id)
        if ep_id is None:
            return None
        return self.episodes.get(ep_id)

    def has_pending_work(self) -> bool:
        return any(
            ep.t_apply is None and ep.obsolete_reason is None
            for ep in self.episodes.values()
        )

    def active_episodes_snapshot(self) -> List[Dict[str, Any]]:
        return [
            self.episodes[eid].to_dict()
            for eid in self.episode_order
            if self.episodes[eid].t_closed is None
            or self.episodes[eid].t_apply is None
        ]

    def completed_episodes(self) -> List[Dict[str, Any]]:
        return [self.episodes[eid].to_dict() for eid in self.episode_order]

    def iter_episodes(self) -> List[ControlEpisode]:
        return [self.episodes[eid] for eid in self.episode_order]

    def resolve_reoptimizer(
        self,
        sim: Any,
        now: float,
        stage_ids: Optional[Set[int]] = None,
    ) -> Dict[str, Any]:
        """Run configured reoptimization across one or all process stages."""
        return sim._greedyRescheduleUnfinished(
            float(now),
            stage_ids=stage_ids,
        )

    def resolve_stage_reoptimizer(
        self,
        sim: Any,
        process_id: int,
        now: float,
    ) -> Dict[str, Any]:
        """Run configured stage reoptimization on simulation clock."""
        if self.reoptimizer_fn is not None:
            return self.reoptimizer_fn(sim, int(process_id), float(now))
        return self.resolve_reoptimizer(
            sim,
            float(now),
            stage_ids={int(process_id)},
        )

    def on_machine_anomaly_truth(
        self,
        sim: Any,
        info: Dict[str, Any],
    ) -> Optional[ControlEpisode]:
        raise NotImplementedError

    def on_machine_recovery_truth(
        self,
        sim: Any,
        machine_id: int,
        recovery_time: float,
        anomaly_type: str,
    ) -> None:
        return None

    def on_material_shortage_truth(
        self,
        sim: Any,
        task: Any,
        machine: Any,
        requirements: Dict[str, float],
        shortages: Dict[str, float],
        now: float,
    ) -> Optional[ControlEpisode]:
        raise NotImplementedError

    def on_external_order_request(
        self,
        sim: Any,
        event: Any,
    ) -> Optional[ControlEpisode]:
        raise NotImplementedError

    def on_control_event(self, sim: Any, event: Any) -> bool:
        return True


class ClosedLoopControlPolicy(ControlPolicy):
    """Automated multi-source closed-loop control policy.

    Models uniform software compute latencies on the discrete-event simulation
    clock (`rule_compute_time` + `solve_compute_time`) without pausing the
    global clock, and dispatches either full stage optimization (`use_local_only=False`)
    or conservative local repair rules (`use_local_only=True` for ablation A1).
    """

    mode: str = "closed_loop"

    def __init__(
        self,
        rule_compute_time: float = 0.1,
        solve_compute_time: float = 0.5,
        use_local_only: bool = False,
        reoptimizer_fn: Optional[Callable[[Any, int, float], Dict[str, Any]]] = None,
    ) -> None:
        super().__init__(reoptimizer_fn=reoptimizer_fn)
        self.rule_compute_time = max(0.0, float(rule_compute_time))
        self.solve_compute_time = max(0.0, float(solve_compute_time))
        self.use_local_only = bool(use_local_only)

    def resolve_reoptimizer(
        self,
        sim: Any,
        now: float,
        stage_ids: Optional[Set[int]] = None,
    ) -> Dict[str, Any]:
        """Use makespan-guarded portfolio optimization on closed-loop paths."""
        if (
            self.reoptimizer_fn is not None
            and stage_ids is not None
            and len(stage_ids) == 1
        ):
            process_id = next(iter(stage_ids))
            return self.reoptimizer_fn(sim, int(process_id), float(now))
        return sim._makespanGuardedRescheduleUnfinished(
            float(now),
            stage_ids=stage_ids,
        )

    def _schedule_command(
        self,
        sim: Any,
        ep: ControlEpisode,
        now: float,
        compute_time: float,
        optimizer_label: str,
        command: ControlCommand,
        emit_compute_event: bool = False,
    ) -> None:
        ep.software_compute_time += float(compute_time)
        apply_time = float(now) + float(compute_time)
        if emit_compute_event:
            sim.addEvent(
                ControlComputeCompleteEvent(
                    sim.newEventId(),
                    apply_time,
                    ep.episode_id,
                    optimizer_label,
                    compute_time=compute_time,
                )
            )
        sim.addEvent(
            ControlCommandApplyEvent(
                sim.newEventId(),
                apply_time,
                ep.episode_id,
                command=command.to_dict(),
            )
        )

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

        if disposal in {
            MachineAnomalyDisposal.NO_ACTION,
            MachineAnomalyDisposal.WAIT,
            MachineAnomalyDisposal.DEGRADED_CONTINUE,
        }:
            ep.t_apply = now
            ep.t_effect = now
            ep.decision_action = disposal.value
            ep.plan_revision_after = ep.plan_revision_before
            ep.phases["auto_rule"] = {
                "ready": now,
                "start": now,
                "end": now,
                "wait": 0.0,
                "duration": 0.0,
                "resources": ["system"],
            }
            return ep

        if disposal == MachineAnomalyDisposal.MIGRATE:
            d_rule = self.rule_compute_time
            ep.phases["auto_rule"] = {
                "ready": now,
                "start": now,
                "end": now + d_rule,
                "wait": 0.0,
                "duration": d_rule,
                "resources": ["system"],
            }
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
            self._schedule_command(sim, ep, now, d_rule, "rule", cmd)
            return ep

        # LONG_FAILURE / REOPTIMIZE
        d_total = self.rule_compute_time + (
            0.0 if self.use_local_only else self.solve_compute_time
        )
        ep.phases["auto_solve"] = {
            "ready": now,
            "start": now,
            "end": now + d_total,
            "wait": 0.0,
            "duration": d_total,
            "resources": ["system"],
        }
        action = (
            "local_migrate_machine" if self.use_local_only else "reoptimize_stage"
        )
        cmd = ControlCommand(
            command_id=self._next_command_id(),
            episode_id=ep.episode_id,
            cause_id=cause_id,
            action_type=action,
            payload={
                "machine_id": machine_id,
                "process_id": process_id,
                "excluded_machines": [machine_id],
                "reason": "long_failure",
            },
        )
        self._schedule_command(
            sim,
            ep,
            now,
            d_total,
            str(getattr(sim, "long_failure_reoptimization_method", "Greedy")),
            cmd,
            emit_compute_event=not self.use_local_only,
        )
        return ep

    def on_machine_recovery_truth(
        self,
        sim: Any,
        machine_id: int,
        recovery_time: float,
        anomaly_type: str,
    ) -> None:
        machine_id = int(machine_id)
        process_id = int(sim.machines[machine_id].stage_id)
        # Close matching machine anomaly episode and record recovery time.
        matched_ep = None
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
            matched_ep.t_recover = float(recovery_time)
            if matched_ep.t_closed is None:
                matched_ep.t_closed = float(recovery_time)
            self.close_open_cause(matched_ep.cause_id)

        if (
            not self.use_local_only
            and anomaly_type == MachineAnomalyType.LONG_FAILURE.value
        ):
            rec_cause = f"machine_recovery:{machine_id}@{recovery_time:.4f}"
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
            d_total = self.rule_compute_time + self.solve_compute_time
            rec_ep.phases["auto_solve"] = {
                "ready": float(recovery_time),
                "start": float(recovery_time),
                "end": float(recovery_time) + d_total,
                "wait": 0.0,
                "duration": d_total,
                "resources": ["system"],
            }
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
            self._schedule_command(
                sim,
                rec_ep,
                float(recovery_time),
                d_total,
                str(getattr(sim, "long_failure_reoptimization_method", "Greedy")),
                cmd,
                emit_compute_event=True,
            )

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
        d_rule = self.rule_compute_time
        ep.phases["auto_rule"] = {
            "ready": float(now),
            "start": float(now),
            "end": float(now) + d_rule,
            "wait": 0.0,
            "duration": d_rule,
            "resources": ["system"],
        }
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
        self._schedule_command(sim, ep, float(now), d_rule, "rule", cmd)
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
        category = "order_insert" if is_insert else "order_cancel"
        ep = ControlEpisode(
            episode_id=self._next_episode_id(),
            cause_id=cause_id,
            category=category,
            process_id=1,
            machine_id=None,
            t_occ=now,
            t_obs=now,
            plan_revision_before=int(getattr(sim, "plan_revision", 0)),
            meta={"request_kind": event.request_kind, "seed": event.seed},
        )
        self.register_episode(ep)
        d_compute = self.rule_compute_time + (
            0.0 if (self.use_local_only or not is_insert) else self.solve_compute_time
        )
        ep.phases["auto_rule"] = {
            "ready": now,
            "start": now,
            "end": now + d_compute,
            "wait": 0.0,
            "duration": d_compute,
            "resources": ["system"],
        }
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
                    "mode": "fifo_append" if self.use_local_only else "reoptimize",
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
                    "mode": "local_compact" if self.use_local_only else "reoptimize",
                },
            )
        self._schedule_command(
            sim,
            ep,
            now,
            d_compute,
            "rule" if self.use_local_only else "solver",
            cmd,
            emit_compute_event=(is_insert and not self.use_local_only),
        )
        return ep

    def on_control_event(self, sim: Any, event: Any) -> bool:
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
                if ep.category != "machine_anomaly" or ep.t_recover is not None:
                    ep.t_closed = float(event.timestamp)
                    self.close_open_cause(ep.cause_id)
            event.result = result
            return True
        return True
