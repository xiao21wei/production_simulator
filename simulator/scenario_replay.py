"""Paired scenario generation, dual-arm execution, and causal audit harness."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from simulator.anomaly import (
    MACHINE_ANOMALY_DURATION_RANGES,
    MachineAnomalyDisposal,
    MachineAnomalyType,
)
from simulator.control_policy import ClosedLoopControlPolicy
from simulator.dataset import get_dataset_source, list_dataset_sources
from simulator.event import ExternalOrderRequestEvent, MachineAnomalyEvent
from simulator.human_control import ManualControlPolicy
from simulator.run_log import SimulationRunLogger
from simulator.simulator import Simulator

VALID_SCENARIO_TYPES = (
    "S0_baseline",
    "S1_machine_multi",
    "S2_degraded_material",
    "S3_order_dynamic",
    "S4_shift_composite",
)


def _seeded_rng(*parts: Any) -> random.Random:
    joined = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big", signed=False))


def _resolve_dataset_source(dataset_root: Path, dataset_id: str) -> Dict[str, Any]:
    key = str(dataset_id).strip()
    sources = list_dataset_sources(dataset_root)
    for src in sources:
        if src["id"] == key or src["name"] == key:
            return src
    lower_key = key.lower()
    matches = [
        src
        for src in sources
        if (
            f".{lower_key}." in f".{src['name'].lower()}."
            or f".{lower_key}." in f".{src['id'].lower()}."
        )
    ]
    if len(matches) == 1:
        return matches[0]
    if matches:
        # Prefer Brandimarte dataset if multiple share a token
        brand = [src for src in matches if "brandimarte" in src["id"].lower()]
        if brand:
            return brand[0]
        return matches[0]
    try:
        return get_dataset_source(dataset_root, key)
    except Exception as exc:
        raise ValueError(f"Unable to resolve dataset '{dataset_id}': {exc}") from exc


@dataclass
class ScenarioSpec:
    """Frozen scenario snapshot shared verbatim by Manual and ClosedLoop arms."""

    scenario_id: str
    dataset_id: str
    scenario_type: str
    seed: int
    T_ref: float
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    initial_stock_overrides: Dict[str, Dict[str, float]] = field(
        default_factory=dict
    )
    order_events: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "dataset_id": self.dataset_id,
            "scenario_type": self.scenario_type,
            "seed": int(self.seed),
            "T_ref": float(self.T_ref),
            "anomalies": [dict(a) for a in self.anomalies],
            "initial_stock_overrides": {
                str(k): {str(mk): float(mv) for mk, mv in v.items()}
                for k, v in self.initial_stock_overrides.items()
            },
            "order_events": [dict(o) for o in self.order_events],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScenarioSpec":
        return cls(
            scenario_id=str(data["scenario_id"]),
            dataset_id=str(data["dataset_id"]),
            scenario_type=str(data["scenario_type"]),
            seed=int(data.get("seed", 42)),
            T_ref=float(data.get("T_ref", 0.0)),
            anomalies=[dict(a) for a in (data.get("anomalies") or [])],
            initial_stock_overrides={
                str(k): {str(mk): float(mv) for mk, mv in v.items()}
                for k, v in (data.get("initial_stock_overrides") or {}).items()
            },
            order_events=[dict(o) for o in (data.get("order_events") or [])],
            metadata=dict(data.get("metadata") or {}),
        )


def build_four_process_simulator(
    dataset_id: str,
    config_path: Optional[str | Path] = None,
    work_dir: Optional[str | Path] = None,
) -> Tuple[Simulator, Dict[str, Any], Path]:
    """Initialize a non-realtime 4-process Simulator with isolated output paths."""
    if work_dir is not None:
        wpath = Path(work_dir)
        wpath.mkdir(parents=True, exist_ok=True)
    else:
        wpath = Path(tempfile.mkdtemp(prefix="sim_replay_"))

    sim = Simulator(speed=1.0, realtime=False, config_path=config_path)
    sim.log_tag = False
    sim.clock.realtime = False
    sim.schedule_file = str(wpath / "result_schedule.csv")
    sim.gantt_file = str(wpath / "gantt_chart.txt")

    raw_ds_root = (sim.config.get("paths") or {}).get("dataset_root", "datasets")
    dataset_root = Path(sim._resolve_config_path(raw_ds_root))
    source = _resolve_dataset_source(dataset_root, dataset_id)
    if source.get("processes"):
        sim.init(process_sources=source["processes"], process_chain=True)
    else:
        sim.init(
            file_path=source["raw_file"],
            additional_file_path=source["additional_file"],
            process_chain=False,
        )
    return sim, source, wpath


def run_undisturbed_reference(
    dataset_id: str,
    config_path: Optional[str | Path] = None,
    work_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run an undisturbed baseline to extract T_ref, stage windows, and load stats."""
    sim, source, wpath = build_four_process_simulator(
        dataset_id,
        config_path=config_path,
        work_dir=work_dir,
    )
    initial_materials = {
        m.machine_id: {str(k): float(v) for k, v in m.materials.items()}
        for m in sim.machines
    }
    ok = sim.run()
    if not ok:
        raise RuntimeError(f"Undisturbed reference failed to complete for {dataset_id}.")

    T_ref = float(sim.makespan)
    stage_windows: Dict[int, List[float]] = {}
    machine_ops: Dict[int, List[Any]] = {m.machine_id: [] for m in sim.machines}

    for job in sim.jobs:
        if job.is_canceled:
            continue
        for task in job.tasks:
            if task.status != "completed" or task.assigned_machine is None:
                continue
            sid = int(task.stage_id)
            a_s = float(task.actual_start)
            a_e = float(task.actual_end)
            if sid not in stage_windows:
                stage_windows[sid] = [a_s, a_e]
            else:
                stage_windows[sid][0] = min(stage_windows[sid][0], a_s)
                stage_windows[sid][1] = max(stage_windows[sid][1], a_e)
            machine_ops[int(task.assigned_machine)].append((task, a_s, a_e))

    stage_machines: Dict[int, List[int]] = {}
    for m in sim.machines:
        stage_machines.setdefault(int(m.stage_id), []).append(m.machine_id)

    machine_stats: List[Dict[str, Any]] = []
    for m in sim.machines:
        mid = int(m.machine_id)
        ops = sorted(machine_ops[mid], key=lambda item: (item[1], item[2]))
        busy_time = sum(e - s for _, s, e in ops)
        first_start = ops[0][1] if ops else 0.0
        last_end = ops[-1][2] if ops else 0.0
        compatible_peers = 0
        for task, _, _ in ops:
            alt = [c for c in task.eligible_machines if c != mid]
            if alt:
                compatible_peers = max(compatible_peers, len(alt))
        op_consumptions = []
        consumed_totals: Dict[str, float] = {}
        for task, a_s, a_e in ops:
            req = {
                str(k): float(v)
                for k, v in (task.material_consumption or {}).items()
                if float(v) > 0
            }
            if req:
                op_consumptions.append(
                    {
                        "job_id": int(task.job_id),
                        "operation_id": int(task.operation_id),
                        "actual_start": a_s,
                        "actual_end": a_e,
                        "requirements": req,
                    }
                )
                for mk, mv in req.items():
                    consumed_totals[mk] = consumed_totals.get(mk, 0.0) + mv

        machine_stats.append(
            {
                "machine_id": mid,
                "stage_id": int(m.stage_id),
                "busy_time": float(busy_time),
                "op_count": len(ops),
                "first_start": float(first_start),
                "last_end": float(last_end),
                "compatible_peers": int(compatible_peers),
                "initial_materials": dict(initial_materials.get(mid, {})),
                "consumed_totals": consumed_totals,
                "op_consumptions": op_consumptions,
            }
        )

    job_completions = {
        int(job.job_id): float(job.completion_time)
        for job in sim.jobs
        if job.completion_time is not None
    }
    return {
        "dataset_id": source["id"],
        "dataset_name": source["name"],
        "T_ref": T_ref,
        "num_jobs": len(sim.jobs),
        "num_machines": len(sim.machines),
        "stage_windows": {k: tuple(v) for k, v in stage_windows.items()},
        "machine_stats": machine_stats,
        "job_completions": job_completions,
        "work_dir": str(wpath),
    }


def _pick_duration(anomaly_type: str, rng: random.Random) -> float:
    low, high = MACHINE_ANOMALY_DURATION_RANGES[MachineAnomalyType(anomaly_type)]
    if anomaly_type == "long_failure":
        return float(rng.randint(max(low, high - 4), high))
    if anomaly_type == "medium_failure":
        return float(rng.randint(max(low, high - 5), high))
    if anomaly_type == "short_failure":
        return float(rng.randint(low + 2, max(low + 3, high - 2)))
    return float(rng.randint(low + 2, high - 1))


def _place_anomaly_on_machine(
    m_stat: Dict[str, Any],
    anomaly_type: str,
    rng: random.Random,
    booked_by_machine: Dict[int, List[Tuple[float, float]]],
    target_t: Optional[float] = None,
    duration_override: Optional[float] = None,
    T_ref: float = 100.0,
) -> Optional[Dict[str, Any]]:
    mid = int(m_stat["machine_id"])
    dur = (
        float(duration_override)
        if duration_override is not None
        else _pick_duration(anomaly_type, rng)
    )
    first_s = float(m_stat["first_start"])
    last_e = float(m_stat["last_end"])
    span = max(10.0, last_e - first_s)
    min_t = max(2.0, first_s + 0.08 * span)
    max_t = max(min_t + 5.0, min(0.75 * T_ref, last_e - 0.12 * span))

    if target_t is None:
        t_cand = round(rng.uniform(min_t, max_t), 2)
    else:
        t_cand = round(max(2.0, min(max_t, float(target_t))), 2)

    existing = booked_by_machine.get(mid, [])
    for _ in range(12):
        conflict = any(
            not (t_cand + dur + 15.0 <= s or t_cand >= e + 15.0)
            for s, e in existing
        )
        if not conflict:
            booked_by_machine.setdefault(mid, []).append((t_cand, t_cand + dur))
            disposal = MachineAnomalyDisposal.DEGRADED_CONTINUE.value
            if anomaly_type == "long_failure":
                disposal = MachineAnomalyDisposal.REOPTIMIZE.value
            elif anomaly_type == "medium_failure":
                disposal = MachineAnomalyDisposal.MIGRATE.value
            elif anomaly_type == "short_failure":
                disposal = MachineAnomalyDisposal.WAIT.value
            return {
                "cause_id": f"anom:{mid}@{t_cand:.2f}:{anomaly_type}",
                "timestamp": float(t_cand),
                "machine_id": mid,
                "stage_id": int(m_stat["stage_id"]),
                "anomaly_type": anomaly_type,
                "duration": float(dur),
                "disposal_method": disposal,
            }
        t_cand = round(t_cand + dur + 16.0, 2)
        if t_cand > 0.85 * T_ref:
            break
    return None


def _build_frozen_job_specs(
    sim: Simulator,
    ready_base: float,
    count: int,
    rng: random.Random,
    priority: int = 1,
    due_scale: float = 0.85,
) -> List[Dict[str, Any]]:
    initial_jobs = list(sim.jobs[: max(1, sim.initial_job_count)])
    specs: List[Dict[str, Any]] = []
    for idx in range(count):
        template = initial_jobs[rng.randrange(len(initial_jobs))]
        t_specs = []
        for task in template.tasks:
            pt = {}
            pe = {}
            for m_id, base_t in task.processing_times.items():
                low = max(1, int(base_t * 0.9))
                high = max(low, int(base_t * 1.1))
                pt[str(int(m_id))] = float(rng.randint(low, high))
                pe[str(int(m_id))] = float(rng.randint(4, 15))
            t_specs.append(
                {
                    "stage_id": int(task.stage_id),
                    "stage_operation_id": int(task.stage_operation_id),
                    "processing_times": pt,
                    "processing_energies": pe,
                    "material_consumption": {
                        str(k): float(v)
                        for k, v in (task.material_consumption or {}).items()
                    },
                }
            )
        r_time = round(float(ready_base) + float(rng.randint(0, 4)), 2)
        base_span = max(
            30.0,
            (float(template.due_time) - float(template.ready_time)) * due_scale,
        )
        specs.append(
            {
                "ready_time": r_time,
                "due_time": round(r_time + base_span, 2),
                "earliness_cost": float(rng.randint(1, 5)),
                "tardiness_cost": float(rng.randint(5, 10)),
                "weight": float(rng.randint(2, 5)),
                "priority": int(priority),
                "material_consumption": copy.deepcopy(
                    template.material_consumption or {}
                ),
                "tasks": t_specs,
            }
        )
    return specs


def _build_stock_overrides(
    reference: Dict[str, Any],
    max_machines: int,
    rng: random.Random,
) -> Tuple[Dict[str, Dict[str, float]], List[Dict[str, Any]]]:
    """Tighten initial inventory on busy machines across stages to force mid-shift replenishment."""
    by_stage: Dict[int, List[Dict[str, Any]]] = {}
    for ms in reference["machine_stats"]:
        if len(ms["op_consumptions"]) >= 2:
            by_stage.setdefault(int(ms["stage_id"]), []).append(ms)
    for lst in by_stage.values():
        lst.sort(key=lambda item: (-len(item["op_consumptions"]), item["machine_id"]))

    chosen: List[Dict[str, Any]] = []
    for sid in sorted(by_stage):
        if len(chosen) >= max_machines:
            break
        chosen.append(by_stage[sid][0])
    # Fill remaining slots from remaining stage runners if fewer stages had material usage.
    if len(chosen) < max_machines:
        extra = [
            ms
            for sid in sorted(by_stage)
            for ms in by_stage[sid][1:]
        ]
        extra.sort(key=lambda item: (-len(item["op_consumptions"]), item["machine_id"]))
        for ms in extra:
            if len(chosen) >= max_machines:
                break
            chosen.append(ms)

    overrides: Dict[str, Dict[str, float]] = {}
    planned_shortages: List[Dict[str, Any]] = []
    for idx, ms in enumerate(chosen):
        mid = str(ms["machine_id"])
        ops = ms["op_consumptions"]
        trigger_idx = min(len(ops) - 1, 1 + (idx % 2))
        mat_override: Dict[str, float] = dict(ms["initial_materials"])
        target_mats = list(ops[trigger_idx]["requirements"].keys())
        rng.shuffle(target_mats)
        chosen_mat = target_mats[0]
        cum_before = sum(
            ops[i]["requirements"].get(chosen_mat, 0.0)
            for i in range(trigger_idx)
        )
        req_at_trigger = ops[trigger_idx]["requirements"][chosen_mat]
        new_qty = round(cum_before + 0.45 * req_at_trigger, 3)
        if new_qty < ms["initial_materials"].get(chosen_mat, float("inf")):
            mat_override[chosen_mat] = max(0.0, new_qty)
            overrides[mid] = mat_override
            planned_shortages.append(
                {
                    "machine_id": int(mid),
                    "stage_id": int(ms["stage_id"]),
                    "material_id": chosen_mat,
                    "initial_qty": mat_override[chosen_mat],
                    "expected_trigger_op": trigger_idx,
                }
            )
    return overrides, planned_shortages


def build_scenario(
    dataset_id: str,
    scenario_type: str,
    seed: int = 42,
    reference: Optional[Dict[str, Any]] = None,
    config_path: Optional[str | Path] = None,
    work_dir: Optional[str | Path] = None,
) -> ScenarioSpec:
    """Deterministically generate a frozen paired comparison scenario."""
    if scenario_type not in VALID_SCENARIO_TYPES:
        raise ValueError(
            f"Unsupported scenario_type '{scenario_type}'; "
            f"expected one of {VALID_SCENARIO_TYPES}."
        )
    if reference is None:
        reference = run_undisturbed_reference(
            dataset_id,
            config_path=config_path,
            work_dir=work_dir,
        )

    sim, source, _ = build_four_process_simulator(
        dataset_id,
        config_path=config_path,
        work_dir=work_dir,
    )
    rng = _seeded_rng(source["id"], scenario_type, seed)
    T_ref = float(reference["T_ref"])
    scenario_id = f"{source['name']}__{scenario_type}__seed{seed}"

    if scenario_type == "S0_baseline":
        return ScenarioSpec(
            scenario_id=scenario_id,
            dataset_id=source["id"],
            scenario_type=scenario_type,
            seed=int(seed),
            T_ref=T_ref,
        )

    anomalies: List[Dict[str, Any]] = []
    stock_overrides: Dict[str, Dict[str, float]] = {}
    order_events: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}
    booked: Dict[int, List[Tuple[float, float]]] = {}

    eligible_machines = [
        ms
        for ms in reference["machine_stats"]
        if ms["op_count"] >= 2 and ms["compatible_peers"] >= 1
    ]
    if not eligible_machines:
        eligible_machines = [
            ms for ms in reference["machine_stats"] if ms["op_count"] >= 1
        ]

    by_stage: Dict[int, List[Dict[str, Any]]] = {}
    for ms in eligible_machines:
        by_stage.setdefault(int(ms["stage_id"]), []).append(ms)
    for lst in by_stage.values():
        lst.sort(key=lambda item: (-item["busy_time"], item["machine_id"]))

    if scenario_type == "S1_machine_multi":
        stages_sorted = sorted(by_stage.keys())
        long_stages = stages_sorted[:3] if len(stages_sorted) >= 3 else stages_sorted
        base_anchor = round(0.16 * T_ref, 2)
        for idx, sid in enumerate(long_stages):
            cand = by_stage[sid][0]
            target_t = base_anchor + idx * (5.5 if idx == 1 else max(22.0, 0.14 * T_ref))
            ev = _place_anomaly_on_machine(
                cand,
                "long_failure",
                rng,
                booked,
                target_t=target_t,
                T_ref=T_ref,
            )
            if ev is not None:
                anomalies.append(ev)

        med_pool = [
            ms
            for sid in stages_sorted
            for ms in by_stage[sid]
        ]
        med_pool.sort(key=lambda item: (-item["busy_time"], item["machine_id"]))
        placed_med = 0
        for idx, cand in enumerate(med_pool):
            if placed_med >= 2:
                break
            t_med = round((0.28 + 0.18 * idx) * T_ref, 2)
            ev = _place_anomaly_on_machine(
                cand,
                "medium_failure",
                rng,
                booked,
                target_t=t_med,
                T_ref=T_ref,
            )
            if ev is not None:
                anomalies.append(ev)
                placed_med += 1

        if med_pool:
            ev = _place_anomaly_on_machine(
                med_pool[-1],
                "short_failure",
                rng,
                booked,
                target_t=round(0.42 * T_ref, 2),
                T_ref=T_ref,
            )
            if ev is not None:
                anomalies.append(ev)

    elif scenario_type == "S2_degraded_material":
        stages_sorted = sorted(by_stage.keys())
        for idx, sid in enumerate(stages_sorted[:2]):
            ev = _place_anomaly_on_machine(
                by_stage[sid][0],
                "degraded",
                rng,
                booked,
                target_t=round((0.15 + 0.25 * idx) * T_ref, 2),
                T_ref=T_ref,
            )
            if ev is not None:
                anomalies.append(ev)
        stock_overrides, planned_shortages = _build_stock_overrides(
            reference,
            max_machines=3,
            rng=rng,
        )
        meta["planned_shortages"] = planned_shortages

    elif scenario_type == "S3_order_dynamic":
        t1 = round(max(5.0, 0.18 * T_ref), 2)
        t2 = round(max(t1 + 15.0, 0.44 * T_ref), 2)
        tc = round(max(t1 + 8.0, 0.30 * T_ref), 2)
        order_events.append(
            {
                "cause_id": f"order:insert_1@{t1:.2f}",
                "timestamp": t1,
                "request_kind": "insert",
                "seed": int(seed) + 101,
                "order_source": "urgent_customer",
                "job_specs": _build_frozen_job_specs(
                    sim,
                    ready_base=t1,
                    count=2,
                    rng=rng,
                    priority=2,
                    due_scale=0.80,
                ),
                "job_ids": [],
            }
        )
        active_cands = [
            jid
            for jid, comp in reference["job_completions"].items()
            if comp > tc + max(25.0, 0.15 * T_ref)
        ]
        if not active_cands:
            active_cands = sorted(
                reference["job_completions"].keys(),
                key=lambda jid: -reference["job_completions"][jid],
            )[:2]
        rng.shuffle(active_cands)
        cancel_ids = sorted(active_cands[: min(2, len(active_cands))])
        if cancel_ids:
            order_events.append(
                {
                    "cause_id": f"order:cancel_1@{tc:.2f}",
                    "timestamp": tc,
                    "request_kind": "cancel",
                    "seed": int(seed) + 102,
                    "order_source": "customer_cancel",
                    "job_specs": [],
                    "job_ids": cancel_ids,
                }
            )
        order_events.append(
            {
                "cause_id": f"order:insert_2@{t2:.2f}",
                "timestamp": t2,
                "request_kind": "insert",
                "seed": int(seed) + 103,
                "order_source": "rush_replenish",
                "job_specs": _build_frozen_job_specs(
                    sim,
                    ready_base=t2,
                    count=2,
                    rng=rng,
                    priority=1,
                    due_scale=0.85,
                ),
                "job_ids": [],
            }
        )

    elif scenario_type == "S4_shift_composite":
        stages_sorted = sorted(by_stage.keys())
        t_cluster_a = round(max(4.0, 0.16 * T_ref), 2)
        t_cluster_b = round(t_cluster_a + 6.0, 2)
        t_long_c = round(max(t_cluster_b + 18.0, 0.42 * T_ref), 2)
        long_targets = [
            (stages_sorted[0], t_cluster_a),
            (stages_sorted[min(1, len(stages_sorted) - 1)], t_cluster_b),
            (stages_sorted[min(2, len(stages_sorted) - 1)], t_long_c),
        ]
        for idx, (sid, t_pref) in enumerate(long_targets):
            pool = by_stage[sid]
            cand = pool[min(idx if sid == stages_sorted[0] and idx > 0 else 0, len(pool) - 1)]
            ev = _place_anomaly_on_machine(
                cand,
                "long_failure",
                rng,
                booked,
                target_t=t_pref,
                T_ref=T_ref,
            )
            if ev is not None:
                anomalies.append(ev)

        med_pool = [
            ms
            for sid in stages_sorted
            for ms in by_stage[sid]
        ]
        med_pool.sort(key=lambda item: (-item["busy_time"], item["machine_id"]))
        for idx, cand in enumerate(med_pool[:2]):
            ev = _place_anomaly_on_machine(
                cand,
                "medium_failure",
                rng,
                booked,
                target_t=round((0.26 + 0.24 * idx) * T_ref, 2),
                T_ref=T_ref,
            )
            if ev is not None:
                anomalies.append(ev)

        if len(stages_sorted) >= 4:
            ev = _place_anomaly_on_machine(
                by_stage[stages_sorted[-1]][0],
                "degraded",
                rng,
                booked,
                target_t=round(0.34 * T_ref, 2),
                T_ref=T_ref,
            )
            if ev is not None:
                anomalies.append(ev)

        stock_overrides, planned_shortages = _build_stock_overrides(
            reference,
            max_machines=2,
            rng=rng,
        )
        meta["planned_shortages"] = planned_shortages

        t_ins = round(max(6.0, 0.22 * T_ref), 2)
        order_events.append(
            {
                "cause_id": f"order:insert_comp@{t_ins:.2f}",
                "timestamp": t_ins,
                "request_kind": "insert",
                "seed": int(seed) + 201,
                "order_source": "composite_urgent",
                "job_specs": _build_frozen_job_specs(
                    sim,
                    ready_base=t_ins,
                    count=2,
                    rng=rng,
                    priority=2,
                    due_scale=0.80,
                ),
                "job_ids": [],
            }
        )
        t_can = round(max(t_ins + 10.0, 0.36 * T_ref), 2)
        active_cands = [
            jid
            for jid, comp in reference["job_completions"].items()
            if comp > t_can + max(25.0, 0.15 * T_ref)
        ]
        if active_cands:
            rng.shuffle(active_cands)
            order_events.append(
                {
                    "cause_id": f"order:cancel_comp@{t_can:.2f}",
                    "timestamp": t_can,
                    "request_kind": "cancel",
                    "seed": int(seed) + 202,
                    "order_source": "composite_cancel",
                    "job_specs": [],
                    "job_ids": sorted(active_cands[:1]),
                }
            )

    anomalies.sort(key=lambda a: (a["timestamp"], a["machine_id"]))
    order_events.sort(key=lambda o: (o["timestamp"], o["cause_id"]))
    return ScenarioSpec(
        scenario_id=scenario_id,
        dataset_id=source["id"],
        scenario_type=scenario_type,
        seed=int(seed),
        T_ref=T_ref,
        anomalies=anomalies,
        initial_stock_overrides=stock_overrides,
        order_events=order_events,
        metadata=meta,
    )


def audit_run_result(
    sim: Simulator,
    policy: Optional[Any] = None,
) -> Dict[str, Any]:
    """Independently verify Cmax, feasibility, physical & control causality."""
    violations: List[str] = []

    completed_jobs = 0
    canceled_jobs = 0
    completed_operations = 0
    recomputed_makespan = 0.0
    machine_intervals: Dict[int, List[Tuple[float, float, int, int]]] = {}

    for job in sim.jobs:
        if job.is_canceled:
            canceled_jobs += 1
            continue
        job_end = 0.0
        prev_end: Optional[float] = None
        for task in job.tasks:
            if task.status != "completed":
                violations.append(
                    f"unfinished_task:J{job.job_id}O{task.operation_id}={task.status}"
                )
                continue
            if task.actual_start is None or task.actual_end is None:
                violations.append(
                    f"missing_actual_times:J{job.job_id}O{task.operation_id}"
                )
                continue
            a_s = float(task.actual_start)
            a_e = float(task.actual_end)
            completed_operations += 1
            if a_e + 1e-6 < a_s:
                violations.append(
                    f"negative_duration:J{job.job_id}O{task.operation_id}:{a_s}>{a_e}"
                )
            if task.operation_id == 0 and a_s + 1e-6 < float(job.ready_time):
                violations.append(
                    f"before_ready_time:J{job.job_id}O0:{a_s}<{job.ready_time}"
                )
            if prev_end is not None and a_s + 1e-6 < prev_end:
                violations.append(
                    f"precedence_violation:J{job.job_id}O{task.operation_id}:{a_s}<{prev_end}"
                )
            for seg in task.transport_segments:
                t_s = seg.get("transport_start")
                t_e = seg.get("transport_end")
                if t_s is None or t_e is None:
                    continue
                if float(t_e) + 1e-6 < float(t_s):
                    violations.append(
                        f"negative_transport:J{job.job_id}O{task.operation_id}"
                    )
                if prev_end is not None and float(t_s) + 1e-6 < prev_end:
                    violations.append(
                        f"transport_before_pred:J{job.job_id}O{task.operation_id}:{t_s}<{prev_end}"
                    )
                if seg.get("completed") and a_s + 1e-6 < float(t_e):
                    violations.append(
                        f"started_before_transport_arrival:J{job.job_id}O{task.operation_id}:{a_s}<{t_e}"
                    )
            if task.assigned_machine is not None:
                machine_intervals.setdefault(int(task.assigned_machine), []).append(
                    (a_s, a_e, job.job_id, task.operation_id)
                )
            prev_end = a_e
            job_end = max(job_end, a_e)
        completed_jobs += 1
        recomputed_makespan = max(recomputed_makespan, job_end)

    if abs(recomputed_makespan - float(sim.makespan)) > 1e-6:
        violations.append(
            f"makespan_mismatch:recomputed={recomputed_makespan:.6f},sim={float(sim.makespan):.6f}"
        )

    for mid, ivs in machine_intervals.items():
        ivs.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        for idx in range(1, len(ivs)):
            prev_s, prev_e, pj, po = ivs[idx - 1]
            cur_s, cur_e, cj, co = ivs[idx]
            if prev_e > cur_s + 1e-6:
                violations.append(
                    f"machine_overlap:M{mid}:J{pj}O{po}({prev_s:.2f}-{prev_e:.2f}) vs J{cj}O{co}({cur_s:.2f}-{cur_e:.2f})"
                )

    for m in sim.machines:
        for mat_id, qty in m.materials.items():
            if float(qty) < -1e-9:
                violations.append(
                    f"negative_stock:M{m.machine_id}:{mat_id}={qty}"
                )

    if policy is not None:
        outages: Dict[int, List[Tuple[float, float]]] = {}
        blocking_order = ("verify", "assess", "coordinate", "decide_release")
        for ep in policy.iter_episodes():
            if ep.t_obs + 1e-9 < ep.t_occ:
                violations.append(f"obs_before_occ:{ep.episode_id}")
            if (
                ep.category == "machine_anomaly"
                and ep.machine_id is not None
                and ep.t_recover is not None
                and (ep.meta or {}).get("disposal_method")
                in {"wait", "migrate", "reoptimize"}
            ):
                outages.setdefault(int(ep.machine_id), []).append(
                    (float(ep.t_occ), float(ep.t_recover))
                )
            prev_phase_end = float(ep.t_obs)
            for pname in blocking_order:
                pdata = ep.phases.get(pname)
                if not pdata:
                    continue
                if pdata["end"] + 1e-9 < pdata["start"]:
                    violations.append(f"negative_phase:{ep.episode_id}:{pname}")
                if pdata["start"] + 1e-9 < prev_phase_end:
                    violations.append(
                        f"phase_order_violation:{ep.episode_id}:{pname}:{pdata['start']}<{prev_phase_end}"
                    )
                prev_phase_end = float(pdata["end"])
            if ep.t_apply is not None:
                if float(ep.t_apply) + 1e-9 < prev_phase_end:
                    violations.append(
                        f"apply_before_phase_end:{ep.episode_id}:{ep.t_apply}<{prev_phase_end}"
                    )
                if (
                    ep.t_effect is not None
                    and float(ep.t_effect) + 1e-9 < float(ep.t_apply)
                ):
                    violations.append(
                        f"effect_before_apply:{ep.episode_id}:{ep.t_effect}<{ep.t_apply}"
                    )
            fb = ep.phases.get("feedback")
            if fb is not None:
                ref_end = (
                    float(ep.t_apply)
                    if ep.t_apply is not None
                    else prev_phase_end
                )
                if fb["start"] + 1e-9 < ref_end:
                    violations.append(
                        f"feedback_before_apply:{ep.episode_id}:{fb['start']}<{ref_end}"
                    )

        # Verify no final operation on machine M executed inside failed/repairing outage [t_occ, t_recover].
        for mid, down_ivs in outages.items():
            for a_s, a_e, jid, oid in machine_intervals.get(mid, []):
                for d_s, d_e in down_ivs:
                    if min(a_e, d_e) - max(a_s, d_s) > 1e-5:
                        violations.append(
                            f"op_inside_outage:M{mid}:J{jid}O{oid}({a_s:.2f}-{a_e:.2f}) in ({d_s:.2f}-{d_e:.2f})"
                        )

        cal = getattr(policy, "calendar", None)
        if cal is not None:
            for res_name, ivs in cal._bookings.items():
                ordered = sorted(ivs, key=lambda x: (x[0], x[1]))
                for idx in range(1, len(ordered)):
                    if ordered[idx - 1][1] > ordered[idx][0] + 1e-9:
                        violations.append(
                            f"calendar_overlap:{res_name}:{ordered[idx-1]} vs {ordered[idx]}"
                        )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "recomputed_makespan": float(recomputed_makespan),
        "sim_makespan": float(sim.makespan),
        "completed_jobs": completed_jobs,
        "canceled_jobs": canceled_jobs,
        "completed_operations": completed_operations,
    }


def run_single_arm(
    base_sim_snapshot: Simulator,
    scenario: ScenarioSpec,
    policy: Any,
    work_dir: Optional[str | Path] = None,
    save_logs: bool = False,
) -> Dict[str, Any]:
    """Execute one control arm from a fresh deep-copied snapshot of the initial plan."""
    wpath = (
        Path(work_dir)
        if work_dir is not None
        else Path(tempfile.mkdtemp(prefix=f"arm_{policy.mode}_"))
    )
    wpath.mkdir(parents=True, exist_ok=True)

    sim = copy.deepcopy(base_sim_snapshot)
    sim.log_tag = False
    sim.clock.realtime = False
    sim.schedule_file = str(wpath / "result_schedule.csv")
    sim.gantt_file = str(wpath / "gantt_chart.txt")

    for str_mid, mat_map in scenario.initial_stock_overrides.items():
        mid = int(str_mid)
        if 0 <= mid < len(sim.machines):
            sim.machines[mid].materials.update(
                {str(k): float(v) for k, v in mat_map.items()}
            )

    sim.attach_control_policy(policy)

    for anom in scenario.anomalies:
        sim.addEvent(
            MachineAnomalyEvent(
                sim.newEventId(),
                float(anom["timestamp"]),
                int(anom["machine_id"]),
                str(anom["anomaly_type"]),
                float(anom["duration"]),
                disposal_method=anom.get("disposal_method"),
                insert_source="scenario",
            )
        )
    for oev in scenario.order_events:
        sim.addEvent(
            ExternalOrderRequestEvent(
                sim.newEventId(),
                float(oev["timestamp"]),
                str(oev["request_kind"]),
                cause_id=str(oev["cause_id"]),
                seed=int(oev.get("seed", 0)),
                order_source=str(oev.get("order_source", "scenario")),
                job_specs=list(oev.get("job_specs") or []),
                job_ids=list(oev.get("job_ids") or []),
            )
        )
    sim.updateEventQueue()

    run_logger: Optional[SimulationRunLogger] = None
    if save_logs:
        run_logger = SimulationRunLogger(wpath.parent, run_dir=wpath)
        run_logger.start(
            {
                "scenario_id": scenario.scenario_id,
                "dataset_id": scenario.dataset_id,
                "scenario_type": scenario.scenario_type,
                "control_mode": policy.mode,
            }
        )

    t0 = time.monotonic()
    ok = sim.run()
    wall_sec = time.monotonic() - t0
    if run_logger is not None:
        run_logger.finish(sim)

    audit = audit_run_result(sim, policy)
    if not ok:
        audit["passed"] = False
        audit["violations"].append("sim_run_returned_false")

    episodes = [ep.to_dict() for ep in policy.iter_episodes()]
    return {
        "mode": policy.mode,
        "makespan": float(sim.makespan),
        "total_energy": float(sim.total_energy),
        "total_penalty": float(sim.total_penalty),
        "episode_count": len(episodes),
        "episodes": episodes,
        "audit": audit,
        "wall_sec": float(wall_sec),
        "work_dir": str(wpath),
    }


def run_paired_scenario(
    scenario: ScenarioSpec,
    replicate_id: int = 0,
    time_scale: float = 1.0,
    deterministic: bool = False,
    manual_use_same_optimizer: bool = False,
    auto_use_local_only: bool = False,
    config_path: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    save_logs: bool = False,
    base_snapshot: Optional[Simulator] = None,
) -> Dict[str, Any]:
    """Run paired (Manual vs ClosedLoop) arms on identical initial snapshot and scenario."""
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        base_dir = out_root / "_base"
        manual_dir = out_root / "manual"
        auto_dir = out_root / "closed_loop"
    else:
        tmp = Path(tempfile.mkdtemp(prefix=f"paired_{scenario.scenario_type}_"))
        base_dir = tmp / "_base"
        manual_dir = tmp / "manual"
        auto_dir = tmp / "closed_loop"

    if base_snapshot is None:
        base_snapshot, _, _ = build_four_process_simulator(
            scenario.dataset_id,
            config_path=config_path,
            work_dir=base_dir,
        )

    ccfg = dict(getattr(base_snapshot, "control_config", {}) or {})
    hcfg = dict(getattr(base_snapshot, "human_control_config", {}) or {})
    hcfg["time_scale"] = float(time_scale)
    hcfg["deterministic"] = bool(deterministic)

    manual_policy = ManualControlPolicy(
        human_config=hcfg,
        control_config=ccfg,
        master_seed=int(scenario.seed),
        scenario_id=scenario.scenario_id,
        replicate_id=int(replicate_id),
        use_same_optimizer=bool(manual_use_same_optimizer),
    )
    auto_policy = ClosedLoopControlPolicy(
        rule_compute_time=float(ccfg.get("rule_compute_time", 0.1)),
        solve_compute_time=float(ccfg.get("solve_compute_time", 0.5)),
        use_local_only=bool(auto_use_local_only),
    )

    manual_res = run_single_arm(
        base_snapshot,
        scenario,
        manual_policy,
        work_dir=manual_dir,
        save_logs=save_logs,
    )
    auto_res = run_single_arm(
        base_snapshot,
        scenario,
        auto_policy,
        work_dir=auto_dir,
        save_logs=save_logs,
    )

    T_H = manual_res["makespan"]
    T_A = auto_res["makespan"]
    eta = ((T_H - T_A) / T_H * 100.0) if T_H > 0 else 0.0
    both_passed = bool(
        manual_res["audit"]["passed"] and auto_res["audit"]["passed"]
    )
    return {
        "scenario_id": scenario.scenario_id,
        "dataset_id": scenario.dataset_id,
        "scenario_type": scenario.scenario_type,
        "seed": scenario.seed,
        "replicate_id": int(replicate_id),
        "T_ref": float(scenario.T_ref),
        "time_scale": float(time_scale),
        "deterministic": bool(deterministic),
        "manual_use_same_optimizer": bool(manual_use_same_optimizer),
        "auto_use_local_only": bool(auto_use_local_only),
        "T_H": T_H,
        "T_A": T_A,
        "eta_pct": float(eta),
        "delta_makespan": float(T_H - T_A),
        "energy_H": manual_res["total_energy"],
        "energy_A": auto_res["total_energy"],
        "penalty_H": manual_res["total_penalty"],
        "penalty_A": auto_res["total_penalty"],
        "manual_episodes": manual_res["episode_count"],
        "auto_episodes": auto_res["episode_count"],
        "audit_passed": both_passed,
        "manual_audit": manual_res["audit"],
        "auto_audit": auto_res["audit"],
        "manual_result": manual_res,
        "auto_result": auto_res,
    }


def compute_hierarchical_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate equal-weight scenario/dataset η per §5 of 指标1.1测试方案."""
    if not records:
        return {"mean_eta_pct": 0.0, "dataset_means": {}, "scenario_means": {}}

    by_ds_type: Dict[Tuple[str, str], List[float]] = {}
    for rec in records:
        if rec["scenario_type"] == "S0_baseline":
            continue
        by_ds_type.setdefault(
            (rec["dataset_id"], rec["scenario_type"]),
            [],
        ).append(float(rec["eta_pct"]))

    pair_means: Dict[Tuple[str, str], float] = {
        k: sum(vals) / len(vals) for k, vals in by_ds_type.items() if vals
    }
    by_dataset: Dict[str, List[float]] = {}
    by_scenario: Dict[str, List[float]] = {}
    for (ds, stype), val in pair_means.items():
        by_dataset.setdefault(ds, []).append(val)
        by_scenario.setdefault(stype, []).append(val)

    dataset_means = {
        ds: sum(vals) / len(vals) for ds, vals in sorted(by_dataset.items())
    }
    scenario_means = {
        st: sum(vals) / len(vals) for st, vals in sorted(by_scenario.items())
    }
    mean_eta = (
        sum(dataset_means.values()) / len(dataset_means)
        if dataset_means
        else 0.0
    )
    return {
        "mean_eta_pct": float(mean_eta),
        "dataset_means": dataset_means,
        "scenario_means": scenario_means,
        "pair_count": len(pair_means),
        "record_count": len(records),
    }


def save_scenario_suite(scenarios: List[ScenarioSpec], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "scenarios": [sc.to_dict() for sc in scenarios],
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


def load_scenario_suite(path: str | Path) -> List[ScenarioSpec]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ScenarioSpec.from_dict(item) for item in data["scenarios"]]
