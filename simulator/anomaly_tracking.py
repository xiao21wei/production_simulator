"""Anomaly evaluation track, lifecycle ledger, and dual-metric evaluator.

Implements Mode L2 closed-interval TP/FN/FP tracking with cycle expansion,
read-only prediction caching, per-anomaly lifecycle records, and Macro-only
dual-metric evaluation for:
- Project metric 3.1: end-to-end makespan C_max reduction rate
- Topic metric 1.1 (control efficiency improvement > 25%):
  - Primary: equipment-anomaly binary detection-as-success rate (TP / N_k)
  - Auxiliary: end-to-end non-obsolete success rate, throughput per handling time,
    strict severity accuracy, FP / Precision / step FPR
"""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import statistics
import threading
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_MISS_DETECTION_DELAY = 5.0
DEFAULT_KPI_DEBOUNCE_STEPS: Dict[int, int] = {
    1: 1,  # Stamping
    2: 2,  # Welding
    3: 1,  # Painting
    4: 2,  # Final assembly
}
DEFAULT_MAKESPAN_OPTIMIZATION_TARGET = 30.0
DEFAULT_RESPONSE_TIME_REDUCTION_TARGET = 25.0
DEFAULT_EFFICIENCY_IMPROVEMENT_TARGET = 25.0
SENSITIVITY_OVERHEAD_SECONDS: Tuple[float, ...] = (1.0, 10.0, 60.0)
LEDGER_FIELDS: Tuple[str, ...] = (
    "batch_id",
    "scenario_id",
    "dataset_id",
    "seed",
    "anomaly_seed",
    "source_anomaly_id",
    "episode_id",
    "event_id",
    "group",
    "category",
    "process_id",
    "machine_id",
    "requested_machine_id",
    "local_machine_id",
    "global_machine_id",
    "resolved_machine_id",
    "true_duration",
    "repair_duration",
    "true_anomaly_type",
    "pred_anomaly_type",
    "raw_true_class",
    "raw_pred_class",
    "method",
    "timing_source",
    "decision_mode",
    "t_occ",
    "t_detected",
    "t_plan",
    "t_action",
    "t_verified",
    "t_recover",
    "t_apply",
    "t_sense",
    "t_decision",
    "measured_inference_ms",
    "kg_ms",
    "solver_ms",
    "action_content",
    "execution_accepted",
    "execution_receipt",
    "outcome",
    "success",
    "end_to_end_success",
    "timeout_or_obsolete_reason",
    "action_failed_reason",
    "physical_conflict",
    "preempted_by",
    "truncated_at_horizon",
    "ignored_config_fields",
)


def assert_finite_values(value: Any, path: str = "root") -> Any:
    """Validate recursively that no float value is NaN or infinite."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, Real) and not isinstance(value, Integral):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float detected at {path}: {value!r}")
        return value
    if isinstance(value, dict):
        for k, v in value.items():
            assert_finite_values(v, f"{path}.{k}")
        return value
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            assert_finite_values(item, f"{path}[{idx}]")
        return value
    return value


def finite_number(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def sanitize_non_finite_values(
    value: Any,
    invalid_fields: Optional[List[str]] = None,
    path: str = "root",
) -> Any:
    """Keep diagnostic data JSON-safe without treating missing evidence as zero."""
    if isinstance(value, Real) and not isinstance(value, Integral) and not math.isfinite(value):
        if invalid_fields is not None:
            invalid_fields.append(path)
        return None
    if isinstance(value, dict):
        return {
            key: sanitize_non_finite_values(child, invalid_fields, f"{path}.{key}")
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            sanitize_non_finite_values(child, invalid_fields, f"{path}[{idx}]")
            for idx, child in enumerate(value)
        ]
    return value


def optimization_rate(manual_value: Any, closed_value: Any) -> Optional[float]:
    manual = finite_number(manual_value)
    closed = finite_number(closed_value)
    if manual is None or closed is None or manual == 0.0:
        return None
    return finite_number((manual - closed) / abs(manual) * 100.0)


def _safe_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite numeric value: {value!r}")
    return parsed


@dataclass
class AnomalyLifecycleRecord:
    """Full lifecycle record for one anomaly or manual/closed-loop episode."""

    batch_id: str = ""
    scenario_id: str = ""
    dataset_id: str = ""
    seed: int = 42
    anomaly_seed: int = 42
    source_anomaly_id: Optional[str] = None
    episode_id: Optional[str] = None
    event_id: Optional[int] = None
    group: str = ""
    category: str = "equipment_anomaly"
    process_id: int = 1
    machine_id: Optional[int] = None
    requested_machine_id: Optional[int] = None
    local_machine_id: Optional[int] = None
    global_machine_id: Optional[int] = None
    resolved_machine_id: Optional[int] = None
    true_duration: Optional[float] = None
    repair_duration: Optional[float] = None
    true_anomaly_type: Optional[str] = None
    pred_anomaly_type: Optional[str] = None
    raw_true_class: Optional[str] = None
    raw_pred_class: Optional[str] = None
    method: Optional[str] = None
    timing_source: str = "simulation_clock"
    decision_mode: str = "offline_context_evaluated_pool_replay"
    t_occ: Optional[float] = None
    t_detected: Optional[float] = None
    t_plan: Optional[float] = None
    t_action: Optional[float] = None
    t_verified: Optional[float] = None
    t_recover: Optional[float] = None
    t_apply: Optional[float] = None
    t_sense: Optional[float] = None
    t_decision: Optional[float] = None
    measured_inference_ms: Optional[float] = None
    kg_ms: Optional[float] = None
    solver_ms: Optional[float] = None
    action_content: Optional[Any] = None
    execution_accepted: Optional[bool] = None
    execution_receipt: Optional[Dict[str, Any]] = None
    outcome: Optional[str] = None
    success: bool = False
    end_to_end_success: bool = False
    timeout_or_obsolete_reason: Optional[str] = None
    action_failed_reason: Optional[str] = None
    physical_conflict: bool = False
    preempted_by: Optional[str] = None
    truncated_at_horizon: bool = False
    ignored_config_fields: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        for key in (
            "t_occ",
            "t_detected",
            "t_plan",
            "t_action",
            "t_verified",
            "t_recover",
            "t_apply",
            "t_sense",
            "t_decision",
            "measured_inference_ms",
            "kg_ms",
            "solver_ms",
            "true_duration",
            "repair_duration",
        ):
            payload[key] = _safe_float(payload.get(key))
        return assert_finite_values(payload, "AnomalyLifecycleRecord")


class AnomalyEvalTrack:
    """Truth interval expander, cached detector reader, and TP/FN/FP matcher."""

    def __init__(self, miss_detection_delay: float = DEFAULT_MISS_DETECTION_DELAY) -> None:
        self.miss_detection_delay = float(miss_detection_delay)
        if not math.isfinite(self.miss_detection_delay) or self.miss_detection_delay < 0:
            raise ValueError("miss_detection_delay must be a finite non-negative number.")
        self._cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._batch_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._inflight: Dict[Tuple[Any, ...], Future] = {}
        self._generation = 0
        self._lock = threading.Lock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._batch_cache.clear()
            self._generation += 1

    def cached_predict(
        self,
        provider: Any,
        process_id: int,
        machine_id: Optional[int],
        t: int,
        machine_count: int = 1,
        detector: str = "ai",
        include_truth: bool = False,
    ) -> Dict[str, Any]:
        """Cache one service batch with a single request for concurrent readers."""
        process_id = int(process_id)
        timestamp = int(t)
        normalized_detector = str(detector or "ai").strip().lower()
        service_sig = (
            id(provider),
            str(getattr(provider, "base_url", "")),
            str(getattr(provider, "protocol", "")),
            str(getattr(provider, "service_signature", "")),
            str(getattr(provider, "prediction_interval", "")),
            str(getattr(provider, "meta_payload", "")),
            str(getattr(provider, "selected_features", "")),
        )
        batch_key = (process_id, int(machine_count), timestamp, normalized_detector,
                     bool(include_truth), service_sig)
        cache_key = batch_key + (None if machine_id is None else int(machine_id),)
        with self._lock:
            if machine_id is not None and cache_key in self._cache:
                return copy.deepcopy(self._cache[cache_key])
            if machine_id is None and batch_key in self._batch_cache:
                return copy.deepcopy(self._batch_cache[batch_key])
            future = self._inflight.get(batch_key)
            leader = future is None
            if leader:
                future = Future()
                self._inflight[batch_key] = future
            generation = self._generation
        if leader:
            try:
                if not include_truth and normalized_detector == "ai":
                    payload = provider.predict(timestamp, int(machine_count))
                else:
                    payload = provider.predict(
                        timestamp, machine_count=int(machine_count),
                        include_truth=bool(include_truth), detector=normalized_detector,
                    )
                with self._lock:
                    if generation == self._generation:
                        self._batch_cache[batch_key] = copy.deepcopy(payload)
                        for item in payload.get("predictions", []):
                            if isinstance(item, dict) and item.get("machine_id") is not None:
                                self._cache[batch_key + (int(item["machine_id"]),)] = copy.deepcopy(item)
                future.set_result(payload)
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                with self._lock:
                    self._inflight.pop(batch_key, None)
        payload = future.result()
        if machine_id is not None:
            for item in payload.get("predictions", []):
                if isinstance(item, dict) and item.get("machine_id") == int(machine_id):
                    return copy.deepcopy(item)
        return copy.deepcopy(payload)

    @staticmethod
    def expand_truth_events(
        raw_events: Sequence[Dict[str, Any]],
        period_t: float,
        horizon_h: float,
        process_id: int,
        machine_id: int,
        machine_offset: int = 0,
        resolved_machine_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Expand backend closed-interval events across cycles covering [0, H_k)."""
        horizon = float(horizon_h)
        if not math.isfinite(horizon) or horizon <= 0:
            return []
        period = float(period_t) if period_t else 0.0
        if not math.isfinite(period) or period < 0.0:
            raise ValueError("period_t must be finite and non-negative.")
        if period > 0 and math.isfinite(period):
            cycles_count = max(1, int(math.ceil(horizon / period)))
        else:
            cycles_count = 1
        expanded: List[Dict[str, Any]] = []
        global_machine_id = int(machine_offset) + int(machine_id)
        for cycle in range(cycles_count):
            offset = cycle * period
            for raw in raw_events or []:
                if not isinstance(raw, dict):
                    continue
                raw_start = raw.get("start", raw.get("t_start", raw.get("interval_start")))
                raw_end = raw.get("end", raw.get("t_end", raw.get("interval_end")))
                if raw_start is None or raw_end is None:
                    continue
                start_i = int(round(float(raw_start)))
                end_i = int(round(float(raw_end)))
                if end_i < start_i:
                    continue
                t_occ = float(start_i) + offset
                t_end = float(end_i) + offset
                if t_occ >= horizon:
                    continue
                duration = int(end_i - start_i + 1)
                resolved_id = int(raw.get("resolved_machine_id", (
                    machine_id if resolved_machine_id is None else resolved_machine_id
                )))
                template = raw.get("truth_event_id_template")
                source_id = (str(template).format(cycles=cycle, cycle=cycle)
                             if template else
                             f"p{int(process_id)}_m{resolved_id}_c{cycle}_{start_i}_{end_i}")
                expanded.append(
                    {
                        "source_anomaly_id": source_id,
                        "cycle": cycle,
                        "process_id": int(process_id),
                        "local_machine_id": int(machine_id),
                        "requested_machine_id": int(machine_id),
                        "global_machine_id": global_machine_id,
                        "resolved_machine_id": resolved_id,
                        "truth_event_id": source_id,
                        "machine_id": global_machine_id,
                        "interval_start": start_i,
                        "interval_end": end_i,
                        "t_occ": t_occ,
                        "t_end": t_end,
                        "duration": duration,
                        "true_duration": duration,
                        "anomaly_type": raw.get("anomaly_type") or raw.get("severity_level"),
                        "raw_true_class": (
                            raw.get("raw_true_class")
                            or raw.get("raw_fault_class")
                            or raw.get("fault_class")
                            or raw.get("fault_type")
                        ),
                        "severity_code": raw.get("severity_code"),
                        "recommended_duration": raw.get("recommended_duration"),
                        "disposal_method": (
                            raw.get("disposal_method") or raw.get("recommended_method")
                        ),
                        "truncated_at_horizon": bool(t_end >= horizon),
                    }
                )
        expanded.sort(key=lambda item: (item["t_occ"], item["process_id"], item["machine_id"]))
        return expanded

    def evaluate_track(
        self,
        truth_events: Sequence[Dict[str, Any]],
        poll_times: Iterable[float],
        alarms: Sequence[Dict[str, Any]],
        horizon_h: float,
        miss_detection_delay: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Match closed-interval truth events against detector alarms.

        Detection window for truth event i is the closed interval:
            W_i = [t_occ, min(t_end, t_occ + miss_delay)], with polls in [0, H_k).
        When a poll timestamp sits exactly on a boundary (e.g., t_occ + miss_delay == t_end),
        the detector reading takes precedence over FN timeout.
        """
        horizon = float(horizon_h)
        miss_delay = (
            self.miss_detection_delay
            if miss_detection_delay is None
            else float(miss_detection_delay)
        )
        if not math.isfinite(horizon) or horizon < 0.0:
            raise ValueError("horizon_h must be finite and non-negative.")
        if not math.isfinite(miss_delay) or miss_delay < 0.0:
            raise ValueError("miss_detection_delay must be finite and non-negative.")
        valid_polls = sorted(
            {
                float(t)
                for t in poll_times
                if math.isfinite(float(t)) and 0.0 <= float(t) < horizon
            }
        )
        alarm_map: Dict[Tuple[int, int, float], Dict[str, Any]] = {}
        for alarm in alarms or []:
            if not isinstance(alarm, dict) or not alarm.get("is_alarm", True):
                continue
            p_id = int(alarm.get("process_id", 1))
            m_id = int(alarm.get("machine_id", 0))
            t_val = float(alarm["t"])
            if math.isfinite(t_val) and 0.0 <= t_val < horizon:
                alarm_map[(p_id, m_id, t_val)] = dict(alarm)

        consumed_alarm_keys: set[Tuple[int, int, float]] = set()
        tp_events: List[Dict[str, Any]] = []
        fn_events: List[Dict[str, Any]] = []
        ordered_truth = sorted(
            truth_events or [],
            key=lambda e: (float(e["t_occ"]), int(e["process_id"]), int(e["machine_id"])),
        )
        for truth in ordered_truth:
            p_id = int(truth["process_id"])
            m_id = int(truth["machine_id"])
            t_occ = float(truth["t_occ"])
            t_end = float(truth["t_end"])
            if not math.isfinite(t_occ) or not math.isfinite(t_end):
                raise ValueError("Truth interval timestamps must be finite.")
            w_end = min(t_end, t_occ + miss_delay)
            matched_t: Optional[float] = None
            matched_alarm: Optional[Dict[str, Any]] = None
            for s in valid_polls:
                if s + 1e-9 < t_occ:
                    continue
                if s - 1e-9 > w_end:
                    break
                key = (p_id, m_id, s)
                if key in alarm_map and key not in consumed_alarm_keys:
                    candidate = alarm_map[key]
                    cand_truth = candidate.get("truth")
                    cand_truth_id = (
                        cand_truth.get("truth_event_id")
                        if isinstance(cand_truth, dict)
                        else None
                    )
                    if (
                        cand_truth_id
                        and truth.get("source_anomaly_id")
                        and str(cand_truth_id) != str(truth["source_anomaly_id"])
                    ):
                        continue
                    matched_t = s
                    matched_alarm = candidate
                    consumed_alarm_keys.add(key)
                    break

            entry = dict(truth)
            entry["window_end"] = w_end
            if matched_t is not None:
                entry["outcome"] = "tp"
                entry["detection_source"] = "detector"
                entry["t_detected"] = matched_t
                entry["alarm"] = matched_alarm
                entry["truncated_at_horizon"] = bool(
                    truth.get("truncated_at_horizon") or t_end >= horizon or matched_t >= horizon
                )
                tp_events.append(entry)
            else:
                t_det = t_occ + miss_delay
                if not math.isfinite(t_det):
                    raise ValueError("Missed-detection timestamp must be finite.")
                entry["outcome"] = "fn"
                entry["detection_source"] = "miss_timeout"
                entry["t_detected"] = t_det
                entry["alarm"] = None
                entry["truncated_at_horizon"] = bool(
                    truth.get("truncated_at_horizon") or t_end >= horizon or t_det >= horizon
                )
                fn_events.append(entry)

        # Any alarm inside a truth interval [t_occ, t_end] (even after W_i) is not an FP.
        fp_events: List[Dict[str, Any]] = []
        for key in sorted(alarm_map):
            if key in consumed_alarm_keys:
                continue
            p_id, m_id, s = key
            inside_any_truth = any(
                int(truth["process_id"]) == p_id
                and int(truth["machine_id"]) == m_id
                and float(truth["t_occ"]) - 1e-9 <= s <= float(truth["t_end"]) + 1e-9
                for truth in ordered_truth
            )
            if inside_any_truth:
                continue
            alarm = alarm_map[key]
            fp_events.append(
                {
                    "source_anomaly_id": f"fp_p{p_id}_m{m_id}_t{int(round(s))}",
                    "process_id": p_id,
                    "machine_id": m_id,
                    "t_occ": s,
                    "t_detected": s,
                    "is_fp": True,
                    "outcome": "fp",
                    "alarm": alarm,
                }
            )

        return {
            "truth_count": len(ordered_truth),
            "tp_count": len(tp_events),
            "fn_count": len(fn_events),
            "fp_count": len(fp_events),
            "tp_events": tp_events,
            "fn_events": fn_events,
            "fp_events": fp_events,
            "poll_count": len(valid_polls),
        }


class DualMetricEvaluator:
    """Macro-only evaluator for topic metric 1.1 and project metric 3.1."""

    def __init__(
        self,
        response_time_reduction_target: float = DEFAULT_RESPONSE_TIME_REDUCTION_TARGET,
        efficiency_improvement_target: float = DEFAULT_EFFICIENCY_IMPROVEMENT_TARGET,
        makespan_optimization_target: float = DEFAULT_MAKESPAN_OPTIMIZATION_TARGET,
    ) -> None:
        self.response_time_reduction_target = finite_number(response_time_reduction_target)
        self.efficiency_improvement_target = finite_number(efficiency_improvement_target)
        self.makespan_optimization_target = float(makespan_optimization_target)
        if self.response_time_reduction_target is None or self.efficiency_improvement_target is None:
            raise ValueError("KPI targets must be finite numbers.")

    @staticmethod
    def _mode_stats(
        records: Sequence[AnomalyLifecycleRecord | Dict[str, Any]],
        truth_count: int,
        total_polls: int = 0,
    ) -> Dict[str, Any]:
        invalid_fields: List[str] = []
        dicts = [
            sanitize_non_finite_values(
                asdict(rec) if isinstance(rec, AnomalyLifecycleRecord) else dict(rec),
                invalid_fields,
                f"records[{idx}]",
            )
            for idx, rec in enumerate(records or [])
        ]
        equip = [
            d for d in dicts if d.get("category", "equipment_anomaly") == "equipment_anomaly"
        ]
        tp = [d for d in equip if d.get("outcome") == "tp"]
        fn = [d for d in equip if d.get("outcome") == "fn"]
        fp = [d for d in equip if d.get("outcome") == "fp"]
        applied_tp = [
            d
            for d in tp
            if d.get("execution_accepted") is True and d.get("end_to_end_success") is True
        ]
        obsolete = [d for d in equip if d.get("timeout_or_obsolete_reason") is not None]
        conflicts = [d for d in equip if d.get("physical_conflict") is True]
        truncated = [d for d in equip if d.get("truncated_at_horizon") is True]
        truncated_timeout = [
            d
            for d in equip
            if d.get("timeout_or_obsolete_reason") == "truncated_by_max_simulation_time"
        ]
        severity_matches = sum(
            1
            for d in tp
            if d.get("true_anomaly_type") is not None
            and d.get("pred_anomaly_type") == d.get("true_anomaly_type")
        )

        handling_time_total = 0.0
        total_anomaly_downtime = 0.0
        fp_downtime = 0.0

        for d in equip:
            t_occ = d.get("t_occ")
            t_det = d.get("t_detected")
            t_act = d.get("t_action")
            t_rec = d.get("t_recover")
            if t_occ is not None:
                if t_rec is not None:
                    downtime = max(0.0, float(t_rec) - float(t_occ))
                    total_anomaly_downtime += downtime
                    if d.get("outcome") == "fp":
                        fp_downtime += downtime
            if d.get("outcome") == "tp" and d.get("t_decision") is not None:
                handling_time_total += max(0.0, float(d["t_decision"]))
            elif d.get("outcome") == "tp" and t_det is not None and t_act is not None:
                handling_time_total += max(0.0, float(t_act) - float(t_det))

        parsed_count = finite_number(truth_count)
        n_k = int(parsed_count) if parsed_count is not None and parsed_count >= 0.0 else 0
        efficiency_rate = (len(tp) / n_k) if n_k > 0 else None
        applied_tp_rate = (len(applied_tp) / n_k) if n_k > 0 else None
        severity_accuracy = (severity_matches / len(tp)) if tp else None
        denom_prec = len(tp) + len(fp)
        precision = (len(tp) / denom_prec) if denom_prec > 0 else None
        parsed_polls = finite_number(total_polls)
        poll_count = int(parsed_polls) if parsed_polls is not None and parsed_polls >= 0.0 else 0
        step_fpr = (len(fp) / poll_count) if poll_count > 0 else None
        fp_downtime_share = (
            (fp_downtime / total_anomaly_downtime) if total_anomaly_downtime > 0 else 0.0
        )
        throughput = (
            (len(applied_tp) / handling_time_total) if handling_time_total > 0 else None
        )
        obsolete_ratio = (len(obsolete) / len(equip)) if equip else 0.0

        stats = {
            "truth_count": n_k,
            "tp_count": len(tp),
            "fn_count": len(fn),
            "fp_count": len(fp),
            "applied_tp_count": len(applied_tp),
            "obsolete_count": len(obsolete),
            "obsolete_ratio": round(obsolete_ratio, 6),
            "conflict_count": len(conflicts),
            "truncated_count": len(truncated),
            "truncated_timeout_count": len(truncated_timeout),
            "efficiency_rate": efficiency_rate,
            "end_to_end_success_rate": applied_tp_rate,
            "strict_severity_accuracy": severity_accuracy,
            "throughput_per_handling_time": throughput,
            "precision": precision,
            "step_fpr": step_fpr,
            "fp_downtime": round(fp_downtime, 4),
            "total_anomaly_downtime": round(total_anomaly_downtime, 4),
            "fp_downtime_share": round(fp_downtime_share, 6),
            "applied_command_count": sum(
                d.get("execution_accepted") is True and d.get("t_action") is not None
                for d in dicts
            ),
            "invalid_numeric_fields": invalid_fields,
        }
        return sanitize_non_finite_values(stats, invalid_fields, "mode_stats")

    def evaluate_dataset_pair(
        self,
        dataset_id: str,
        manual_makespan: float,
        closed_loop_makespan: float,
        records_manual: Sequence[AnomalyLifecycleRecord | Dict[str, Any]],
        records_closed: Sequence[AnomalyLifecycleRecord | Dict[str, Any]],
        truth_count: int,
        total_polls: int = 0,
        *,
        execution_success: bool = True,
        l2_mode_active: bool = False,
    ) -> Dict[str, Any]:
        manual_stats = self._mode_stats(records_manual, truth_count, total_polls)
        closed_stats = self._mode_stats(records_closed, truth_count, total_polls)

        e_h = manual_stats["efficiency_rate"]
        e_a = closed_stats["efficiency_rate"]
        if manual_stats["truth_count"] <= 0 or e_h is None or e_h <= 0.0 or e_a is None:
            g_k = None
            eff_status = "pending_review"
        else:
            g_k = finite_number((e_a - e_h) / e_h * 100.0)
            eff_status = "ok" if g_k is not None else "pending_review"

        c_h = finite_number(manual_makespan)
        c_a = finite_number(closed_loop_makespan)
        if c_h is None or c_a is None or c_h <= 0.0 or c_a < 0.0:
            r1_k = None
            r1_status = "pending_review"
        else:
            r1_k = optimization_rate(c_h, c_a)
            r1_status = "ok" if r1_k is not None else "pending_review"

        # Software wall-clock overhead sensitivity: 1s / 10s / 60s -> sim minutes (1 sim unit = 1 min)
        sensitivity = []
        n_closed_events = closed_stats["applied_command_count"]
        for overhead_s in SENSITIVITY_OVERHEAD_SECONDS:
            delay_sim = overhead_s / 60.0
            # Conservative upper bound: sequential impact on C_max
            adj_c_a = None if c_a is None else finite_number(c_a + n_closed_events * delay_sim)
            adj_r1 = (
                optimization_rate(c_h, adj_c_a)
                if c_h is not None and c_h > 0.0
                else None
            )
            sensitivity.append(
                {
                    "overhead_seconds": overhead_s,
                    "delay_sim_units": round(delay_sim, 6),
                    "assumption": "1_sim_unit_equals_1_minute",
                    "r1_makespan_reduction_pct": adj_r1,
                }
            )

        return assert_finite_values(
            {
                "dataset_id": dataset_id,
                "truth_count": manual_stats["truth_count"],
                "manual_makespan": c_h,
                "closed_loop_makespan": c_a,
                "g_k": g_k,
                "r1_k": r1_k,
                "efficiency_status": eff_status,
                "response_metric_1_status": r1_status,
                "execution_success": execution_success is True,
                "l2_mode_active": l2_mode_active is True,
                "status": (
                    "ok"
                    if execution_success is True and l2_mode_active is True
                    and eff_status == r1_status == "ok"
                    and not manual_stats["invalid_numeric_fields"]
                    and not closed_stats["invalid_numeric_fields"]
                    else "pending_review"
                ),
                "manual": manual_stats,
                "closed_loop": closed_stats,
                "sensitivity_1s_10s_60s": sensitivity,
            },
            f"dataset_pair[{dataset_id}]",
        )

    def aggregate_macro(
        self,
        dataset_metrics: Sequence[Dict[str, Any]],
        expected_dataset_count: Optional[int] = None,
        expected_dataset_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Aggregate strictly by equal-weight Macro mean across datasets (no Pooled/Micro)."""
        invalid_fields: List[str] = []
        metrics = sanitize_non_finite_values(list(dataset_metrics or []), invalid_fields)
        expected_ids = None if expected_dataset_ids is None else list(expected_dataset_ids)
        expected = (
            len(expected_ids) if expected_ids is not None else len(metrics)
        ) if expected_dataset_count is None else int(expected_dataset_count)
        reasons = []
        if expected <= 0:
            reasons.append("no_expected_datasets")
        if len(metrics) != expected:
            reasons.append("dataset_count_mismatch")
        actual_ids = [item.get("dataset_id") for item in metrics]
        if any(not dataset_id for dataset_id in actual_ids) or len(set(actual_ids)) != len(actual_ids):
            reasons.append("missing_or_duplicate_dataset_ids")
        if expected_ids is not None:
            if (
                len(expected_ids) != expected or len(set(expected_ids)) != expected
                or len(set(actual_ids)) != expected or set(actual_ids) != set(expected_ids)
            ):
                reasons.append("dataset_ids_mismatch")
        if any(item.get("execution_success") is not True for item in metrics):
            reasons.append("incomplete_execution")
        if any(item.get("l2_mode_active") is not True for item in metrics):
            reasons.append("non_l2_dataset")
        if any(item.get("status", "ok") != "ok" for item in metrics):
            reasons.append("incomplete_dataset")
        if invalid_fields or any(
            (item.get("manual") or {}).get("invalid_numeric_fields")
            or (item.get("closed_loop") or {}).get("invalid_numeric_fields")
            for item in metrics
        ):
            reasons.append("invalid_numeric_fields")
        coverage_complete = not reasons

        def _summarize(field_name: str, status_name: str) -> Dict[str, Any]:
            values = [
                parsed
                for item in metrics
                if item.get(status_name, "ok") == "ok"
                and (parsed := finite_number(item.get(field_name))) is not None
            ]
            mean = finite_number(math.fsum(value / len(values) for value in values)) if values else None
            complete = coverage_complete and len(values) == expected and mean is not None
            return {
                "value": mean if complete else None,
                "median": finite_number(statistics.median(values)) if complete else None,
                "min": min(values) if complete else None,
                "max": max(values) if complete else None,
                "valid_count": len(values),
                "status": "ok" if complete else "pending_review",
                "exploratory": (
                    None if complete else {
                        "status": "exploratory_incomplete",
                        "value": mean,
                        "valid_count": len(values),
                    }
                ),
            }

        g_macro = _summarize("g_k", "efficiency_status")
        r1_macro = _summarize("r1_k", "response_metric_1_status")
        any_pending = any(
            block["status"] == "pending_review" for block in (g_macro, r1_macro)
        )
        if any_pending:
            reasons.append("incomplete_metrics")
        eff_met = not any_pending and g_macro["value"] > self.efficiency_improvement_target
        r1_met = not any_pending and r1_macro["value"] > self.response_time_reduction_target

        # Macro sensitivity table across 1s / 10s / 60s
        sensitivity_macro = []
        for idx, overhead_s in enumerate(SENSITIVITY_OVERHEAD_SECONDS):
            r1_vals = []
            for item in metrics:
                sens = item.get("sensitivity_1s_10s_60s") or []
                if idx < len(sens):
                    if sens[idx].get("r1_makespan_reduction_pct") is not None:
                        r1_vals.append(float(sens[idx]["r1_makespan_reduction_pct"]))
            sensitivity_macro.append(
                {
                    "overhead_seconds": overhead_s,
                    "delay_sim_units": round(overhead_s / 60.0, 6),
                    "assumption": "1_sim_unit_equals_1_minute",
                    "r1_macro_pct": (
                        finite_number(math.fsum(value / len(r1_vals) for value in r1_vals))
                        if not any_pending and len(r1_vals) == expected else None
                    ),
                }
            )

        return assert_finite_values(
            {
                "aggregation_mode": "macro",
                "dataset_count": len(metrics),
                "expected_dataset_count": expected,
                "expected_dataset_ids": expected_ids,
                "status": "pending_review" if any_pending else "ok",
                "pending_review_reasons": reasons,
                "targets": {
                    "response_time_reduction_target": self.response_time_reduction_target,
                    "efficiency_improvement_target": self.efficiency_improvement_target,
                },
                "efficiency_improvement_macro": g_macro,
                "efficiency_target_met": eff_met,
                "response_metric_1_makespan_macro": r1_macro,
                "response_metric_1_target_met": r1_met,
                "target_met": eff_met and r1_met,
                "overall_target_met": eff_met and r1_met,
                "sensitivity_1s_10s_60s_macro": sensitivity_macro,
                "per_dataset": metrics,
            },
            "DualMetricEvaluator.aggregate_macro",
        )


def serialize_records_json(
    records: Sequence[AnomalyLifecycleRecord | Dict[str, Any]],
) -> str:
    payload = [
        rec.to_dict() if isinstance(rec, AnomalyLifecycleRecord) else assert_finite_values(dict(rec))
        for rec in (records or [])
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)


def serialize_records_csv(
    records: Sequence[AnomalyLifecycleRecord | Dict[str, Any]],
) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(LEDGER_FIELDS), extrasaction="ignore")
    writer.writeheader()
    for rec in records or []:
        row = rec.to_dict() if isinstance(rec, AnomalyLifecycleRecord) else dict(rec)
        assert_finite_values(row, "serialize_records_csv")
        formatted: Dict[str, Any] = {}
        for field_name in LEDGER_FIELDS:
            val = row.get(field_name)
            if isinstance(val, (dict, list)):
                formatted[field_name] = json.dumps(val, ensure_ascii=False, allow_nan=False)
            else:
                formatted[field_name] = val
        writer.writerow(formatted)
    return buf.getvalue()


def export_records_json(
    records: Sequence[AnomalyLifecycleRecord | Dict[str, Any]],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_records_json(records), encoding="utf-8")
    return path


def export_records_csv(
    records: Sequence[AnomalyLifecycleRecord | Dict[str, Any]],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_records_csv(records), encoding="utf-8-sig")
    return path
