"""Frozen management-efficiency runner from feat/scheduling-from-1c66547.

The management-efficiency API uses this module so its manual Greedy and
closed-loop HLS execution remain isolated from the newer shared monitor and
model-test implementations on master.
"""

from __future__ import annotations

import copy
import logging
import math
import random
import threading
import time
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from simulator.anomaly import (
    DEFAULT_DISPOSAL_BY_ANOMALY,
    MACHINE_ANOMALY_DEFAULT_DURATIONS,
    MachineAnomalyType,
    normalize_machine_anomaly_disposal,
    validate_machine_anomaly_duration,
)
from simulator.anomaly_tracking import (
    DEFAULT_EFFICIENCY_IMPROVEMENT_TARGET,
    DEFAULT_KPI_DEBOUNCE_STEPS,
    DEFAULT_MAKESPAN_OPTIMIZATION_TARGET,
    DEFAULT_MISS_DETECTION_DELAY,
    DEFAULT_RESPONSE_TIME_REDUCTION_TARGET,
    AnomalyEvalTrack,
    AnomalyLifecycleRecord,
    DualMetricEvaluator,
    assert_finite_values,
    finite_number,
    optimization_rate,
    sanitize_non_finite_values,
)
from simulator.config import load_simulator_config
from simulator.event import (
    AnomalyDetectedEvent,
    ClosedLoopCommandApplyEvent,
    MachineAnomalyEvent,
    MachinePhysicalAnomalyEvent,
    MachineRecoveryEvent,
    OrderInsertEvent,
)
from simulator.human_control import (
    ManualControlWorkflow,
    default_manual_control_config,
    validate_manual_control_config,
)
from simulator.simulator import Simulator

logger = logging.getLogger(__name__)


SCHEDULER_METHODS = ("Greedy", "DRL", "LNS", "HLS", "IAC")
DEFAULT_BRANDIMARTE_INSTANCES = (
    "AMJS.T2.001",
    "AMJS.T2.002",
    "AMJS.T2.003",
    "AMJS.T2.004",
    "AMJS.T2.005",
    "AMJS.T2.006",
    "AMJS.T2.007",
    "AMJS.T2.008",
    "AMJS.T2.009",
    "AMJS.T2.010",
)
CLOSED_LOOP_METHOD_FIELDS = (
    "initial_scheduling_method",
    "order_anomaly_method",
    "equipment_anomaly_method",
)
RESCHEDULING_METHOD_FIELDS = (
    "manual_job_insertion_method",
    "auto_job_insertion_method",
    "job_cancellation_method",
    "order_cancellation_method",
    "equipment_long_failure_method",
)
MAX_SIMULATION_EVENTS = 30000
MANAGEMENT_DETECTION_TIMEOUT_SECONDS = 30.0
MANAGEMENT_HLS_TIME_BUDGET_SECONDS = 5
MANAGEMENT_HLS_FIXED_SEED = 42
MANAGEMENT_HLS_FIXED_ITERATIONS = 1000
TEST_MODES = (
    "event_driven",
    "cached_anomaly_replay",
)


def default_comparison_config(default_dataset_id=None):
    dataset_ids = (
        [default_dataset_id]
        if default_dataset_id
        else list(DEFAULT_BRANDIMARTE_INSTANCES)
    )
    return {
        "dataset_id": dataset_ids[0] if dataset_ids else None,
        "dataset_ids": dataset_ids,
        "seed": 42,
        "anomaly_seed": 42,
        "max_simulation_time": 5000,
        "test_mode": "event_driven",
        "initial_schedule_strategy": "merged",
        "scenario": {
            "order_anomaly": {
                "insert_enabled": True,
            },
            "equipment_anomaly": {
                "enabled": True,
                "use_detection_model_results_for_equipment_anomaly": True,
                "prediction_interval": 5,
                "miss_detection_delay": DEFAULT_MISS_DETECTION_DELAY,
                "kpi_debounce_steps": dict(DEFAULT_KPI_DEBOUNCE_STEPS),
            },
            "material_anomaly": {
                "automatic_handling": True,
            },
        },
        "miss_detection_delay": DEFAULT_MISS_DETECTION_DELAY,
        "kpi_debounce_steps": dict(DEFAULT_KPI_DEBOUNCE_STEPS),
        "makespan_optimization_target": DEFAULT_MAKESPAN_OPTIMIZATION_TARGET,
        "response_time_reduction_target": DEFAULT_RESPONSE_TIME_REDUCTION_TARGET,
        "efficiency_improvement_target": DEFAULT_EFFICIENCY_IMPROVEMENT_TARGET,
        "ignored_config_fields": [],
        "random_anomaly": {
            "order_event_count_min": 1,
            "order_event_count_max": 3,
            "jobs_per_order_min": 1,
            "jobs_per_order_max": 5,
        },
        "manual_control": default_manual_control_config(),
        "closed_loop": {
            "initial_scheduling_method": "HLS",
            "order_anomaly_method": "HLS",
            "equipment_anomaly_method": "HLS",
        },
        "method_options": {
            "HLS": {
                "seed": MANAGEMENT_HLS_FIXED_SEED,
                "total_time_seconds": MANAGEMENT_HLS_TIME_BUDGET_SECONDS,
                "search_mode": 0.75,
                "random_strategy": 0.3,
                "max_repeat_count": 100000,
                "max_iter_count": MANAGEMENT_HLS_FIXED_ITERATIONS,
                "population_size": 96,
                "tabu_length": 60,
                "deterministic_mode": True,
            },
            "LNS": {
                "seed": 42,
                "timeout": 30,
                "num_samples": 1,
                "max_iters": 5000,
            },
        },
    }


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if str(value).strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if str(value).strip().lower() in {"0", "false", "no", "off"}:
        return False
    raise ValueError("value must be a boolean.")


def _as_positive_number(value, label):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if parsed < 0:
        raise ValueError(f"{label} must be non-negative.")
    return parsed


def _as_positive_integer(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive integer.") from exc
    if parsed < 1:
        raise ValueError(f"{label} must be a positive integer.")
    return parsed


def _management_hls_iterations(config):
    management = (
        config.get("management_efficiency", {})
        if isinstance(config, dict)
        else {}
    )
    if not isinstance(management, dict):
        management = {}
    return _as_positive_integer(
        management.get(
            "hls_max_iterations",
            MANAGEMENT_HLS_FIXED_ITERATIONS,
        ),
        "management_efficiency.hls_max_iterations",
    )


def _as_method(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")
    normalized = value.strip()
    if normalized not in SCHEDULER_METHODS:
        raise ValueError(
            f"{label} must be one of: {', '.join(SCHEDULER_METHODS)}."
        )
    return normalized


def validate_comparison_config(config, hls_iterations=None):
    if not isinstance(config, dict):
        raise ValueError("comparison config must be an object.")

    dataset_id = config.get("dataset_id")
    if dataset_id is not None and (
        not isinstance(dataset_id, str) or not dataset_id
    ):
        raise ValueError("dataset_id must be a non-empty string or null.")
    dataset_ids = config.get("dataset_ids")
    if dataset_ids is not None:
        if not isinstance(dataset_ids, list):
            raise ValueError("dataset_ids must be a non-empty list.")
        if not dataset_ids and dataset_id:
            raise ValueError("dataset_ids must be a non-empty list.")
        normalized_dataset_ids = []
        for index, value in enumerate(dataset_ids):
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"dataset_ids[{index}] must be a non-empty string."
                )
            if value not in normalized_dataset_ids:
                normalized_dataset_ids.append(value)
        dataset_ids = normalized_dataset_ids
    elif dataset_id:
        dataset_ids = [dataset_id]
    else:
        dataset_ids = []
    seed = config.get("seed", 42)
    if isinstance(seed, bool):
        raise ValueError("seed must be an integer.")
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed must be an integer.") from exc
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    test_mode = str(
        config.get("test_mode", "event_driven")
    ).strip().lower()
    if test_mode not in TEST_MODES:
        raise ValueError(
            "test_mode must be one of: "
            + ", ".join(TEST_MODES)
            + "."
        )
    anomaly_seed = config.get("anomaly_seed", 42)
    if isinstance(anomaly_seed, bool):
        raise ValueError("anomaly_seed must be an integer.")
    try:
        anomaly_seed = int(anomaly_seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("anomaly_seed must be an integer.") from exc
    if anomaly_seed < 0:
        raise ValueError("anomaly_seed must be non-negative.")
    # The comparison uses one merged four-process scheduling problem.
    initial_schedule_strategy = "merged"

    scenario = config.get("scenario")
    if not isinstance(scenario, dict):
        raise ValueError("scenario must be an object.")

    order_anomaly = scenario.get("order_anomaly", {})
    equipment_anomaly = scenario.get("equipment_anomaly", {})
    material_anomaly = scenario.get("material_anomaly", {})
    if not isinstance(order_anomaly, dict):
        raise ValueError("scenario.order_anomaly must be an object.")
    if not isinstance(equipment_anomaly, dict):
        raise ValueError("scenario.equipment_anomaly must be an object.")
    if not isinstance(material_anomaly, dict):
        raise ValueError("scenario.material_anomaly must be an object.")

    order_anomaly.setdefault("insert_enabled", True)
    order_anomaly["insert_enabled"] = _as_bool(
        order_anomaly["insert_enabled"]
    )
    order_anomaly = {
        "insert_enabled": order_anomaly["insert_enabled"],
    }

    equipment_anomaly.setdefault("enabled", True)
    equipment_anomaly.setdefault(
        "use_detection_model_results_for_equipment_anomaly",
        True,
    )
    equipment_anomaly.setdefault("prediction_interval", 5)
    raw_miss_delay = equipment_anomaly.get(
        "miss_detection_delay",
        config.get("miss_detection_delay", DEFAULT_MISS_DETECTION_DELAY),
    )
    miss_detection_delay = _as_positive_number(
        raw_miss_delay,
        "equipment_anomaly.miss_detection_delay",
    )
    if not math.isfinite(miss_detection_delay):
        raise ValueError("equipment_anomaly.miss_detection_delay must be finite.")
    raw_debounce = equipment_anomaly.get(
        "kpi_debounce_steps",
        config.get("kpi_debounce_steps", DEFAULT_KPI_DEBOUNCE_STEPS),
    )
    if not isinstance(raw_debounce, dict):
        raise ValueError("kpi_debounce_steps must be an object.")
    kpi_debounce_steps = {}
    for proc_id, default_step in DEFAULT_KPI_DEBOUNCE_STEPS.items():
        raw_val = raw_debounce.get(proc_id, raw_debounce.get(str(proc_id), default_step))
        step_val = int(raw_val)
        if step_val < 1:
            raise ValueError(f"kpi_debounce_steps[{proc_id}] must be >= 1.")
        kpi_debounce_steps[str(proc_id)] = step_val
    equipment_anomaly["miss_detection_delay"] = miss_detection_delay
    equipment_anomaly["kpi_debounce_steps"] = dict(kpi_debounce_steps)
    ignored_config_fields = []
    for legacy_key in (
        "reoptimization_cooldown",
        "reoptimize_on_recovery",
        "replenishment_target_factor",
        "anomaly_types",
    ):
        if legacy_key in config:
            ignored_config_fields.append(legacy_key)
        if legacy_key in scenario:
            ignored_config_fields.append(f"scenario.{legacy_key}")
        if legacy_key in equipment_anomaly:
            ignored_config_fields.append(f"scenario.equipment_anomaly.{legacy_key}")
        if legacy_key in material_anomaly:
            ignored_config_fields.append(f"scenario.material_anomaly.{legacy_key}")
    if "enabled" in material_anomaly:
        ignored_config_fields.append("scenario.material_anomaly.enabled")
    if ignored_config_fields:
        ignored_config_fields = sorted(set(ignored_config_fields))
        logger.warning(
            "Ignoring unsupported legacy management-efficiency config fields: %s",
            ", ".join(ignored_config_fields),
        )
    equipment_anomaly["enabled"] = _as_bool(
        equipment_anomaly["enabled"]
    )
    equipment_anomaly[
        "use_detection_model_results_for_equipment_anomaly"
    ] = _as_bool(
        equipment_anomaly[
            "use_detection_model_results_for_equipment_anomaly"
        ]
    )
    equipment_anomaly[
        "use_detection_model_results_for_equipment_anomaly"
    ] = True
    equipment_anomaly["prediction_interval"] = int(
        equipment_anomaly["prediction_interval"]
    )
    if equipment_anomaly["prediction_interval"] < 1:
        raise ValueError(
            "equipment_anomaly.prediction_interval must be positive."
        )

    material_anomaly.setdefault("automatic_handling", True)
    material_anomaly["automatic_handling"] = _as_bool(
        material_anomaly["automatic_handling"]
    )
    material_anomaly["automatic_handling"] = True

    random_anomaly = config.get("random_anomaly", {})
    if not isinstance(random_anomaly, dict):
        raise ValueError("random_anomaly must be an object.")
    random_anomaly.setdefault("order_event_count_min", 1)
    random_anomaly.setdefault("order_event_count_max", 3)
    random_anomaly.setdefault("jobs_per_order_min", 1)
    random_anomaly.setdefault("jobs_per_order_max", 5)
    allowed_random_fields = {
        "order_event_count_min",
        "order_event_count_max",
        "jobs_per_order_min",
        "jobs_per_order_max",
    }
    for key in allowed_random_fields:
        if key not in random_anomaly:
            continue
        try:
            random_anomaly[key] = int(random_anomaly[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"random_anomaly.{key} must be an integer."
            ) from exc
    if not (
        1
        <= random_anomaly["order_event_count_min"]
        <= random_anomaly["order_event_count_max"]
    ):
        raise ValueError(
            "random_anomaly order_event_count_min/max must be positive "
            "and ordered."
        )
    if not (
        1
        <= random_anomaly["jobs_per_order_min"]
        <= random_anomaly["jobs_per_order_max"]
    ):
        raise ValueError(
            "random_anomaly jobs_per_order_min/max must be positive and ordered."
        )
    random_anomaly = {
        key: random_anomaly[key]
        for key in allowed_random_fields
    }

    closed_loop = config.get("closed_loop", {})
    if not isinstance(closed_loop, dict):
        raise ValueError("closed_loop must be an object.")
    for field in CLOSED_LOOP_METHOD_FIELDS:
        closed_loop[field] = _as_method(
            closed_loop.get(field, "HLS"),
            f"closed_loop.{field}",
        )
    closed_loop = {
        field: closed_loop[field]
        for field in CLOSED_LOOP_METHOD_FIELDS
    }

    method_options = config.get("method_options", {})
    if not isinstance(method_options, dict):
        raise ValueError("method_options must be an object.")
    for method_name in ("HLS", "LNS"):
        options = method_options.get(method_name, {})
        if not isinstance(options, dict):
            raise ValueError(
                f"method_options.{method_name} must be an object."
            )
        method_options[method_name] = dict(options)
    resolved_hls_iterations = _as_positive_integer(
        (
            MANAGEMENT_HLS_FIXED_ITERATIONS
            if hls_iterations is None
            else hls_iterations
        ),
        "management_efficiency.hls_max_iterations",
    )
    method_options["HLS"].update(
        {
            "seed": MANAGEMENT_HLS_FIXED_SEED,
            "max_iter_count": resolved_hls_iterations,
            "deterministic_mode": True,
        }
    )
    hls_time = _as_positive_number(
        method_options["HLS"].get(
            "total_time_seconds",
            MANAGEMENT_HLS_TIME_BUDGET_SECONDS,
        ),
        "method_options.HLS.total_time_seconds",
    )
    lns_time = _as_positive_number(
        method_options["LNS"].get("timeout", 30),
        "method_options.LNS.timeout",
    )
    if hls_time <= 0 or lns_time <= 0:
        raise ValueError("HLS and LNS time budgets must be positive.")

    manual_control = validate_manual_control_config(
        config.get("manual_control")
    )

    makespan_target = _as_positive_number(
        config.get(
            "makespan_optimization_target",
            DEFAULT_MAKESPAN_OPTIMIZATION_TARGET,
        ),
        "makespan_optimization_target",
    )
    response_target = _as_positive_number(
        config.get(
            "response_time_reduction_target",
            DEFAULT_RESPONSE_TIME_REDUCTION_TARGET,
        ),
        "response_time_reduction_target",
    )
    efficiency_target = _as_positive_number(
        config.get(
            "efficiency_improvement_target",
            DEFAULT_EFFICIENCY_IMPROVEMENT_TARGET,
        ),
        "efficiency_improvement_target",
    )
    config.update(
        {
            "seed": seed,
            "test_mode": test_mode,
            "anomaly_seed": anomaly_seed,
            "dataset_ids": dataset_ids,
            "initial_schedule_strategy": initial_schedule_strategy,
            "miss_detection_delay": miss_detection_delay,
            "kpi_debounce_steps": dict(kpi_debounce_steps),
            "makespan_optimization_target": makespan_target,
            "response_time_reduction_target": response_target,
            "efficiency_improvement_target": efficiency_target,
            "ignored_config_fields": ignored_config_fields,
            "manual_control": manual_control,
            "scenario": {
                "order_anomaly": order_anomaly,
                "equipment_anomaly": equipment_anomaly,
                "material_anomaly": material_anomaly,
            },
            "random_anomaly": random_anomaly,
            "closed_loop": closed_loop,
            "method_options": method_options,
        }
    )
    return config


def _is_valid_completed_comparison(result):
    """Accept complete pairs, including legacy results with job totals."""
    if not isinstance(result, dict) or result.get("success") is not True:
        return False
    for name in ("manual", "closed_loop"):
        mode = result.get(name)
        if not isinstance(mode, dict) or not mode:
            return False
        if "completed" in mode and mode["completed"] is not True:
            return False
        if "termination_reason" in mode and mode["termination_reason"] != "completed":
            return False
        if "incomplete_count" in mode and mode["incomplete_count"] != 0:
            return False
        if mode.get("incomplete_operations") or mode.get("pending_manual_order_jobs"):
            return False
        if all(key in mode for key in ("finished_jobs", "total_jobs", "canceled_jobs")):
            try:
                if mode["finished_jobs"] + mode["canceled_jobs"] < mode["total_jobs"]:
                    return False
            except TypeError:
                return False
    return True


def _incomplete_mode_error(result):
    preview = ", ".join(
        f"{item['job_id']}-{item['operation_id']}({item['status']})"
        for item in result.get("incomplete_operations", [])[:12]
    )
    return (
        "Simulation did not complete: "
        f"termination_reason={result.get('termination_reason')}, "
        f"incomplete_count={result.get('incomplete_count', 0)}, "
        f"operations={preview}, "
        f"pending_manual_order_jobs={result.get('pending_manual_order_jobs', [])}."
    )


def aggregate_comparison_results(
    results, expected_dataset_count=None, expected_dataset_ids=None,
    comparison_config=None,
):
    safe_results = []
    for result in results or []:
        invalid_fields = []
        result = sanitize_non_finite_values(result, invalid_fields)
        if invalid_fields:
            result["invalid_numeric_fields"] = list(result.get("invalid_numeric_fields") or []) + invalid_fields
        safe_results.append(result)
    results = safe_results
    first = {
        **next((result for result in results if isinstance(result, dict)), {}),
        **(comparison_config or {}),
    }
    expected = (
        len(expected_dataset_ids) if expected_dataset_ids is not None else len(results)
    ) if expected_dataset_count is None else expected_dataset_count
    response_target = first.get(
        "response_time_reduction_target", DEFAULT_RESPONSE_TIME_REDUCTION_TARGET
    )
    efficiency_target = first.get(
        "efficiency_improvement_target", DEFAULT_EFFICIENCY_IMPROVEMENT_TARGET
    )
    evaluator = DualMetricEvaluator(
        response_time_reduction_target=response_target,
        efficiency_improvement_target=efficiency_target,
    )
    dataset_metrics = []
    for result in results:
        manual = result.get("manual") if isinstance(result.get("manual"), dict) else {}
        closed = result.get("closed_loop") if isinstance(result.get("closed_loop"), dict) else {}
        track = result.get("eval_track_summary") or {}
        stored = result.get("dual_metrics") or {}
        ledger = result.get("anomaly_ledger") or []

        def records_for(mode, group):
            records = mode.get("anomaly_records")
            return records if isinstance(records, list) else [
                record for record in ledger if record.get("group") == group
            ]

        records_h = records_for(manual, "manual")
        records_a = records_for(closed, "closed_loop")
        truth_count = track.get("truth_count", stored.get("truth_count"))
        if truth_count is None:
            truth_count = sum(
                record.get("category", "equipment_anomaly") == "equipment_anomaly"
                and record.get("outcome") in {"tp", "fn"}
                for record in records_h
            )
        pair = evaluator.evaluate_dataset_pair(
            str(result.get("dataset_id") or ""),
            manual.get("makespan"), closed.get("makespan"),
            records_h, records_a, truth_count,
            total_polls=track.get("total_polls_ai", 0),
            execution_success=_is_valid_completed_comparison(result),
            l2_mode_active=track.get("l2_mode_active") is True,
        )
        invalid_raw = [
            f"{name}.{key}"
            for name, mode in (("manual", manual), ("closed_loop", closed))
            for key in ("makespan", "energy", "penalty")
            if finite_number(mode.get(key)) is None
        ]
        if invalid_raw or result.get("invalid_numeric_fields"):
            pair["invalid_raw_fields"] = invalid_raw
            pair["status"] = "pending_review"
        dataset_metrics.append(pair)
    dual_metrics = evaluator.aggregate_macro(
        dataset_metrics, expected_dataset_count=expected,
        expected_dataset_ids=expected_dataset_ids,
    )
    successful = [
        result for result in results
        if _is_valid_completed_comparison(result)
    ]
    if not successful:
        return {
            "success": False,
            "status": "pending_review",
            "overall_target_met": False,
            "target_met": False,
            "expected_dataset_count": dual_metrics["expected_dataset_count"],
            "expected_dataset_ids": dual_metrics["expected_dataset_ids"],
            "manual": {},
            "closed_loop": {},
            "comparison": {},
            "dual_metrics": dual_metrics,
            "anomaly_ledger": [
                rec for res in results for rec in (res.get("anomaly_ledger") or [])
            ],
        }

    def average(results_for_mode, key):
        values = [
            value
            for result in results_for_mode
            if (value := finite_number(result.get(key))) is not None
        ]
        return finite_number(math.fsum(value / len(values) for value in values)) if values else (
            None if key in {"makespan", "energy", "penalty"} else 0.0
        )

    def summed(results_for_mode, key):
        return sum(int(result.get(key, 0)) for result in results_for_mode)

    manual_results = [result["manual"] for result in successful]
    closed_results = [result["closed_loop"] for result in successful]

    def aggregate_mode(mode_results):
        return {
            "mode": mode_results[0].get("mode"),
            "dataset_count": len(mode_results),
            "makespan": average(mode_results, "makespan"),
            "energy": average(mode_results, "energy"),
            "penalty": average(mode_results, "penalty"),
            "finished_jobs": summed(mode_results, "finished_jobs"),
            "total_jobs": summed(mode_results, "total_jobs"),
            "canceled_jobs": summed(mode_results, "canceled_jobs"),
            "reoptimization_count": summed(
                mode_results,
                "reoptimization_count",
            ),
            "reoptimization_methods": [
                method
                for mode_result in mode_results
                for method in mode_result.get(
                    "reoptimization_methods",
                    [],
                )
            ],
            "initial_scheduling_method": mode_results[0].get(
                "initial_scheduling_method"
            ),
            "initial_schedule_strategy": mode_results[0].get(
                "initial_schedule_strategy"
            ),
            "initial_scheduling_process_ids": mode_results[0].get(
                "initial_scheduling_process_ids",
                [],
            ),
            "initial_scheduling_runtime_seconds": average(
                mode_results,
                "initial_scheduling_runtime_seconds",
            ),
            "runtime_seconds": average(
                mode_results,
                "runtime_seconds",
            ),
            "order_insert_count": summed(
                mode_results,
                "order_insert_count",
            ),
            "order_cancel_count": summed(
                mode_results,
                "order_cancel_count",
            ),
            "machine_anomaly_count": summed(
                mode_results,
                "machine_anomaly_count",
            ),
            "machine_recovery_count": summed(
                mode_results,
                "machine_recovery_count",
            ),
            "equipment_model_check_count": sum(
                (
                    int(result["equipment_model_check_count"])
                    if result.get("equipment_model_check_count") is not None
                    else len(result.get("equipment_model_checks", []))
                )
                for result in mode_results
            ),
            "equipment_model_alarm_count": sum(
                (
                    int(result["equipment_model_alarm_count"])
                    if result.get("equipment_model_alarm_count") is not None
                    else sum(
                        int(check.get("alarm_count", 0))
                        for check in result.get("equipment_model_checks", [])
                    )
                )
                for result in mode_results
            ),
            "material_replenishment_count": summed(
                mode_results,
                "material_replenishment_count",
            ),
            "material_recovery_count": summed(
                mode_results,
                "material_recovery_count",
            ),
        }

    manual_summary = aggregate_mode(manual_results)
    workflow_entries = [
        res.get("manual_workflow")
        for res in manual_results
        if isinstance(res.get("manual_workflow"), dict)
    ]
    if workflow_entries:
        delays = [
            float(entry["avg_decision_delay"])
            for entry in workflow_entries
            if int(entry.get("episode_count", 0)) > 0
        ]
        waits = [
            float(entry["avg_queue_wait"])
            for entry in workflow_entries
            if int(entry.get("episode_count", 0)) > 0
        ]
        manual_summary["manual_workflow"] = {
            "enabled": any(bool(entry.get("enabled")) for entry in workflow_entries),
            "planner_count": workflow_entries[0].get("planner_count", 1),
            "stage_coordinator_count": workflow_entries[0].get(
                "stage_coordinator_count", 1
            ),
            "phase_durations": dict(workflow_entries[0].get("phase_durations", {})),
            "episode_count": sum(
                int(entry.get("episode_count", 0)) for entry in workflow_entries
            ),
            "obsolete_count": sum(
                int(entry.get("obsolete_count", 0)) for entry in workflow_entries
            ),
            "merged_count": sum(
                int(entry.get("merged_count", 0)) for entry in workflow_entries
            ),
            "avg_decision_delay": (
                round(sum(delays) / len(delays), 3) if delays else 0.0
            ),
            "avg_queue_wait": (
                round(sum(waits) / len(waits), 3) if waits else 0.0
            ),
        }
    closed_summary = aggregate_mode(closed_results)
    baseline_manual_makespans = [
        value
        for result in successful
        if (value := finite_number((result.get("baseline") or {}).get("manual_makespan"))) is not None
    ]
    baseline_closed_makespans = [
        value
        for result in successful
        if (value := finite_number((result.get("baseline") or {}).get("closed_loop_makespan"))) is not None
    ]
    anomaly_horizons = [
        value
        for result in successful
        if (value := finite_number(result.get("anomaly_horizon"))) is not None
    ]
    anomaly_plans = [
        {
            "dataset_id": result.get("dataset_id"),
            "anomaly_horizon": result.get("anomaly_horizon"),
            "events": result.get("anomaly_plan", []),
        }
        for result in successful
    ]

    def macro_opt_rate(key):
        values = [
            value
            for result in successful
            if (value := optimization_rate(
                result["manual"].get(key), result["closed_loop"].get(key)
            )) is not None
        ]
        complete = (
            len(values) == expected and expected > 0
            and dual_metrics["status"] == "ok"
        )
        return finite_number(math.fsum(value / len(values) for value in values)) if complete else None

    makespan_opt_rate = dual_metrics["response_metric_1_makespan_macro"]["value"]
    energy_opt_rate = macro_opt_rate("energy")
    penalty_opt_rate = macro_opt_rate("penalty")
    comparison = {
        "makespan_change_percent": None if makespan_opt_rate is None else -makespan_opt_rate,
        "energy_change_percent": None if energy_opt_rate is None else -energy_opt_rate,
        "penalty_change_percent": None if penalty_opt_rate is None else -penalty_opt_rate,
        "makespan_optimization_rate": makespan_opt_rate,
        "energy_optimization_rate": energy_opt_rate,
        "penalty_optimization_rate": penalty_opt_rate,
        "makespan_optimization_target": response_target,
        "makespan_target_met": dual_metrics["response_metric_1_target_met"],
        "response_time_reduction_target": response_target,
        "efficiency_improvement_target": efficiency_target,
        "aggregation_mode": "macro",
    }
    comparison.update(
        {
            "finished_jobs_delta": sum(
                int(
                    result.get("comparison", {}).get(
                        "finished_jobs_delta",
                        0,
                    )
                )
                for result in successful
            ),
            "reoptimization_count_delta": sum(
                int(
                    result.get("comparison", {}).get(
                        "reoptimization_count_delta",
                        0,
                    )
                )
                for result in successful
            ),
            "runtime_delta_seconds": sum(
                float(
                    result.get("comparison", {}).get(
                        "runtime_delta_seconds",
                        0.0,
                    )
                )
                for result in successful
            ),
        }
    )
    summary = {
        "success": True,
        "status": dual_metrics["status"],
        "target_met": dual_metrics["target_met"],
        "overall_target_met": dual_metrics["overall_target_met"],
        "expected_dataset_count": dual_metrics["expected_dataset_count"],
        "expected_dataset_ids": dual_metrics["expected_dataset_ids"],
        "dataset_count": len(successful),
        "manual": manual_summary,
        "closed_loop": closed_summary,
        "comparison": comparison,
        "test_mode": successful[0].get(
            "test_mode",
            "event_driven",
        ),
        "anomaly_cache_summary": {
            "check_count": sum(
                int(
                    result.get("anomaly_cache_summary", {}).get(
                        "check_count",
                        0,
                    )
                )
                for result in successful
            ),
            "alarm_count": sum(
                int(
                    result.get("anomaly_cache_summary", {}).get(
                        "alarm_count",
                        0,
                    )
                )
                for result in successful
            ),
            "datasets": [
                result.get("anomaly_cache_summary", {})
                for result in successful
                if result.get("anomaly_cache_summary")
            ],
        },
        "anomaly_seed": successful[0].get("anomaly_seed"),
        "anomaly_horizon": (
            sum(anomaly_horizons) / len(anomaly_horizons)
            if anomaly_horizons
            else 0.0
        ),
        "baseline": {
            "manual_makespan": (
                sum(baseline_manual_makespans)
                / len(baseline_manual_makespans)
                if baseline_manual_makespans
                else 0.0
            ),
            "closed_loop_makespan": (
                sum(baseline_closed_makespans)
                / len(baseline_closed_makespans)
                if baseline_closed_makespans
                else 0.0
            ),
        },
        "anomaly_plans": anomaly_plans,
        "manual_control": successful[0].get("manual_control", {}),
        "closed_loop_config": successful[0].get(
            "closed_loop_config",
            {},
        ),
        "scenario": successful[0].get("scenario", {}),
        "miss_detection_delay": successful[0].get(
            "miss_detection_delay",
            DEFAULT_MISS_DETECTION_DELAY,
        ),
        "kpi_debounce_steps": dict(
            successful[0].get("kpi_debounce_steps", DEFAULT_KPI_DEBOUNCE_STEPS)
        ),
        "ignored_config_fields": sorted(
            {
                field
                for res in successful
                for field in (res.get("ignored_config_fields") or [])
            }
        ),
        "dual_metrics": dual_metrics,
        "anomaly_ledger": [
            rec
            for res in results
            for rec in (res.get("anomaly_ledger") or [])
        ],
    }
    invalid_fields = []
    summary = sanitize_non_finite_values(summary, invalid_fields)
    if invalid_fields:
        summary["invalid_numeric_fields"] = invalid_fields
        summary["status"] = summary["dual_metrics"]["status"] = "pending_review"
        summary["target_met"] = summary["overall_target_met"] = False
        for key in ("target_met", "overall_target_met", "efficiency_target_met",
                    "response_metric_1_target_met"):
            summary["dual_metrics"][key] = False
        summary["comparison"]["makespan_target_met"] = False
    return assert_finite_values(summary)


def _process_machine_range(simulator, process_id):
    definition = next(
        (
            process
            for process in getattr(
                simulator,
                "process_definitions",
                [],
            )
            if int(process["id"]) == int(process_id)
        ),
        None,
    )
    if definition is not None:
        return (
            int(definition["machine_offset"]),
            int(definition["machine_count"]),
        )
    if int(process_id) == 1:
        return 0, len(simulator.machines)
    raise ValueError(f"Unknown process_id: {process_id}.")


def _resolve_process_machine_id(
    raw_machine_id, machine_offset, machine_count, total_machine_count=None,
):
    """Validate a process-local integer ID before mapping it globally."""
    if isinstance(raw_machine_id, bool) or not isinstance(raw_machine_id, (int, str)):
        return None, None, "invalid_machine_id"
    try:
        local_id = int(raw_machine_id)
    except (TypeError, ValueError):
        return None, None, "invalid_machine_id"
    if not 0 <= local_id < machine_count:
        return local_id, None, "out_of_range_local_machine_id"
    machine_id = machine_offset + local_id
    if machine_id < 0 or (
        total_machine_count is not None and machine_id >= total_machine_count
    ):
        return local_id, None, "out_of_range_machine_id"
    return local_id, machine_id, None


def _job_state_progress(simulator):
    """Count each active Job once by wait, processing process, or finish."""
    definitions = sorted(
        getattr(simulator, "process_definitions", []),
        key=lambda process: int(process["id"]),
    )
    process_names = {
        int(definition["id"]): (
            definition.get("name") or f"工艺 {definition['id']}"
        )
        for definition in definitions
    }
    process_counts = {
        int(definition["id"]): 0
        for definition in definitions
    }
    waiting_jobs = 0
    completed_jobs = 0
    for job in simulator.jobs:
        if job.is_canceled:
            continue
        if all(task.status == "completed" for task in job.tasks):
            completed_jobs += 1
            continue
        processing_tasks = [
            task
            for task in job.tasks
            if task.status == "processing"
        ]
        if processing_tasks:
            process_id = int(
                getattr(processing_tasks[0], "stage_id", 1)
            )
            process_counts[process_id] = (
                process_counts.get(process_id, 0) + 1
            )
        else:
            waiting_jobs += 1
    return {
        "waiting_jobs": waiting_jobs,
        "process_jobs": [
            {
                "process_id": process_id,
                "process_name": process_names.get(
                    process_id,
                    f"工艺 {process_id}",
                ),
                "job_count": process_counts.get(process_id, 0),
            }
            for process_id in range(1, 5)
        ],
        "completed_jobs": completed_jobs,
    }


class ManagementEfficiencyRunner:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.hls_iterations = _management_hls_iterations(
            load_simulator_config(self.config_path)
        )
        self._detection_service_locks = {}
        self._detection_service_locks_guard = threading.Lock()

    def _service_lock(self, provider, process_id=None):
        base_url = str(
            getattr(provider, "base_url", f"process-{process_id}")
        )
        with self._detection_service_locks_guard:
            return self._detection_service_locks.setdefault(
                base_url,
                threading.Lock(),
            )

    def _detection_prediction(
        self,
        manager,
        process_id,
        detection_time,
        machine_count,
        include_truth=False,
        detector="ai",
    ):
        """Serialize requests to each process service and bound failures."""
        provider = manager.detection_data_for_process(process_id)
        normalized_detector = str(detector or "ai").strip().lower()
        service_lock = self._service_lock(provider, process_id=process_id)
        with service_lock:
            previous_timeout = getattr(provider, "timeout", None)
            try:
                previous_timeout = float(previous_timeout)
            except (TypeError, ValueError):
                previous_timeout = None
            if previous_timeout is not None:
                provider.timeout = max(
                    previous_timeout,
                    MANAGEMENT_DETECTION_TIMEOUT_SECONDS,
                )
            try:
                if not include_truth and normalized_detector == "ai":
                    # Preserve 2-positional-arg compatibility for existing mocks/tests.
                    prediction = provider.predict(
                        int(detection_time),
                        int(machine_count),
                    )
                else:
                    prediction = provider.predict(
                        int(detection_time),
                        machine_count=int(machine_count),
                        include_truth=bool(include_truth),
                        detector=normalized_detector,
                    )
            except Exception as exc:
                return {
                    "t": int(detection_time),
                    "predictions": [],
                    "management_model_error": str(exc),
                }, str(exc)
            finally:
                if previous_timeout is not None:
                    provider.timeout = previous_timeout
            return prediction, None

    def run(self, request, progress_callback=None):
        def report(stage, progress=None, **details):
            if isinstance(stage, dict):
                payload = dict(stage)
                stage = payload.pop("stage", "运行管控场景")
                progress = payload.pop("progress", 0)
                details.update(payload)
            if progress_callback is None:
                return
            try:
                progress_callback(
                    {
                        "stage": stage,
                        "progress": max(
                            0.0,
                            min(
                                99.9,
                                float(
                                    0 if progress is None else progress
                                ),
                            ),
                        ),
                        **details,
                    }
                )
            except Exception:
                pass

        config = validate_comparison_config(
            dict(request),
            hls_iterations=self.hls_iterations,
        )
        report("正在准备无异常基线", 2)
        manual_methods = {
            field: "Greedy"
            for field in (
                "initial_scheduling_method",
                *RESCHEDULING_METHOD_FIELDS,
            )
        }
        configured_closed_loop = {
            field: config["closed_loop"][field]
            for field in CLOSED_LOOP_METHOD_FIELDS
        }
        order_method = configured_closed_loop["order_anomaly_method"]
        equipment_method = configured_closed_loop[
            "equipment_anomaly_method"
        ]
        closed_methods = {
            "initial_scheduling_method": configured_closed_loop[
                "initial_scheduling_method"
            ],
            **{
                field: order_method
                for field in RESCHEDULING_METHOD_FIELDS
                if field != "equipment_long_failure_method"
            },
            "equipment_long_failure_method": equipment_method,
        }
        baseline_config = copy.deepcopy(config)
        baseline_config["scenario"]["order_anomaly"][
            "insert_enabled"
        ] = False
        baseline_config["scenario"]["equipment_anomaly"][
            "enabled"
        ] = False
        baseline = {}
        for mode, methods, progress_range, stage in (
            ("manual", manual_methods, (5, 20), "运行无异常人工管控基线"),
            ("closed_loop", closed_methods, (20, 40), "运行无异常闭环管控基线"),
        ):
            mode_result = self._run_mode(
                baseline_config,
                mode,
                methods,
                methods["equipment_long_failure_method"],
                include_schedule=False,
                progress_callback=report,
                progress_range=progress_range,
                progress_stage=stage,
            )
            baseline[mode] = mode_result
            baseline[f"{mode}_makespan"] = mode_result.get("makespan")
            if (
                mode_result.get("completed") is not True
                or mode_result.get("termination_reason") != "completed"
            ):
                return {
                    "success": False,
                    "error": f"baseline_{mode}: {_incomplete_mode_error(mode_result)}",
                    "termination_reason": mode_result.get("termination_reason"),
                    "baseline": baseline,
                    "manual": {},
                    "closed_loop": {},
                    "comparison": {},
                }
            report(f"{stage}完成", progress_range[1])
        baseline_manual = baseline["manual"]
        baseline_closed_loop = baseline["closed_loop"]
        completion_times = [
            float(result["makespan"])
            for result in (baseline_manual, baseline_closed_loop)
            if float(result["makespan"]) > 0
        ]
        anomaly_horizon = (
            min(completion_times)
            if completion_times
            else float(config["max_simulation_time"])
        )
        cached_anomaly_events = []
        anomaly_cache_summary = {}
        l2_meta = None
        l2_fallback_reason = None
        if config["test_mode"] == "cached_anomaly_replay":
            report("正在扫描并缓存设备异常事件", 42)
            (
                cached_anomaly_events,
                anomaly_cache_summary,
            ) = self._collect_cached_anomaly_events(
                config,
                anomaly_horizon,
            )
            order_only_config = copy.deepcopy(config)
            order_only_config["scenario"]["equipment_anomaly"][
                "enabled"
            ] = False
            event_plan = self._build_random_event_plan(
                order_only_config,
                anomaly_horizon,
            ) + cached_anomaly_events
            event_plan.sort(
                key=lambda event: (
                    float(event["time"]),
                    str(event["type"]),
                    int(event.get("process_id", 0)),
                    int(event.get("machine_id", -1)),
                )
            )
            manual_event_plan = event_plan
            closed_loop_event_plan = event_plan
        else:
            if config["scenario"]["equipment_anomaly"]["enabled"]:
                report("正在构建四工艺真值与双轨检测计划", 42)
                (
                    l2_manual_plan,
                    l2_closed_plan,
                    l2_meta,
                    l2_fallback_reason,
                ) = self._build_l2_paired_event_plans(
                    config,
                    anomaly_horizon,
                )
            else:
                l2_manual_plan = None
                l2_closed_plan = None
                l2_fallback_reason = "equipment_anomaly_disabled"
            if l2_meta is not None:
                manual_event_plan = l2_manual_plan
                closed_loop_event_plan = l2_closed_plan
                event_plan = list(l2_closed_plan)
            else:
                event_plan = self._build_random_event_plan(
                    config,
                    anomaly_horizon,
                )
                manual_event_plan = event_plan
                closed_loop_event_plan = event_plan
        report(
            "异常注入计划已生成",
            48 if (cached_anomaly_events or l2_meta is not None) else 42,
            anomaly_horizon=anomaly_horizon,
            cached_anomaly_event_count=len(cached_anomaly_events),
            l2_mode_active=l2_meta is not None,
        )
        manual = self._run_mode(
            config,
            "manual",
            manual_methods,
            "Greedy",
            event_plan=manual_event_plan,
            use_manual_workflow=bool(
                config.get("manual_control", {}).get("enabled", True)
            ),
            progress_callback=report,
            progress_range=(
                50 if (cached_anomaly_events or l2_meta is not None) else 42,
                69,
            ),
            progress_stage="运行异常场景人工管控",
            progress_horizon=anomaly_horizon,
            progress_mode="manual",
        )
        report("人工管控异常场景完成", 69)
        closed_loop = self._run_mode(
            config,
            "closed_loop",
            closed_methods,
            closed_methods["equipment_long_failure_method"],
            event_plan=closed_loop_event_plan,
            progress_callback=report,
            progress_range=(
                70 if (cached_anomaly_events or l2_meta is not None) else 68,
                97,
            ),
            progress_stage="运行异常场景闭环管控",
            progress_horizon=anomaly_horizon,
            progress_mode="closed_loop",
        )
        if l2_meta is not None:
            l2_check_count = int(l2_meta["model_check_count"])
            l2_truth_count = int(l2_meta["truth_count"])
            manual["equipment_model_check_count"] = l2_check_count
            manual["equipment_model_alarm_count"] = int(
                l2_meta["manual_alarm_count"]
            )
            manual["machine_anomaly_count"] = l2_truth_count
            closed_loop["equipment_model_check_count"] = l2_check_count
            closed_loop["equipment_model_alarm_count"] = int(
                l2_meta["closed_loop_alarm_count"]
            )
            closed_loop["machine_anomaly_count"] = l2_truth_count
        report("正在汇总对比结果", 98)
        failed_modes = [
            (mode, result)
            for mode, result in (("manual", manual), ("closed_loop", closed_loop))
            if result.get("completed") is not True
            or result.get("termination_reason") != "completed"
        ]
        evaluator = DualMetricEvaluator(
            response_time_reduction_target=float(
                config.get(
                    "response_time_reduction_target",
                    DEFAULT_RESPONSE_TIME_REDUCTION_TARGET,
                )
            ),
            efficiency_improvement_target=float(
                config.get(
                    "efficiency_improvement_target",
                    DEFAULT_EFFICIENCY_IMPROVEMENT_TARGET,
                )
            ),
            makespan_optimization_target=float(
                config.get(
                    "makespan_optimization_target",
                    DEFAULT_MAKESPAN_OPTIMIZATION_TARGET,
                )
            ),
        )
        manual_records = list(manual.get("anomaly_records") or [])
        closed_records = list(closed_loop.get("anomaly_records") or [])
        if l2_meta is not None:
            truth_count = int(l2_meta["truth_count"])
            total_polls = int(l2_meta["total_polls"])
        else:
            truth_count = int(
                config.get(
                    "truth_count",
                    sum(
                        1
                        for rec in manual_records
                        if rec.get("outcome") in {"tp", "fn"}
                    ),
                )
            )
            total_polls = sum(
                int(c.get("prediction_count", 0))
                for c in (closed_loop.get("equipment_model_checks") or [])
            )
        dataset_id = str(config.get("dataset_id") or "")
        dual_metrics = evaluator.evaluate_dataset_pair(
                dataset_id=dataset_id,
                manual_makespan=manual.get("makespan"),
                closed_loop_makespan=closed_loop.get("makespan"),
                records_manual=manual_records,
                records_closed=closed_records,
                truth_count=truth_count,
                total_polls=total_polls,
                execution_success=not failed_modes,
                l2_mode_active=l2_meta is not None,
            )
        anomaly_ledger = manual_records + closed_records
        result = {
                "success": not failed_modes,
                "config_snapshot": copy.deepcopy(config),
                "error": (
                    "; ".join(
                        f"{mode}: {_incomplete_mode_error(result)}"
                        for mode, result in failed_modes
                    )
                    if failed_modes else None
                ),
                "termination_reason": (
                    failed_modes[0][1].get("termination_reason")
                    if failed_modes else "completed"
                ),
                "scenario": config["scenario"],
                "test_mode": config["test_mode"],
                "miss_detection_delay": config["miss_detection_delay"],
                "kpi_debounce_steps": dict(config["kpi_debounce_steps"]),
                "makespan_optimization_target": config["makespan_optimization_target"],
                "response_time_reduction_target": config["response_time_reduction_target"],
                "efficiency_improvement_target": config["efficiency_improvement_target"],
                "ignored_config_fields": list(config.get("ignored_config_fields", [])),
                "manual_control": config.get("manual_control", {}),
                "closed_loop_config": configured_closed_loop,
                "applied_rescheduling_methods": closed_methods,
                "anomaly_seed": int(config["anomaly_seed"]),
                "anomaly_horizon": anomaly_horizon,
                "anomaly_plan": event_plan,
                "cached_anomaly_events": cached_anomaly_events,
                "anomaly_cache_summary": anomaly_cache_summary,
                "kpi_thresholds": (
                    dict(l2_meta["kpi_thresholds"])
                    if l2_meta is not None
                    else {}
                ),
                "eval_track_summary": (
                    dict(l2_meta["summary"])
                    if l2_meta is not None
                    else {
                        "l2_mode_active": False,
                        "fallback_reason": l2_fallback_reason,
                    }
                ),
                "baseline": {
                    **baseline,
                    "makespan": anomaly_horizon,
                    "manual_makespan": baseline_manual["makespan"],
                    "closed_loop_makespan": baseline_closed_loop["makespan"],
                },
                "manual": manual,
                "closed_loop": closed_loop,
                "dual_metrics": dual_metrics,
                "anomaly_ledger": anomaly_ledger,
                "comparison": {} if failed_modes else self._compare(manual, closed_loop),
            }
        invalid_fields = []
        result = sanitize_non_finite_values(result, invalid_fields)
        if invalid_fields:
            result["invalid_numeric_fields"] = invalid_fields
            result["dual_metrics"]["status"] = "pending_review"
        return assert_finite_values(result, "ManagementEfficiencyRunner.run")

    @staticmethod
    def _map_fp_anomaly(detected_by, payload=None):
        """Map FP alarms: manual FP always -> short_failure(10), AI FP -> model prediction."""
        data = dict(payload or {})
        if str(detected_by or "").strip().lower() in {"kpi", "manual"}:
            return (
                MachineAnomalyType.SHORT_FAILURE.value,
                10,
                DEFAULT_DISPOSAL_BY_ANOMALY[MachineAnomalyType.SHORT_FAILURE].value,
            )
        raw_type = data.get("anomaly_type")
        try:
            anomaly = MachineAnomalyType.normalize(raw_type)
        except (TypeError, ValueError):
            anomaly = MachineAnomalyType.SHORT_FAILURE
        try:
            duration = validate_machine_anomaly_duration(
                anomaly,
                data.get(
                    "recommended_duration",
                    data.get("duration", MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly]),
                ),
            )
        except (TypeError, ValueError):
            duration = MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly]
        try:
            disposal = normalize_machine_anomaly_disposal(
                data.get("disposal_method", data.get("recommended_method")),
                anomaly,
            ).value
        except (TypeError, ValueError):
            disposal = DEFAULT_DISPOSAL_BY_ANOMALY[anomaly].value
        return anomaly.value, int(duration), disposal

    @staticmethod
    def _schedule_closed_loop_command_apply(
        simulator,
        source_anomaly_id,
        machine_id,
        action_type,
        target_task_keys,
        disposal_method,
        detected_at,
        measured_inference_ms=0.0,
        kg_ms=0.0,
        solver_ms=0.0,
        deterministic_timing=False,
        payload=None,
    ):
        """Enqueue ClosedLoopCommandApplyEvent after wall_ms / 60000.0 sim units."""
        wall_ms = max(0.0, float(measured_inference_ms) + float(kg_ms) + float(solver_ms))
        delay_sim = (
            0.0
            if deterministic_timing
            else wall_ms / 60000.0
        )  # Assumption: 1 simulation unit = 1 minute
        apply_time = float(detected_at) + delay_sim
        if not math.isfinite(apply_time):
            raise ValueError(f"Non-finite apply_time: {apply_time!r}")
        command_payload = dict(payload or {})
        prepared_plan = command_payload.pop("prepared_plan", None)
        cmd_event = ClosedLoopCommandApplyEvent(
            simulator.newEventId(),
            apply_time,
            source_anomaly_id=source_anomaly_id,
            machine_id=int(machine_id),
            action_type=str(action_type),
            target_task_keys=list(target_task_keys or []),
            disposal_method=disposal_method,
            payload={
                **command_payload,
                "pre_solved": prepared_plan is not None,
                "detected_at": float(detected_at),
                "measured_inference_ms": float(measured_inference_ms),
                "kg_ms": float(kg_ms),
                "solver_ms": float(solver_ms),
                "wall_ms": wall_ms,
                "delay_sim": delay_sim,
                "deterministic_timing": bool(deterministic_timing),
            },
        )
        lock_key = str(source_anomaly_id)
        existing = simulator.pending_closed_loop_commands.get(lock_key)
        if existing is not None and existing.get("machine_id") != int(machine_id):
            lock_key = (int(machine_id), str(source_anomaly_id))
        simulator.pending_closed_loop_commands[lock_key] = {
            "event_id": int(cmd_event.id),
            "machine_id": int(machine_id),
            "scheduled_apply_time": apply_time,
            "action_type": str(action_type),
            "prepared_plan": prepared_plan,
            "wall_ms": wall_ms,
            "deterministic_timing": bool(deterministic_timing),
        }
        simulator.addEvent(cmd_event)
        simulator.updateEventQueue()
        return cmd_event

    def _prepare_closed_loop_plan(self, manager, method, method_config, now):
        """Compute assignments without publishing them to the live simulator."""
        simulator = manager.simulator
        normalized = str(method).strip().upper()
        if normalized in {"HLS", "LNS"}:
            if normalized == "HLS" and not callable(getattr(manager, "_get_hls_scheduler", None)):
                return None
            return self._apply_merged_schedule(
                manager, normalized, int(method_config.get("seed", simulator.seed)), [],
                phase="anomaly", method_config=method_config, prepare_only=True,
                planning_time=now,
            )
        if not hasattr(manager, "selected_source") and callable(getattr(manager, "reoptimize_command", None)):
            return None
        preferred = dict(simulator.preferred_start_times)
        try:
            if normalized == "GREEDY":
                assignments = simulator._greedyUnfinishedAssignments()
                times = {}
            else:
                assignments = {}
                process_ids = sorted({task.stage_id for job in simulator.jobs for task in job.tasks})
                for process_id in process_ids:
                    assignments.update(self._compute_initial_process_assignments(
                        manager, method, method_config, process_id))
                times = {key: now + value for key, value in simulator.preferred_start_times.items()
                         if key in assignments}
            return {
                "success": True, "assignments": assignments, "preferred_start_times": times,
                "prepared_at": now, "method": str(method), "config": dict(method_config),
                "original_assignments": {
                    key: simulator.jobs[key[0]].tasks[key[1]].assigned_machine for key in assignments
                }, "objectives": {},
            }
        finally:
            simulator.preferred_start_times.clear()
            simulator.preferred_start_times.update(preferred)

    def _apply_prepared_closed_loop_plan(self, manager, plan, now):
        if plan.get("success") is not True:
            raise RuntimeError(plan.get("error") or "pre_solve_failed")
        if plan.get("applied") is True:
            return {**plan["receipt"], "reused": True}
        simulator = manager.simulator
        assignments = {}
        locked_keys = set()
        unavailable = {m.machine_id for m in simulator.machines
                       if m.machine_status in {"failed", "repairing"}}
        for key, machine_id in plan["assignments"].items():
            task = simulator.jobs[key[0]].tasks[key[1]]
            if task.status not in {"pending", "scheduled", "blocked"} or simulator._isDeferredTask(key):
                continue
            # Do not overwrite work transferred by another command during solver latency.
            if task.assigned_machine != plan["original_assignments"].get(key):
                if task.assigned_machine in task.eligible_machines:
                    assignments[key] = task.assigned_machine
                    locked_keys.add(key)
                continue
            transport_locked = (
                not task.transport_completed and task.transport_start is not None
                and task.transport_start <= now + 1e-9
                and task.transport_end is not None and task.transport_end > now + 1e-9
            )
            if transport_locked:
                locked_keys.add(key)
            assignments[key] = task.assigned_machine if transport_locked else machine_id
            if assignments[key] in unavailable:
                candidates = [m for m in task.eligible_machines if m not in unavailable]
                if candidates and not transport_locked:
                    assignments[key] = min(candidates, key=lambda m: (task.processing_times[m], m))
        for key, machine_id in simulator._greedyUnfinishedAssignments().items():
            assignments.setdefault(key, machine_id)
        if not assignments:
            raise RuntimeError("no_eligible_tasks_after_revalidation")
        preferences = dict(simulator.preferred_start_times)
        machine_preferences = dict(simulator.preferred_machine_assignments)
        readiness = [(task, task.ready_not_before) for job in simulator.jobs for task in job.tasks]
        try:
            for key, machine_id in assignments.items():
                task = simulator.jobs[key[0]].tasks[key[1]]
                if task.assigned_machine in unavailable and machine_id not in unavailable:
                    task.ready_not_before = None
            for key in assignments:
                if key not in locked_keys:
                    simulator.preferred_start_times.pop(key, None)
            simulator.preferred_start_times.update({
                key: value + max(0.0, now - plan["prepared_at"])
                for key, value in plan.get("preferred_start_times", {}).items()
                if key in assignments and key not in locked_keys
            })
            simulator.preferred_machine_assignments.update(assignments)
            result = self._apply_all_process_assignments(
                manager, assignments, current_time=now, clamp_new_transport_to_now=True,
                preserve_unavailable_assignments=True,
                respect_ready_not_before=True,
            )
        except Exception:
            simulator.preferred_start_times.clear()
            simulator.preferred_start_times.update(preferences)
            simulator.preferred_machine_assignments.clear()
            simulator.preferred_machine_assignments.update(machine_preferences)
            for task, ready in readiness:
                task.ready_not_before = ready
            raise
        receipt = {"success": True, "assignment_count": len(assignments), **result}
        plan["applied"] = True
        plan["applied_assignments"] = dict(assignments)
        plan["receipt"] = receipt
        return dict(receipt)

    def _bind_l2_handlers(self, manager, simulator, config, mode, state, manual_workflow):
        records = state.setdefault("anomaly_records", {})
        dataset_id = str(config.get("dataset_id") or "")
        seed = int(config.get("seed", 42))
        anomaly_seed = int(config.get("anomaly_seed", 42))
        ignored = list(config.get("ignored_config_fields", []))
        deterministic_timing = bool(
            (config.get("method_options") or {})
            .get("HLS", {})
            .get("deterministic_mode", False)
        )
        batch_id = str(config.get("batch_id") or f"{dataset_id}:{seed}:{anomaly_seed}")
        scenario_id = str(config.get("scenario_id") or f"{batch_id}:{mode}")
        state["ledger_context"] = {
            "batch_id": batch_id, "scenario_id": scenario_id, "dataset_id": dataset_id,
            "group": str(mode), "seed": seed, "anomaly_seed": anomaly_seed,
        }

        def record_key(machine_id, source_id):
            existing = records.get(source_id)
            if existing is None or existing.machine_id == int(machine_id):
                return source_id
            return (int(machine_id), source_id)

        def on_recovery(machine_id, source_id, now):
            rec = records.get(record_key(machine_id, source_id))
            if rec is not None and source_id is not None:
                rec.t_verified = rec.t_recover = float(now)
                rec.end_to_end_success = rec.outcome == "tp" and rec.execution_accepted is True

        simulator.machine_recovery_observer = on_recovery
        # The comparison's merged solver has one global four-process scope.
        detection_batches = {}

        def flush_detection_batch(event):
            now = float(event.timestamp)
            if any(isinstance(queued, AnomalyDetectedEvent) and queued.id != event.id
                   and float(queued.timestamp) == now for queued in simulator.event_queue):
                return
            commands = detection_batches.pop(now, [])
            if not commands:
                return
            method = getattr(manager, "long_failure_reoptimization_method", "Greedy")
            helper = getattr(manager, "_reoptimization_request_for_method", None)
            method_name, options = helper(method, seed=seed) if callable(helper) else (method, {})
            started = time.perf_counter()
            try:
                plan = self._prepare_closed_loop_plan(manager, method_name, dict(options), now)
            except Exception as exc:
                plan = {"success": False, "error": str(exc)}
            solver_ms = (time.perf_counter() - started) * 1000.0 if plan is not None else 0.0
            for command in commands:
                command["solver_ms"] = solver_ms
                command["payload"]["prepared_plan"] = plan
                rec = records.get(record_key(command["machine_id"], command["source_anomaly_id"]))
                if rec is not None:
                    rec.solver_ms = solver_ms
                    rec.t_plan = now
                self._schedule_closed_loop_command_apply(simulator=simulator, **command)

        def on_physical(event):
            source_id = event.source_anomaly_id or f"phys_{event.id}"
            result = simulator.startUnnoticedMachineAnomaly(
                event.machine_id,
                event.anomaly_type,
                event.duration,
                source_anomaly_id=source_id,
                current_time=event.timestamp,
                disposal_method=event.disposal_method,
                insert_source=event.insert_source,
                metadata=event.payload,
            )
            event.machine_status = result.get("machine_status")
            event.result = result
            preempted_id = result.get("preempted_source_anomaly_id")
            old_rec = records.get(record_key(event.machine_id, preempted_id)) if preempted_id else None
            if old_rec is not None:
                old_rec.preempted_by = source_id
                old_rec.timeout_or_obsolete_reason = "preempted_by_new_anomaly"
                old_rec.execution_accepted = old_rec.end_to_end_success = False
            if preempted_id and manual_workflow is not None:
                manual_workflow.cancel_source_anomaly(
                    simulator, preempted_id, source_id, event.timestamp, machine_id=event.machine_id
                )
            mach = simulator.machines[int(event.machine_id)]
            records[record_key(event.machine_id, source_id)] = AnomalyLifecycleRecord(
                batch_id=batch_id, scenario_id=scenario_id,
                dataset_id=dataset_id,
                seed=seed,
                anomaly_seed=anomaly_seed,
                source_anomaly_id=source_id,
                event_id=int(event.id),
                group=str(mode),
                category="equipment_anomaly",
                process_id=int(event.process_id or getattr(mach, "stage_id", 1)),
                machine_id=int(event.machine_id),
                requested_machine_id=event.payload.get("requested_machine_id"),
                local_machine_id=event.payload.get("local_machine_id"),
                global_machine_id=int(event.machine_id),
                resolved_machine_id=event.payload.get("resolved_machine_id"),
                true_duration=float(event.payload.get("true_duration", event.duration)),
                truncated_at_horizon=bool(event.payload.get("truncated_at_horizon")),
                true_anomaly_type=str(event.anomaly_type),
                raw_true_class=event.raw_true_class,
                t_occ=float(event.timestamp),
                physical_conflict=bool(result.get("physical_conflict", False)),
                timeout_or_obsolete_reason=(
                    "physical_conflict" if result.get("physical_conflict") else None
                ),
                outcome="physical_conflict" if result.get("physical_conflict") else None,
                ignored_config_fields=list(ignored),
            )
            return bool(result.get("accepted"))

        def process_detection(event):
            now = float(event.timestamp)
            source_id = event.source_anomaly_id or f"det_{event.id}"
            key = record_key(event.machine_id, source_id)
            kg_ms = float(event.payload.get("kg_ms", 0.0) or 0.0)
            chosen_type, chosen_duration, chosen_disposal = (
                event.anomaly_type, event.duration, event.disposal_method
            )
            if event.detected_by == "ai" and event.payload.get("detection_source") != "miss_timeout":
                chosen_type = event.payload.get("pred_anomaly_type") or {
                    "1": "degraded", "2": "short_failure", "3": "medium_failure", "4": "long_failure",
                }.get(str(event.payload.get("pred_severity_code")), "short_failure")
                chosen_duration = event.payload.get("pred_recommended_duration")
                chosen_disposal = event.payload.get("pred_disposal_method")
                kg_client = getattr(manager, "kg_client", None)
                if kg_client is not None and getattr(kg_client, "enabled", False):
                    try:
                        from simulator.kg_client import normalize_kg_fault_context
                        fault_class, labels = normalize_kg_fault_context(
                            event.raw_pred_class, event.payload.get("active_fault_labels")
                        )
                        if fault_class:
                            started = time.perf_counter()
                            candidate = kg_client.infer({
                                "process_id": int(event.process_id or 1),
                                "machine_id": int(event.machine_id), "sim_time": now,
                                "raw_fault_class": fault_class,
                                "active_fault_labels": list(labels or [fault_class]),
                            })
                            kg_ms += (time.perf_counter() - started) * 1000.0
                            if isinstance(candidate, dict) and candidate.get("available") is not False:
                                decision = candidate.get("decision", candidate)
                                if isinstance(decision, dict) and decision.get("anomaly_type") not in {None, "normal"}:
                                    kg_anomaly = MachineAnomalyType.normalize(decision["anomaly_type"])
                                    kg_duration = validate_machine_anomaly_duration(
                                        kg_anomaly, decision.get("recommended_duration") or
                                        MACHINE_ANOMALY_DEFAULT_DURATIONS[kg_anomaly]
                                    )
                                    kg_disposal = normalize_machine_anomaly_disposal(
                                        decision.get("disposal_method") or decision.get("recommended_method"),
                                        kg_anomaly,
                                    ).value
                                    chosen_type, chosen_duration, chosen_disposal = (
                                        kg_anomaly.value, kg_duration, kg_disposal
                                    )
                    except Exception as exc:
                        logger.debug("KG unavailable; retaining detector prediction: %s", exc)
                pred_anomaly = MachineAnomalyType.normalize(chosen_type)
                chosen_duration = validate_machine_anomaly_duration(
                    pred_anomaly, chosen_duration or MACHINE_ANOMALY_DEFAULT_DURATIONS[pred_anomaly]
                )
                chosen_disposal = normalize_machine_anomaly_disposal(chosen_disposal, pred_anomaly).value
                chosen_type = pred_anomaly.value
            if event.is_fp:
                fp_type, fp_dur, fp_disposal = self._map_fp_anomaly(
                    event.detected_by,
                    {
                        **dict(event.payload or {}),
                        "anomaly_type": chosen_type,
                        "duration": chosen_duration,
                        "disposal_method": chosen_disposal,
                    },
                )
                ack = simulator.acknowledgeUnnoticedAnomaly(
                    event.machine_id,
                    source_anomaly_id=source_id,
                    detected_at=now,
                    anomaly_type=fp_type,
                    duration=fp_dur,
                    disposal_method=fp_disposal,
                    insert_source=f"fp_{event.detected_by}",
                    is_fp=True,
                )
                event.result = ack
                mach = simulator.machines[int(event.machine_id)]
                rec = AnomalyLifecycleRecord(
                    batch_id=batch_id, scenario_id=scenario_id,
                    dataset_id=dataset_id,
                    seed=seed,
                    anomaly_seed=anomaly_seed,
                    source_anomaly_id=source_id,
                    event_id=int(event.id),
                    group=str(mode),
                    category="equipment_anomaly",
                    process_id=int(event.process_id or getattr(mach, "stage_id", 1)),
                    machine_id=int(event.machine_id),
                    global_machine_id=int(event.machine_id),
                    requested_machine_id=event.payload.get("requested_machine_id"),
                    local_machine_id=event.payload.get("local_machine_id"),
                    resolved_machine_id=event.payload.get("resolved_machine_id"),
                    repair_duration=float(fp_dur),
                    pred_anomaly_type=(
                        event.payload.get("pred_anomaly_type")
                        if "pred_anomaly_type" in event.payload
                        else fp_type
                    ),
                    raw_pred_class=event.raw_pred_class,
                    method="kpi+verify" if event.detected_by == "kpi" else "ai+kg",
                    t_occ=now,
                    t_detected=now,
                    t_sense=0.0,
                    t_recover=ack.get("recovery_time"),
                    measured_inference_ms=float(
                        event.payload.get("measured_inference_ms", 0.0) or 0.0
                    ),
                    outcome="fp",
                    execution_accepted=False,
                    timeout_or_obsolete_reason=(
                        None if ack.get("accepted") else ack.get("reason")
                    ),
                    ignored_config_fields=list(ignored),
                )
                records[key] = rec
            else:
                ack = simulator.acknowledgeUnnoticedAnomaly(
                    event.machine_id,
                    source_anomaly_id=source_id,
                    detected_at=now,
                    anomaly_type=chosen_type,
                    duration=chosen_duration,
                    disposal_method=chosen_disposal,
                    insert_source=f"detection_{event.detected_by}",
                    is_fp=False,
                )
                event.result = ack
                rec = records.get(key)
                if rec is not None:
                    rec.t_detected = now
                    rec.t_sense = (
                        None if rec.t_occ is None else max(0.0, now - float(rec.t_occ))
                    )
                    rec.t_recover = ack.get("recovery_time")
                    rec.repair_duration = float(ack.get("duration") or chosen_duration)
                    rec.pred_anomaly_type = (
                        event.payload.get("pred_anomaly_type")
                        if "pred_anomaly_type" in event.payload
                        else (event.anomaly_type or ack.get("anomaly_type"))
                    )
                    rec.raw_pred_class = event.raw_pred_class
                    rec.method = "kpi+verify" if event.detected_by == "kpi" else "ai+kg"
                    rec.measured_inference_ms = float(
                        event.payload.get("measured_inference_ms", 0.0) or 0.0
                    )
                    rec.outcome = (
                        "fn"
                        if event.payload.get("detection_source") == "miss_timeout"
                        else "tp"
                    )
                    rec.success = rec.outcome == "tp"
                if not ack.get("accepted"):
                    return False

            if not ack.get("accepted"):
                return False
            rec = records.get(key)
            if rec is not None:
                rec.action_content = {
                    "anomaly_type": ack.get("anomaly_type"), "repair_duration": ack.get("duration"),
                    "disposal_method": ack.get("disposal_method"),
                    "pred_anomaly_type": event.payload.get("pred_anomaly_type"),
                    "pred_severity_code": event.payload.get("pred_severity_code"),
                    "pred_recommended_duration": event.payload.get("pred_recommended_duration"),
                }

            # Rebuild queue strictly via _recalculate_unfinished_times (V3.2-P1-1).
            ordered_released = list(ack.get("ordered_released_keys") or [])
            solver_ms = 0.0
            if ordered_released or ack.get("disposal_method") in {"wait", "migrate", "reoptimize"}:
                self._recalculate_unfinished_times(
                    manager,
                    current_time=now,
                    injected_events=[
                        {
                            "machine_id": int(event.machine_id),
                            "disposal_method": ack.get("disposal_method", "wait"),
                            "recovery_time": ack.get("recovery_time"),
                        }
                    ],
                    ordered_released_keys=ordered_released,
                )

            if manual_workflow is not None:
                ack_info = {
                    **dict(ack),
                    "anomaly_type": "short_failure",
                    "disposal_method": "wait",
                    "t_occ": (
                        records[key].t_occ
                        if key in records and records[key].t_occ is not None
                        else now
                    ),
                    "t_detected": now,
                    "is_fp": bool(event.is_fp),
                    "true_anomaly_type": (
                        None if event.is_fp else records[key].true_anomaly_type
                    ),
                    "true_duration": None if event.is_fp else records[key].true_duration,
                    "repair_duration": ack.get("duration"),
                    "true_disposal_method": (
                        None if event.is_fp else ack.get("disposal_method")
                    ),
                    "interrupted_task_keys": list(
                        ordered_released or ack.get("interrupted_task_keys") or []
                    ),
                    "trigger_event_id": int(event.id),
                    "trigger_timestamp": now,
                }
                ep = manual_workflow.on_machine_anomaly(simulator, ack_info, now)
                if ep is not None and key in records:
                    records[key].episode_id = ep.episode_id
            else:
                inf_ms = float(
                    event.payload.get("measured_inference_ms", 0.0) or 0.0
                )
                rec = records.get(key)
                if rec is not None:
                    rec.measured_inference_ms = inf_ms
                    rec.kg_ms = kg_ms
                    rec.solver_ms = solver_ms
                    rec.t_plan = now
                command = dict(
                    source_anomaly_id=source_id,
                    machine_id=int(event.machine_id),
                    action_type=str(ack.get("disposal_method") or "wait"),
                    target_task_keys=list(
                        ordered_released or ack.get("interrupted_task_keys") or []
                    ),
                    disposal_method=ack.get("disposal_method"),
                    detected_at=now,
                    measured_inference_ms=inf_ms,
                    kg_ms=kg_ms,
                    solver_ms=solver_ms,
                    deterministic_timing=deterministic_timing,
                    payload={
                        "recovery_time": ack.get("recovery_time"),
                        "ordered_released_keys": ordered_released,
                    },
                )
                if command["action_type"] in {"migrate", "reoptimize", "long_failure_reoptimize"}:
                    detection_batches.setdefault(now, []).append(command)
                else:
                    self._schedule_closed_loop_command_apply(simulator=simulator, **command)
            return True

        def on_detected(event):
            try:
                return process_detection(event)
            finally:
                if manual_workflow is None:
                    flush_detection_batch(event)

        def apply_closed_loop(event):
            now = float(event.timestamp)
            source_id = str(event.source_anomaly_id)
            rec = records.get(record_key(event.machine_id, source_id))
            machine = simulator.machines[int(event.machine_id)]
            active_id = getattr(machine, "_active_anomaly_id", None)

            # Branch 1: machine already recovered or preempted by another anomaly.
            if (
                machine.machine_status not in {"failed", "repairing", "degraded"}
                or active_id != source_id
            ):
                if rec is not None:
                    rec.execution_accepted = False
                    rec.t_action = None
                    rec.timeout_or_obsolete_reason = (
                        "machine_recovered_or_preempted_before_apply"
                    )
                event.result = {
                    "applied": False,
                    "timeout_or_obsolete_reason": (
                        "machine_recovered_or_preempted_before_apply"
                    ),
                }
                return False

            disposal = str(event.disposal_method or event.action_type or "wait")
            prepared_plan = None
            for lock_key in (source_id, (int(event.machine_id), source_id)):
                entry = simulator.pending_closed_loop_commands.get(lock_key)
                if entry is not None and entry.get("machine_id", event.machine_id) == event.machine_id:
                    prepared_plan = entry.get("prepared_plan")
                    break
            if event.payload.get("pre_solved") is True and prepared_plan is None:
                raise RuntimeError("missing_pre_solved_plan")
            # Branch 3: L3/L4 only — check if any target tasks remain eligible.
            if disposal in {"migrate", "reoptimize", "long_failure_reoptimize"}:
                eligible_keys = []
                for raw_key in event.target_task_keys or []:
                    j_id, o_id = int(raw_key[0]), int(raw_key[1])
                    if not (0 <= j_id < len(simulator.jobs)):
                        continue
                    job = simulator.jobs[j_id]
                    if job.is_canceled or not (0 <= o_id < len(job.tasks)):
                        continue
                    task = job.tasks[o_id]
                    same_batch_transfer = (
                        prepared_plan is not None and prepared_plan.get("applied") is True
                        and (j_id, o_id) in prepared_plan.get("applied_assignments", {})
                        and prepared_plan["original_assignments"].get((j_id, o_id)) == int(event.machine_id)
                        and prepared_plan["applied_assignments"][(j_id, o_id)] == task.assigned_machine
                    )
                    if task.status in {"pending", "scheduled"} and (
                        task.assigned_machine == int(event.machine_id) or same_batch_transfer
                    ):
                        eligible_keys.append((j_id, o_id))
                if not eligible_keys and (event.target_task_keys or prepared_plan is not None):
                    if rec is not None:
                        rec.execution_accepted = False
                        rec.t_action = None
                        rec.action_failed_reason = (
                            "no_eligible_tasks_after_revalidation"
                        )
                    event.result = {
                        "applied": False,
                        "action_failed_reason": (
                            "no_eligible_tasks_after_revalidation"
                        ),
                    }
                    return False

            # Branch 2: apply valid plan and record receipt.
            receipt = {
                "source_anomaly_id": source_id,
                "machine_id": int(event.machine_id),
                "action_type": event.action_type,
                "applied_at": now,
                "disposal_method": disposal,
            }
            if prepared_plan is not None and disposal in {"migrate", "reoptimize", "long_failure_reoptimize"}:
                result = self._apply_prepared_closed_loop_plan(manager, prepared_plan, now)
                receipt["reoptimization"] = {
                    "method": prepared_plan.get("method"), "success": True,
                    "assignment_count": result.get("assignment_count", 0),
                    "solver_ms": float(event.payload.get("solver_ms", 0)),
                    "pre_solved": True,
                }
                recorder = getattr(manager, "_record_prepared_closed_loop_apply", None)
                if callable(recorder) and result.get("reused") is not True:
                    recorder(event, prepared_plan, result)
            elif disposal in {"wait", "degraded_continue"}:
                pass
            elif disposal == "migrate":
                mig = simulator.migrateInterruptedTasksSPT(
                    int(event.machine_id),
                    list(event.target_task_keys or []),
                    now,
                    machine.recovery_time,
                )
                if not isinstance(mig, dict) or mig.get("applied") is not True:
                    raise RuntimeError(
                        (mig.get("action_failed_reason") or mig.get("reason") or "migrate_not_applied")
                        if isinstance(mig, dict) else "invalid_migrate_receipt"
                    )
                receipt["migrated"] = list(mig.get("moved", []))
                if mig.get("applied") is True:
                    self._recalculate_unfinished_times(
                        manager,
                        current_time=now,
                        injected_events=[
                            {
                                "machine_id": int(event.machine_id),
                                "disposal_method": "migrate",
                                "recovery_time": machine.recovery_time,
                            }
                        ],
                        clamp_new_transport_to_now=True,
                    )
            else:
                reopt_fn = getattr(manager, "reoptimize_command", None)
                if callable(reopt_fn):
                    m_id = int(event.machine_id)
                    unavailable = {
                        m.machine_id
                        for m in simulator.machines
                        if m.machine_status in {"failed", "repairing"}
                    }
                    pending_manual = set(
                        getattr(simulator, "pending_manual_order_jobs", ())
                    )
                    for job in simulator.jobs:
                        if job.is_canceled or job.job_id in pending_manual:
                            continue
                        for task in job.tasks:
                            if (
                                task.status in {"pending", "scheduled"}
                                and task.assigned_machine == m_id
                                and any(
                                    c not in unavailable
                                    for c in task.eligible_machines
                                )
                            ):
                                task.ready_not_before = None
                    simulator.deferUnavailableTasks(current_time=now)
                    long_failure_method = getattr(
                        manager, "long_failure_reoptimization_method", "Greedy"
                    )
                    req_helper = getattr(
                        manager, "_reoptimization_request_for_method", None
                    )
                    if callable(req_helper):
                        method_name, method_config = req_helper(
                            long_failure_method, seed=seed
                        )
                    else:
                        method_name, method_config = str(long_failure_method), {}
                    manager._management_trigger_context = {
                        "timestamp": now,
                        "trigger": "closed_loop_command_apply",
                        "event_id": int(event.id),
                    }
                    reopt_started = time.perf_counter()
                    reopt_res = reopt_fn(method_name, method_config)
                    reopt_ms = (time.perf_counter() - reopt_started) * 1000.0
                    if rec is not None:
                        rec.solver_ms = float(rec.solver_ms or 0.0) + reopt_ms
                    if not isinstance(reopt_res, dict) or reopt_res.get("success") is not True:
                        raise RuntimeError(
                            (reopt_res.get("error") or reopt_res.get("reason") or "reoptimization_not_accepted")
                            if isinstance(reopt_res, dict) else "invalid_reoptimization_receipt"
                        )
                    receipt["reoptimization"] = {
                        "method": str(method_name),
                        "success": True,
                        "assignment_count": int(
                            reopt_res.get("assignment_count", 0) or 0
                        ),
                        "solver_ms": round(reopt_ms, 4),
                    }
                else:
                    rebuilt = self._recalculate_unfinished_times(
                        manager,
                        current_time=now,
                        injected_events=[
                            {
                                "machine_id": int(event.machine_id),
                                "disposal_method": disposal,
                                "recovery_time": machine.recovery_time,
                            }
                        ],
                        ordered_released_keys=event.payload.get("ordered_released_keys"),
                        clamp_new_transport_to_now=True,
                    )
                    if not isinstance(rebuilt, dict) or rebuilt.get("applied") is not True:
                        raise RuntimeError("missing_explicit_reoptimization_receipt")
            if rec is not None:
                rec.execution_accepted = True
                rec.t_action = now
                rec.t_apply = now
                rec.t_decision = (
                    None if rec.t_detected is None else max(0.0, now - float(rec.t_detected))
                )
                rec.execution_receipt = receipt
                rec.end_to_end_success = rec.outcome == "tp" and rec.t_verified is not None
            event.result = {
                "applied": True,
                "execution_receipt": receipt,
            }
            return True

        def on_closed_loop_apply(event):
            source_id = str(event.source_anomaly_id)
            rec = records.get(record_key(event.machine_id, source_id))
            readiness = [(task, task.ready_not_before) for job in simulator.jobs for task in job.tasks]
            deferred = copy.deepcopy(simulator.deferred_process_stage_tasks)
            try:
                applied = apply_closed_loop(event)
                if not applied:
                    for task, ready in readiness:
                        task.ready_not_before = ready
                    simulator.deferred_process_stage_tasks = deferred
                    if rec is not None:
                        rec.end_to_end_success = False
                return applied
            except Exception as exc:
                for task, ready in readiness:
                    task.ready_not_before = ready
                simulator.deferred_process_stage_tasks = deferred
                if rec is not None:
                    rec.execution_accepted = rec.end_to_end_success = False
                    rec.t_apply = rec.t_action = None
                    rec.action_failed_reason = str(exc)
                    rec.execution_receipt = {"applied": False, "reason": str(exc)}
                event.result = {"applied": False, "execution_accepted": False,
                                "end_to_end_success": False, "action_failed_reason": str(exc)}
                return False
            finally:
                for lock_key in (source_id, (int(event.machine_id), source_id)):
                    entry = simulator.pending_closed_loop_commands.get(lock_key)
                    if entry is not None and entry.get("machine_id", int(event.machine_id)) == int(event.machine_id):
                        simulator.pending_closed_loop_commands.pop(lock_key, None)

        simulator.physical_anomaly_handler = on_physical
        simulator.anomaly_detected_handler = on_detected
        simulator.closed_loop_command_apply_handler = on_closed_loop_apply

    def _run_mode(
        self,
        config,
        mode,
        methods,
        long_failure_method,
        event_plan=None,
        include_schedule=True,
        use_manual_workflow=False,
        progress_callback=None,
        progress_range=(0, 100),
        progress_stage="运行管控场景",
        progress_horizon=None,
        progress_mode=None,
    ):
        from web_app import SimulationManager

        manager = SimulationManager(
            config_path=self.config_path,
            speed=10,
            realtime=False,
            rescheduling_methods=methods,
            long_failure_reoptimization_method=long_failure_method,
        )
        dataset_id = (
            config.get("dataset_id") or manager.default_dataset_id
        )
        source = manager.datasets_by_id.get(dataset_id)
        if source is None:
            raise ValueError(f"Unknown dataset_id: {dataset_id}")
        manager.selected_source = source
        manager.state.prepare(manager.speed)
        manager.management_initial_schedule_strategy = config[
            "initial_schedule_strategy"
        ]
        manager.management_method_options = (
            default_comparison_config()["method_options"]
        )
        manager.use_detection_results_for_equipment_anomaly = bool(
            config["scenario"]["equipment_anomaly"].get(
                "use_detection_model_results_for_equipment_anomaly",
                True,
            )
        )

        simulator = Simulator(
            config_path=self.config_path,
            speed=manager.speed,
            realtime=False,
        )
        simulator.log_tag = False
        simulator.init(
            file_path=source["raw_file"],
            additional_file_path=source["additional_file"],
            process_sources=source.get("processes"),
            process_chain=True,
        )
        simulator.event_lock = manager.mutation_lock
        simulator.machine_recovery_reoptimizer = (
            manager._reoptimize_after_machine_recovery
        )
        reoptimization_calls = []
        event_timeline = []
        manual_workflow = None
        if use_manual_workflow:
            def execute_manual_action(sim, episode, now):
                action = episode.action_type
                payload = episode.payload
                now = float(now)

                def _record_manual_greedy_reopt(trigger_name):
                    self._unblock_all_stages(sim)
                    sim.preferred_start_times.clear()
                    assignments = sim._greedyUnfinishedAssignments()
                    reopt_result = {}
                    if assignments:
                        reopt_result = self._apply_all_process_assignments(
                            manager,
                            assignments,
                            current_time=now,
                            clamp_new_transport_to_now=True,
                        )
                    trigger_event_id = payload.get("trigger_event_id")
                    if trigger_name == "equipment_recovery":
                        trigger_event_id = payload.get(
                            "recovery_trigger_event_id", trigger_event_id
                        )
                    reoptimization_calls.append(
                        {
                            "method": "Greedy",
                            "config": {},
                            "process_id": 0,
                            "process_ids": [1, 2, 3, 4],
                            "merged": True,
                            "phase": "anomaly",
                            "trigger": trigger_name,
                            "timestamp": (
                                payload.get("trigger_timestamp", now)
                                if trigger_event_id is not None
                                else now
                            ),
                            "applied_timestamp": now,
                            "trigger_event_id": trigger_event_id,
                            "episode_id": episode.episode_id,
                            "manual_delayed": True,
                        }
                    )
                    return reopt_result

                if action == "no_action":
                    return {"applied": False}

                if action in {"wait", "degraded_continue"}:
                    m_id = int(payload["machine_id"])
                    mach = sim.machines[m_id]
                    if mach.machine_status not in {
                        "failed",
                        "repairing",
                        "degraded",
                    }:
                        return {
                            "applied": False,
                            "obsolete_reason": "machine_recovered_before_decision",
                        }
                    return {"applied": True}

                if action == "migrate":
                    m_id = int(payload["machine_id"])
                    mach = sim.machines[m_id]
                    if mach.machine_status not in {"failed", "repairing"}:
                        return {
                            "applied": False,
                            "obsolete_reason": "machine_recovered_before_decision",
                        }
                    mig = sim.migrateInterruptedTasksSPT(
                        m_id,
                        payload.get("interrupted_task_keys", []),
                        now,
                        payload.get("recovery_time"),
                    )
                    if not isinstance(mig, dict) or mig.get("applied") is not True:
                        return {
                            "applied": False,
                            "obsolete_reason": (mig.get("obsolete_reason") if isinstance(mig, dict) else None)
                            or "migrate_not_applied",
                            "action_failed_reason": (
                                (mig.get("action_failed_reason") or mig.get("reason"))
                                if isinstance(mig, dict) else "invalid_migrate_receipt"
                            ),
                            "migrated": [],
                        }
                    self._recalculate_unfinished_times(
                        manager,
                        current_time=now,
                        injected_events=[
                            {
                                "machine_id": m_id,
                                "disposal_method": "migrate",
                                "recovery_time": payload.get("recovery_time"),
                            }
                        ],
                        clamp_new_transport_to_now=True,
                    )
                    return {
                        "applied": True,
                        "obsolete_reason": mig.get("obsolete_reason"),
                        "migrated": mig.get("moved", []),
                    }

                if action == "long_failure_reoptimize":
                    m_id = int(payload["machine_id"])
                    mach = sim.machines[m_id]
                    if mach.machine_status not in {"failed", "repairing"}:
                        return {
                            "applied": False,
                            "obsolete_reason": "machine_recovered_before_decision",
                        }
                    unavailable = {
                        m.machine_id
                        for m in sim.machines
                        if m.machine_status in {"failed", "repairing"}
                    }
                    for job in sim.jobs:
                        if job.is_canceled or job.job_id in sim.pending_manual_order_jobs:
                            continue
                        for task in job.tasks:
                            if (
                                task.status in {"pending", "scheduled"}
                                and task.assigned_machine == m_id
                                and any(c not in unavailable for c in task.eligible_machines)
                            ):
                                task.ready_not_before = None
                    sim.deferUnavailableTasks(current_time=now)
                    res = _record_manual_greedy_reopt("equipment_anomaly")
                    return {"applied": True, **res}

                if action == "recovery_reoptimize":
                    res = _record_manual_greedy_reopt("equipment_recovery")
                    return {"applied": True, **res}

                if action == "order_insert":
                    job_ids = list(payload.get("job_ids", []))
                    sim.releasePendingManualOrderJobs(job_ids, now)
                    res = _record_manual_greedy_reopt("order_insert")
                    return {"applied": True, "released_job_ids": job_ids, **res}

                if action == "material_replenishment":
                    waiting = list(payload.get("waiting_tasks", []))
                    any_dispatched = False
                    last_reason = None
                    for item in waiting:
                        d_res = sim.dispatchApprovedMaterialReplenishment(
                            item["job_id"],
                            item["operation_id"],
                            item["machine_id"],
                            now,
                        )
                        if d_res.get("dispatched"):
                            any_dispatched = True
                        elif d_res.get("obsolete_reason"):
                            last_reason = d_res.get("obsolete_reason")
                    if not any_dispatched:
                        return {
                            "applied": False,
                            "obsolete_reason": (
                                last_reason or "stock_recovered_before_decision"
                            ),
                        }
                    return {"applied": True}

                return {"applied": False}

            manual_workflow = ManualControlWorkflow(
                config=config.get("manual_control"),
                action_executor=execute_manual_action,
            )
            simulator.manual_control_workflow = manual_workflow
        manager.simulator = simulator
        manager.state.selected_dataset = {
            "id": source["id"],
            "name": source["name"],
            "label": source["label"],
        }
        manager.state.set_running(simulator)
        range_start, range_end = progress_range
        if progress_callback is not None:
            progress_callback(
                {
                    "stage": f"{progress_stage} · 初始调度",
                    "progress": range_start,
                    "mode": progress_mode,
                }
            )

        manager._management_trigger_context = None
        original_reoptimize = manager.reoptimize_command

        def annotate_reoptimization_call(call):
            context = getattr(
                manager,
                "_management_trigger_context",
                None,
            )
            if context:
                call.update(
                    {
                        "timestamp": context["timestamp"],
                        "trigger": context["trigger"],
                        "trigger_event_id": context["event_id"],
                    }
                )
            manager._management_trigger_context = None
            return call

        def record_reoptimization(method, method_config=None, **kwargs):
            context = getattr(
                manager,
                "_management_trigger_context",
                None,
            )
            combined_reoptimization = bool(
                context
                and context.get("trigger") in {
                    "order_insert",
                    "equipment_anomaly",
                    "equipment_recovery",
                    "closed_loop_command_apply",
                }
            )
            if combined_reoptimization:
                normalized_method = str(method).strip().upper()
                if normalized_method in {"HLS", "LNS"}:
                    method_config = dict(method_config or {})
                    result = self._apply_merged_schedule(
                        manager,
                        normalized_method,
                        int(
                            method_config.get(
                                "seed",
                                manager.simulator.seed,
                            )
                        ),
                        reoptimization_calls,
                        phase="anomaly",
                        method_config=method_config,
                    )
                    if reoptimization_calls:
                        annotate_reoptimization_call(
                            reoptimization_calls[-1]
                        )
                    return result

                call = annotate_reoptimization_call(
                    {
                        "method": str(method),
                        "config": dict(method_config or {}),
                        "process_id": 0,
                        "process_ids": [1, 2, 3, 4],
                        "merged": True,
                        "phase": "anomaly",
                    }
                )
                reoptimization_calls.append(call)
                simulator = manager.simulator
                now = float(context["timestamp"])
                self._unblock_all_stages(simulator)
                if normalized_method == "GREEDY":
                    simulator.preferred_start_times.clear()
                    assignments = (
                        simulator._greedyUnfinishedAssignments()
                    )
                else:
                    results = {}
                    with ThreadPoolExecutor(
                        max_workers=4,
                        thread_name_prefix=(
                            "management-order-process-schedule"
                        ),
                    ) as executor:
                        futures = {
                            executor.submit(
                                self._compute_initial_process_assignments,
                                manager,
                                normalized_method,
                                dict(method_config or {}),
                                process_id,
                            ): process_id
                            for process_id in range(1, 5)
                        }
                        for future in as_completed(futures):
                            process_id = futures[future]
                            results[process_id] = future.result()
                    assignments = {}
                    for process_id in range(1, 5):
                        assignments.update(results[process_id])
                    for key, machine_id in (
                        simulator._greedyUnfinishedAssignments().items()
                    ):
                        assignments.setdefault(key, machine_id)
                result = self._apply_all_process_assignments(
                    manager,
                    assignments,
                    current_time=now,
                )
                return {
                    "success": True,
                    "reschedule_method": str(method),
                    "merged_process_scheduling": True,
                    "process_ids": [1, 2, 3, 4],
                    "assignment_count": len(assignments),
                    **result,
                }

            call = annotate_reoptimization_call(
                {
                    "method": str(method),
                    "config": dict(method_config or {}),
                    "process_id": kwargs.get("process_id", 1),
                    "phase": "anomaly",
                }
            )
            reoptimization_calls.append(call)
            return original_reoptimize(
                method,
                method_config,
                **kwargs,
            )

        manager.reoptimize_command = record_reoptimization

        def record_prepared_closed_loop_apply(event, plan, result):
            reoptimization_calls.append({
                "method": plan["method"], "config": dict(plan["config"]),
                "process_id": 0, "process_ids": [1, 2, 3, 4], "merged": True,
                "phase": "anomaly", "trigger": "closed_loop_command_apply",
                "timestamp": float(event.timestamp), "trigger_event_id": int(event.id),
                "objectives": dict(plan.get("objectives", {})), "pre_solved": True,
            })
            if manager.run_logger is not None:
                manager.run_logger.record_reoptimization(
                    {"trigger": "closed_loop_command_apply", "optimizer": plan["method"],
                     "simulation_time": float(event.timestamp), "pre_solved": True},
                    result, simulator,
                )
            manager._management_trigger_context = None

        manager._record_prepared_closed_loop_apply = record_prepared_closed_loop_apply
        original_request_for_method = (
            manager._reoptimization_request_for_method
        )

        def managed_request_for_method(method, seed=None):
            method_name, method_config = original_request_for_method(
                method,
                seed=seed,
            )
            configured_options = dict(
                manager.management_method_options.get(method_name, {})
            )
            method_config.update(configured_options)
            if method_name == "HLS":
                method_config["seed"] = MANAGEMENT_HLS_FIXED_SEED
                method_config["max_iter_count"] = (
                    self.hls_iterations
                )
                method_config["deterministic_mode"] = True
                method_config["total_time_seconds"] = (
                    MANAGEMENT_HLS_TIME_BUDGET_SECONDS
                )
            elif method_name == "LNS":
                method_config["timeout"] = 30
            return method_name, method_config

        manager._reoptimization_request_for_method = (
            managed_request_for_method
        )
        event_counts = Counter()
        original_handle_event = simulator.handleEvent

        def handle_event(event):
            manager._management_trigger_context = None
            trigger = None
            details = {}
            if isinstance(event, OrderInsertEvent):
                trigger = "order_insert"
                details = {
                    "order_source": event.order_source,
                }
            elif isinstance(event, MachineAnomalyEvent):
                trigger = "equipment_anomaly"
                machine = simulator.machines[int(event.machine_id)]
                details = {
                    "machine_id": event.machine_id,
                    "process_id": getattr(machine, "stage_id", 1),
                    "anomaly_type": event.anomaly_type,
                    "duration": event.duration,
                }
            elif isinstance(event, MachinePhysicalAnomalyEvent):
                trigger = "equipment_physical_anomaly"
                machine = simulator.machines[int(event.machine_id)]
                details = {
                    "machine_id": event.machine_id,
                    "process_id": getattr(machine, "stage_id", 1),
                    "source_anomaly_id": event.source_anomaly_id,
                    "anomaly_type": event.anomaly_type,
                    "duration": event.duration,
                }
            elif isinstance(event, AnomalyDetectedEvent):
                trigger = "equipment_anomaly_detected"
                machine = simulator.machines[int(event.machine_id)]
                details = {
                    "machine_id": event.machine_id,
                    "process_id": getattr(machine, "stage_id", 1),
                    "source_anomaly_id": event.source_anomaly_id,
                    "detected_by": event.detected_by,
                    "is_fp": event.is_fp,
                    "anomaly_type": event.anomaly_type,
                }
            elif isinstance(event, ClosedLoopCommandApplyEvent):
                trigger = "closed_loop_command_apply"
                machine = simulator.machines[int(event.machine_id)]
                details = {
                    "machine_id": event.machine_id,
                    "process_id": getattr(machine, "stage_id", 1),
                    "source_anomaly_id": event.source_anomaly_id,
                    "action_type": event.action_type,
                }
            elif isinstance(event, MachineRecoveryEvent):
                trigger = "equipment_recovery"
                machine = simulator.machines[int(event.machine_id)]
                details = {
                    "machine_id": event.machine_id,
                    "process_id": getattr(machine, "stage_id", 1),
                    "source_anomaly_id": getattr(event, "source_anomaly_id", None),
                }
            if trigger is not None:
                manager._management_trigger_context = {
                    "timestamp": float(event.timestamp),
                    "trigger": trigger,
                    "event_id": int(event.id),
                }
            event_counts[type(event).__name__] += 1
            handled = original_handle_event(event)
            if trigger is not None:
                if isinstance(event, OrderInsertEvent):
                    details.update(
                        {
                            "order_id": event.order_id,
                            "job_count": event.job_count,
                            "job_ids": list(event.job_ids),
                        }
                    )
                event_timeline.append(
                    {
                        "event_id": int(event.id),
                        "timestamp": float(event.timestamp),
                        "trigger": trigger,
                        "details": details,
                    }
                )
            return handled

        simulator.handleEvent = handle_event
        started_at = time.monotonic()
        (
            initial_scheduling_process_ids,
            initial_scheduling_runtime_seconds,
        ) = self._apply_initial_schedule(
            manager,
            methods["initial_scheduling_method"],
            int(config["seed"]),
            reoptimization_calls,
        )
        state = {
            "inserted_order_ids": [],
            "inserted_order_specs": [],
            "equipment_model_checks": [],
            "equipment_model_failures": [],
            "handled_fault_event_ids": set(),
            "cached_anomaly_applications": [],
            "anomaly_records": {},
            "truncated_timeout_source_ids": [],
            "event_counts": event_counts,
            "event_timeline": event_timeline,
        }
        self._bind_l2_handlers(manager, simulator, config, mode, state, manual_workflow)
        termination = self._run_scenario(
            manager,
            config,
            state,
            reoptimization_calls,
            event_plan=event_plan,
            progress_callback=progress_callback,
            progress_range=(range_start + 2, range_end - 2),
            progress_stage=progress_stage,
            progress_horizon=progress_horizon,
            progress_mode=progress_mode,
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "stage": f"{progress_stage}完成",
                    "progress": range_end,
                    "mode": progress_mode,
                    "job_state_counts": _job_state_progress(
                        simulator
                    ),
                }
            )
        calls_by_event = {}
        for call in reoptimization_calls:
            event_id = call.get("trigger_event_id")
            if event_id is not None:
                calls_by_event.setdefault(event_id, []).append(call)
        for item in event_timeline:
            item["reoptimization_calls"] = list(
                calls_by_event.get(item["event_id"], [])
            )
            item["triggered_reoptimization"] = bool(
                item["reoptimization_calls"]
            )
        elapsed = round(time.monotonic() - started_at, 3)
        if manual_workflow is not None:
            anomaly_records = state.get("anomaly_records", {})
            for ep in manual_workflow.episodes.values():
                src_id = ep.source_anomaly_id
                rec = next((r for r in anomaly_records.values()
                            if r.source_anomaly_id == src_id and r.machine_id == ep.machine_id), None) if src_id else None
                if rec is None:
                    rec = AnomalyLifecycleRecord(
                        **state["ledger_context"],
                        source_anomaly_id=src_id, process_id=ep.process_id,
                        machine_id=ep.machine_id, category=ep.category, t_occ=ep.t_occ,
                    )
                    anomaly_records[("episode", ep.episode_id)] = rec
                rec.episode_id = ep.episode_id
                rec.t_plan = ep.t_plan
                rec.preempted_by = ep.preempted_by
                if ep.t_apply is not None:
                    rec.t_apply = float(ep.t_apply)
                if ep.t_action is not None:
                    rec.t_action = float(ep.t_action)
                if ep.t_recover is not None:
                    rec.t_recover = float(ep.t_recover)
                if ep.t_verified is not None:
                    rec.t_verified = float(ep.t_verified)
                if ep.obsolete_reason is not None:
                    rec.timeout_or_obsolete_reason = ep.obsolete_reason
                if ep.action_failed_reason is not None:
                    rec.action_failed_reason = ep.action_failed_reason
                if ep.execution_receipt is not None:
                    rec.execution_receipt = dict(ep.execution_receipt)
                rec.execution_accepted = bool(
                    ep.t_apply is not None and ep.obsolete_reason is None
                )
                if rec.t_detected is not None and rec.t_action is not None:
                    rec.t_decision = max(
                        0.0, float(rec.t_action) - float(rec.t_detected)
                    )
                rec.end_to_end_success = bool(
                    rec.outcome == "tp" and rec.execution_accepted is True and rec.t_verified is not None
                )
        simulator.calculateObjectives()
        objectives = simulator.objectives

        return {
            "mode": mode,
            **termination,
            "error": (
                None if termination["completed"]
                else _incomplete_mode_error(termination)
            ),
            "dataset_id": source["id"],
            "initial_scheduling_method": methods[
                "initial_scheduling_method"
            ],
            "initial_schedule_strategy": config[
                "initial_schedule_strategy"
            ],
            "initial_scheduling_process_ids": (
                initial_scheduling_process_ids
            ),
            "initial_scheduling_runtime_seconds": (
                initial_scheduling_runtime_seconds
            ),
            "initial_merged_objectives": next(
                (
                    call.get("objectives", {})
                    for call in reoptimization_calls
                    if call.get("phase") == "initial"
                    and call.get("merged")
                ),
                {},
            ),
            "makespan": objectives["makespan"],
            "energy": objectives["energy"],
            "penalty": objectives["penalty"],
            "process_definitions": [
                dict(process)
                for process in simulator.process_definitions
            ],
            "schedule": (
                [
                    asdict(operation)
                    for operation in simulator.planned_operations
                ]
                if include_schedule
                else []
            ),
            "finished_jobs": len(simulator.finished_queue),
            "total_jobs": len(simulator.jobs),
            "canceled_jobs": len(simulator.canceled_orders),
            "reoptimization_count": sum(
                1
                for call in reoptimization_calls
                if call.get("phase") != "initial"
            ),
            "reoptimization_methods": [
                call["method"] for call in reoptimization_calls
            ],
            "reoptimization_calls": reoptimization_calls,
            "event_timeline": event_timeline,
            "event_counts": dict(event_counts),
            "injected_events": {
                "orders": list(state["inserted_order_ids"]),
            },
            "inserted_orders": list(state["inserted_order_specs"]),
            "equipment_model_checks": list(
                state["equipment_model_checks"]
            ),
            "equipment_model_failures": list(
                state["equipment_model_failures"]
            ),
            "cached_anomaly_applications": list(
                state["cached_anomaly_applications"]
            ),
            "material_replenishment_count": event_counts.get(
                "MaterialReplenishmentEvent",
                0,
            ),
            "material_recovery_count": event_counts.get(
                "MaterialRecoveryEvent",
                0,
            ),
            "machine_anomaly_count": event_counts.get(
                "MachineAnomalyEvent",
                0,
            ),
            "machine_recovery_count": event_counts.get(
                "MachineRecoveryEvent",
                0,
            ),
            "order_insert_count": event_counts.get(
                "OrderInsertEvent",
                0,
            ),
            "order_cancel_count": event_counts.get(
                "OrderCancelEvent",
                0,
            ),
            "manual_workflow": (
                manual_workflow.summary() if manual_workflow is not None else None
            ),
            "anomaly_records": [
                rec.to_dict() if isinstance(rec, AnomalyLifecycleRecord) else dict(rec)
                for rec in state.get("anomaly_records", {}).values()
            ],
            "truncated_timeout_source_ids": list(
                state.get("truncated_timeout_source_ids", [])
            ),
            "ignored_config_fields": list(config.get("ignored_config_fields", [])),
            "runtime_seconds": elapsed,
        }

    def _collect_cached_anomaly_events(self, config, horizon):
        """Scan detection models once and cache replayable anomaly events."""
        from web_app import SimulationManager

        manager = SimulationManager(
            config_path=self.config_path,
            speed=10,
            realtime=False,
        )
        dataset_id = (
            config.get("dataset_id") or manager.default_dataset_id
        )
        source = manager.datasets_by_id.get(dataset_id)
        if source is None:
            raise ValueError(f"Unknown dataset_id: {dataset_id}")
        prediction_interval = int(
            config["scenario"]["equipment_anomaly"][
                "prediction_interval"
            ]
        )
        events = []
        process_checks = []
        seen_fault_event_ids = set()
        processes = source.get("processes", [])
        total_machine_count = max(
            (
                int(process.get("machine_offset", 0))
                + int(process.get("machine_count", process.get("num_machines", 1)))
                for process in processes
            ),
            default=0,
        )
        for process in processes:
            process_id = int(process["id"])
            machine_offset = int(process.get("machine_offset", 0))
            machine_count = int(
                process.get(
                    "machine_count",
                    process.get("num_machines", 1),
                )
            )
            provider = manager.detection_data_for_process(process_id)
            checks = 0
            alarms = 0
            skipped_alarms = 0
            detection_time = prediction_interval
            while detection_time < float(horizon) - 1e-9:
                prediction = provider.predict(
                    detection_time,
                    machine_count=machine_count,
                )
                checks += 1
                for item in prediction.get("predictions", []):
                    if (
                        not isinstance(item, dict)
                        or not item.get("is_alarm")
                    ):
                        continue
                    _, machine_id, invalid_reason = _resolve_process_machine_id(
                        item.get("machine_id"),
                        machine_offset,
                        machine_count,
                        total_machine_count,
                    )
                    if invalid_reason is not None:
                        skipped_alarms += 1
                        continue
                    raw_fault_id = item.get("fault_event_id")
                    if raw_fault_id is not None and str(raw_fault_id).strip():
                        fault_key = (process_id, machine_id, str(raw_fault_id).strip())
                        if fault_key in seen_fault_event_ids:
                            continue
                        seen_fault_event_ids.add(fault_key)
                    raw_anomaly_type = item.get("anomaly_type")
                    try:
                        anomaly = MachineAnomalyType.normalize(
                            raw_anomaly_type
                        )
                    except (TypeError, ValueError):
                        rng = random.Random(
                            int(config["anomaly_seed"])
                            + detection_time * 104729
                            + machine_id * 1000003
                        )
                        anomaly = rng.choice(list(MachineAnomalyType))
                    try:
                        duration = validate_machine_anomaly_duration(
                            anomaly,
                            item.get(
                                "recommended_duration",
                                MACHINE_ANOMALY_DEFAULT_DURATIONS[
                                    anomaly
                                ],
                            ),
                        )
                    except (TypeError, ValueError):
                        duration = MACHINE_ANOMALY_DEFAULT_DURATIONS[
                            anomaly
                        ]
                    try:
                        disposal_method = (
                            normalize_machine_anomaly_disposal(
                                item.get(
                                    "disposal_method",
                                    item.get("recommended_method"),
                                ),
                                anomaly,
                            ).value
                        )
                    except (TypeError, ValueError):
                        disposal_method = DEFAULT_DISPOSAL_BY_ANOMALY[
                            anomaly
                        ].value
                    events.append(
                        {
                            "type": "cached_equipment_anomaly",
                            "time": float(detection_time),
                            "process_id": process_id,
                            "machine_id": machine_id,
                            "raw_model_anomaly_type": raw_anomaly_type,
                            "anomaly_type": anomaly.value,
                            "duration": int(duration),
                            "disposal_method": disposal_method,
                            "fault_event_id": item.get(
                                "fault_event_id"
                            ),
                            "anomaly_score": item.get(
                                "anomaly_score",
                                item.get("probability"),
                            ),
                            "severity_level": item.get(
                                "severity_level"
                            ),
                        }
                    )
                    alarms += 1
                detection_time += prediction_interval
            process_checks.append(
                {
                    "process_id": process_id,
                    "check_count": checks,
                    "alarm_count": alarms,
                    "skipped_alarm_count": skipped_alarms,
                }
            )
        events.sort(
            key=lambda event: (
                event["time"],
                event["process_id"],
                event["machine_id"],
            )
        )
        return events, {
            "dataset_id": dataset_id,
            "horizon": float(horizon),
            "prediction_interval": prediction_interval,
            "process_checks": process_checks,
            "check_count": sum(
                item["check_count"] for item in process_checks
            ),
            "alarm_count": len(events),
            "skipped_alarm_count": sum(
                item["skipped_alarm_count"] for item in process_checks
            ),
        }

    def _build_l2_paired_event_plans(self, config, anomaly_horizon):
        """Build paired Mode L2 truth + KPI (manual) / AI (closed-loop) plans."""
        from web_app import SimulationManager

        try:
            manager = SimulationManager(
                config_path=self.config_path,
                speed=10,
                realtime=False,
            )
        except Exception as exc:
            logger.warning("L2 track disabled (manager init failed): %s", exc)
            return None, None, None, str(exc)

        dataset_id = config.get("dataset_id") or manager.default_dataset_id
        source = manager.datasets_by_id.get(dataset_id)
        if source is None:
            return None, None, None, f"unknown_dataset_id:{dataset_id}"
        processes = list(source.get("processes") or [])
        if not processes:
            return None, None, None, "no_processes_defined"

        horizon = float(anomaly_horizon)
        max_time = float(config.get("max_simulation_time", horizon))
        prediction_interval = int(
            config["scenario"]["equipment_anomaly"]["prediction_interval"]
        )
        miss_delay = float(
            config.get("miss_detection_delay", DEFAULT_MISS_DETECTION_DELAY)
        )
        total_machine_count = max(
            (
                int(proc.get("machine_offset", 0))
                + int(proc.get("machine_count", proc.get("num_machines", 1)))
                for proc in processes
            ),
            default=0,
        )

        track = AnomalyEvalTrack(miss_detection_delay=miss_delay)
        truth_events = []
        kpi_thresholds = {}
        threshold_warnings = []
        insufficient_evidence_counts = {"ai": 0, "kpi": 0}
        providers = {}

        try:
            for proc in processes:
                process_id = int(proc["id"])
                machine_offset = int(proc.get("machine_offset", 0))
                machine_count = int(
                    proc.get("machine_count", proc.get("num_machines", 1))
                )
                provider = manager.detection_data_for_process(process_id)
                if not (
                    callable(getattr(provider, "events", None))
                    and callable(getattr(provider, "predict", None))
                ):
                    return (
                        None,
                        None,
                        None,
                        f"provider_missing_events_or_predict:p{process_id}",
                    )
                providers[process_id] = (provider, machine_offset, machine_count)
                lock = self._service_lock(provider, process_id=process_id)
                with lock:
                    if callable(getattr(provider, "kpi_thresholds", None)):
                        thresh_payload = provider.kpi_thresholds()
                        if isinstance(thresh_payload, dict):
                            kpi_thresholds[str(process_id)] = thresh_payload
                            actual_steps = thresh_payload.get("debounce_steps")
                            configured_steps = config.get("kpi_debounce_steps", {}).get(
                                str(process_id), config.get("kpi_debounce_steps", {}).get(process_id)
                            )
                            if actual_steps is not None and configured_steps is not None and int(actual_steps) != int(configured_steps):
                                warning = f"p{process_id}: debounce_steps backend={actual_steps}, configured={configured_steps}"
                                threshold_warnings.append(warning)
                                logger.warning(warning)
                    for local_m in range(machine_count):
                        ev_payload = provider.events(local_m)
                        if not isinstance(ev_payload, dict) or not isinstance(
                            ev_payload.get("events"), list
                        ):
                            return (
                                None,
                                None,
                                None,
                                f"invalid_events_payload:p{process_id}_m{local_m}",
                            )
                        period_t = float(ev_payload.get("T") or 0.0)
                        expanded = track.expand_truth_events(
                            ev_payload["events"],
                            period_t=period_t,
                            horizon_h=horizon,
                            process_id=process_id,
                            machine_id=local_m,
                            machine_offset=machine_offset,
                            resolved_machine_id=ev_payload.get("resolved_machine_id"),
                        )
                        truth_events.extend(expanded)

            poll_times = []
            t_poll = prediction_interval
            while t_poll < horizon - 1e-9:
                poll_times.append(int(t_poll))
                t_poll += prediction_interval

            kpi_alarms = []
            ai_alarms = []
            total_polls_kpi = 0
            total_polls_ai = 0

            def _extract_alarm(item, process_id, global_machine_id, poll_t, batch_inf_ms):
                raw_type = item.get("pred_anomaly_type") or item.get("anomaly_type")
                normalized_type = None
                if raw_type is not None:
                    try:
                        normalized_type = MachineAnomalyType.normalize(raw_type).value
                    except (TypeError, ValueError):
                        normalized_type = str(raw_type)
                raw_pred_cls = (
                    item.get("raw_pred_class")
                    or item.get("raw_fault_class")
                    or item.get("fault_class")
                    or item.get("fault_type")
                    or item.get("label")
                )
                active_labels = item.get("active_fault_labels")
                if not raw_pred_cls and isinstance(active_labels, list) and active_labels:
                    raw_pred_cls = "+".join(str(x) for x in active_labels)
                inf_ms = item.get("measured_inference_ms")
                if inf_ms is None:
                    inf_ms = batch_inf_ms
                return {
                    "process_id": int(process_id),
                    "machine_id": int(global_machine_id),
                    "global_machine_id": int(global_machine_id),
                    "requested_machine_id": item.get("requested_machine_id", item.get("machine_id")),
                    "local_machine_id": int(global_machine_id) - providers[int(process_id)][1],
                    "resolved_machine_id": item.get("resolved_machine_id"),
                    "t": float(poll_t),
                    "is_alarm": True,
                    "anomaly_type": raw_type,
                    "normalized_anomaly_type": normalized_type,
                    "recommended_duration": item.get("recommended_duration"),
                    "pred_severity_code": item.get("pred_severity_code", item.get("severity_code")),
                    "disposal_method": (
                        item.get("disposal_method")
                        or item.get("recommended_method")
                    ),
                    "raw_pred_class": raw_pred_cls,
                    "active_fault_labels": (
                        list(active_labels) if isinstance(active_labels, list) else []
                    ),
                    "fault_event_id": item.get("fault_event_id"),
                    "measured_inference_ms": float(inf_ms or 0.0),
                }

            for process_id, (provider, machine_offset, machine_count) in providers.items():
                lock = self._service_lock(provider, process_id=process_id)
                for detector in ("kpi", "ai"):
                    bucket = kpi_alarms if detector == "kpi" else ai_alarms
                    for poll_t in poll_times:
                        with lock:
                            payload = track.cached_predict(
                                provider,
                                process_id=process_id,
                                machine_id=None,
                                t=poll_t,
                                machine_count=machine_count,
                                detector=detector,
                                include_truth=detector == "kpi",
                            )
                        if payload.get("available") is False:
                            raise RuntimeError(f"detector_unavailable:p{process_id}:{detector}")
                        preds = list(payload.get("predictions") or [])
                        insufficient_evidence_counts[detector] += int(payload.get("insufficient_evidence_count") or 0)
                        if detector == "kpi":
                            total_polls_kpi += int(machine_count)
                        else:
                            total_polls_ai += int(machine_count)
                        batch_inf_ms = payload.get("measured_inference_ms")
                        for item in preds:
                            if isinstance(item, dict) and (
                                item.get("available") is False or item.get("error")
                            ):
                                raise RuntimeError(f"detector_unavailable:p{process_id}:{item.get('error')}")
                            if not isinstance(item, dict) or not item.get("is_alarm"):
                                continue
                            _, global_m, invalid_reason = _resolve_process_machine_id(
                                item.get("machine_id"),
                                machine_offset,
                                machine_count,
                                total_machine_count,
                            )
                            if invalid_reason is not None:
                                continue
                            bucket.append(
                                _extract_alarm(
                                    item, process_id, global_m, poll_t, batch_inf_ms
                                )
                            )
        except Exception as exc:
            logger.warning("L2 track disabled (backend fetch failed): %s", exc)
            return None, None, None, str(exc)

        kpi_eval = track.evaluate_track(
            truth_events=truth_events,
            poll_times=poll_times,
            alarms=kpi_alarms,
            horizon_h=horizon,
            miss_detection_delay=miss_delay,
        )
        ai_eval = track.evaluate_track(
            truth_events=truth_events,
            poll_times=poll_times,
            alarms=ai_alarms,
            horizon_h=horizon,
            miss_detection_delay=miss_delay,
        )

        order_only_config = copy.deepcopy(config)
        order_only_config["scenario"]["equipment_anomaly"]["enabled"] = False
        order_events = self._build_random_event_plan(order_only_config, horizon)

        event_type_order = {
            "order_insert": 0,
            "l2_physical_anomaly": 1,
            "l2_anomaly_detected": 2,
        }

        def _normalize_truth_spec(truth):
            raw_type = truth.get("anomaly_type") or MachineAnomalyType.SHORT_FAILURE.value
            try:
                anomaly = MachineAnomalyType.normalize(raw_type)
            except (TypeError, ValueError):
                anomaly = MachineAnomalyType.SHORT_FAILURE
            try:
                dur = validate_machine_anomaly_duration(
                    anomaly,
                    truth.get("recommended_duration")
                    or MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly],
                )
            except (TypeError, ValueError):
                dur = MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly]
            try:
                disposal = normalize_machine_anomaly_disposal(
                    truth.get("disposal_method"),
                    anomaly,
                ).value
            except (TypeError, ValueError):
                disposal = DEFAULT_DISPOSAL_BY_ANOMALY[anomaly].value
            return anomaly.value, int(dur), disposal

        def _build_mode_plan(eval_res, detected_by):
            plan = [dict(ev) for ev in order_events]
            for truth in truth_events:
                atype, dur, disposal = _normalize_truth_spec(truth)
                plan.append(
                    {
                        "type": "l2_physical_anomaly",
                        "time": float(truth["t_occ"]),
                        "process_id": int(truth["process_id"]),
                        "machine_id": int(truth["machine_id"]),
                        "source_anomaly_id": str(truth["source_anomaly_id"]),
                        "anomaly_type": atype,
                        "duration": int(truth["true_duration"]),
                        "disposal_method": disposal,
                        "raw_true_class": truth.get("raw_true_class"),
                        "insert_source": "truth_schedule",
                        "payload": {
                            "cycle": int(truth.get("cycle", 0)),
                            "interval_start": int(truth.get("interval_start", 0)),
                            "interval_end": int(truth.get("interval_end", 0)),
                            "truncated_at_horizon": bool(truth.get("truncated_at_horizon")),
                            "true_duration": int(truth["true_duration"]),
                            "repair_duration": dur,
                            "requested_machine_id": truth["requested_machine_id"],
                            "local_machine_id": truth["local_machine_id"],
                            "global_machine_id": truth["global_machine_id"],
                            "resolved_machine_id": truth["resolved_machine_id"],
                        },
                    }
                )
            for tp in eval_res["tp_events"]:
                t_det = float(tp["t_detected"])
                if t_det > max_time:
                    continue
                atype, dur, disposal = _normalize_truth_spec(tp)
                alarm = tp.get("alarm") or {}
                pred_type = (
                    atype
                    if detected_by == "kpi"
                    else alarm.get("normalized_anomaly_type")
                )
                if detected_by == "ai":
                    atype, dur, disposal = _normalize_truth_spec({
                        "anomaly_type": pred_type,
                        "recommended_duration": alarm.get("recommended_duration"),
                        "disposal_method": alarm.get("disposal_method"),
                    })
                plan.append(
                    {
                        "type": "l2_anomaly_detected",
                        "time": t_det,
                        "process_id": int(tp["process_id"]),
                        "machine_id": int(tp["machine_id"]),
                        "source_anomaly_id": str(tp["source_anomaly_id"]),
                        "detected_by": detected_by,
                        "is_fp": False,
                        "anomaly_type": atype,
                        "duration": dur,
                        "disposal_method": disposal,
                        "raw_pred_class": alarm.get("raw_pred_class"),
                        "payload": {
                            "detection_source": "detector",
                            "measured_inference_ms": float(
                                alarm.get("measured_inference_ms", 0.0) or 0.0
                            ),
                            "active_fault_labels": list(
                                alarm.get("active_fault_labels") or []
                            ),
                            "fault_event_id": alarm.get("fault_event_id"),
                            "pred_anomaly_type": pred_type,
                            "pred_recommended_duration": alarm.get("recommended_duration"),
                            "pred_severity_code": alarm.get("pred_severity_code"),
                            "pred_disposal_method": alarm.get("disposal_method"),
                            "requested_machine_id": alarm.get("requested_machine_id"),
                            "local_machine_id": alarm.get("local_machine_id"),
                            "resolved_machine_id": alarm.get("resolved_machine_id"),
                            "truth_truncated": bool(tp.get("truncated_at_horizon")),
                        },
                    }
                )
            for fn in eval_res["fn_events"]:
                t_det = float(fn["t_detected"])
                atype, dur, disposal = _normalize_truth_spec(fn)
                plan.append(
                    {
                        "type": "l2_anomaly_detected",
                        "time": t_det,
                        "process_id": int(fn["process_id"]),
                        "machine_id": int(fn["machine_id"]),
                        "source_anomaly_id": str(fn["source_anomaly_id"]),
                        "detected_by": detected_by,
                        "is_fp": False,
                        "anomaly_type": atype,
                        "duration": dur,
                        "disposal_method": disposal,
                        "raw_pred_class": None,
                        "payload": {
                            "detection_source": "miss_timeout",
                            "measured_inference_ms": 0.0,
                            "pred_anomaly_type": None,
                            "truth_truncated": bool(fn.get("truncated_at_horizon")),
                            "truncated_at_horizon": bool(fn.get("truncated_at_horizon")) or t_det > max_time,
                            "timeout_or_obsolete_reason": (
                                "truncated_by_max_simulation_time" if t_det > max_time else None
                            ),
                        },
                    }
                )
            for fp in eval_res["fp_events"]:
                t_det = float(fp["t_detected"])
                if t_det > max_time:
                    continue
                alarm = fp.get("alarm") or {}
                fp_atype = alarm.get("normalized_anomaly_type") or alarm.get("anomaly_type")
                plan.append(
                    {
                        "type": "l2_anomaly_detected",
                        "time": t_det,
                        "process_id": int(fp["process_id"]),
                        "machine_id": int(fp["machine_id"]),
                        "source_anomaly_id": str(fp["source_anomaly_id"]),
                        "detected_by": detected_by,
                        "is_fp": True,
                        "anomaly_type": fp_atype,
                        "duration": alarm.get("recommended_duration"),
                        "disposal_method": alarm.get("disposal_method"),
                        "raw_pred_class": alarm.get("raw_pred_class"),
                        "payload": {
                            "detection_source": "fp_alarm",
                            "measured_inference_ms": float(
                                alarm.get("measured_inference_ms", 0.0) or 0.0
                            ),
                            "active_fault_labels": list(
                                alarm.get("active_fault_labels") or []
                            ),
                            "fault_event_id": alarm.get("fault_event_id"),
                            "pred_anomaly_type": (
                                "short_failure"
                                if detected_by == "kpi"
                                else alarm.get("normalized_anomaly_type")
                            ),
                            "pred_recommended_duration": alarm.get("recommended_duration"),
                            "pred_severity_code": alarm.get("pred_severity_code"),
                            "pred_disposal_method": alarm.get("disposal_method"),
                            "requested_machine_id": alarm.get("requested_machine_id"),
                            "local_machine_id": alarm.get("local_machine_id"),
                            "resolved_machine_id": alarm.get("resolved_machine_id"),
                        },
                    }
                )
            plan.sort(
                key=lambda event: (
                    float(event["time"]),
                    event_type_order.get(str(event["type"]), 5),
                    int(event.get("process_id", 0)),
                    int(event.get("machine_id", -1)),
                )
            )
            return plan

        manual_plan = _build_mode_plan(kpi_eval, "kpi")
        closed_plan = _build_mode_plan(ai_eval, "ai")
        model_check_count = len(providers) * len(poll_times)
        l2_meta = {
            "truth_count": len(truth_events),
            "total_polls": total_polls_ai,
            "model_check_count": model_check_count,
            "manual_alarm_count": (
                int(kpi_eval["tp_count"])
                + int(kpi_eval["fp_count"])
            ),
            "closed_loop_alarm_count": (
                int(ai_eval["tp_count"])
                + int(ai_eval["fp_count"])
            ),
            "kpi_thresholds": kpi_thresholds,
            "summary": {
                "l2_mode_active": True,
                "fallback_reason": None,
                "threshold_warnings": threshold_warnings,
                "insufficient_evidence_counts": insufficient_evidence_counts,
                "dataset_id": dataset_id,
                "horizon": horizon,
                "prediction_interval": prediction_interval,
                "miss_detection_delay": miss_delay,
                "poll_count_per_machine": len(poll_times),
                "model_check_count": model_check_count,
                "total_polls_kpi": total_polls_kpi,
                "total_polls_ai": total_polls_ai,
                "truth_count": len(truth_events),
                "kpi_track": {
                    "tp_count": kpi_eval["tp_count"],
                    "fn_count": kpi_eval["fn_count"],
                    "fp_count": kpi_eval["fp_count"],
                },
                "ai_track": {
                    "tp_count": ai_eval["tp_count"],
                    "fn_count": ai_eval["fn_count"],
                    "fp_count": ai_eval["fp_count"],
                },
                "fp_by_process_ai": dict(
                    Counter(int(fp["process_id"]) for fp in ai_eval["fp_events"])
                ),
                "fp_by_process_kpi": dict(
                    Counter(int(fp["process_id"]) for fp in kpi_eval["fp_events"])
                ),
                "truth_by_process": dict(
                    Counter(int(ev["process_id"]) for ev in truth_events)
                ),
            },
        }
        return manual_plan, closed_plan, l2_meta, None

    def _build_random_event_plan(self, config, horizon):
        rng = random.Random(int(config["anomaly_seed"]))
        scenario = config["scenario"]
        limits = config["random_anomaly"]
        upper_time = max(1.0, float(horizon) - 1.0)

        def random_time():
            return round(
                rng.uniform(
                    max(0.0, upper_time * 0.05),
                    max(0.05, upper_time * 0.95),
                ),
                3,
            )

        events = []
        order_config = scenario["order_anomaly"]
        if order_config["insert_enabled"]:
            order_count = rng.randint(
                int(limits["order_event_count_min"]),
                int(limits["order_event_count_max"]),
            )
            for order_index in range(order_count):
                events.append(
                    {
                        "type": "order_insert",
                        "time": random_time(),
                        "seed": (
                            int(config["seed"])
                            + 1009 * (order_index + 1)
                        ),
                        "job_count": rng.randint(
                            int(limits["jobs_per_order_min"]),
                            int(limits["jobs_per_order_max"]),
                        ),
                    }
                )
        equipment_config = scenario["equipment_anomaly"]
        if equipment_config["enabled"]:
            prediction_interval = int(
                equipment_config["prediction_interval"]
            )
            detection_times = []
            detection_time = prediction_interval
            while detection_time < float(horizon) - 1e-9:
                detection_times.append(detection_time)
                detection_time += prediction_interval
            for process_id in range(1, 5):
                for detection_time in detection_times:
                    events.append(
                        {
                            "type": "equipment_detection",
                            "time": float(detection_time),
                            "process_id": process_id,
                            "detection_key": int(detection_time),
                        }
                    )
        events.sort(key=lambda event: (event["time"], event["type"]))
        return events

    def _apply_initial_schedule(
        self,
        manager,
        method,
        seed,
        reoptimization_calls,
    ):
        from simulator.reoptimization import _current_event_timestamp

        method_name, method_config = (
            manager._reoptimization_request_for_method(
                method,
                seed=seed,
            )
        )
        process_ids = sorted(
            {
                int(process["id"])
                for process in getattr(
                    manager.simulator,
                    "process_definitions",
                    [],
                )
            }
        ) or [1]
        if (
            method_name in {"HLS", "LNS"}
            and manager.management_initial_schedule_strategy == "merged"
        ):
            started_at = time.monotonic()
            self._apply_merged_schedule(
                manager,
                method_name,
                int(method_config.get("seed", seed)),
                reoptimization_calls,
                phase="initial",
                method_config=method_config,
            )
            return (
                process_ids,
                round(time.monotonic() - started_at, 3),
            )
        started_at = time.monotonic()
        results = {}
        with ThreadPoolExecutor(
            max_workers=len(process_ids),
            thread_name_prefix="management-initial-schedule",
        ) as executor:
            futures = {
                executor.submit(
                    self._compute_initial_process_assignments,
                    manager,
                    method_name,
                    dict(method_config),
                    process_id,
                ): process_id
                for process_id in process_ids
            }
            for future in as_completed(futures):
                process_id = futures[future]
                results[process_id] = future.result()

        for process_id in process_ids:
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config),
                    "process_id": process_id,
                    "phase": "initial",
                    "global_applied": True,
                }
            )
        combined_assignments = {}
        for process_id in process_ids:
            combined_assignments.update(results.get(process_id) or {})

        simulator = manager.simulator
        self._unblock_all_stages(simulator)
        unavailable_machines = {
            machine.machine_id
            for machine in simulator.machines
            if machine.machine_status in {"failed", "repairing"}
        }
        is_deferred = getattr(simulator, "_isDeferredTask", None)
        pending_manual = getattr(simulator, "pending_manual_order_jobs", ())
        sanitized_assignments = {}
        for job in simulator.jobs:
            if job.is_canceled or job.job_id in pending_manual:
                continue
            for task in job.tasks:
                key = (job.job_id, task.operation_id)
                if task.status not in {"pending", "scheduled"}:
                    continue
                if callable(is_deferred) and is_deferred(key):
                    continue
                chosen = combined_assignments.get(key)
                if (
                    chosen not in task.eligible_machines
                    or chosen in unavailable_machines
                ):
                    candidates = [
                        candidate
                        for candidate in task.eligible_machines
                        if candidate is not None
                        and candidate not in unavailable_machines
                    ]
                    if not candidates:
                        candidates = [
                            candidate
                            for candidate in task.eligible_machines
                            if candidate is not None
                        ]
                    if not candidates:
                        raise ValueError(
                            f"No eligible machine for task {task.task_id}."
                        )
                    chosen = min(
                        candidates,
                        key=lambda candidate: (
                            task.processing_times[candidate],
                            candidate,
                        ),
                    )
                sanitized_assignments[key] = int(chosen)

        simulator.preferred_machine_assignments.update(sanitized_assignments)
        self._apply_all_process_assignments(
            manager,
            sanitized_assignments,
            current_time=_current_event_timestamp(manager),
        )
        elapsed = round(time.monotonic() - started_at, 3)
        return process_ids, elapsed

    def _apply_merged_schedule(
        self,
        manager,
        method_name,
        seed,
        reoptimization_calls,
        phase,
        method_config=None,
        prepare_only=False,
        planning_time=None,
    ):
        from simulator.reoptimization import _current_event_timestamp

        process_ids = sorted(
            {
                int(process["id"])
                for process in getattr(
                    manager.simulator,
                    "process_definitions",
                    [],
                )
            }
        ) or [1]
        is_anomaly = phase != "initial"
        current_time = (
            0.0 if not is_anomaly else float(_current_event_timestamp(manager))
        )
        if planning_time is not None:
            current_time = float(planning_time)
        method_options = dict(method_config or {})
        if not prepare_only:
            with manager.state.lock:
                if manager.state.status != "running":
                    raise ValueError(
                        "Simulation must be running to generate a merged schedule."
                    )
                manager.state.status = "reoptimizing"
            manager.simulator.pause()
        try:
            if is_anomaly and not prepare_only:
                self._unblock_all_stages(manager.simulator)
                manager.simulator.deferUnavailableTasks(
                    current_time=current_time
                )
            spec = self._build_merged_instance_spec(
                manager,
                only_unfinished=is_anomaly,
                exclude_unavailable_machines=is_anomaly,
                current_time=current_time,
            )
            if spec["job_count"] == 0:
                if prepare_only:
                    return {"success": True, "assignments": {}, "preferred_start_times": {},
                            "method": method_name, "config": method_options, "objectives": {}}
                with manager.state.lock:
                    manager.state.status = "running"
                reoptimization_calls.append(
                    {
                        "method": method_name,
                        "config": dict(method_options),
                        "process_id": 0,
                        "process_ids": process_ids,
                        "merged": True,
                        "phase": phase,
                        "objectives": {},
                    }
                )
                return {
                    "success": True,
                    "applied": False,
                    "assignment_count": 0,
                    "merged_objectives": {},
                }
            raw_text = spec["raw_text"]
            additional_text = spec["additional_text"]
            delivery_text = spec["delivery_text"]
            operation_map = spec["operation_map"]
            unavailable_machines = spec["unavailable_machines"]

            if method_name == "HLS":
                num_jobs = spec["job_count"]
                additional_lines = additional_text.splitlines()
                delivery_lines = [
                    line
                    for line in delivery_text.splitlines()
                    if line.strip() and not line.startswith("#")
                ]
                hls_additional_text = "\n".join(
                    additional_lines[:num_jobs]
                    + delivery_lines
                    + additional_lines[num_jobs:]
                ) + "\n"
                hls_request = {
                    "raw_lines": raw_text,
                    "additional_lines": hls_additional_text,
                    "instance_name": "management_efficiency_merged",
                    "seed": MANAGEMENT_HLS_FIXED_SEED,
                    "total_time_seconds": MANAGEMENT_HLS_TIME_BUDGET_SECONDS,
                    "max_iter_count": self.hls_iterations,
                    "deterministic_mode": True,
                    **{
                        key: value
                        for key, value in method_options.items()
                        if key
                        not in {
                            "seed",
                            "total_time_seconds",
                            "max_iter_count",
                            "deterministic_mode",
                        }
                    },
                }
                hls_scheduler = manager._get_hls_scheduler()
                deterministic_predict = getattr(
                    hls_scheduler,
                    "predict_deterministic",
                    None,
                )
                if callable(deterministic_predict):
                    model_result = deterministic_predict(hls_request)
                else:
                    model_result = hls_scheduler.predict(hls_request)
                applied_method_config = dict(method_options)
                applied_method_config["seed"] = MANAGEMENT_HLS_FIXED_SEED
                applied_method_config["max_iter_count"] = (
                    self.hls_iterations
                )
                applied_method_config["deterministic_mode"] = True
                applied_method_config["total_time_seconds"] = (
                    MANAGEMENT_HLS_TIME_BUDGET_SECONDS
                )
            else:
                from simulator.drl_lns import solve_drl_lns

                with tempfile.TemporaryDirectory(
                    prefix="management_merged_lns_"
                ) as temp_dir:
                    root = Path(temp_dir)
                    raw_dir = root / "raw"
                    add_dir = root / "add"
                    delivery_dir = root / "delivery_cost"
                    raw_dir.mkdir()
                    add_dir.mkdir()
                    delivery_dir.mkdir()
                    instance_name = "management_efficiency_merged.fjs"
                    raw_path = raw_dir / instance_name
                    additional_path = add_dir / instance_name
                    delivery_path = delivery_dir / instance_name
                    raw_path.write_text(raw_text, encoding="utf-8")
                    additional_path.write_text(
                        additional_text,
                        encoding="utf-8",
                    )
                    delivery_path.write_text(
                        delivery_text,
                        encoding="utf-8",
                    )
                    lns_options = dict(
                        manager.drl_lns_config.get(
                            "lns_options",
                            {},
                        )
                    )
                    for key, value in method_options.items():
                        if key in {
                            "seed",
                            "timeout",
                            "num_samples",
                            "lns_options",
                        }:
                            continue
                        lns_options[key] = value
                    request = {
                        **dict(manager.drl_lns_config),
                        "raw_file": str(raw_path),
                        "additional_file": str(additional_path),
                        "delivery_cost_file": str(delivery_path),
                        "dataset_root": str(root),
                        "process_id": 1,
                        "seed": int(method_options.get("seed", seed)),
                        "timeout": 30,
                        "num_samples": int(
                            method_options.get(
                                "num_samples",
                                manager.drl_lns_config.get(
                                    "num_samples",
                                    1,
                                ),
                            )
                        ),
                        "lns_options": lns_options,
                    }
                    if manager.drl_lns_solver_factory is not None:
                        model_result = manager.drl_lns_solver_factory(
                            **request
                        )
                    else:
                        model_result = solve_drl_lns(**request)
                applied_method_config = dict(method_options)
                applied_method_config["timeout"] = 30

            if prepare_only:
                if not isinstance(model_result, dict) or model_result.get("success") is not True:
                    raise RuntimeError("Solver did not return an explicit successful plan")
                rows = model_result.get("schedule")
                if not isinstance(rows, list) or {
                    (int(row["job_id"]), int(row["operation_index"])) for row in rows
                } != set(operation_map) or len(rows) != len(operation_map):
                    raise RuntimeError("Solver returned duplicate or missing operations")
            if not prepare_only:
                for real_key in operation_map.values():
                    manager.simulator.preferred_start_times.pop(real_key, None)

            def _fallback_machine_for_task(task):
                candidates = [
                    candidate
                    for candidate in task.eligible_machines
                    if candidate not in unavailable_machines
                ]
                if not candidates:
                    candidates = list(task.eligible_machines)
                return min(
                    candidates,
                    key=lambda candidate: (
                        task.processing_times[candidate],
                        candidate,
                    ),
                )

            assignments = {}
            preferred_times = {}
            for row in model_result.get("schedule", []):
                inst_key = (
                    int(row["job_id"]),
                    int(row["operation_index"]),
                )
                real_key = operation_map.get(inst_key)
                if real_key is None:
                    continue
                real_job_id, real_op_id = real_key
                task = manager.simulator.jobs[real_job_id].tasks[real_op_id]
                if task.status in {"completed", "processing"}:
                    continue
                machine_id = int(row["machine_id"])
                if (
                    machine_id not in task.eligible_machines
                    or machine_id in unavailable_machines
                ):
                    machine_id = _fallback_machine_for_task(task)
                assignments[real_key] = machine_id
                preferred_times[real_key] = (
                    current_time + float(row.get("start_time", 0.0))
                )
                if not math.isfinite(preferred_times[real_key]):
                    raise ValueError("Solver returned a non-finite preferred start time")

            is_deferred = getattr(manager.simulator, "_isDeferredTask", None)
            for real_key in operation_map.values():
                if real_key in assignments:
                    continue
                real_job_id, real_op_id = real_key
                task = manager.simulator.jobs[real_job_id].tasks[real_op_id]
                if task.status not in {"pending", "scheduled", "blocked"}:
                    continue
                if callable(is_deferred) and is_deferred(real_key):
                    continue
                assignments[real_key] = _fallback_machine_for_task(task)

            if prepare_only:
                return {
                    "success": True, "assignments": assignments,
                    "preferred_start_times": preferred_times, "prepared_at": current_time,
                    "original_assignments": {
                        key: manager.simulator.jobs[key[0]].tasks[key[1]].assigned_machine
                        for key in assignments
                    },
                    "method": method_name, "config": applied_method_config,
                    "objectives": dict(model_result.get("objectives", {})),
                }
            manager.simulator.preferred_start_times.update(preferred_times)
            manager.simulator.preferred_machine_assignments.update(
                assignments
            )
            reoptimization = self._apply_all_process_assignments(
                manager,
                assignments,
                current_time=current_time,
            )
        except Exception:
            if not prepare_only:
                with manager.state.lock:
                    manager.state.status = "running"
            raise
        finally:
            if not prepare_only:
                manager.simulator.resume()

        reoptimization_calls.append(
            {
                "method": method_name,
                "config": applied_method_config,
                "process_id": 0,
                "process_ids": process_ids,
                "merged": True,
                "phase": phase,
                "objectives": dict(
                    model_result.get("objectives", {})
                ),
            }
        )
        return {
            "success": True,
            "optimizer": method_name.lower(),
            "reschedule_method": method_name,
            "merged_process_scheduling": True,
            "process_ids": process_ids,
            "assignment_count": len(assignments),
            "merged_objectives": model_result.get("objectives", {}),
            **reoptimization,
        }

    @staticmethod
    def _unblock_all_stages(simulator):
        for job in simulator.jobs:
            if job.is_canceled or job.job_id in getattr(
                simulator, "pending_manual_order_jobs", ()
            ):
                continue
            for task in job.tasks:
                if (
                    task.status == "blocked"
                    and not simulator._isDeferredTask((job.job_id, task.operation_id))
                ):
                    task.status = "pending"

    @classmethod
    def _apply_all_process_assignments(
        cls,
        manager,
        assignments,
        current_time,
        clamp_new_transport_to_now=False,
        preserve_unavailable_assignments=False,
        respect_ready_not_before=False,
    ):
        """Apply one combined assignment map to every process uniformly."""
        cls._unblock_all_stages(manager.simulator)
        result = manager.simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=current_time,
            stage_ids=None,
            clamp_new_transport_to_now=clamp_new_transport_to_now,
            preserve_unavailable_assignments=preserve_unavailable_assignments,
            respect_ready_not_before=respect_ready_not_before,
        )
        with manager.state.lock:
            manager.state.plan = [
                asdict(operation)
                for operation in manager.simulator.planned_operations
            ]
            manager.state.plan_revision += 1
            manager.state.status = "running"
            manager.state._update_simulator(manager.simulator)
        return result

    @classmethod
    def _recalculate_unfinished_times(
        cls,
        manager,
        current_time,
        injected_events,
        clamp_new_transport_to_now=False,
        ordered_released_keys=None,
        preferred_start_times=None,
    ):
        """Apply type-specific downtime constraints without changing methods."""
        simulator = manager.simulator
        unavailable_recovery_times = {}
        for machine in simulator.machines:
            recovery_time = getattr(machine, "recovery_time", None)
            unavailable = (
                machine.machine_status in {"failed", "repairing"}
                or recovery_time is not None
                and float(recovery_time) > float(current_time) + 1e-9
            )
            if unavailable and recovery_time is not None:
                unavailable_recovery_times[machine.machine_id] = float(recovery_time)
        for event in injected_events:
            recovery_time = event.get("recovery_time")
            machine_id = event.get("machine_id")
            if (
                recovery_time is not None
                and machine_id is not None
                and event.get("disposal_method") in {"wait", "migrate"}
            ):
                machine_id = int(machine_id)
                unavailable_recovery_times[machine_id] = max(
                    float(recovery_time),
                    unavailable_recovery_times.get(machine_id, 0.0),
                )

        for job in simulator.jobs:
            if job.is_canceled or job.job_id in getattr(
                simulator, "pending_manual_order_jobs", ()
            ):
                continue
            for task in job.tasks:
                if (
                    task.status in {"pending", "scheduled"}
                    and not simulator._isDeferredTask((job.job_id, task.operation_id))
                ):
                    machine_id = task.assigned_machine
                    recovery_time = unavailable_recovery_times.get(machine_id)
                    if recovery_time is not None:
                        task.ready_not_before = max(
                            float(task.ready_not_before or 0.0), recovery_time,
                        )

        cls._unblock_all_stages(simulator)
        assignments = {
            (job.job_id, task.operation_id): task.assigned_machine
            for job in simulator.jobs
            if not job.is_canceled
            for task in job.tasks
            if (
                task.status in {"pending", "scheduled"}
                and task.assigned_machine is not None
                and not simulator._isDeferredTask(
                    (job.job_id, task.operation_id)
                )
            )
        }
        for key, machine_id in (
            simulator._greedyUnfinishedAssignments().items()
        ):
            assignments.setdefault(key, machine_id)
        for job in simulator.jobs:
            if job.is_canceled or job.job_id in getattr(
                simulator, "pending_manual_order_jobs", ()
            ):
                continue
            for task in job.tasks:
                if task.status not in {"pending", "scheduled"}:
                    continue
                key = (job.job_id, task.operation_id)
                if simulator._isDeferredTask(key):
                    continue
                if key in assignments:
                    continue
                candidates = list(task.eligible_machines)
                if not candidates:
                    raise ValueError(
                        f"No eligible machine for task {task.task_id}."
                    )
                assignments[key] = min(
                    candidates,
                    key=lambda machine_id: (
                        task.processing_times[machine_id],
                        machine_id,
                    ),
                )
        for (job_id, operation_id), machine_id in assignments.items():
            task = simulator.jobs[job_id].tasks[operation_id]
            recovery_time = unavailable_recovery_times.get(machine_id)
            if recovery_time is not None:
                task.ready_not_before = max(
                    float(task.ready_not_before or 0.0), recovery_time,
                )
        if not assignments:
            return {"applied": False, "assignment_count": 0}
        # V3.2-P1-1: preserve interrupted_key (rank 0) followed by blocked_order
        # in original arrival order when rebuilding queues after stage-2 takeover.
        explicit_pref = {}
        if preferred_start_times:
            for k, v in preferred_start_times.items():
                explicit_pref[tuple(k)] = float(v)
        if ordered_released_keys:
            for rank, raw_key in enumerate(ordered_released_keys):
                key = tuple(raw_key)
                if key not in explicit_pref:
                    explicit_pref[key] = -1e9 + float(rank)
        effective_pref = explicit_pref if explicit_pref else None
        result = simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=current_time,
            stage_ids=None,
            preserve_unavailable_assignments=True,
            respect_ready_not_before=True,
            defer_unavailable=False,
            priority_times=effective_pref,
            preferred_start_times=effective_pref,
            clamp_new_transport_to_now=clamp_new_transport_to_now,
        )
        with manager.state.lock:
            manager.state.plan = [
                asdict(operation)
                for operation in simulator.planned_operations
            ]
            manager.state.plan_revision += 1
            manager.state.status = "running"
            manager.state._update_simulator(simulator)
        return {
            "applied": True,
            "assignment_count": len(assignments),
            **result,
        }

    @staticmethod
    def _build_merged_instance_spec(
        manager,
        *,
        only_unfinished=False,
        exclude_unavailable_machines=False,
        current_time=0.0,
    ):
        simulator = manager.simulator
        num_machines = len(simulator.machines)
        if exclude_unavailable_machines:
            unavailable_machines = {
                int(getattr(machine, "machine_id", idx))
                for idx, machine in enumerate(simulator.machines)
                if getattr(machine, "machine_status", "idle")
                in {"failed", "repairing"}
            }
        else:
            unavailable_machines = set()

        pending_manual_jobs = set(
            getattr(simulator, "pending_manual_order_jobs", ())
        )
        is_deferred = getattr(simulator, "_isDeferredTask", None)
        raw_job_rows = []
        energy_rows = []
        delivery_rows = [
            "# priority ready_time due_time earliness_cost tardiness_cost"
        ]
        operation_map = {}

        for job_idx, job in enumerate(simulator.jobs):
            real_job_id = int(getattr(job, "job_id", job_idx))
            if getattr(job, "is_canceled", False) or (
                real_job_id in pending_manual_jobs
            ):
                continue
            if only_unfinished:
                selected_tasks = [
                    task
                    for op_idx, task in enumerate(job.tasks)
                    if getattr(task, "status", "pending")
                    in {"pending", "scheduled", "blocked"}
                    and not (
                        callable(is_deferred)
                        and is_deferred(
                            (
                                real_job_id,
                                int(getattr(task, "operation_id", op_idx)),
                            )
                        )
                    )
                ]
            else:
                selected_tasks = list(job.tasks)

            if not selected_tasks:
                continue

            inst_job_idx = len(energy_rows)
            raw_values = [str(len(selected_tasks))]
            energy_values = [str(len(selected_tasks))]
            for inst_op_idx, task in enumerate(selected_tasks):
                real_op_id = int(getattr(task, "operation_id", inst_op_idx))
                operation_map[(inst_job_idx, inst_op_idx)] = (
                    real_job_id,
                    real_op_id,
                )
                options = sorted(
                    m
                    for m in task.eligible_machines
                    if m not in unavailable_machines
                )
                if not options:
                    options = sorted(task.eligible_machines)
                raw_values.append(str(len(options)))
                energy_values.append(str(len(options)))
                for machine_id in options:
                    raw_values.extend(
                        [
                            str(machine_id + 1),
                            str(
                                max(
                                    1,
                                    int(
                                        round(
                                            float(
                                                task.processing_times[
                                                    machine_id
                                                ]
                                            )
                                        )
                                    ),
                                )
                            ),
                        ]
                    )
                    energy_values.extend(
                        [
                            str(machine_id + 1),
                            str(
                                max(
                                    1,
                                    int(
                                        round(
                                            float(
                                                task.processing_energies[
                                                    machine_id
                                                ]
                                            )
                                        )
                                    ),
                                )
                            ),
                        ]
                    )
            raw_job_rows.append(" ".join(raw_values))
            energy_rows.append(" ".join(energy_values))

            weight = max(1, int(round(float(getattr(job, "priority", 1)))))
            if only_unfinished:
                first_task = selected_tasks[0]
                first_op_id = int(getattr(first_task, "operation_id", 0))
                if first_op_id == 0:
                    eff_ready = max(
                        float(current_time),
                        float(getattr(job, "ready_time", 0.0)),
                    )
                else:
                    predecessor = job.tasks[first_op_id - 1]
                    pred_end = (
                        simulator._taskEffectiveEnd(predecessor)
                        if hasattr(simulator, "_taskEffectiveEnd")
                        else float(current_time)
                    )
                    eff_ready = max(
                        float(current_time),
                        float(
                            pred_end
                            if pred_end is not None
                            else current_time
                        ),
                    )
                rel_ready = max(0, int(round(eff_ready - float(current_time))))
                rel_due = max(
                    rel_ready,
                    int(
                        round(
                            float(getattr(job, "due_time", 0.0))
                            - float(current_time)
                        )
                    ),
                )
            else:
                rel_ready = max(
                    0, int(round(float(getattr(job, "ready_time", 0.0))))
                )
                rel_due = max(
                    rel_ready,
                    int(round(float(getattr(job, "due_time", 0.0)))),
                )
            early_cost = max(
                0, int(round(float(getattr(job, "earliness_cost", 0.0))))
            )
            tardy_cost = max(
                0, int(round(float(getattr(job, "tardiness_cost", 0.0))))
            )
            delivery_rows.append(
                " ".join(
                    str(value)
                    for value in (
                        weight,
                        rel_ready,
                        rel_due,
                        early_cost,
                        tardy_cost,
                    )
                )
            )

        raw_rows = [f"{len(energy_rows)} {num_machines} 0", *raw_job_rows]
        additional_rows = [
            *energy_rows,
            *[
                " ".join(
                    str(max(0, int(round(float(value)))))
                    for value in row
                )
                for row in simulator.transport_time
            ],
            *[
                " ".join(
                    str(max(0, int(round(float(value)))))
                    for value in row
                )
                for row in simulator.transport_energy
            ],
        ]
        return {
            "raw_text": "\n".join(raw_rows) + "\n",
            "additional_text": "\n".join(additional_rows) + "\n",
            "delivery_text": "\n".join(delivery_rows) + "\n",
            "job_count": len(energy_rows),
            "operation_map": operation_map,
            "unavailable_machines": unavailable_machines,
        }

    @staticmethod
    def _build_merged_instance(manager):
        spec = ManagementEfficiencyRunner._build_merged_instance_spec(
            manager,
            only_unfinished=False,
            exclude_unavailable_machines=False,
            current_time=0.0,
        )
        return (
            spec["raw_text"],
            spec["additional_text"],
            spec["delivery_text"],
        )

    @staticmethod
    def _compute_initial_process_assignments(
        manager,
        method_name,
        method_config,
        process_id,
    ):
        from simulator.reoptimization import (
            _build_lns_request,
            _select_process_source,
        )

        _, process_source = _select_process_source(
            manager,
            process_id,
        )
        process_tasks = [
            task
            for job in manager.simulator.jobs
            if not job.is_canceled
            for task in job.tasks
            if task.stage_id == int(process_id)
        ]
        operation_map = {
            (task.job_id, task.stage_operation_id): task.operation_id
            for task in process_tasks
        }
        machine_offset = int(process_source.get("machine_offset", 0))

        def normalized_schedule_assignments(rows):
            assignments = {}
            for row in rows:
                stage_key = (
                    int(row["job_id"]),
                    int(row["operation_index"]),
                )
                operation_id = operation_map.get(stage_key)
                if operation_id is None:
                    continue
                task = manager.simulator.jobs[stage_key[0]].tasks[
                    operation_id
                ]
                machine_id = int(row["machine_id"]) + machine_offset
                if machine_id not in task.eligible_machines:
                    machine_id = min(
                        task.eligible_machines,
                        key=lambda candidate: (
                            task.processing_times[candidate],
                            candidate,
                        ),
                    )
                assignments[(stage_key[0], operation_id)] = machine_id
                manager.simulator.preferred_start_times[
                    (stage_key[0], operation_id)
                ] = float(row.get("start_time", 0.0))
            return assignments

        if method_name == "Greedy":
            return {
                (task.job_id, task.operation_id): min(
                    task.eligible_machines,
                    key=lambda machine_id: (
                        task.processing_times[machine_id],
                        machine_id,
                    ),
                )
                for task in process_tasks
            }

        if method_name == "DRL":
            _, assignments = manager._request_drl_assignments(
                num_samples=method_config.get("num_samples", 1),
                seed=method_config.get(
                    "seed",
                    int(manager.simulator.seed),
                ),
                process_id=process_id,
            )
            return assignments

        if method_name == "HLS":
            from simulator.dataset import load_model_additional_text

            request = {
                "raw_lines": Path(
                    process_source["raw_file"]
                ).read_text(encoding="utf-8"),
                "additional_lines": load_model_additional_text(
                    process_source["raw_file"],
                    process_source["additional_file"],
                    process_source.get("delivery_cost_file"),
                ),
                "instance_name": process_source["id"],
                "seed": method_config.get(
                    "seed",
                    int(manager.simulator.seed),
                ),
                **{
                    key: value
                    for key, value in method_config.items()
                    if key != "seed"
                },
            }
            model_result = manager._get_hls_scheduler().predict(request)
            return normalized_schedule_assignments(
                model_result.get("schedule", [])
            )

        if method_name == "LNS":
            from simulator.drl_lns import solve_drl_lns

            request = _build_lns_request(
                manager,
                process_source,
                process_id,
                method_config,
            )
            if manager.drl_lns_solver_factory is not None:
                model_result = manager.drl_lns_solver_factory(**request)
            else:
                model_result = solve_drl_lns(**request)
            return normalized_schedule_assignments(
                model_result.get("schedule", [])
            )

        if method_name == "IAC":
            model_result = manager.construct_schedule(
                dataset_id=manager.selected_source["id"],
                process_id=process_id,
                method=method_config.get(
                    "method",
                    "InfluenceAwareConstruct",
                ),
            )
            return {
                (
                    int(row["job_id"]),
                    operation_map[
                        (
                            int(row["job_id"]),
                            int(row["operation_id"]),
                        )
                    ],
                ): int(row["machine_id"]) + machine_offset
                for row in model_result.get("schedule", {}).get(
                    "operations",
                    [],
                )
                if (
                    int(row["job_id"]),
                    int(row["operation_id"]),
                ) in operation_map
            }
        raise ValueError(f"Unsupported initial scheduling method: {method_name}")

    def _run_scenario(
        self,
        manager,
        config,
        state,
        reoptimization_calls,
        event_plan=None,
        progress_callback=None,
        progress_range=(0, 100),
        progress_stage="运行场景",
        progress_horizon=None,
        progress_mode=None,
    ):
        simulator = manager.simulator
        event_type_order = {
            "order_insert": 0,
            "l2_physical_anomaly": 1,
            "l2_anomaly_detected": 2,
        }
        pending = sorted(
            [dict(event) for event in (event_plan or [])],
            key=lambda item: (
                float(item["time"]),
                event_type_order.get(str(item["type"]), 5),
                str(item["type"]),
            ),
        )
        pending_index = 0
        max_time = config.get("max_simulation_time")
        max_time = (
            None
            if max_time in {None, ""}
            else float(max_time)
        )
        simulator.updateEventQueue()
        steps = 0
        termination_reason = None

        def handle_simulator_event(event):
            nonlocal steps
            simulator.curr_time = max(
                simulator.curr_time,
                event.timestamp,
            )
            simulator.pending_event_timestamp = event.timestamp
            try:
                simulator.handleEvent(event)
            finally:
                simulator.pending_event_timestamp = None
            simulator.updateEventQueue()
            steps += 1
            if progress_callback is not None and steps % 25 == 0:
                fraction = 0.0
                if progress_horizon:
                    fraction = min(
                        0.98,
                        max(
                            0.0,
                            float(simulator.curr_time)
                            / float(progress_horizon),
                        ),
                    )
                range_start, range_end = progress_range
                progress_callback(
                    {
                        "stage": progress_stage,
                        "progress": (
                            range_start
                            + (range_end - range_start) * fraction
                        ),
                        "current_time": float(simulator.curr_time),
                        "horizon": progress_horizon,
                        "mode": progress_mode,
                        "job_state_counts": _job_state_progress(
                            simulator
                        ),
                    }
                )

        while True:
            simulator._discardStaleTransportEvents()
            current_time = float(simulator.curr_time)
            if max_time is not None and current_time > max_time:
                termination_reason = "max_time_exceeded"
                break
            if not simulator.event_queue and pending_index >= len(pending):
                break
            if steps >= MAX_SIMULATION_EVENTS:
                termination_reason = "max_events_exceeded"
                break

            next_scenario_time = (
                float(pending[pending_index]["time"])
                if pending_index < len(pending)
                else float("inf")
            )
            dispatch_simulator_event = (
                simulator.event_queue
                and float(simulator.event_queue[0].timestamp)
                < next_scenario_time - 1e-9
            )
            next_event_time = (
                float(simulator.event_queue[0].timestamp)
                if dispatch_simulator_event else next_scenario_time
            )
            if max_time is not None and next_event_time > max_time:
                termination_reason = "max_time_exceeded"
                break
            if dispatch_simulator_event:
                handle_simulator_event(simulator.event_queue.pop(0))
                continue

            if pending_index >= len(pending):
                break
            scheduled_event = pending[pending_index]
            event_time = float(scheduled_event["time"])
            if event_time + 1e-9 < simulator.curr_time:
                pending_index += 1
                continue
            simulator.curr_time = event_time
            simulator.pending_event_timestamp = event_time
            try:
                self._inject_event(
                    manager,
                    config,
                    state,
                    reoptimization_calls,
                    scheduled_event=scheduled_event,
                )
            finally:
                simulator.pending_event_timestamp = None
            pending_index += 1
            simulator.updateEventQueue()
            steps += 1
            if progress_callback is not None and steps % 25 == 0:
                fraction = 0.0
                if progress_horizon:
                    fraction = min(
                        0.98,
                        max(
                            0.0,
                            float(simulator.curr_time)
                            / float(progress_horizon),
                        ),
                    )
                range_start, range_end = progress_range
                progress_callback(
                    {
                        "stage": progress_stage,
                        "progress": (
                            range_start
                            + (range_end - range_start) * fraction
                        ),
                        "current_time": float(simulator.curr_time),
                        "horizon": progress_horizon,
                        "mode": progress_mode,
                        "job_state_counts": _job_state_progress(
                            simulator
                        ),
                    }
                )

        simulator._discardStaleTransportEvents()
        residual = simulator.has_unnoticed_anomalies() or bool(simulator.unnoticed_suspended_task_keys) or any(
            getattr(task, "suspended_unnoticed", False) for job in simulator.jobs for task in job.tasks
        )
        cleanup_reason = (
            "truncated_by_max_simulation_time" if termination_reason == "max_time_exceeded"
            else "truncated_by_max_events" if termination_reason == "max_events_exceeded"
            else "truncated_by_event_queue_exhaustion"
        )
        cleaned_ids = simulator.clear_unnoticed_anomalies_on_horizon_timeout()
        cleaned_keys = set(simulator.last_unnoticed_cleanup_keys)
        state.setdefault("truncated_timeout_source_ids", []).extend(cleaned_ids)
        anomaly_records = state.setdefault("anomaly_records", {})
        for rec in anomaly_records.values():
            if (rec.machine_id, rec.source_anomaly_id) in cleaned_keys:
                rec.truncated_at_horizon = True
                rec.timeout_or_obsolete_reason = cleanup_reason
                rec.outcome = rec.outcome or "fn"
        if termination_reason in {"max_time_exceeded", "max_events_exceeded"}:
            cutoff = float(max_time) if termination_reason == "max_time_exceeded" else float(simulator.curr_time)
            for planned in event_plan or []:
                if planned["type"] not in {"l2_physical_anomaly", "l2_anomaly_detected"}:
                    continue
                source_id = planned.get("source_anomaly_id")
                machine_id = int(planned["machine_id"])
                rec = next((r for r in anomaly_records.values() if
                            r.source_anomaly_id == source_id and r.machine_id == machine_id), None)
                if (float(planned["time"]) <= cutoff and rec is not None
                        and (planned["type"] == "l2_physical_anomaly" or rec.t_detected is not None)):
                    continue
                if rec is None and planned["type"] == "l2_physical_anomaly":
                    payload = planned.get("payload") or {}
                    rec = AnomalyLifecycleRecord(
                        **state.get("ledger_context", {}),
                        source_anomaly_id=source_id, machine_id=machine_id,
                        global_machine_id=machine_id, process_id=int(planned.get("process_id", 1)),
                        requested_machine_id=payload.get("requested_machine_id"),
                        local_machine_id=payload.get("local_machine_id"),
                        resolved_machine_id=payload.get("resolved_machine_id"),
                        t_occ=float(planned["time"]), true_anomaly_type=planned.get("anomaly_type"),
                        true_duration=float(planned["duration"]),
                        raw_true_class=planned.get("raw_true_class"),
                    )
                    anomaly_records[(machine_id, source_id)] = rec
                if rec is not None:
                    rec.truncated_at_horizon = True
                    rec.timeout_or_obsolete_reason = cleanup_reason
                    if (planned.get("payload") or {}).get("detection_source") == "miss_timeout":
                        rec.outcome = "fn"
                    else:
                        rec.outcome = rec.outcome or "truncated"
        for machine_id in range(len(simulator.machines)):
            workflow = getattr(simulator, "manual_control_workflow", None)
            if workflow is not None:
                for rec in list(anomaly_records.values()):
                    if (rec.machine_id, rec.source_anomaly_id) in cleaned_keys and rec.machine_id == machine_id:
                        workflow.cancel_source_anomaly(simulator, rec.source_anomaly_id, cleanup_reason,
                                                       simulator.curr_time, machine_id=machine_id)
        had_pending_commands = bool(simulator.pending_closed_loop_commands)
        simulator.pending_closed_loop_commands.clear()
        diagnostics = simulator.collectCompletionDiagnostics()
        incomplete = bool(
            diagnostics["incomplete_count"]
            or diagnostics["pending_manual_order_jobs"] or residual or had_pending_commands
        )
        if termination_reason is None:
            if steps >= MAX_SIMULATION_EVENTS and (
                simulator.event_queue or pending_index < len(pending) or incomplete
            ):
                termination_reason = "max_events_exceeded"
            elif incomplete:
                termination_reason = "incomplete_queue_exhausted"
            else:
                termination_reason = "completed"
        return {
            "completed": termination_reason == "completed",
            "termination_reason": termination_reason,
            **diagnostics,
            "cleanup_reason": cleanup_reason if residual else None,
            "cleaned_unnoticed_source_ids": list(cleaned_ids),
            "terminated_at": float(simulator.curr_time),
        }

    def _inject_event(
        self,
        manager,
        config,
        state,
        reoptimization_calls,
        scheduled_event,
    ):
        action = scheduled_event["type"]
        simulator = manager.simulator
        workflow = getattr(simulator, "manual_control_workflow", None)
        if action == "l2_physical_anomaly":
            now = float(simulator.curr_time)
            phys_event = MachinePhysicalAnomalyEvent(
                simulator.newEventId(),
                now,
                int(scheduled_event["machine_id"]),
                scheduled_event["anomaly_type"],
                int(scheduled_event["duration"]),
                source_anomaly_id=scheduled_event["source_anomaly_id"],
                process_id=int(scheduled_event.get("process_id", 1)),
                raw_true_class=scheduled_event.get("raw_true_class"),
                disposal_method=scheduled_event.get("disposal_method"),
                insert_source=scheduled_event.get("insert_source", "truth_schedule"),
                payload=dict(scheduled_event.get("payload") or {}),
            )
            simulator.addEvent(phys_event)
            return
        if action == "l2_anomaly_detected":
            now = float(simulator.curr_time)
            det_event = AnomalyDetectedEvent(
                simulator.newEventId(),
                now,
                int(scheduled_event["machine_id"]),
                source_anomaly_id=scheduled_event.get("source_anomaly_id"),
                process_id=int(scheduled_event.get("process_id", 1)),
                detected_by=str(scheduled_event.get("detected_by", "ai")),
                is_fp=bool(scheduled_event.get("is_fp", False)),
                anomaly_type=scheduled_event.get("anomaly_type"),
                duration=scheduled_event.get("duration"),
                disposal_method=scheduled_event.get("disposal_method"),
                raw_pred_class=scheduled_event.get("raw_pred_class"),
                payload=dict(scheduled_event.get("payload") or {}),
            )
            simulator.addEvent(det_event)
            return
        if action == "order_insert":
            event_seed = int(
                scheduled_event.get(
                    "seed",
                    int(config["seed"]) + len(state["inserted_order_ids"]),
                )
            )
            if workflow is not None:
                now = float(simulator.curr_time)
                order_event = OrderInsertEvent(
                    simulator.newEventId(),
                    now,
                    seed=event_seed,
                    source="manual",
                    reschedule=False,
                    job_count=int(scheduled_event["job_count"]),
                )
                staged = simulator.stageOrderInsertForManualApproval(
                    current_time=now,
                    seed=event_seed,
                    order_source="manual",
                    job_count=int(scheduled_event["job_count"]),
                )
                order_event.order_id = staged.get("order_id")
                order_event.job_ids = list(staged.get("job_ids", []))
                order_event.job_count = int(staged.get("job_count", 0))
                order_event.result = staged
                state["event_counts"][type(order_event).__name__] += 1
                state["event_timeline"].append(
                    {
                        "event_id": int(order_event.id),
                        "timestamp": now,
                        "trigger": "order_insert",
                        "details": {
                            "order_source": order_event.order_source,
                            "order_id": order_event.order_id,
                            "job_count": order_event.job_count,
                            "job_ids": list(order_event.job_ids),
                        },
                    }
                )
                order_id = staged.get("order_id")
                if order_id is not None:
                    state["inserted_order_ids"].append(order_id)
                state["inserted_order_specs"].append(
                    {
                        "time": now,
                        "order_id": order_id,
                        "job_count": int(staged.get("job_count", 0)),
                        "job_ids": list(staged.get("job_ids", [])),
                    }
                )
                staged["trigger_event_id"] = int(order_event.id)
                staged["trigger_timestamp"] = now
                workflow.on_order_insert(simulator, staged, now)
                return

            result = manager.submit_random_jobs(
                seed=event_seed,
                order_source="manual",
                process_id=1,
                job_count=int(scheduled_event["job_count"]),
            )
            order_id = result.get("order_id")
            if order_id is not None:
                state["inserted_order_ids"].append(order_id)
            state["inserted_order_specs"].append(
                {
                    "time": float(simulator.curr_time),
                    "order_id": order_id,
                    "job_count": int(result.get("submitted_job_count", 0)),
                    "job_ids": list(result.get("order_job_ids", [])),
                }
            )
            return
        if action == "cached_equipment_anomaly":
            reoptimization_count_before = len(reoptimization_calls)
            if workflow is not None:
                now = float(simulator.curr_time)
                machine_id = int(scheduled_event["machine_id"])
                mach_before = simulator.machines[machine_id]
                if mach_before.machine_status in {"failed", "repairing"}:
                    state["cached_anomaly_applications"].append(
                        {
                            **dict(scheduled_event),
                            "applied": False,
                            "reason": "active_anomaly",
                        }
                    )
                    return
                anom_event = MachineAnomalyEvent(
                    simulator.newEventId(),
                    now,
                    machine_id,
                    scheduled_event["anomaly_type"],
                    int(scheduled_event["duration"]),
                    disposal_method=scheduled_event["disposal_method"],
                    insert_source="detection",
                )
                try:
                    simulator.handleEvent(anom_event)
                except ValueError as exc:
                    if "already has an active anomaly" in str(exc):
                        state["cached_anomaly_applications"].append(
                            {
                                **dict(scheduled_event),
                                "applied": False,
                                "reason": "active_anomaly",
                            }
                        )
                        return
                    raise
                result = dict(anom_event.result or {})
                time_recalculated = False
                disposal = result.get("disposal_method")
                if disposal in {"wait", "migrate", "reoptimize"}:
                    recalculated = self._recalculate_unfinished_times(
                        manager,
                        current_time=now,
                        injected_events=[
                            {
                                "machine_id": machine_id,
                                "disposal_method": "wait",
                                "recovery_time": result.get("recovery_time"),
                            }
                        ],
                    )
                    time_recalculated = bool(recalculated.get("applied"))
                result["trigger_event_id"] = int(anom_event.id)
                result["trigger_timestamp"] = now
                workflow.on_machine_anomaly(simulator, result, now)
                state["cached_anomaly_applications"].append(
                    {
                        **dict(scheduled_event),
                        "applied": True,
                        "reoptimization_triggered": False,
                        "time_recalculated": time_recalculated,
                        "result": {
                            "event_id": int(anom_event.id),
                            "machine_status": result.get("machine_status"),
                            "recovery_time": result.get("recovery_time"),
                            "disposal_method": disposal,
                        },
                    }
                )
                return

            try:
                result = manager.handle_machine_anomaly(
                    int(scheduled_event["machine_id"]),
                    scheduled_event["anomaly_type"],
                    int(scheduled_event["duration"]),
                    insert_source="detection",
                    disposal_method=scheduled_event[
                        "disposal_method"
                    ],
                )
            except ValueError as exc:
                if "already has an active anomaly" in str(exc):
                    state["cached_anomaly_applications"].append(
                        {
                            **dict(scheduled_event),
                            "applied": False,
                            "reason": "active_anomaly",
                        }
                    )
                    return
                raise
            reoptimized = (
                len(reoptimization_calls)
                > reoptimization_count_before
            )
            time_recalculated = False
            if not reoptimized:
                recalculated = self._recalculate_unfinished_times(
                    manager,
                    current_time=float(simulator.curr_time),
                    injected_events=[
                        {
                            "machine_id": int(
                                scheduled_event["machine_id"]
                            ),
                            "disposal_method": scheduled_event[
                                "disposal_method"
                            ],
                            "recovery_time": result.get(
                                "recovery_time"
                            ),
                        }
                    ],
                )
                time_recalculated = bool(
                    recalculated.get("applied")
                )
            state["cached_anomaly_applications"].append(
                {
                    **dict(scheduled_event),
                    "applied": True,
                    "reoptimization_triggered": reoptimized,
                    "time_recalculated": time_recalculated,
                    "result": {
                        "event_id": result.get("event_id"),
                        "machine_status": result.get("machine_status"),
                        "recovery_time": result.get("recovery_time"),
                        "disposal_method": result.get(
                            "disposal_method"
                        ),
                    },
                }
            )
            return
        if action == "equipment_detection":
            process_id = int(scheduled_event["process_id"])
            machine_offset, machine_count = _process_machine_range(
                simulator,
                process_id,
            )
            model_time = max(0, int(round(simulator.curr_time)))
            prediction, model_error = self._detection_prediction(
                manager,
                process_id,
                model_time,
                machine_count,
            )
            if model_error is not None:
                state["equipment_model_failures"].append(
                    {
                        "process_id": process_id,
                        "time": float(simulator.curr_time),
                        "model_time": model_time,
                        "machine_count": machine_count,
                        "error": model_error,
                        "fallback": "skip_detection_event",
                    }
                )
                return
            predictions = prediction.get("predictions", [])
            if workflow is not None:
                now = float(simulator.curr_time)
                injected_machine_ids = []
                injected_events = []
                handled_local_ids = set()
                handled_fault_event_ids = state.setdefault("handled_fault_event_ids", set())
                skipped_alarms = 0
                for item in predictions:
                    if not isinstance(item, dict) or not item.get("is_alarm"):
                        continue
                    local_id, machine_id, invalid_reason = _resolve_process_machine_id(
                        item.get("machine_id"),
                        machine_offset,
                        machine_count,
                        total_machine_count=len(simulator.machines),
                    )
                    if invalid_reason is not None:
                        skipped_alarms += 1
                        continue
                    raw_fault_id = item.get("fault_event_id")
                    fault_key = None
                    if raw_fault_id is not None and str(raw_fault_id).strip():
                        fault_key = (process_id, machine_id, str(raw_fault_id).strip())
                        if fault_key in handled_fault_event_ids:
                            continue
                    if local_id in handled_local_ids:
                        continue
                    mach = simulator.machines[machine_id]
                    if (
                        mach.anomaly_type is not None
                        or mach.machine_status in {"failed", "repairing", "degraded"}
                    ):
                        continue
                    if mach.machine_status in {"unnoticed_stopped", "unnoticed_degraded"}:
                        # Stage-2 takeover for an active unnoticed anomaly.
                        handled_local_ids.add(local_id)
                        ack_res = simulator.acknowledgeUnnoticedAnomaly(
                            machine_id,
                            detected_at=now,
                            insert_source="detection",
                        )
                        if ack_res.get("accepted"):
                            injected_machine_ids.append(machine_id)
                            injected_events.append(
                                {
                                    "machine_id": machine_id,
                                    "disposal_method": ack_res.get("disposal_method"),
                                    "recovery_time": ack_res.get("recovery_time"),
                                    "ordered_released_keys": ack_res.get(
                                        "ordered_released_keys", []
                                    ),
                                }
                            )
                            ack_res["trigger_timestamp"] = now
                            workflow.on_machine_anomaly(simulator, ack_res, now)
                        continue
                    handled_local_ids.add(local_id)
                    raw_type = item.get("anomaly_type")
                    try:
                        anomaly = MachineAnomalyType.normalize(raw_type)
                    except (TypeError, ValueError):
                        rng = random.Random(
                            int(config["anomaly_seed"])
                            + model_time * 104729
                            + machine_id * 1000003
                        )
                        anomaly = rng.choice(list(MachineAnomalyType))
                    try:
                        duration = validate_machine_anomaly_duration(
                            anomaly,
                            item.get(
                                "recommended_duration",
                                MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly],
                            ),
                        )
                    except (TypeError, ValueError):
                        duration = MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly]
                    try:
                        disposal_method = normalize_machine_anomaly_disposal(
                            item.get("disposal_method", item.get("recommended_method")),
                            anomaly,
                        ).value
                    except (TypeError, ValueError):
                        disposal_method = DEFAULT_DISPOSAL_BY_ANOMALY[anomaly].value
                    anom_event = MachineAnomalyEvent(
                        simulator.newEventId(),
                        now,
                        machine_id,
                        anomaly.value,
                        int(duration),
                        disposal_method=disposal_method,
                        insert_source="detection",
                    )
                    simulator.handleEvent(anom_event)
                    if fault_key is not None:
                        handled_fault_event_ids.add(fault_key)
                    res = dict(anom_event.result or {})
                    res["trigger_event_id"] = int(anom_event.id)
                    res["trigger_timestamp"] = now
                    injected_machine_ids.append(machine_id)
                    injected_events.append(
                        {
                            "machine_id": machine_id,
                            "disposal_method": res.get("disposal_method"),
                            "recovery_time": res.get("recovery_time"),
                        }
                    )
                    workflow.on_machine_anomaly(simulator, res, now)
                time_recalculated = False
                wait_updates = [
                    {
                        "machine_id": ev["machine_id"],
                        "disposal_method": "wait",
                        "recovery_time": ev.get("recovery_time"),
                        "ordered_released_keys": list(ev.get("ordered_released_keys") or []),
                    }
                    for ev in injected_events
                    if ev.get("disposal_method") in {"wait", "migrate", "reoptimize"}
                ]
                if wait_updates:
                    recalculated = self._recalculate_unfinished_times(
                        manager,
                        current_time=now,
                        injected_events=wait_updates,
                        ordered_released_keys=[
                            key for ev in wait_updates for key in ev["ordered_released_keys"]
                        ],
                    )
                    time_recalculated = bool(recalculated.get("applied"))
                state["equipment_model_checks"].append(
                    {
                        "time": now,
                        "process_id": process_id,
                        "model_time": int(prediction.get("t", model_time)),
                        "prediction_count": len(predictions),
                        "alarm_count": sum(
                            bool(item.get("is_alarm"))
                            for item in predictions
                            if isinstance(item, dict)
                        ),
                        "skipped_alarm_count": skipped_alarms,
                        "injected_machine_ids": injected_machine_ids,
                        "reoptimization_triggered": False,
                        "time_recalculated": time_recalculated,
                        "disposal_methods": [
                            ev.get("disposal_method") for ev in injected_events
                        ],
                    }
                )
                return

            reoptimization_count_before = len(reoptimization_calls)
            injection = manager.handle_prediction_alarms(
                int(
                    scheduled_event.get(
                        "detection_key",
                        model_time,
                    )
                ),
                predictions,
                process_id=process_id,
            )
            injected_events = injection.get("injected_events", [])
            reoptimized = (
                len(reoptimization_calls) > reoptimization_count_before
            )
            time_recalculated = False
            if (
                injected_events
                and not reoptimized
            ):
                recalculated = self._recalculate_unfinished_times(
                    manager,
                    current_time=float(simulator.curr_time),
                    injected_events=injected_events,
                )
                time_recalculated = bool(recalculated.get("applied"))
            state["equipment_model_checks"].append(
                {
                    "time": float(simulator.curr_time),
                    "process_id": process_id,
                    "model_time": int(
                        prediction.get("t", model_time)
                    ),
                    "prediction_count": len(predictions),
                    "alarm_count": sum(
                        bool(item.get("is_alarm"))
                        for item in predictions
                        if isinstance(item, dict)
                    ),
                    "injected_machine_ids": list(
                        injection.get("injected_machine_ids", [])
                    ),
                    "reoptimization_triggered": (
                        reoptimized
                    ),
                    "time_recalculated": time_recalculated,
                    "disposal_methods": [
                        event.get("disposal_method")
                        for event in injected_events
                    ],
                }
            )
            return
        raise ValueError(f"Unknown scenario action: {action}")

    @staticmethod
    def _compare(manual, closed_loop):
        def ratio(closed_value, manual_value):
            rate = optimization_rate(manual_value, closed_value)
            return None if rate is None else -rate

        makespan_change = ratio(
            closed_loop.get("makespan"),
            manual.get("makespan"),
        )
        energy_change = ratio(
            closed_loop.get("energy"),
            manual.get("energy"),
        )
        penalty_change = ratio(
            closed_loop.get("penalty"),
            manual.get("penalty"),
        )
        return {
            "makespan_change_percent": makespan_change,
            "energy_change_percent": energy_change,
            "penalty_change_percent": penalty_change,
            "makespan_optimization_rate": None if makespan_change is None else -makespan_change,
            "energy_optimization_rate": None if energy_change is None else -energy_change,
            "penalty_optimization_rate": None if penalty_change is None else -penalty_change,
            "finished_jobs_delta": (
                closed_loop["finished_jobs"]
                - manual["finished_jobs"]
            ),
            "reoptimization_count_delta": (
                closed_loop["reoptimization_count"]
                - manual["reoptimization_count"]
            ),
            "runtime_delta_seconds": round(
                closed_loop["runtime_seconds"]
                - manual["runtime_seconds"],
                3,
            ),
        }
