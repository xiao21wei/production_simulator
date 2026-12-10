"""Run management-mode comparison scenarios.

The feature intentionally keeps the comparison away from the live monitor and
model-test pages.  Each mode runs in an isolated ``SimulationManager`` with a
fresh simulator.  The manual mode forces every scheduler-triggering case to
``Greedy``, while the closed-loop mode uses HLS for all scheduling actions.
"""

from __future__ import annotations

import copy
import json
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
from simulator.event import (
    MachineAnomalyEvent,
    MachineRecoveryEvent,
    OrderInsertEvent,
)
from simulator.human_control import (
    ManualControlWorkflow,
    default_manual_control_config,
    validate_manual_control_config,
)
from simulator.simulator import Simulator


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
TEST_MODES = (
    "event_driven",
    "cached_anomaly_replay",
)
DEFAULT_EQUIPMENT_ANOMALY_TYPES = tuple(
    anomaly.value for anomaly in MachineAnomalyType
)


def _equipment_anomaly_types(equipment_config):
    configured = equipment_config.get(
        "anomaly_types",
        DEFAULT_EQUIPMENT_ANOMALY_TYPES,
    )
    return {
        MachineAnomalyType.normalize(value).value
        for value in configured
    }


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
            },
            "material_anomaly": {
                "automatic_handling": True,
            },
        },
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
                "seed": 2,
                "total_time_seconds": 30,
                "search_mode": 0.75,
                "random_strategy": 0.3,
                "max_repeat_count": 100000,
                "max_iter_count": 200,
                "population_size": 96,
                "tabu_length": 60,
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


def _as_method(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string.")
    normalized = value.strip()
    if normalized not in SCHEDULER_METHODS:
        raise ValueError(
            f"{label} must be one of: {', '.join(SCHEDULER_METHODS)}."
        )
    return normalized


def validate_comparison_config(config):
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
    equipment_anomaly.setdefault("reoptimization_cooldown", 0)
    equipment_anomaly.setdefault(
        "anomaly_types",
        [
            "short_failure",
            "medium_failure",
            "long_failure",
            "degraded",
        ],
    )
    equipment_anomaly.setdefault("reoptimize_on_recovery", True)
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
    equipment_anomaly["reoptimization_cooldown"] = (
        _as_positive_number(
            equipment_anomaly["reoptimization_cooldown"],
            "equipment_anomaly.reoptimization_cooldown",
        )
    )
    configured_anomaly_types = equipment_anomaly["anomaly_types"]
    if (
        not isinstance(configured_anomaly_types, list)
        or not configured_anomaly_types
    ):
        raise ValueError(
            "equipment_anomaly.anomaly_types must be a non-empty list."
        )
    equipment_anomaly["anomaly_types"] = list(
        dict.fromkeys(
            MachineAnomalyType.normalize(value).value
            for value in configured_anomaly_types
        )
    )
    equipment_anomaly["reoptimize_on_recovery"] = _as_bool(
        equipment_anomaly["reoptimize_on_recovery"],
        True,
    )

    material_anomaly.setdefault("enabled", True)
    material_anomaly.setdefault("automatic_handling", True)
    material_anomaly["enabled"] = _as_bool(
        material_anomaly["enabled"]
    )
    material_anomaly["automatic_handling"] = _as_bool(
        material_anomaly["automatic_handling"]
    )
    material_anomaly["automatic_handling"] = True
    replenishment_target_factor = material_anomaly.get(
        "replenishment_target_factor"
    )
    if replenishment_target_factor is not None:
        replenishment_target_factor = float(
            _as_positive_number(
                replenishment_target_factor,
                "material_anomaly.replenishment_target_factor",
            )
        )
        if replenishment_target_factor <= 0:
            raise ValueError(
                "material_anomaly.replenishment_target_factor "
                "must be positive."
            )
    material_anomaly = {
        "enabled": material_anomaly["enabled"],
        "automatic_handling": True,
    }
    if replenishment_target_factor is not None:
        material_anomaly["replenishment_target_factor"] = (
            replenishment_target_factor
        )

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
            closed_loop.get(field, "Greedy"),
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
    hls_time = _as_positive_number(
        method_options["HLS"].get("total_time_seconds", 30),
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

    config.update(
        {
            "seed": seed,
            "test_mode": test_mode,
            "anomaly_seed": anomaly_seed,
            "dataset_ids": dataset_ids,
            "initial_schedule_strategy": initial_schedule_strategy,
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


def aggregate_comparison_results(results):
    successful = [
        result for result in results
        if _is_valid_completed_comparison(result)
    ]
    if not successful:
        return {
            "success": False,
            "manual": {},
            "closed_loop": {},
            "comparison": {},
        }

    def average(results_for_mode, key):
        values = [
            float(result[key])
            for result in results_for_mode
            if result.get(key) is not None
        ]
        return sum(values) / len(values) if values else 0.0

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
                len(result.get("equipment_model_checks", []))
                for result in mode_results
            ),
            "equipment_model_alarm_count": sum(
                int(check.get("alarm_count", 0))
                for result in mode_results
                for check in result.get("equipment_model_checks", [])
            ),
            "equipment_model_failure_count": sum(
                len(result.get("equipment_model_failures", []))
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
        float(
            result.get("baseline", {}).get(
                "manual_makespan",
                0.0,
            )
        )
        for result in successful
    ]
    baseline_closed_makespans = [
        float(
            result.get("baseline", {}).get(
                "closed_loop_makespan",
                0.0,
            )
        )
        for result in successful
    ]
    anomaly_horizons = [
        float(result.get("anomaly_horizon", 0.0))
        for result in successful
    ]
    anomaly_plans = [
        {
            "dataset_id": result.get("dataset_id"),
            "anomaly_horizon": result.get("anomaly_horizon"),
            "events": result.get("anomaly_plan", []),
        }
        for result in successful
    ]

    def average_optimization_rate(objective_key):
        values = []
        for result in successful:
            manual_value = float(result["manual"][objective_key])
            closed_value = float(result["closed_loop"][objective_key])
            if manual_value == 0:
                continue
            values.append(
                (manual_value - closed_value)
                / abs(manual_value)
                * 100
            )
        return sum(values) / len(values) if values else 0.0

    makespan_optimization_rate = average_optimization_rate(
        "makespan"
    )
    energy_optimization_rate = average_optimization_rate(
        "energy"
    )
    penalty_optimization_rate = average_optimization_rate(
        "penalty"
    )
    comparison = {
        "makespan_change_percent": round(
            -makespan_optimization_rate,
            2,
        ),
        "energy_change_percent": round(
            -energy_optimization_rate,
            2,
        ),
        "penalty_change_percent": round(
            -penalty_optimization_rate,
            2,
        ),
        "makespan_optimization_rate": round(
            makespan_optimization_rate,
            2,
        ),
        "makespan_optimization_target": 30.0,
        "makespan_target_met": makespan_optimization_rate >= 30.0,
        "energy_optimization_rate": round(
            energy_optimization_rate,
            2,
        ),
        "penalty_optimization_rate": round(
            penalty_optimization_rate,
            2,
        ),
        "rate_aggregation": (
            "mean_of_per_instance_rates_from_raw_objectives"
        ),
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
    return {
        "success": True,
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
            "raw_alarm_count": sum(
                int(
                    result.get("anomaly_cache_summary", {}).get(
                        "raw_alarm_count",
                        0,
                    )
                )
                for result in successful
            ),
            "duplicate_report_count": sum(
                int(
                    result.get("anomaly_cache_summary", {}).get(
                        "duplicate_report_count",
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
    }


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
        self._detection_service_locks = {}
        self._detection_service_locks_guard = threading.Lock()

    def _detection_prediction(
        self,
        manager,
        process_id,
        detection_time,
        machine_count,
    ):
        """Request one process model without overloading its single worker."""
        provider = manager.detection_data_for_process(process_id)
        base_url = str(
            getattr(provider, "base_url", f"process-{process_id}")
        )

        with self._detection_service_locks_guard:
            service_lock = self._detection_service_locks.setdefault(
                base_url,
                threading.Lock(),
            )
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
                prediction = provider.predict(
                    int(detection_time),
                    machine_count=int(machine_count),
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

        config = validate_comparison_config(dict(request))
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
        baseline_config["scenario"]["material_anomaly"][
            "enabled"
        ] = False
        baseline_config["scenario"]["material_anomaly"][
            "automatic_handling"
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
        if (
            config["test_mode"] == "cached_anomaly_replay"
            and config["scenario"]["equipment_anomaly"]["enabled"]
        ):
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
            cached_by_time = {}
            for anomaly_event in cached_anomaly_events:
                cached_by_time.setdefault(
                    float(anomaly_event["time"]),
                    [],
                ).append(anomaly_event)
            cached_replay_events = [
                {
                    "type": "cached_anomaly_batch",
                    "time": event_time,
                    "events": events_at_time,
                }
                for event_time, events_at_time in sorted(
                    cached_by_time.items()
                )
            ]
            event_plan = self._build_random_event_plan(
                order_only_config,
                anomaly_horizon,
            ) + cached_replay_events
            event_plan.sort(
                key=lambda event: (
                    float(event["time"]),
                    str(event["type"]),
                )
            )
        else:
            event_plan = self._build_random_event_plan(
                config,
                anomaly_horizon,
            )
        report(
            "异常注入计划已生成",
            48 if cached_anomaly_events else 42,
            anomaly_horizon=anomaly_horizon,
            cached_anomaly_event_count=len(cached_anomaly_events),
        )
        manual = self._run_mode(
            config,
            "manual",
            manual_methods,
            "Greedy",
            event_plan=event_plan,
            use_manual_workflow=bool(
                config.get("manual_control", {}).get("enabled", True)
            ),
            progress_callback=report,
            progress_range=(
                50 if cached_anomaly_events else 42,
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
            event_plan=event_plan,
            progress_callback=report,
            progress_range=(
                70 if cached_anomaly_events else 68,
                97,
            ),
            progress_stage="运行异常场景闭环管控",
            progress_horizon=anomaly_horizon,
            progress_mode="closed_loop",
        )
        report("正在汇总对比结果", 98)
        failed_modes = [
            (mode, result)
            for mode, result in (("manual", manual), ("closed_loop", closed_loop))
            if result.get("completed") is not True
            or result.get("termination_reason") != "completed"
        ]
        return {
            "success": not failed_modes,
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
            "manual_control": config.get("manual_control", {}),
            "closed_loop_config": configured_closed_loop,
            "applied_rescheduling_methods": closed_methods,
            "anomaly_seed": int(config["anomaly_seed"]),
            "anomaly_horizon": anomaly_horizon,
            "anomaly_plan": event_plan,
            "cached_anomaly_events": cached_anomaly_events,
            "anomaly_cache_summary": anomaly_cache_summary,
            "baseline": {
                **baseline,
                "makespan": anomaly_horizon,
                "manual_makespan": baseline_manual["makespan"],
                "closed_loop_makespan": baseline_closed_loop["makespan"],
            },
            "manual": manual,
            "closed_loop": closed_loop,
            "comparison": {} if failed_modes else self._compare(manual, closed_loop),
        }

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
        manager.management_method_options = config["method_options"]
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
        material_config = config["scenario"]["material_anomaly"]
        simulator.management_ignore_material_constraints = not bool(
            material_config.get("enabled", True)
        )
        if "replenishment_target_factor" in material_config:
            simulator.material_replenishment_target_factor = float(
                material_config["replenishment_target_factor"]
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
            lambda machine_id, recovery_time:
            self._recalculate_after_machine_recovery(
                manager,
                machine_id,
                recovery_time,
            )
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
                    process_ids = sorted(
                        {
                            int(process["id"])
                            for process in getattr(
                                sim,
                                "process_definitions",
                                [],
                            )
                        }
                    ) or [1, 2, 3, 4]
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
                    for process_id in process_ids:
                        reoptimization_calls.append(
                            {
                                "method": "Greedy",
                                "config": {},
                                "process_id": process_id,
                                "process_ids": process_ids,
                                "merged": False,
                                "split_four_process": False,
                                "legacy_greedy_global_assignment": True,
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

                def _record_manual_order_insert(job_ids):
                    """Keep existing assignments and add new Jobs by stage SPT."""
                    self._unblock_all_stages(sim)
                    sim.preferred_start_times.clear()
                    process_ids = sorted(
                        {
                            int(process["id"])
                            for process in getattr(
                                sim,
                                "process_definitions",
                                [],
                            )
                        }
                    ) or [1, 2, 3, 4]
                    new_job_ids = {int(job_id) for job_id in job_ids}
                    priority_times = {
                        (operation.job_id, operation.operation_id): (
                            float(operation.start_time)
                        )
                        for operation in sim.planned_operations
                        if operation.status in {"pending", "scheduled"}
                    }
                    assignments = {}
                    preserved_count = 0
                    new_assignment_count = 0
                    for job in sim.jobs:
                        if job.is_canceled:
                            continue
                        for task in job.tasks:
                            key = (job.job_id, task.operation_id)
                            if task.status not in {
                                "pending",
                                "scheduled",
                                "blocked",
                            }:
                                continue
                            if sim._isDeferredTask(key):
                                continue
                            current_machine = task.assigned_machine
                            if (
                                job.job_id not in new_job_ids
                                and current_machine
                                in task.eligible_machines
                            ):
                                assignments[key] = current_machine
                                preserved_count += 1
                                continue
                            assignments[key] = min(
                                task.eligible_machines,
                                key=lambda machine_id: (
                                    task.processing_times[machine_id],
                                    machine_id,
                                ),
                            )
                            if job.job_id in new_job_ids:
                                new_assignment_count += 1
                    reopt_result = {}
                    if assignments:
                        reopt_result = self._apply_all_process_assignments(
                            manager,
                            assignments,
                            current_time=now,
                            priority_times=priority_times or None,
                            clamp_new_transport_to_now=True,
                        )
                    for process_id in process_ids:
                        reoptimization_calls.append(
                            {
                                "method": "Greedy",
                                "config": {},
                                "process_id": process_id,
                                "process_ids": process_ids,
                                "merged": False,
                                "split_four_process": False,
                                "manual_order_insert_stage_spt": True,
                                "legacy_greedy_global_assignment": False,
                                "phase": "anomaly",
                                "trigger": "order_insert",
                                "timestamp": now,
                                "applied_timestamp": now,
                                "trigger_event_id": payload.get(
                                    "trigger_event_id"
                                ),
                                "episode_id": episode.episode_id,
                                "manual_delayed": True,
                                "preserved_assignment_count": (
                                    preserved_count
                                ),
                                "new_assignment_count": new_assignment_count,
                                "released_job_ids": list(job_ids),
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
                    return {"applied": True, "migrated": mig.get("moved", [])}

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
                    res = _record_manual_order_insert(job_ids)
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
        manager.management_reoptimization_cooldown = float(
                config["scenario"]["equipment_anomaly"].get(
                    "reoptimization_cooldown",
                    240,
                )
        )
        manager._management_last_long_reoptimization_time = None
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
            if (
                getattr(
                    manager,
                    "_management_defer_reoptimization",
                    False,
                )
            ):
                manager._management_trigger_context = None
                return {
                    "success": True,
                    "deferred_reoptimization": True,
                    "reschedule_method": str(method),
                }
            combined_reoptimization = bool(
                context
                and context.get("trigger") in {
                    "order_insert",
                    "equipment_anomaly",
                    "equipment_recovery",
                }
            )
            if combined_reoptimization:
                normalized_method = str(method).strip().upper()
                if (
                    normalized_method == "HLS"
                    and context["trigger"]
                    in {"equipment_anomaly", "equipment_recovery"}
                ):
                    simulator = manager.simulator
                    now = float(context["timestamp"])
                    last_time = getattr(
                        manager,
                        "_management_last_long_reoptimization_time",
                        None,
                    )
                    cooldown = float(
                        getattr(
                            manager,
                            "management_reoptimization_cooldown",
                            0.0,
                        )
                    )
                    if (
                        last_time is not None
                        and now - float(last_time) < cooldown
                    ):
                        recalculated = self._recalculate_unfinished_times(
                            manager,
                            current_time=now,
                            injected_events=[],
                        )
                        reoptimization_calls.append(
                            {
                                "method": str(method),
                                "config": dict(method_config or {}),
                                "process_id": 0,
                                "process_ids": [1, 2, 3, 4],
                                "merged": False,
                                "phase": "anomaly",
                                "timestamp": now,
                                "trigger": context["trigger"],
                                "trigger_event_id": context["event_id"],
                                "deferred_by_cooldown": True,
                                "time_recalculated": bool(
                                    recalculated.get("applied")
                                ),
                            }
                        )
                        manager._management_trigger_context = None
                        return {
                            "success": True,
                            "reschedule_method": str(method),
                            "deferred_by_cooldown": True,
                            "time_recalculated": bool(
                                recalculated.get("applied")
                            ),
                            **recalculated,
                        }
                if normalized_method == "GREEDY":
                    simulator = manager.simulator
                    now = float(context["timestamp"])
                    self._unblock_all_stages(simulator)
                    process_ids = sorted(
                        {
                            int(process["id"])
                            for process in getattr(
                                simulator,
                                "process_definitions",
                                [],
                            )
                        }
                    ) or [1, 2, 3, 4]
                    simulator.preferred_start_times.clear()
                    assignments = (
                        simulator._greedyUnfinishedAssignments()
                    )
                    for process_id in process_ids:
                        reoptimization_calls.append(
                            {
                                "method": str(method),
                                "config": dict(method_config or {}),
                                "process_id": process_id,
                                "process_ids": process_ids,
                                "merged": False,
                                "split_four_process": False,
                                "legacy_greedy_global_assignment": True,
                                "phase": "anomaly",
                                "global_applied": True,
                                "timestamp": float(context["timestamp"]),
                                "trigger": context["trigger"],
                                "trigger_event_id": context["event_id"],
                            }
                        )
                    manager._management_trigger_context = None
                    priority_times = {
                        key: float(simulator.preferred_start_times[key])
                        for key in assignments
                        if key in simulator.preferred_start_times
                    }
                    result = self._apply_all_process_assignments(
                        manager,
                        assignments,
                        current_time=now,
                        priority_times=priority_times or None,
                    )
                    return {
                        "success": True,
                        "reschedule_method": str(method),
                        "split_four_process_scheduling": True,
                        "process_ids": process_ids,
                        "assignment_count": len(assignments),
                        **result,
                    }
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
                    if context["trigger"] in {
                        "equipment_anomaly",
                        "equipment_recovery",
                    }:
                        manager._management_last_long_reoptimization_time = (
                            float(context["timestamp"])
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
        if config["scenario"]["equipment_anomaly"].get(
            "reoptimize_on_recovery",
            True,
        ):
            simulator.machine_recovery_reoptimizer = (
                lambda machine_id, recovery_time:
                self._reoptimize_at_machine_recovery(
                    manager,
                    machine_id,
                    recovery_time,
                )
            )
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
                method_config["total_time_seconds"] = 30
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
            elif isinstance(event, MachineRecoveryEvent):
                trigger = "equipment_recovery"
                machine = simulator.machines[int(event.machine_id)]
                details = {
                    "machine_id": event.machine_id,
                    "process_id": getattr(machine, "stage_id", 1),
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
            "event_counts": event_counts,
            "event_timeline": event_timeline,
        }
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
                state.get("equipment_model_failures", [])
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
            "runtime_seconds": elapsed,
        }

    def _collect_cached_anomaly_events(self, config, horizon):
        """Scan detection models once and cache replayable anomaly events."""
        cache_file = config.get("anomaly_cache_file")
        if cache_file:
            cache_path = Path(cache_file).expanduser()
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            dataset_id = config.get("dataset_id")
            entry = payload.get("datasets", {}).get(dataset_id)
            if isinstance(entry, dict):
                allowed_anomaly_types = _equipment_anomaly_types(
                    config["scenario"]["equipment_anomaly"]
                )
                events = [
                    dict(event)
                    for event in entry.get("events", [])
                    if (
                        event.get("anomaly_type")
                        in allowed_anomaly_types
                        and float(event.get("time", 0.0))
                        < float(horizon) - 1e-9
                    )
                ]
                summary = copy.deepcopy(entry.get("summary", {}))
                summary.update(
                    {
                        "cache_source": str(cache_path),
                        "horizon": float(horizon),
                        "alarm_count": len(events),
                    }
                )
                return events, summary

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
        allowed_anomaly_types = _equipment_anomaly_types(
            config["scenario"]["equipment_anomaly"]
        )
        total_machine_count = max(
            (
                int(process.get("machine_offset", 0))
                + int(
                    process.get(
                        "machine_count",
                        process.get("num_machines", 1),
                    )
                )
                for process in source.get("processes", [])
            ),
            default=0,
        )

        def scan_process(process):
            process_id = int(process["id"])
            machine_offset = int(process.get("machine_offset", 0))
            machine_count = int(
                process.get(
                    "machine_count",
                    process.get("num_machines", 1),
                )
            )
            checks = 0
            raw_alarm_count = 0
            duplicate_report_count = 0
            skipped_alarm_count = 0
            model_failure_count = 0
            model_errors = []
            seen_fault_keys = set()
            process_events = []
            detection_time = prediction_interval
            while detection_time < float(horizon) - 1e-9:
                prediction, model_error = self._detection_prediction(
                    manager,
                    process_id,
                    detection_time,
                    machine_count,
                )
                checks += 1
                if model_error is not None:
                    model_failure_count += 1
                    model_errors.append(
                        {
                            "time": float(detection_time),
                            "error": model_error,
                        }
                    )
                for item in prediction.get("predictions", []):
                    if (
                        not isinstance(item, dict)
                        or not item.get("is_alarm")
                    ):
                        continue
                    (
                        _,
                        machine_id,
                        invalid_reason,
                    ) = _resolve_process_machine_id(
                        item.get("machine_id"),
                        machine_offset,
                        machine_count,
                        total_machine_count,
                    )
                    if invalid_reason is not None:
                        skipped_alarm_count += 1
                        continue
                    raw_alarm_count += 1
                    fault_event_id = item.get("fault_event_id")
                    normalized_fault_event_id = (
                        str(fault_event_id).strip()
                        if fault_event_id is not None
                        else ""
                    )
                    if normalized_fault_event_id:
                        fault_key = (
                            process_id,
                            machine_id,
                            normalized_fault_event_id,
                        )
                    else:
                        interval_start = item.get(
                            "fault_start_time",
                            item.get("event_start_time"),
                        )
                        interval_end = item.get(
                            "fault_end_time",
                            item.get("event_end_time"),
                        )
                        if (
                            interval_start is not None
                            and interval_end is not None
                        ):
                            fault_key = (
                                process_id,
                                machine_id,
                                "interval",
                                str(interval_start),
                                str(interval_end),
                            )
                        else:
                            fault_key = None
                    if fault_key is not None and fault_key in seen_fault_keys:
                        duplicate_report_count += 1
                        continue
                    if fault_key is not None:
                        seen_fault_keys.add(fault_key)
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
                    if anomaly.value not in allowed_anomaly_types:
                        continue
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
                    process_events.append(
                        {
                            "type": "cached_equipment_anomaly",
                            "time": float(detection_time),
                            "process_id": process_id,
                            "machine_id": machine_id,
                            "raw_model_anomaly_type": raw_anomaly_type,
                            "anomaly_type": anomaly.value,
                            "duration": int(duration),
                            "disposal_method": disposal_method,
                            "fault_event_id": fault_event_id,
                            "anomaly_score": item.get(
                                "anomaly_score",
                                item.get("probability"),
                            ),
                            "severity_level": item.get(
                                "severity_level"
                            ),
                        }
                    )
                detection_time += prediction_interval
            return process_events, {
                "process_id": process_id,
                "check_count": checks,
                "alarm_count": len(process_events),
                "raw_alarm_count": raw_alarm_count,
                "duplicate_report_count": duplicate_report_count,
                "skipped_alarm_count": skipped_alarm_count,
                "model_failure_count": model_failure_count,
                "model_errors": model_errors,
            }

        events = []
        process_checks = []
        processes = list(source.get("processes", []))
        if processes:
            with ThreadPoolExecutor(
                max_workers=len(processes),
                thread_name_prefix=(
                    "management-anomaly-cache"
                ),
            ) as executor:
                futures = [
                    executor.submit(scan_process, process)
                    for process in processes
                ]
                for future in as_completed(futures):
                    process_events, process_summary = future.result()
                    events.extend(process_events)
                    process_checks.append(process_summary)
        process_checks.sort(
            key=lambda item: item["process_id"]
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
            "raw_alarm_count": sum(
                item["raw_alarm_count"] for item in process_checks
            ),
            "duplicate_report_count": sum(
                item["duplicate_report_count"]
                for item in process_checks
            ),
            "skipped_alarm_count": sum(
                item["skipped_alarm_count"]
                for item in process_checks
            ),
            "model_failure_count": sum(
                item["model_failure_count"]
                for item in process_checks
            ),
        }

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

    def _split_process_assignments(
        self,
        manager,
        method_name,
        method_config,
        process_ids,
        *,
        unfinished_only,
    ):
        """Solve each process independently, then combine one assignment map."""
        results = {}
        with ThreadPoolExecutor(
            max_workers=max(1, len(process_ids)),
            thread_name_prefix="management-split-process-schedule",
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

        simulator = manager.simulator
        pending_manual = set(
            getattr(simulator, "pending_manual_order_jobs", ())
        )
        active_tasks = {
            (job.job_id, task.operation_id): task
            for job in simulator.jobs
            if not job.is_canceled and job.job_id not in pending_manual
            for task in job.tasks
            if (
                task.status in {"pending", "scheduled", "blocked"}
                and not simulator._isDeferredTask(
                    (job.job_id, task.operation_id)
                )
            )
        }
        combined_assignments = {}
        for process_id in process_ids:
            for key, machine_id in (results.get(process_id) or {}).items():
                task = active_tasks.get(key)
                if task is None or task.stage_id != int(process_id):
                    continue
                combined_assignments[key] = int(machine_id)

        unavailable_machines = {
            machine.machine_id
            for machine in simulator.machines
            if machine.machine_status in {"failed", "repairing"}
        }
        for key, task in active_tasks.items():
            if key in combined_assignments:
                candidate = combined_assignments[key]
                if (
                    candidate in task.eligible_machines
                    and candidate not in unavailable_machines
                ):
                    continue
            candidates = [
                candidate
                for candidate in task.eligible_machines
                if candidate not in unavailable_machines
            ] or list(task.eligible_machines)
            if not candidates:
                raise ValueError(
                    f"No eligible machine for task {task.task_id}."
                )
            combined_assignments[key] = min(
                candidates,
                key=lambda candidate: (
                    task.processing_times[candidate],
                    candidate,
                ),
            )
        return combined_assignments

    def _apply_initial_schedule(
        self,
        manager,
        method,
        seed,
        reoptimization_calls,
    ):
        from simulator.reoptimization import (
            _apply_assignments,
            _current_event_timestamp,
        )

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
        if method_name == "Greedy":
            started_at = time.monotonic()
            results = {}
            with ThreadPoolExecutor(
                max_workers=len(process_ids),
                thread_name_prefix=(
                    "management-initial-greedy-process"
                ),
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
                        "process_ids": process_ids,
                        "phase": "initial",
                        "legacy_greedy_per_process_apply": True,
                        "split_four_process": True,
                        "merged": False,
                    }
                )
                _apply_assignments(
                    manager,
                    results[process_id],
                    process_id,
                )
            return (
                process_ids,
                round(time.monotonic() - started_at, 3),
            )
        started_at = time.monotonic()
        if (
            method_name in {"HLS", "LNS"}
            and manager.management_initial_schedule_strategy == "merged"
        ):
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
        combined_assignments = self._split_process_assignments(
            manager,
            method_name,
            method_config,
            process_ids,
            unfinished_only=False,
        )

        for process_id in process_ids:
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config),
                    "process_id": process_id,
                    "process_ids": process_ids,
                    "phase": "initial",
                    "global_applied": True,
                    "split_four_process": True,
                    "merged": False,
                }
            )

        simulator = manager.simulator
        self._unblock_all_stages(simulator)
        simulator.preferred_machine_assignments.update(combined_assignments)
        priority_times = {
            key: float(simulator.preferred_start_times[key])
            for key in combined_assignments
            if key in simulator.preferred_start_times
        }
        self._apply_all_process_assignments(
            manager,
            combined_assignments,
            current_time=_current_event_timestamp(manager),
            priority_times=priority_times or None,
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
    ):
        from simulator.reoptimization import _current_event_timestamp

        method_options = dict(method_config or {})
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
        with manager.state.lock:
            if manager.state.status != "running":
                raise ValueError(
                    "Simulation must be running to generate a merged schedule."
                )
            manager.state.status = "reoptimizing"
        manager.simulator.pause()
        try:
            if is_anomaly:
                self._unblock_all_stages(manager.simulator)
                manager.simulator.deferUnavailableTasks(
                    current_time=current_time
                )
            spec = self._build_merged_instance_spec(
                manager,
                only_unfinished=is_anomaly,
                exclude_unavailable_machines=is_anomaly,
                current_time=current_time,
                processing_time_factor=(
                    float(
                        method_options.get(
                            "processing_time_factor",
                            1.1,
                        )
                    )
                    if not is_anomaly
                    else 1.0
                ),
            )
            if spec["job_count"] == 0:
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
                hls_total_time = int(
                    method_options.get(
                        "total_time_seconds",
                        60 if is_anomaly else 30,
                    )
                )
                if is_anomaly:
                    hls_total_time = max(hls_total_time, 60)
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
                model_result = manager._get_hls_scheduler().predict(
                    {
                        "raw_lines": raw_text,
                        "additional_lines": hls_additional_text,
                        "instance_name": "management_efficiency_merged",
                        "seed": int(method_options.get("seed", seed)),
                        "total_time_seconds": hls_total_time,
                        **{
                            key: value
                            for key, value in method_options.items()
                            if key not in {
                                "seed",
                                "total_time_seconds",
                            }
                        },
                    }
                )
                applied_method_config = dict(method_options)
                applied_method_config["total_time_seconds"] = (
                    hls_total_time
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

            is_deferred = getattr(manager.simulator, "_isDeferredTask", None)

            def build_candidate(schedule):
                assignments = {}
                model_priority_times = {}
                for row in schedule:
                    inst_key = (
                        int(row["job_id"]),
                        int(row["operation_index"]),
                    )
                    real_key = operation_map.get(inst_key)
                    if real_key is None:
                        continue
                    real_job_id, real_op_id = real_key
                    task = manager.simulator.jobs[
                        real_job_id
                    ].tasks[real_op_id]
                    if task.status in {"completed", "processing"}:
                        continue
                    machine_id = int(row["machine_id"])
                    if (
                        machine_id not in task.eligible_machines
                        or machine_id in unavailable_machines
                    ):
                        machine_id = _fallback_machine_for_task(task)
                    assignments[real_key] = machine_id
                    preferred_start = current_time + float(
                        row.get("start_time", 0.0)
                    )
                    model_priority_times[real_key] = preferred_start

                model_assignment_count = len(assignments)
                for real_key in operation_map.values():
                    if real_key in assignments:
                        continue
                    real_job_id, real_op_id = real_key
                    task = manager.simulator.jobs[
                        real_job_id
                    ].tasks[real_op_id]
                    if task.status not in {
                        "pending",
                        "scheduled",
                        "blocked",
                    }:
                        continue
                    if callable(is_deferred) and is_deferred(real_key):
                        continue
                    assignments[real_key] = _fallback_machine_for_task(task)
                return (
                    assignments,
                    model_priority_times,
                    model_assignment_count,
                )

            portfolio = model_result.get("portfolio_candidates") or [{
                "seed": model_result.get("seed"),
                "objectives": dict(
                    model_result.get("objectives", {})
                ),
                "schedule": model_result.get("schedule", []),
            }]
            evaluated_candidates = []
            best_candidate = None
            for candidate_index, candidate in enumerate(portfolio):
                assignments, model_priority_times, model_assignment_count = (
                    build_candidate(candidate.get("schedule", []))
                )
                if not assignments:
                    continue
                for real_key in operation_map.values():
                    manager.simulator.preferred_start_times.pop(
                        real_key,
                        None,
                    )
                manager.simulator.preferred_start_times.update(
                    model_priority_times
                )
                manager.simulator.preferred_machine_assignments.update(
                    assignments
                )
                reoptimization = self._apply_all_process_assignments(
                    manager,
                    assignments,
                    current_time=current_time,
                    priority_times=model_priority_times,
                )
                exact_objectives = self._estimate_plan_objectives(
                    manager.simulator
                )
                evaluated = {
                    "candidate_index": candidate_index,
                    "seed": candidate.get("seed"),
                    "model_objectives": dict(
                        candidate.get("objectives", {})
                    ),
                    "exact_objectives": dict(exact_objectives),
                }
                evaluated_candidates.append(evaluated)
                candidate_key = (
                    float(exact_objectives["makespan"]),
                    float(exact_objectives["penalty"]),
                    float(exact_objectives["energy"]),
                    candidate_index,
                )
                if (
                    best_candidate is None
                    or candidate_key < best_candidate["candidate_key"]
                ):
                    best_candidate = {
                        "candidate_key": candidate_key,
                        "assignments": assignments,
                        "model_priority_times": model_priority_times,
                        "model_assignment_count": model_assignment_count,
                        "evaluated": evaluated,
                        "reoptimization": reoptimization,
                    }

            if best_candidate is None:
                raise ValueError(
                    "HLS returned no applicable schedule candidate."
                )
            assignments = best_candidate["assignments"]
            model_priority_times = best_candidate[
                "model_priority_times"
            ]
            model_assignment_count = best_candidate[
                "model_assignment_count"
            ]
            unfinished_task_count = len(assignments)
            candidate_selection = {
                "mode": "transport_aware_exact_makespan",
                "candidate_count": len(evaluated_candidates),
                "selected_index": best_candidate["evaluated"][
                    "candidate_index"
                ],
                "selected_seed": best_candidate["evaluated"]["seed"],
                "candidates": evaluated_candidates,
            }
            for real_key in operation_map.values():
                manager.simulator.preferred_start_times.pop(
                    real_key,
                    None,
                )
            manager.simulator.preferred_start_times.update(
                model_priority_times
            )
            manager.simulator.preferred_machine_assignments.update(
                assignments
            )
            reoptimization = self._apply_all_process_assignments(
                manager,
                assignments,
                current_time=current_time,
                priority_times=model_priority_times,
            )
            best_exact_objectives = self._estimate_plan_objectives(
                manager.simulator
            )
            local_search = {
                "evaluated_candidates": 0,
                "accepted_moves": [],
            }
            max_local_candidates = 10
            max_passes = 20
            for pass_index in range(max_passes):
                if (
                    local_search["evaluated_candidates"]
                    >= max_local_candidates
                ):
                    break
                critical_tasks = sorted(
                    (
                        task
                        for job in manager.simulator.jobs
                        if not job.is_canceled
                        for task in job.tasks
                        if (
                            task.status in {"pending", "scheduled"}
                            and task.planned_end is not None
                            and len(task.eligible_machines) > 1
                        )
                    ),
                    key=lambda task: (
                        -float(task.planned_end),
                        task.job_id,
                        task.operation_id,
                    ),
                )
                improved = False
                for task in critical_tasks:
                    if (
                        local_search["evaluated_candidates"]
                        >= max_local_candidates
                    ):
                        break
                    key = (task.job_id, task.operation_id)
                    current_machine = assignments.get(key)
                    alternatives = [
                        machine_id
                        for machine_id in sorted(
                            task.eligible_machines,
                            key=lambda candidate: (
                                task.processing_times[candidate],
                                candidate,
                            ),
                        )
                        if (
                            machine_id != current_machine
                            and machine_id not in unavailable_machines
                        )
                    ][:2]
                    for alternative in alternatives:
                        trial_assignments = dict(assignments)
                        trial_assignments[key] = alternative
                        manager.simulator.preferred_machine_assignments.update(
                            trial_assignments
                        )
                        self._apply_all_process_assignments(
                            manager,
                            trial_assignments,
                            current_time=current_time,
                            priority_times=model_priority_times,
                        )
                        local_search["evaluated_candidates"] += 1
                        trial_objectives = self._estimate_plan_objectives(
                            manager.simulator
                        )
                        trial_key = (
                            float(trial_objectives["makespan"]),
                            float(trial_objectives["penalty"]),
                            float(trial_objectives["energy"]),
                        )
                        best_key = (
                            float(best_exact_objectives["makespan"]),
                            float(best_exact_objectives["penalty"]),
                            float(best_exact_objectives["energy"]),
                        )
                        if trial_key < best_key:
                            assignments = trial_assignments
                            best_exact_objectives = trial_objectives
                            improved = True
                            local_search["accepted_moves"].append(
                                {
                                    "pass": pass_index,
                                    "job_id": task.job_id,
                                    "operation_id": task.operation_id,
                                    "from_machine": current_machine,
                                    "to_machine": alternative,
                                    "makespan": float(
                                        trial_objectives["makespan"]
                                    ),
                                }
                            )
                            break
                        if (
                            local_search["evaluated_candidates"]
                            >= max_local_candidates
                        ):
                            break
                    if improved:
                        break
                if not improved:
                    break

            for real_key in operation_map.values():
                manager.simulator.preferred_start_times.pop(
                    real_key,
                    None,
                )
            manager.simulator.preferred_start_times.update(
                model_priority_times
            )
            manager.simulator.preferred_machine_assignments.update(
                assignments
            )
            reoptimization = self._apply_all_process_assignments(
                manager,
                assignments,
                current_time=current_time,
                priority_times=model_priority_times,
            )
            candidate_selection["transport_aware_local_search"] = (
                local_search
            )
            candidate_selection["selected_exact_objectives"] = dict(
                self._estimate_plan_objectives(manager.simulator)
            )
        except Exception:
            with manager.state.lock:
                manager.state.status = "running"
            raise
        finally:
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
                "candidate_selection": candidate_selection,
                "model_assignment_count": model_assignment_count,
                "fallback_assignment_count": (
                    unfinished_task_count
                    - min(
                        unfinished_task_count,
                        model_assignment_count,
                    )
                ),
                "unfinished_task_count": unfinished_task_count,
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
            "candidate_selection": candidate_selection,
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
                if task.status == "blocked":
                    task.status = "pending"

    @classmethod
    def _apply_all_process_assignments(
        cls,
        manager,
        assignments,
        current_time,
        priority_times=None,
        clamp_new_transport_to_now=False,
    ):
        """Apply one combined assignment map to every process uniformly."""
        simulator = manager.simulator
        cls._unblock_all_stages(simulator)
        simulator.deferUnavailableTasks(
            current_time=current_time,
        )
        normalized_assignments = dict(assignments)
        unavailable_machines = {
            machine.machine_id
            for machine in simulator.machines
            if machine.machine_status in {"failed", "repairing"}
        }
        for job in simulator.jobs:
            if job.is_canceled:
                continue
            for task in job.tasks:
                key = (job.job_id, task.operation_id)
                if (
                    task.status not in {"pending", "scheduled"}
                    or simulator._isDeferredTask(key)
                    or key in normalized_assignments
                ):
                    continue
                available_machines = [
                    machine_id
                    for machine_id in task.eligible_machines
                    if machine_id not in unavailable_machines
                ]
                if not available_machines:
                    # Keep the task deferred until one of its eligible
                    # machines recovers, matching live-monitor behavior.
                    continue
                normalized_assignments[key] = min(
                    available_machines,
                    key=lambda machine_id: (
                        task.processing_times[machine_id],
                        machine_id,
                    ),
                )
        result = simulator.reoptimizeUnfinishedOperations(
            normalized_assignments,
            current_time=current_time,
            stage_ids=None,
            priority_times=priority_times,
            clamp_new_transport_to_now=clamp_new_transport_to_now,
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

    @staticmethod
    def _estimate_plan_objectives(simulator):
        """Estimate unfinished-plan objectives without advancing simulation."""
        completion_times = []
        processing_energy = 0.0
        transport_energy = 0.0
        penalty = 0.0
        for job in simulator.jobs:
            if job.is_canceled:
                continue
            task_ends = []
            for task in job.tasks:
                end = (
                    task.actual_end
                    if task.actual_end is not None
                    else task.planned_end
                )
                if end is not None:
                    task_ends.append(float(end))
                if task.actual_end is not None:
                    processing_energy += (
                        simulator._taskProcessingEnergy(task)
                    )
                elif task.assigned_machine is not None:
                    processing_energy += float(
                        task.processing_energies.get(
                            task.assigned_machine,
                            0.0,
                        )
                    )
                transport_energy += float(
                    getattr(task, "total_transport_energy", 0.0)
                )
            if not task_ends:
                continue
            completion = max(task_ends)
            completion_times.append(completion)
            penalty += job.weight * (
                job.earliness_cost
                * max(float(job.due_time) - completion, 0.0)
                + job.tardiness_cost
                * max(completion - float(job.due_time), 0.0)
            )
        makespan = max(completion_times, default=0.0)
        return {
            "makespan": makespan,
            "energy": (
                processing_energy
                + transport_energy
                + float(simulator.auxiliary_energy) * makespan
            ),
            "penalty": penalty,
        }

    @classmethod
    def _recalculate_unfinished_times(
        cls,
        manager,
        current_time,
        injected_events,
        clamp_new_transport_to_now=False,
    ):
        """Apply type-specific downtime constraints without changing methods."""
        simulator = manager.simulator
        priority_times = {
            (operation.job_id, operation.operation_id): (
                float(operation.start_time)
            )
            for operation in simulator.planned_operations
            if operation.status in {"pending", "scheduled"}
        }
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
        result = simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=current_time,
            stage_ids=None,
            preserve_unavailable_assignments=True,
            respect_ready_not_before=True,
            defer_unavailable=False,
            priority_times=priority_times,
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

    @classmethod
    def _recalculate_after_machine_recovery(
        cls,
        manager,
        machine_id,
        recovery_time,
    ):
        """Resume with existing assignments instead of solving HLS/LNS again."""
        simulator = manager.simulator
        priority_times = {
            (operation.job_id, operation.operation_id): (
                float(operation.start_time)
            )
            for operation in simulator.planned_operations
            if operation.status in {"pending", "scheduled"}
        }
        with manager.state.lock:
            manager.state.status = "reoptimizing"
        simulator.pause()
        try:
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
            for key, assigned_machine in (
                simulator._greedyUnfinishedAssignments().items()
            ):
                assignments.setdefault(key, assigned_machine)
            result = (
                simulator.reoptimizeUnfinishedOperations(
                    assignments,
                    current_time=float(recovery_time),
                    stage_ids=None,
                    preserve_unavailable_assignments=True,
                    respect_ready_not_before=True,
                    defer_unavailable=True,
                    priority_times=priority_times,
                )
                if assignments
                else {
                    "applied": False,
                    "unfinished_task_count": 0,
                }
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
                "success": True,
                "machine_id": int(machine_id),
                "recovery_time": float(recovery_time),
                "reschedule_method": None,
                "time_recalculated": bool(result.get("applied")),
                "reoptimization": result,
            }
        finally:
            simulator.resume()

    @staticmethod
    def _reoptimize_at_machine_recovery(
        manager,
        machine_id,
        recovery_time,
    ):
        """Run the configured method when a long-failure machine recovers."""
        machine = manager.simulator.machines[int(machine_id)]
        method_name, method_config = (
            manager._long_failure_reoptimization_request()
        )
        result = manager.reoptimize_command(
            method_name,
            method_config,
            process_id=int(machine.stage_id),
            wait_for_animation=False,
        )
        return {
            **result,
            "reschedule_method": (
                manager.long_failure_reoptimization_method
            ),
            "recovery_time": float(recovery_time),
        }

    @staticmethod
    def _build_merged_instance_spec(
        manager,
        *,
        only_unfinished=False,
        exclude_unavailable_machines=False,
        current_time=0.0,
        processing_time_factor=1.0,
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
                                            * float(
                                                processing_time_factor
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
    def _build_merged_instance(
        manager,
        schedule_jobs=None,
        processing_time_factor=1.0,
    ):
        if schedule_jobs is not None:
            simulator = manager.simulator
            schedule_jobs = [
                (job, list(tasks))
                for job, tasks in schedule_jobs
            ]
            num_jobs = len(schedule_jobs)
            num_machines = len(simulator.machines)
            raw_rows = [f"{num_jobs} {num_machines} 0"]
            energy_rows = []
            delivery_rows = [
                "# priority ready_time due_time earliness_cost tardiness_cost"
            ]
            for job, tasks in schedule_jobs:
                raw_values = [str(len(tasks))]
                energy_values = [str(len(tasks))]
                for task in tasks:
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
                                                * float(
                                                    processing_time_factor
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
                raw_rows.append(" ".join(raw_values))
                energy_rows.append(" ".join(energy_values))
                delivery_rows.append(
                    " ".join(
                        str(max(0, int(round(float(value)))))
                        for value in (
                            job.priority,
                            job.ready_time,
                            job.due_time,
                            job.earliness_cost,
                            job.tardiness_cost,
                        )
                    )
                )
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
            return (
                "\n".join(raw_rows) + "\n",
                "\n".join(additional_rows) + "\n",
                "\n".join(delivery_rows) + "\n",
            )
        spec = ManagementEfficiencyRunner._build_merged_instance_spec(
            manager,
            only_unfinished=False,
            exclude_unavailable_machines=False,
            current_time=0.0,
            processing_time_factor=processing_time_factor,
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
        pending = sorted(
            [dict(event) for event in (event_plan or [])],
            key=lambda item: (
                float(item["time"]),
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
                <= next_scenario_time + 1e-9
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
        diagnostics = simulator.collectCompletionDiagnostics()
        incomplete = bool(
            diagnostics["incomplete_count"]
            or diagnostics["pending_manual_order_jobs"]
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
        scenario = config["scenario"]
        workflow = getattr(simulator, "manual_control_workflow", None)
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
        if action == "cached_anomaly_batch":
            batch_events = list(scheduled_event.get("events", []))
            if workflow is not None:
                manager._management_defer_reoptimization = True
                try:
                    for anomaly_event in batch_events:
                        try:
                            result = manager.handle_machine_anomaly(
                                int(anomaly_event["machine_id"]),
                                anomaly_event["anomaly_type"],
                                int(anomaly_event["duration"]),
                                insert_source="detection",
                                disposal_method=anomaly_event[
                                    "disposal_method"
                                ],
                            )
                        except ValueError as exc:
                            if "already has an active anomaly" in str(exc):
                                state["cached_anomaly_applications"].append(
                                    {
                                        **dict(anomaly_event),
                                        "applied": False,
                                        "reason": "active_anomaly",
                                    }
                                )
                                continue
                            raise
                        trigger_event_id = int(result["event_id"])
                        result["trigger_event_id"] = trigger_event_id
                        result["trigger_timestamp"] = float(
                            simulator.curr_time
                        )
                        workflow.on_machine_anomaly(
                            simulator,
                            result,
                            float(simulator.curr_time),
                        )
                        state["cached_anomaly_applications"].append(
                            {
                                **dict(anomaly_event),
                                "applied": True,
                                "reoptimization_triggered": False,
                                "time_recalculated": False,
                                "result": {
                                    "event_id": trigger_event_id,
                                    "machine_status": result.get(
                                        "machine_status"
                                    ),
                                    "recovery_time": result.get(
                                        "recovery_time"
                                    ),
                                    "disposal_method": result.get(
                                        "disposal_method"
                                    ),
                                },
                            }
                        )
                finally:
                    manager._management_defer_reoptimization = False
                return
            results = []
            manager._management_defer_reoptimization = True
            try:
                for anomaly_event in batch_events:
                    try:
                        result = manager.handle_machine_anomaly(
                            int(anomaly_event["machine_id"]),
                            anomaly_event["anomaly_type"],
                            int(anomaly_event["duration"]),
                            insert_source="detection",
                            disposal_method=anomaly_event[
                                "disposal_method"
                            ],
                        )
                    except ValueError as exc:
                        if "already has an active anomaly" in str(exc):
                            results.append(
                                (
                                    anomaly_event,
                                    None,
                                    "active_anomaly",
                                )
                            )
                            continue
                        raise
                    results.append((anomaly_event, result, None))
            finally:
                manager._management_defer_reoptimization = False

            reoptimization_events = [
                (event, result)
                for event, result, error in results
                if (
                    error is None
                    and result is not None
                    and result.get("requires_reoptimization")
                )
            ]
            reoptimized = bool(reoptimization_events)
            reoptimization_deferred_by_cooldown = False
            if reoptimized:
                current_time = float(simulator.curr_time)
                last_time = getattr(
                    manager,
                    "_management_last_long_reoptimization_time",
                    None,
                )
                cooldown = float(
                    getattr(
                        manager,
                        "management_reoptimization_cooldown",
                        0.0,
                    )
                )
                if (
                    last_time is not None
                    and current_time - float(last_time) < cooldown
                ):
                    reoptimized = False
                    reoptimization_deferred_by_cooldown = True
            recalculated = {"applied": False}
            if reoptimized:
                first_event, first_result = reoptimization_events[0]
                manager._management_trigger_context = {
                    "timestamp": float(simulator.curr_time),
                    "trigger": "equipment_anomaly",
                    "event_id": int(first_result["event_id"]),
                }
                try:
                    method_name, method_config = (
                        manager._long_failure_reoptimization_request()
                    )
                    manager.reoptimize_command(
                        method_name,
                        method_config,
                        process_id=int(first_event["process_id"]),
                        wait_for_animation=False,
                    )
                    manager._management_last_long_reoptimization_time = (
                        float(simulator.curr_time)
                    )
                finally:
                    manager._management_trigger_context = None
            else:
                recalculated = self._recalculate_unfinished_times(
                    manager,
                    current_time=float(simulator.curr_time),
                    injected_events=[
                        {
                            "machine_id": int(event["machine_id"]),
                            "process_id": int(event["process_id"]),
                            "disposal_method": event["disposal_method"],
                            "recovery_time": result.get(
                                "recovery_time"
                            ),
                        }
                        for event, result, error in results
                        if error is None and result is not None
                    ],
                )
            for anomaly_event, result, error in results:
                state["cached_anomaly_applications"].append(
                    {
                        **dict(anomaly_event),
                        "applied": error is None,
                        "reason": error,
                        "reoptimization_triggered": reoptimized,
                        "reoptimization_deferred_by_cooldown": (
                            reoptimization_deferred_by_cooldown
                        ),
                        "time_recalculated": bool(
                            recalculated.get("applied")
                        ),
                        "candidate_selection": recalculated.get(
                            "candidate_selection"
                        ),
                        "result": (
                            None
                            if result is None
                            else {
                                "event_id": result.get("event_id"),
                                "machine_status": result.get(
                                    "machine_status"
                                ),
                                "recovery_time": result.get(
                                    "recovery_time"
                                ),
                                "disposal_method": result.get(
                                    "disposal_method"
                                ),
                            }
                        ),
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
                            "process_id": int(
                                scheduled_event["process_id"]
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
                    "candidate_selection": recalculated.get(
                        "candidate_selection"
                    ),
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
                state.setdefault(
                    "equipment_model_failures",
                    [],
                ).append(
                    {
                        "process_id": process_id,
                        "time": float(simulator.curr_time),
                        "model_time": model_time,
                        "machine_count": machine_count,
                        "error": model_error,
                        "fallback": "skip_detection_event",
                    }
                )
            predictions = prediction.get("predictions", [])
            allowed_anomaly_types = _equipment_anomaly_types(
                scenario["equipment_anomaly"]
            )
            injection_predictions = []
            for item in predictions:
                if not isinstance(item, dict) or not item.get("is_alarm"):
                    injection_predictions.append(item)
                    continue
                try:
                    anomaly_type = MachineAnomalyType.normalize(
                        item.get("anomaly_type")
                    ).value
                except (TypeError, ValueError):
                    continue
                if anomaly_type in allowed_anomaly_types:
                    injection_predictions.append(item)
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
                    if anomaly.value not in allowed_anomaly_types:
                        continue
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
                    }
                    for ev in injected_events
                    if ev.get("disposal_method") in {"wait", "migrate", "reoptimize"}
                ]
                if wait_updates:
                    recalculated = self._recalculate_unfinished_times(
                        manager,
                        current_time=now,
                        injected_events=wait_updates,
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
                        "model_error": model_error,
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
                injection_predictions,
                process_id=process_id,
                normalize_fault_classes=True,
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
                    injected_events=[
                        {**event, "process_id": process_id}
                        for event in injected_events
                    ],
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
                    "model_error": model_error,
                }
            )
            return
        raise ValueError(f"Unknown scenario action: {action}")

    @staticmethod
    def _compare(manual, closed_loop):
        def ratio(closed_value, manual_value):
            if manual_value == 0:
                return 0.0
            return round(
                (closed_value - manual_value) / abs(manual_value) * 100,
                2,
            )

        makespan_change = ratio(
            closed_loop["makespan"],
            manual["makespan"],
        )
        energy_change = ratio(
            closed_loop["energy"],
            manual["energy"],
        )
        penalty_change = ratio(
            closed_loop["penalty"],
            manual["penalty"],
        )
        return {
            "makespan_change_percent": makespan_change,
            "energy_change_percent": energy_change,
            "penalty_change_percent": penalty_change,
            "makespan_optimization_rate": round(
                -makespan_change,
                2,
            ),
            "makespan_optimization_target": 30.0,
            "makespan_target_met": makespan_change <= -30.0,
            "energy_optimization_rate": round(
                -energy_change,
                2,
            ),
            "penalty_optimization_rate": round(
                -penalty_change,
                2,
            ),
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
