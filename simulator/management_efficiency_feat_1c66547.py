"""Frozen management-efficiency runner from feat/scheduling-from-1c66547.

The management-efficiency API uses this module so its manual Greedy and
closed-loop HLS execution remain isolated from the newer shared monitor and
model-test implementations on master.
"""

from __future__ import annotations

import copy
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
    "fjsp.brandimarte.Mk01.m6j10c3",
    "fjsp.brandimarte.Mk02.m6j10c6",
    "fjsp.brandimarte.Mk03.m8j15c5",
    "fjsp.brandimarte.Mk04.m8j15c3",
    "fjsp.brandimarte.Mk05.m4j15c2",
    "fjsp.brandimarte.Mk06.m15j10c5",
    "fjsp.brandimarte.Mk07.m5j20c5",
    "fjsp.brandimarte.Mk08.m10j20c2",
    "fjsp.brandimarte.Mk09.m10j20c5",
    "fjsp.brandimarte.Mk10.m15j20c5",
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
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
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

    def change_percent(closed_key, manual_key):
        manual_value = float(manual_summary[manual_key])
        closed_value = float(closed_summary[closed_key])
        if manual_value == 0:
            return 0.0
        return round(
            (closed_value - manual_value)
            / abs(manual_value)
            * 100,
            2,
        )

    makespan_change = change_percent("makespan", "makespan")
    energy_change = change_percent("energy", "energy")
    penalty_change = change_percent("penalty", "penalty")
    comparison = {
        "makespan_change_percent": makespan_change,
        "energy_change_percent": energy_change,
        "penalty_change_percent": penalty_change,
        "makespan_optimization_rate": round(-makespan_change, 2),
        "energy_optimization_rate": round(-energy_change, 2),
        "penalty_optimization_rate": round(-penalty_change, 2),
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
        """Serialize requests to each process service and bound failures."""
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
        method_options = dict(method_config or {})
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
                        "total_time_seconds": 30,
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
                applied_method_config["total_time_seconds"] = 30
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

            assignments = {}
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
                manager.simulator.preferred_start_times[real_key] = (
                    current_time + float(row.get("start_time", 0.0))
                )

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

            manager.simulator.preferred_machine_assignments.update(
                assignments
            )
            reoptimization = self._apply_all_process_assignments(
                manager,
                assignments,
                current_time=current_time,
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
                if task.status == "blocked":
                    task.status = "pending"

    @classmethod
    def _apply_all_process_assignments(
        cls,
        manager,
        assignments,
        current_time,
        clamp_new_transport_to_now=False,
    ):
        """Apply one combined assignment map to every process uniformly."""
        cls._unblock_all_stages(manager.simulator)
        result = manager.simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=current_time,
            stage_ids=None,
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
