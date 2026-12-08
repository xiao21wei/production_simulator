"""Run management-mode comparison scenarios.

The feature intentionally keeps the comparison away from the live monitor and
model-test pages.  Each mode runs in an isolated ``SimulationManager`` with a
fresh simulator.  The manual mode forces every scheduler-triggering case to
``Greedy``, while the closed-loop mode uses the methods supplied by the UI.
"""

from __future__ import annotations

import copy
import json
import random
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
MAX_SIMULATION_EVENTS = 100000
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
                "insert_enabled": False,
            },
            "equipment_anomaly": {
                "enabled": True,
                "use_detection_model_results_for_equipment_anomaly": True,
                "prediction_interval": 5,
                "reoptimization_cooldown": 240,
                "anomaly_types": [
                    "medium_failure",
                    "long_failure",
                ],
                "reoptimize_on_recovery": True,
            },
            "material_anomaly": {
                "enabled": False,
                "automatic_handling": True,
                "replenishment_target_factor": 10,
            },
        },
        "random_anomaly": {
            "order_event_count_min": 1,
            "order_event_count_max": 3,
            "jobs_per_order_min": 1,
            "jobs_per_order_max": 5,
        },
        "closed_loop": {
            "initial_scheduling_method": "HLS",
            "order_anomaly_method": "HLS",
            "equipment_anomaly_method": "HLS",
        },
        "method_options": {
            "HLS": {
                "seed": 2,
                "total_time_seconds": 30,
                "search_mode": 0.85,
                "random_strategy": 0.15,
                "max_repeat_count": 100000,
                "max_iter_count": 400,
                "population_size": 160,
                "tabu_length": 100,
                "processing_time_factor": 1.1,
            },
            "LNS": {
                "seed": 42,
                "timeout": 30,
                "num_samples": 1,
                "max_iters": 5000,
                "lns_options": {
                    "weights": {
                        "makespan": 100.0,
                        "energy": 0.01,
                        "penalty": 0.01,
                    },
                    "polish": True,
                    "intensification_passes": 10,
                    "intensification_max_targets": 30,
                    "no_improve_restart": 20,
                },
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
    initial_schedule_strategy = str(
        config.get("initial_schedule_strategy", "merged")
    ).strip().lower()
    if initial_schedule_strategy not in {"split", "merged"}:
        raise ValueError(
            "initial_schedule_strategy must be 'split' or 'merged'."
        )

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

    order_anomaly.setdefault("insert_enabled", False)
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
    equipment_anomaly.setdefault("reoptimization_cooldown", 240)
    equipment_anomaly.setdefault(
        "anomaly_types",
        ["medium_failure", "long_failure"],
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

    material_anomaly.setdefault("automatic_handling", True)
    material_anomaly.setdefault("enabled", False)
    material_anomaly["enabled"] = _as_bool(
        material_anomaly["enabled"]
    )
    material_anomaly["automatic_handling"] = _as_bool(
        material_anomaly["automatic_handling"]
    )
    material_anomaly["automatic_handling"] = (
        material_anomaly["enabled"]
        and material_anomaly["automatic_handling"]
    )
    material_anomaly["replenishment_target_factor"] = float(
        _as_positive_number(
            material_anomaly.get(
                "replenishment_target_factor",
                10,
            ),
            "material_anomaly.replenishment_target_factor",
        )
    )
    if material_anomaly["replenishment_target_factor"] <= 0:
        raise ValueError(
            "material_anomaly.replenishment_target_factor "
            "must be positive."
        )
    material_anomaly = {
        "enabled": material_anomaly["enabled"],
        "automatic_handling": material_anomaly[
            "automatic_handling"
        ],
        "replenishment_target_factor": material_anomaly[
            "replenishment_target_factor"
        ],
    }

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

    config.update(
        {
            "seed": seed,
            "test_mode": test_mode,
            "anomaly_seed": anomaly_seed,
            "dataset_ids": dataset_ids,
            "initial_schedule_strategy": initial_schedule_strategy,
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


def aggregate_comparison_results(results):
    successful = [
        result for result in results
        if result.get("success") and result.get("manual")
        and result.get("closed_loop")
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
        "makespan_optimization_target": 30.0,
        "makespan_target_met": makespan_change <= -30.0,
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
        baseline_manual = self._run_mode(
            baseline_config,
            "manual",
            manual_methods,
            "Greedy",
            include_schedule=False,
            progress_callback=report,
            progress_range=(5, 20),
            progress_stage="运行无异常人工管控基线",
        )
        report("无异常人工基线完成", 20)
        baseline_closed_loop = self._run_mode(
            baseline_config,
            "closed_loop",
            closed_methods,
            closed_methods["equipment_long_failure_method"],
            include_schedule=False,
            progress_callback=report,
            progress_range=(20, 40),
            progress_stage="运行无异常闭环管控基线",
        )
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
        return {
            "success": True,
            "scenario": config["scenario"],
            "test_mode": config["test_mode"],
            "closed_loop_config": configured_closed_loop,
            "applied_rescheduling_methods": closed_methods,
            "anomaly_seed": int(config["anomaly_seed"]),
            "anomaly_horizon": anomaly_horizon,
            "anomaly_plan": event_plan,
            "cached_anomaly_events": cached_anomaly_events,
            "anomaly_cache_summary": anomaly_cache_summary,
            "baseline": {
                "makespan": anomaly_horizon,
                "manual_makespan": baseline_manual["makespan"],
                "closed_loop_makespan": baseline_closed_loop["makespan"],
            },
            "manual": manual,
            "closed_loop": closed_loop,
            "comparison": self._compare(manual, closed_loop),
        }

    def _run_mode(
        self,
        config,
        mode,
        methods,
        long_failure_method,
        event_plan=None,
        include_schedule=True,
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
        simulator.management_ignore_material_constraints = not bool(
            config["scenario"]["material_anomaly"].get(
                "enabled",
                False,
            )
        )
        simulator.material_replenishment_target_factor = float(
            config["scenario"]["material_anomaly"].get(
                "replenishment_target_factor",
                12,
            )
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

        reoptimization_calls = []
        event_timeline = []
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
        if config["scenario"]["equipment_anomaly"][
            "reoptimize_on_recovery"
        ]:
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
            "cached_anomaly_applications": [],
        }
        self._run_scenario(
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
                allowed_anomaly_types = set(
                    config["scenario"]["equipment_anomaly"][
                        "anomaly_types"
                    ]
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
        allowed_anomaly_types = set(
            config["scenario"]["equipment_anomaly"][
                "anomaly_types"
            ]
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
            provider = manager.detection_data_for_process(process_id)
            checks = 0
            raw_alarm_count = 0
            duplicate_report_count = 0
            seen_fault_keys = set()
            process_events = []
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
                    local_machine_id = int(item["machine_id"])
                    machine_id = machine_offset + local_machine_id
                    raw_alarm_count += 1
                    fault_event_id = item.get("fault_event_id")
                    if fault_event_id not in {None, ""}:
                        fault_key = (
                            process_id,
                            machine_id,
                            str(fault_event_id),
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
                            fault_key = (
                                process_id,
                                machine_id,
                                "detection",
                                float(detection_time),
                            )
                    if fault_key in seen_fault_keys:
                        duplicate_report_count += 1
                        continue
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
        if (
            method_name == "Greedy"
            and manager.management_initial_schedule_strategy == "merged"
        ):
            started_at = time.monotonic()
            self._unblock_all_stages(manager.simulator)
            assignments = (
                manager.simulator._greedyUnfinishedAssignments()
            )
            self._apply_all_process_assignments(
                manager,
                assignments,
                current_time=_current_event_timestamp(manager),
            )
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config),
                    "process_id": 0,
                    "process_ids": process_ids,
                    "merged": True,
                    "phase": "initial",
                }
            )
            return (
                process_ids,
                round(time.monotonic() - started_at, 3),
            )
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
                }
            )
        if method_name in {"HLS", "LNS"}:
            combined_assignments = {}
            for process_id in process_ids:
                combined_assignments.update(results[process_id])
            manager.simulator.preferred_machine_assignments.update(
                combined_assignments
            )
            self._unblock_all_stages(manager.simulator)
            manager.simulator.reoptimizeUnfinishedOperations(
                combined_assignments,
                current_time=_current_event_timestamp(manager),
                stage_ids=None,
            )
            with manager.state.lock:
                manager.state.plan = [
                    asdict(operation)
                    for operation in manager.simulator.planned_operations
                ]
                manager.state.plan_revision += 1
                manager.state._update_simulator(manager.simulator)
        else:
            for process_id in process_ids:
                _apply_assignments(
                    manager,
                    results[process_id],
                    process_id,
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
        if phase == "initial":
            schedule_jobs = [
                (job, list(job.tasks))
                for job in manager.simulator.jobs
                if not getattr(job, "is_canceled", False)
                and job.tasks
            ]
        else:
            self._unblock_all_stages(manager.simulator)
            schedule_jobs = [
                (
                    job,
                    [
                        task
                        for task in job.tasks
                        if task.status in {
                            "pending",
                            "scheduled",
                            "blocked",
                        }
                    ],
                )
                for job in manager.simulator.jobs
                if not getattr(job, "is_canceled", False)
            ]
            schedule_jobs = [
                (job, tasks)
                for job, tasks in schedule_jobs
                if tasks
            ]
        if phase != "initial" and not schedule_jobs:
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_options),
                    "process_id": 0,
                    "process_ids": process_ids,
                    "merged": True,
                    "phase": phase,
                    "objectives": {},
                    "skipped": "no_unfinished_tasks",
                }
            )
            return {
                "success": True,
                "optimizer": method_name.lower(),
                "reschedule_method": method_name,
                "merged_process_scheduling": True,
                "process_ids": process_ids,
                "assignment_count": 0,
                "skipped": "no_unfinished_tasks",
            }
        raw_text, additional_text, delivery_text = (
            self._build_merged_instance(
                manager,
                schedule_jobs=schedule_jobs,
                processing_time_factor=(
                    float(
                        method_options.get(
                            "processing_time_factor",
                            1.1,
                        )
                    )
                    if phase == "initial"
                    else 1.0
                ),
            )
        )
        with manager.state.lock:
            if manager.state.status != "running":
                raise ValueError(
                    "Simulation must be running to generate a merged schedule."
                )
            manager.state.status = "reoptimizing"
        manager.simulator.pause()
        try:
            if method_name == "HLS":
                hls_total_time = int(
                    method_options.get(
                        "total_time_seconds",
                        30,
                    )
                )
                num_jobs = len(schedule_jobs)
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

            assignments = {}
            model_priority_times = {}
            for row in model_result.get("schedule", []):
                job_id = int(row["job_id"])
                operation_index = int(row["operation_index"])
                if not 0 <= job_id < len(schedule_jobs):
                    continue
                job, schedule_tasks = schedule_jobs[job_id]
                if not 0 <= operation_index < len(schedule_tasks):
                    continue
                task = schedule_tasks[operation_index]
                if task.status in {"completed", "processing"}:
                    continue
                machine_id = int(row["machine_id"])
                if machine_id not in task.eligible_machines:
                    machine_id = min(
                        task.eligible_machines,
                        key=lambda candidate: (
                            task.processing_times[candidate],
                            candidate,
                        ),
                    )
                assignments[
                    (job.job_id, task.operation_id)
                ] = machine_id
                model_priority_times[
                    (job.job_id, task.operation_id)
                ] = float(row.get("start_time", 0.0))
                manager.simulator.preferred_start_times[
                    (job.job_id, task.operation_id)
                ] = float(row.get("start_time", 0.0))
            self._unblock_all_stages(manager.simulator)
            model_assignment_count = len(assignments)
            for key, machine_id in (
                manager.simulator._greedyUnfinishedAssignments().items()
            ):
                assignments.setdefault(key, machine_id)
            unfinished_task_count = sum(
                1
                for job in manager.simulator.jobs
                if not job.is_canceled
                for task in job.tasks
                if task.status in {"pending", "scheduled"}
                and not manager.simulator._isDeferredTask(
                    (job.job_id, task.operation_id)
                )
            )
            manager.simulator.preferred_machine_assignments.update(
                assignments
            )
            candidate_selection = None
            if phase == "initial":
                reoptimization = (
                    self._apply_all_process_assignments(
                        manager,
                        assignments,
                        current_time=0.0,
                        priority_times=model_priority_times,
                    )
                )
            else:
                now = _current_event_timestamp(manager)
                model_reoptimization = (
                    self._apply_all_process_assignments(
                        manager,
                        assignments,
                        current_time=now,
                        priority_times=model_priority_times,
                    )
                )
                model_objectives = (
                    self._estimate_plan_objectives(
                        manager.simulator
                    )
                )
                selected_solution = "model"
                post_reoptimization_task_status = {}
                for job in manager.simulator.jobs:
                    if job.is_canceled:
                        continue
                    for task in job.tasks:
                        stage_status = (
                            post_reoptimization_task_status.setdefault(
                                int(task.stage_id),
                                {},
                            )
                        )
                        stage_status[task.status] = (
                            stage_status.get(task.status, 0) + 1
                        )
                post_reoptimization_planned_end = {
                    stage_id: max(
                        (
                            float(operation.end_time)
                            for operation
                            in manager.simulator.planned_operations
                            if int(operation.stage_id) == stage_id
                        ),
                        default=0.0,
                    )
                    for stage_id in process_ids
                }
                reoptimization = model_reoptimization
                selected_objectives = model_objectives
                candidate_selection = {
                    "selected": selected_solution,
                    "selection_metric": "configured_model",
                    "model_estimate": model_objectives,
                    "greedy_estimate": None,
                    "selected_estimate": selected_objectives,
                    "post_reoptimization_task_status": (
                        post_reoptimization_task_status
                    ),
                    "post_reoptimization_planned_end": (
                        post_reoptimization_planned_end
                    ),
                }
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
            "assignment_count": (
                len(greedy_assignments)
                if (
                    candidate_selection
                    and candidate_selection.get("selected") == "greedy"
                )
                else len(assignments)
            ),
            "merged_objectives": model_result.get("objectives", {}),
            "candidate_selection": candidate_selection,
            **reoptimization,
        }

    @staticmethod
    def _unblock_all_stages(simulator):
        for job in simulator.jobs:
            if job.is_canceled:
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
                    raise ValueError(
                        "No available machine for unfinished task "
                        f"{job.job_id}-{task.operation_id}."
                    )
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
    ):
        """Apply type-specific downtime constraints without changing methods."""
        simulator = manager.simulator
        affected_stage_ids = sorted(
            {
                int(event["process_id"])
                for event in injected_events
                if event.get("process_id") is not None
            }
        )
        priority_times = {
            (operation.job_id, operation.operation_id): (
                float(operation.start_time)
            )
            for operation in simulator.planned_operations
            if operation.status in {"pending", "scheduled"}
        }
        simulator.deferUnavailableTasks(current_time=current_time)
        for event in injected_events:
            recovery_time = event.get("recovery_time")
            machine_id = event.get("machine_id")
            if recovery_time is None or machine_id is None:
                continue
            if event.get("disposal_method") not in {
                "wait",
                "migrate",
            }:
                continue
            unavailable_machines = {
                machine.machine_id
                for machine in simulator.machines
                if machine.machine_status in {"failed", "repairing"}
            }
            for job in simulator.jobs:
                if job.is_canceled:
                    continue
                for task in job.tasks:
                    if (
                        task.status in {"pending", "scheduled"}
                        and task.assigned_machine == int(machine_id)
                        and not simulator._isDeferredTask(
                            (job.job_id, task.operation_id)
                        )
                    ):
                        if event.get("disposal_method") == "migrate":
                            candidates = [
                                candidate
                                for candidate in task.eligible_machines
                                if candidate not in unavailable_machines
                            ]
                            if candidates:
                                task.assigned_machine = min(
                                    candidates,
                                    key=lambda candidate: (
                                        task.processing_times[candidate],
                                        candidate,
                                    ),
                                )
                                task.ready_not_before = max(
                                    float(current_time),
                                    float(
                                        task.ready_not_before or 0.0
                                    ),
                                )
                                continue
                        task.ready_not_before = max(
                            float(recovery_time),
                            float(task.ready_not_before or 0.0),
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
            if job.is_canceled:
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
        if not assignments:
            return {"applied": False, "assignment_count": 0}
        result = simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=current_time,
            stage_ids=affected_stage_ids or None,
            preserve_unavailable_assignments=True,
            respect_ready_not_before=True,
            defer_unavailable=True,
            priority_times=priority_times,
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
    def _build_merged_instance(
        manager,
        schedule_jobs=None,
        processing_time_factor=1.0,
    ):
        simulator = manager.simulator
        if schedule_jobs is None:
            schedule_jobs = [
                (job, list(job.tasks))
                for job in simulator.jobs
                if not getattr(job, "is_canceled", False)
                and job.tasks
            ]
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

        while (
            simulator.event_queue
            or pending_index < len(pending)
        ) and steps < MAX_SIMULATION_EVENTS:
            current_time = float(simulator.curr_time)
            if max_time is not None and current_time > max_time:
                break

            next_scenario_time = (
                float(pending[pending_index]["time"])
                if pending_index < len(pending)
                else float("inf")
            )
            if (
                simulator.event_queue
                and float(simulator.event_queue[0].timestamp)
                <= next_scenario_time + 1e-9
            ):
                handle_simulator_event(simulator.event_queue.pop(0))
                continue

            if pending_index >= len(pending):
                break
            scheduled_event = pending[pending_index]
            event_time = float(scheduled_event["time"])
            if max_time is not None and event_time > max_time:
                break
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
        if action == "order_insert":
            event_seed = int(
                scheduled_event.get(
                    "seed",
                    int(config["seed"]) + len(state["inserted_order_ids"]),
                )
            )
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
            _, machine_count = _process_machine_range(
                simulator,
                process_id,
            )
            model_time = max(0, int(round(simulator.curr_time)))
            try:
                prediction = manager.detection_data_for_process(
                    process_id
                ).predict(
                    model_time,
                    machine_count=machine_count,
                )
            except Exception as exc:
                raise RuntimeError(
                    "设备异常检测模型调用失败 "
                    f"(process_id={process_id}, t={model_time}): {exc}"
                ) from exc
            predictions = prediction.get("predictions", [])
            allowed_anomaly_types = set(
                scenario["equipment_anomaly"]["anomaly_types"]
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
