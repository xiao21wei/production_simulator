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
MAX_SIMULATION_EVENTS = 30000
INITIAL_SCHEDULE_TIME = 0.0
ANOMALY_TRIGGER_TIME = 100.0
ANOMALY_DURATION = 40
FIXED_ANOMALY_PROCESS_ID = 3
FIXED_ANOMALY_LOCAL_MACHINE_ID = 2
RECOVERY_TIME = ANOMALY_TRIGGER_TIME + ANOMALY_DURATION
FIXED_RESCHEDULE_TIMES = (
    INITIAL_SCHEDULE_TIME,
    ANOMALY_TRIGGER_TIME,
    RECOVERY_TIME,
)
TEST_MODES = (
    "event_driven",
    "cached_anomaly_replay",
)
HLS_MODEL_TEST_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "HLS_test" / "config.json"
)
MANAGEMENT_HLS_TIME_BUDGET_SECONDS = 30


def default_management_hls_options():
    """Return the HLS model-test defaults with the comparison time budget."""
    with HLS_MODEL_TEST_CONFIG_PATH.open(encoding="utf-8") as stream:
        hls_config = json.load(stream)
    defaults = hls_config.get("search_defaults")
    if not isinstance(defaults, dict):
        raise ValueError(
            "HLS_test/config.json must define search_defaults."
        )
    return {
        "seed": int(defaults["seed"]),
        "total_time_seconds": MANAGEMENT_HLS_TIME_BUDGET_SECONDS,
        "search_mode": float(defaults["search_mode"]),
        "random_strategy": float(defaults["random_strategy"]),
        "max_repeat_count": int(defaults["max_repeat_count"]),
        "max_iter_count": int(defaults["max_iter_count"]),
        "population_size": int(defaults["population_size"]),
        "tabu_length": int(defaults["tabu_length"]),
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
        "test_mode": "cached_anomaly_replay",
        "initial_schedule_strategy": "merged",
        "scenario": {
            "order_anomaly": {
                "insert_enabled": False,
            },
            "equipment_anomaly": {
                "enabled": True,
                "use_detection_model_results_for_equipment_anomaly": False,
                "prediction_interval": 5,
            },
            "material_anomaly": {
                "automatic_handling": False,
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
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        },
        "method_options": {
            "HLS": default_management_hls_options(),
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
        config.get("test_mode", "cached_anomaly_replay")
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

    order_anomaly.setdefault("insert_enabled", False)
    order_anomaly["insert_enabled"] = _as_bool(
        order_anomaly["insert_enabled"]
    )
    order_anomaly["insert_enabled"] = False
    order_anomaly = {
        "insert_enabled": order_anomaly["insert_enabled"],
    }

    equipment_anomaly.setdefault("enabled", True)
    equipment_anomaly.setdefault(
        "use_detection_model_results_for_equipment_anomaly",
        False,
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
    ] = False
    equipment_anomaly["prediction_interval"] = int(
        equipment_anomaly["prediction_interval"]
    )
    if equipment_anomaly["prediction_interval"] < 1:
        raise ValueError(
            "equipment_anomaly.prediction_interval must be positive."
        )

    material_anomaly.setdefault("automatic_handling", False)
    material_anomaly["automatic_handling"] = _as_bool(
        material_anomaly["automatic_handling"]
    )
    material_anomaly["automatic_handling"] = False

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
    closed_loop["equipment_anomaly_method"] = "HLS"
    closed_loop["order_anomaly_method"] = "Greedy"
    closed_loop["initial_scheduling_method"] = "HLS"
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
    method_options["HLS"] = default_management_hls_options()
    _as_positive_number(
        method_options["LNS"].get("timeout", 30),
        "method_options.LNS.timeout",
    )
    method_options["LNS"]["timeout"] = 30

    config.update(
        {
            "seed": seed,
            "test_mode": "cached_anomaly_replay",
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
            "reschedule_count": summed(
                mode_results,
                "reschedule_count",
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
        "anomaly_trigger_time": ANOMALY_TRIGGER_TIME,
        "anomaly_duration": ANOMALY_DURATION,
        "recovery_time": RECOVERY_TIME,
        "reschedule_times": list(FIXED_RESCHEDULE_TIMES),
        "fixed_anomaly": {
            "process_id": FIXED_ANOMALY_PROCESS_ID,
            "local_machine_id": FIXED_ANOMALY_LOCAL_MACHINE_ID,
            "trigger_time": ANOMALY_TRIGGER_TIME,
            "duration": ANOMALY_DURATION,
            "recovery_time": RECOVERY_TIME,
        },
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
        report("正在准备固定长故障对比场景", 2)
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
        anomaly_horizon = ANOMALY_TRIGGER_TIME
        report("正在缓存 T100 工艺3第二台机器长故障", 42)
        (
            cached_anomaly_events,
            anomaly_cache_summary,
        ) = self._build_cached_long_failure_event(
            config,
            anomaly_horizon,
        )
        event_plan = list(cached_anomaly_events)
        report(
            "异常注入计划已生成",
            48,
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
                50,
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
                70,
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
            "anomaly_trigger_time": ANOMALY_TRIGGER_TIME,
            "anomaly_duration": ANOMALY_DURATION,
            "recovery_time": RECOVERY_TIME,
            "reschedule_times": list(FIXED_RESCHEDULE_TIMES),
            "fixed_anomaly": {
                "process_id": FIXED_ANOMALY_PROCESS_ID,
                "local_machine_id": FIXED_ANOMALY_LOCAL_MACHINE_ID,
                "global_machine_id": int(
                    anomaly_cache_summary["machine_id"]
                ),
                "trigger_time": ANOMALY_TRIGGER_TIME,
                "duration": ANOMALY_DURATION,
                "recovery_time": RECOVERY_TIME,
            },
            "anomaly_plan": event_plan,
            "cached_anomaly_events": cached_anomaly_events,
            "anomaly_cache_summary": anomaly_cache_summary,
            "baseline": {
                "makespan": min(
                    manual["initial_schedule_makespan"],
                    closed_loop["initial_schedule_makespan"],
                ),
                "manual_makespan": manual[
                    "initial_schedule_makespan"
                ],
                "closed_loop_makespan": closed_loop[
                    "initial_schedule_makespan"
                ],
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
        manager.management_method_options = copy.deepcopy(
            config["method_options"]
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
        if not config["scenario"]["material_anomaly"][
            "automatic_handling"
        ]:
            self._disable_material_anomalies(simulator)
        simulator.event_lock = manager.mutation_lock
        simulator.machine_recovery_reoptimizer = (
            manager._reoptimize_after_machine_recovery
        )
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
                phase = self._reschedule_phase(
                    context.get("trigger")
                )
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
                        phase=phase,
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
                        "phase": phase,
                    }
                )
                reoptimization_calls.append(call)
                simulator = manager.simulator
                now = float(context["timestamp"])
                self._unblock_all_stages(simulator)
                if normalized_method == "GREEDY":
                    assignments = self._build_greedy_raw_schedule(
                        manager,
                        current_time=now,
                    )
                    reoptimization = (
                        self._apply_all_process_assignments(
                            manager,
                            assignments,
                            current_time=now,
                            preserve_machine_order=True,
                        )
                    )
                    transport_recalculation = (
                        self._transport_adjusted_schedule_summary(
                            simulator,
                            reoptimization,
                            None,
                        )
                    )
                    call["transport_recalculation"] = (
                        transport_recalculation
                    )
                    return {
                        "success": True,
                        "reschedule_method": str(method),
                        "merged_process_scheduling": True,
                        "process_ids": [1, 2, 3, 4],
                        "assignment_count": len(assignments),
                        "transport_recalculation": (
                            transport_recalculation
                        ),
                        **reoptimization,
                    }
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
                transport_recalculation = (
                    self._transport_adjusted_schedule_summary(
                        simulator,
                        result,
                        None,
                    )
                )
                call["transport_recalculation"] = (
                    transport_recalculation
                )
                return {
                    "success": True,
                    "reschedule_method": str(method),
                    "merged_process_scheduling": True,
                    "process_ids": [1, 2, 3, 4],
                    "assignment_count": len(assignments),
                    "transport_recalculation": (
                        transport_recalculation
                    ),
                    **result,
                }

            call = annotate_reoptimization_call(
                {
                    "method": str(method),
                    "config": dict(method_config or {}),
                    "process_id": kwargs.get("process_id", 1),
                    "phase": self._reschedule_phase(
                        context.get("trigger")
                        if context
                        else None
                    ),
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
            if method_name == "LNS":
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
            initial_transport_recalculation,
        ) = self._apply_initial_schedule(
            manager,
            methods["initial_scheduling_method"],
            int(config["seed"]),
            reoptimization_calls,
        )
        initial_schedule = [
            asdict(operation)
            for operation in simulator.planned_operations
        ]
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
        reschedule_steps = self._build_reschedule_steps(
            reoptimization_calls
        )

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
            "initial_schedule_makespan": (
                initial_transport_recalculation.get(
                    "projected_makespan"
                )
            ),
            "initial_transport_recalculation": (
                initial_transport_recalculation
            ),
            "initial_schedule": initial_schedule,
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
            "reschedule_count": len(reschedule_steps),
            "reschedule_steps": reschedule_steps,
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

    def _build_cached_long_failure_event(self, config, horizon):
        """Create one deterministic long-failure event shared by both modes."""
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

        process_three = None
        for process in source.get("processes", []):
            process_id = int(process["id"])
            if process_id == FIXED_ANOMALY_PROCESS_ID:
                process_three = process
                break
        if process_three is None:
            raise ValueError(
                f"Dataset {dataset_id} does not define process "
                f"{FIXED_ANOMALY_PROCESS_ID}."
            )
        machine_count = int(
            process_three.get(
                "machine_count",
                process_three.get("num_machines", 1),
            )
        )
        machine_offset = int(
            process_three.get("machine_offset", 0)
        )
        if machine_count < FIXED_ANOMALY_LOCAL_MACHINE_ID:
            raise ValueError(
                f"Process {FIXED_ANOMALY_PROCESS_ID} must contain at "
                f"least {FIXED_ANOMALY_LOCAL_MACHINE_ID} machines."
            )
        process_id = FIXED_ANOMALY_PROCESS_ID
        machine_id = (
            machine_offset + FIXED_ANOMALY_LOCAL_MACHINE_ID - 1
        )
        failure_time = float(ANOMALY_TRIGGER_TIME)
        anomaly = MachineAnomalyType.LONG_FAILURE
        duration = int(ANOMALY_DURATION)
        event = {
            "type": "cached_equipment_anomaly",
            "time": failure_time,
            "process_id": int(process_id),
            "local_machine_id": FIXED_ANOMALY_LOCAL_MACHINE_ID,
            "machine_id": int(machine_id),
            "raw_model_anomaly_type": anomaly.value,
            "anomaly_type": anomaly.value,
            "duration": duration,
            "recovery_time": float(RECOVERY_TIME),
            "disposal_method": DEFAULT_DISPOSAL_BY_ANOMALY[anomaly].value,
            "fault_event_id": (
                f"management-long-{int(config['anomaly_seed'])}"
            ),
            "source": "fixed_long_failure",
        }
        summary = {
            "dataset_id": dataset_id,
            "horizon": float(horizon),
            "source": "fixed_long_failure",
            "check_count": 0,
            "alarm_count": 1,
            "process_checks": [],
            "machine_id": int(machine_id),
            "local_machine_id": FIXED_ANOMALY_LOCAL_MACHINE_ID,
            "process_id": int(process_id),
            "fault_time": failure_time,
            "duration": duration,
            "recovery_time": float(RECOVERY_TIME),
        }
        return [event], summary

    def _apply_initial_schedule(
        self,
        manager,
        method,
        seed,
        reoptimization_calls,
    ):
        from simulator.reoptimization import (
            _current_event_timestamp,
        )

        method_name, method_config = (
            manager._reoptimization_request_for_method(
                method,
                seed=seed,
            )
        )
        self._unblock_all_stages(manager.simulator)
        if method_name == "Greedy":
            started_at = time.monotonic()
            assignments = self._build_greedy_raw_schedule(
                manager,
                current_time=INITIAL_SCHEDULE_TIME,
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
            reoptimized = self._apply_all_process_assignments(
                manager,
                assignments,
                current_time=INITIAL_SCHEDULE_TIME,
                preserve_machine_order=True,
            )
            elapsed = round(time.monotonic() - started_at, 3)
            transport_recalculation = (
                self._transport_adjusted_schedule_summary(
                    manager.simulator,
                    reoptimized,
                    None,
                )
            )
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config),
                    "process_id": 0,
                    "process_ids": process_ids,
                    "merged": True,
                    "phase": "initial",
                    "timestamp": INITIAL_SCHEDULE_TIME,
                    "trigger": "initial_schedule",
                    "transport_recalculation": (
                        transport_recalculation
                    ),
                }
            )
            return process_ids, elapsed, transport_recalculation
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
            merged_result = self._apply_merged_schedule(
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
                merged_result.get("transport_recalculation"),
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

        combined_assignments = {}
        for process_id in process_ids:
            combined_assignments.update(results[process_id])
        manager.simulator.preferred_machine_assignments.update(
            combined_assignments
        )
        self._unblock_all_stages(manager.simulator)
        reoptimized = self._apply_all_process_assignments(
            manager,
            combined_assignments,
            current_time=_current_event_timestamp(manager),
        )
        elapsed = round(time.monotonic() - started_at, 3)
        transport_recalculation = (
            self._transport_adjusted_schedule_summary(
                manager.simulator,
                reoptimized,
                None,
            )
        )
        reoptimization_calls.append(
            {
                "method": method_name,
                "config": dict(method_config),
                "process_id": 0,
                "process_ids": process_ids,
                "merged": True,
                "phase": "initial",
                "timestamp": INITIAL_SCHEDULE_TIME,
                "trigger": "initial_schedule",
                "transport_recalculation": transport_recalculation,
            }
        )
        return process_ids, elapsed, transport_recalculation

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
        method_options = dict(method_config or {})
        raw_text, additional_text, delivery_text = (
            self._build_merged_instance(manager)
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
                hls_time_budget = int(
                    method_options.get(
                        "total_time_seconds",
                        MANAGEMENT_HLS_TIME_BUDGET_SECONDS,
                    )
                )
                model_result = manager._get_hls_scheduler().predict(
                    {
                        "raw_lines": raw_text,
                        "instance_name": "management_efficiency_merged",
                        "seed": int(method_options.get("seed", seed)),
                        "total_time_seconds": hls_time_budget,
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
                    hls_time_budget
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
            for row in model_result.get("schedule", []):
                job_id = int(row["job_id"])
                operation_index = int(row["operation_index"])
                task = manager.simulator.jobs[job_id].tasks[
                    operation_index
                ]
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
                assignments[(job_id, task.operation_id)] = machine_id
                manager.simulator.preferred_start_times[
                    (job_id, task.operation_id)
                ] = float(row.get("start_time", 0.0))
            manager.simulator.preferred_machine_assignments.update(
                assignments
            )
            if phase == "initial":
                reoptimization = (
                    self._apply_all_process_assignments(
                        manager,
                        assignments,
                        current_time=0.0,
                        preserve_machine_order=method_name == "HLS",
                    )
                )
            else:
                reoptimization = (
                    self._apply_all_process_assignments(
                        manager,
                        assignments,
                        current_time=_current_event_timestamp(manager),
                        preserve_machine_order=method_name == "HLS",
                    )
                )
        except Exception:
            with manager.state.lock:
                manager.state.status = "running"
            raise
        finally:
            manager.simulator.resume()

        transport_recalculation = (
            self._transport_adjusted_schedule_summary(
                manager.simulator,
                reoptimization,
                model_result.get("objectives", {}).get("makespan"),
            )
        )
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
                "transport_recalculation": transport_recalculation,
                "timestamp": (
                    INITIAL_SCHEDULE_TIME
                    if phase == "initial"
                    else None
                ),
                "trigger": (
                    "initial_schedule"
                    if phase == "initial"
                    else None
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
            "transport_recalculation": transport_recalculation,
            **reoptimization,
        }

    @staticmethod
    def _reschedule_phase(trigger):
        if trigger == "equipment_anomaly":
            return "failure"
        if trigger == "equipment_recovery":
            return "recovery"
        return "anomaly"

    @staticmethod
    def _build_reschedule_steps(reoptimization_calls):
        steps = []
        for call in reoptimization_calls:
            recalculation = call.get("transport_recalculation") or {}
            timestamp = call.get("timestamp")
            if timestamp is None and call.get("phase") == "initial":
                timestamp = INITIAL_SCHEDULE_TIME
            steps.append(
                {
                    "time": (
                        None if timestamp is None else float(timestamp)
                    ),
                    "phase": call.get("phase"),
                    "method": call.get("method"),
                    "trigger": call.get("trigger"),
                    "makespan": recalculation.get("projected_makespan"),
                    "unfinished_operation_count": int(
                        recalculation.get(
                            "recalculated_operation_count",
                            0,
                        )
                    ),
                    "operations": list(
                        recalculation.get("operations", [])
                    ),
                }
            )
        return steps

    @staticmethod
    def _unblock_all_stages(simulator):
        for job in simulator.jobs:
            if job.is_canceled:
                continue
            for task in job.tasks:
                if task.status == "blocked":
                    task.status = "pending"

    @staticmethod
    def _disable_material_anomalies(simulator):
        """Remove material requirements for the isolated comparison."""
        for job in simulator.jobs:
            job.material_consumption = {}
            for task in job.tasks:
                task.material_consumption = {}

    @classmethod
    def _apply_all_process_assignments(
        cls,
        manager,
        assignments,
        current_time,
        preserve_machine_order=False,
    ):
        """Apply one combined assignment map to every process uniformly."""
        cls._unblock_all_stages(manager.simulator)
        result = manager.simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=current_time,
            stage_ids=None,
            preserve_machine_order=preserve_machine_order,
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
    def _transport_adjusted_schedule_summary(
        simulator,
        reoptimization,
        model_makespan,
    ):
        """Describe the transport-aware rebuild applied after a model solve."""
        projected_makespan = max(
            (
                float(operation.end_time)
                for operation in simulator.planned_operations
            ),
            default=0.0,
        )
        recalculated_operations = [
            operation
            for operation in simulator.planned_operations
            if operation.status in {"pending", "scheduled"}
        ]
        operation_times = [
            {
                "job_id": int(operation.job_id),
                "operation_id": int(operation.operation_id),
                "stage_id": operation.stage_id,
                "machine_id": int(operation.machine_id),
                "source_machine": operation.source_machine,
                "start_time": float(operation.start_time),
                "end_time": float(operation.end_time),
                "status": operation.status,
                "transport_time": float(
                    operation.transport_time
                ),
                "transport_segments": [
                    dict(segment)
                    for segment in operation.transport_segments
                ],
            }
            for operation in sorted(
                recalculated_operations,
                key=lambda item: (
                    item.start_time,
                    item.machine_id,
                    item.job_id,
                    item.operation_id,
                ),
            )
        ]
        transport_time = sum(
            sum(
                float(segment.get("transport_time", 0.0))
                for segment in operation.transport_segments
            )
            for operation in recalculated_operations
        )
        simulator.transport_adjusted_makespan = projected_makespan
        return {
            "transport_considered": True,
            "model_makespan": (
                None
                if model_makespan is None
                else float(model_makespan)
            ),
            "projected_makespan": round(projected_makespan, 6),
            "recalculated_operation_count": len(
                recalculated_operations
            ),
            "operations": operation_times,
            "transport_time": round(transport_time, 6),
            "transport_time_added": float(
                reoptimization.get("transport_time_added", 0.0)
            ),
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
            stage_ids=None,
            preserve_unavailable_assignments=True,
            respect_ready_not_before=True,
            defer_unavailable=True,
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
    def _build_merged_instance(manager):
        simulator = manager.simulator
        num_jobs = len(simulator.jobs)
        num_machines = len(simulator.machines)
        raw_rows = [f"{num_jobs} {num_machines} 0"]
        energy_rows = []
        delivery_rows = [
            "# priority ready_time due_time earliness_cost tardiness_cost"
        ]
        for job in simulator.jobs:
            raw_values = [str(job.operation_count)]
            energy_values = [str(job.operation_count)]
            for task in job.tasks:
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
    def _build_greedy_raw_schedule(manager, current_time):
        """Build a transport-blind Greedy assignment and operation order."""
        simulator = manager.simulator
        now = float(current_time)
        available_machines = {
            machine.machine_id
            for machine in simulator.machines
            if machine.machine_status not in {"failed", "repairing"}
        }
        machine_ready = {
            machine_id: now for machine_id in available_machines
        }
        fixed_ends = {}
        for job in simulator.jobs:
            if job.is_canceled:
                continue
            for task in job.tasks:
                key = (job.job_id, task.operation_id)
                if task.status == "processing":
                    machine_ready[task.assigned_machine] = max(
                        machine_ready.get(task.assigned_machine, now),
                        float(
                            simulator._taskEffectiveEnd(task) or now
                        ),
                    )
                if task.status in {"completed", "processing"}:
                    fixed_ends[key] = float(
                        simulator._taskEffectiveEnd(task) or now
                    )

        assignments = {}
        next_operations = {
            job.job_id: next(
                (
                    task.operation_id
                    for task in job.tasks
                    if (
                        task.status in {"pending", "scheduled"}
                        and not simulator._isDeferredTask(
                            (job.job_id, task.operation_id)
                        )
                    )
                ),
                None,
            )
            for job in simulator.jobs
            if not job.is_canceled
        }
        scheduled_ends = dict(fixed_ends)

        while True:
            candidates = []
            for job in simulator.jobs:
                if job.is_canceled:
                    continue
                operation_id = next_operations.get(job.job_id)
                if operation_id is None:
                    continue
                task = job.tasks[operation_id]
                eligible = [
                    machine_id
                    for machine_id in task.eligible_machines
                    if machine_id in available_machines
                ]
                if not eligible:
                    continue
                machine_id = min(
                    eligible,
                    key=lambda candidate: (
                        task.processing_times[candidate],
                        candidate,
                    ),
                )
                if operation_id == 0:
                    release_time = max(now, job.ready_time)
                else:
                    release_time = max(
                        now,
                        scheduled_ends.get(
                            (job.job_id, operation_id - 1),
                            now,
                        ),
                    )
                if task.ready_not_before is not None:
                    release_time = max(
                        release_time,
                        float(task.ready_not_before),
                    )
                start_time = max(
                    release_time,
                    machine_ready[machine_id],
                )
                end_time = (
                    start_time + task.processing_times[machine_id]
                )
                candidates.append(
                    (
                        start_time,
                        -int(job.priority),
                        job.job_id,
                        operation_id,
                        machine_id,
                        end_time,
                    )
                )
            if not candidates:
                break
            (
                start_time,
                _priority,
                job_id,
                operation_id,
                machine_id,
                end_time,
            ) = min(candidates)
            key = (job_id, operation_id)
            assignments[key] = machine_id
            simulator.preferred_start_times[key] = float(start_time)
            scheduled_ends[key] = end_time
            machine_ready[machine_id] = end_time
            job = simulator.jobs[job_id]
            next_operations[job_id] = next(
                (
                    task.operation_id
                    for task in job.tasks
                    if (
                        task.operation_id > operation_id
                        and task.status in {"pending", "scheduled"}
                        and not simulator._isDeferredTask(
                            (job_id, task.operation_id)
                        )
                    )
                ),
                None,
            )
        return assignments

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
