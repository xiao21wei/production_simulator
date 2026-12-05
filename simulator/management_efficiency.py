"""Run management-mode comparison scenarios.

The feature intentionally keeps the comparison away from the live monitor and
model-test pages.  Each mode runs in an isolated ``SimulationManager`` with a
fresh simulator.  The manual mode forces every scheduler-triggering case to
``Greedy``, while the closed-loop mode uses the methods supplied by the UI.
"""

from __future__ import annotations

import time
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from simulator.simulator import Simulator


SCHEDULER_METHODS = ("Greedy", "DRL", "LNS", "HLS", "IAC")
CLOSED_LOOP_METHOD_FIELDS = (
    "initial_scheduling_method",
    "manual_job_insertion_method",
    "auto_job_insertion_method",
    "job_cancellation_method",
    "order_cancellation_method",
    "equipment_long_failure_method",
)
ANOMALY_TYPES = (
    "short_failure",
    "medium_failure",
    "long_failure",
    "degraded",
)
MAX_SIMULATION_EVENTS = 30000


def default_comparison_config(default_dataset_id=None):
    return {
        "dataset_id": default_dataset_id,
        "dataset_ids": [default_dataset_id] if default_dataset_id else [],
        "seed": 42,
        "max_simulation_time": 5000,
        "initial_schedule_strategy": "merged",
        "scenario": {
            "order_anomaly": {
                "insert_enabled": False,
                "insert_time": 20,
                "cancel_enabled": False,
                "cancel_time": 80,
                "cancel_kind": "job",
            },
            "equipment_anomaly": {
                "enabled": False,
                "use_detection_model_results_for_equipment_anomaly": False,
                "trigger_time": 50,
                "process_id": 1,
                "machine_id": None,
                "anomaly_type": "long_failure",
                "duration": 30,
            },
            "material_anomaly": {
                "enabled": False,
                "trigger_time": 40,
                "process_id": 1,
                "machine_id": None,
            },
        },
        "closed_loop": {
            "initial_scheduling_method": "Greedy",
            "manual_job_insertion_method": "Greedy",
            "auto_job_insertion_method": "Greedy",
            "job_cancellation_method": "Greedy",
            "order_cancellation_method": "Greedy",
            "equipment_long_failure_method": "Greedy",
        },
        "method_options": {
            "HLS": {
                "seed": 2,
                "total_time_seconds": 60,
                "search_mode": 0.75,
                "random_strategy": 0.3,
                "max_repeat_count": 100000,
                "max_iter_count": 200,
                "population_size": 96,
                "tabu_length": 60,
            },
            "LNS": {
                "seed": 42,
                "timeout": 60,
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
    initial_schedule_strategy = str(
        config.get("initial_schedule_strategy", "merged")
    ).strip().lower()
    if initial_schedule_strategy not in {"merged", "split"}:
        raise ValueError(
            "initial_schedule_strategy must be 'merged' or 'split'."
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
    order_anomaly.setdefault("cancel_enabled", False)
    order_anomaly.setdefault("insert_time", 20)
    order_anomaly.setdefault("cancel_time", 80)
    order_anomaly.setdefault("cancel_kind", "job")
    order_anomaly["insert_enabled"] = _as_bool(
        order_anomaly["insert_enabled"]
    )
    order_anomaly["cancel_enabled"] = _as_bool(
        order_anomaly["cancel_enabled"]
    )
    order_anomaly["insert_time"] = _as_positive_number(
        order_anomaly["insert_time"],
        "order_anomaly.insert_time",
    )
    order_anomaly["cancel_time"] = _as_positive_number(
        order_anomaly["cancel_time"],
        "order_anomaly.cancel_time",
    )
    cancel_kind = str(order_anomaly["cancel_kind"]).strip().lower()
    if cancel_kind not in {"job", "order"}:
        raise ValueError("order_anomaly.cancel_kind must be 'job' or 'order'.")
    order_anomaly["cancel_kind"] = cancel_kind

    equipment_anomaly.setdefault("enabled", False)
    equipment_anomaly.setdefault(
        "use_detection_model_results_for_equipment_anomaly",
        False,
    )
    equipment_anomaly.setdefault("trigger_time", 50)
    equipment_anomaly.setdefault("process_id", 1)
    equipment_anomaly.setdefault("anomaly_type", "long_failure")
    equipment_anomaly.setdefault("duration", 30)
    equipment_anomaly.setdefault("machine_id", None)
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
    equipment_anomaly["trigger_time"] = _as_positive_number(
        equipment_anomaly["trigger_time"],
        "equipment_anomaly.trigger_time",
    )
    equipment_anomaly["process_id"] = int(
        equipment_anomaly["process_id"]
    )
    if equipment_anomaly["process_id"] < 1:
        raise ValueError("equipment_anomaly.process_id must be positive.")
    anomaly_type = str(equipment_anomaly["anomaly_type"]).strip()
    if anomaly_type not in ANOMALY_TYPES:
        raise ValueError(
            "equipment_anomaly.anomaly_type must be one of: "
            + ", ".join(ANOMALY_TYPES)
            + "."
        )
    equipment_anomaly["anomaly_type"] = anomaly_type
    equipment_anomaly["duration"] = int(
        _as_positive_number(
            equipment_anomaly["duration"],
            "equipment_anomaly.duration",
        )
    )

    material_anomaly.setdefault("enabled", False)
    material_anomaly.setdefault("trigger_time", 40)
    material_anomaly.setdefault("process_id", 1)
    material_anomaly.setdefault("machine_id", None)
    material_anomaly["enabled"] = _as_bool(
        material_anomaly["enabled"]
    )
    material_anomaly["trigger_time"] = _as_positive_number(
        material_anomaly["trigger_time"],
        "material_anomaly.trigger_time",
    )
    material_anomaly["process_id"] = int(
        material_anomaly["process_id"]
    )
    if material_anomaly["process_id"] < 1:
        raise ValueError("material_anomaly.process_id must be positive.")

    closed_loop = config.get("closed_loop", {})
    if not isinstance(closed_loop, dict):
        raise ValueError("closed_loop must be an object.")
    for field in CLOSED_LOOP_METHOD_FIELDS:
        closed_loop[field] = _as_method(
            closed_loop.get(field, "Greedy"),
            f"closed_loop.{field}",
        )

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
        method_options["HLS"].get("total_time_seconds", 60),
        "method_options.HLS.total_time_seconds",
    )
    lns_time = _as_positive_number(
        method_options["LNS"].get("timeout", 60),
        "method_options.LNS.timeout",
    )
    if hls_time <= 0 or lns_time <= 0:
        raise ValueError("HLS and LNS time budgets must be positive.")

    config.update(
        {
            "seed": seed,
            "dataset_ids": dataset_ids,
            "initial_schedule_strategy": initial_schedule_strategy,
            "scenario": {
                "order_anomaly": order_anomaly,
                "equipment_anomaly": equipment_anomaly,
                "material_anomaly": material_anomaly,
            },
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
        "closed_loop_config": successful[0].get(
            "closed_loop_config",
            {},
        ),
        "scenario": successful[0].get("scenario", {}),
    }


def _choose_machine(simulator, process_id, machine_id=None):
    if machine_id is not None:
        normalized = int(machine_id)
        if not 0 <= normalized < len(simulator.machines):
            raise ValueError(f"Unknown machine_id: {normalized}")
        return normalized
    for machine in simulator.machines:
        if getattr(machine, "stage_id", 1) != int(process_id):
            continue
        if machine.machine_status in {"failed", "repairing"}:
            continue
        return machine.machine_id
    raise ValueError(f"No available machine in process {process_id}.")


class ManagementEfficiencyRunner:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()

    def run(self, request):
        config = validate_comparison_config(dict(request))
        manual_methods = {
            field: "Greedy"
            for field in CLOSED_LOOP_METHOD_FIELDS
        }
        closed_methods = {
            field: config["closed_loop"][field]
            for field in CLOSED_LOOP_METHOD_FIELDS
        }
        manual = self._run_mode(
            config,
            "manual",
            manual_methods,
            "Greedy",
        )
        closed_loop = self._run_mode(
            config,
            "closed_loop",
            closed_methods,
            closed_methods["equipment_long_failure_method"],
        )
        return {
            "success": True,
            "scenario": config["scenario"],
            "closed_loop_config": closed_methods,
            "manual": manual,
            "closed_loop": closed_loop,
            "comparison": self._compare(manual, closed_loop),
        }

    def _run_mode(self, config, mode, methods, long_failure_method):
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
        manager.simulator = simulator
        manager.state.selected_dataset = {
            "id": source["id"],
            "name": source["name"],
            "label": source["label"],
        }
        manager.state.set_running(simulator)

        reoptimization_calls = []
        original_reoptimize = manager.reoptimize_command

        def record_reoptimization(method, method_config=None, **kwargs):
            normalized_method = str(method).strip().upper()
            if (
                normalized_method in {"HLS", "LNS"}
                and manager.management_initial_schedule_strategy
                == "merged"
            ):
                method_config = dict(method_config or {})
                return self._apply_merged_schedule(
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
            reoptimization_calls.append(
                {
                    "method": str(method),
                    "config": dict(method_config or {}),
                    "process_id": kwargs.get("process_id", 1),
                }
            )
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
                method_config["total_time_seconds"] = 60
            elif method_name == "LNS":
                method_config["timeout"] = 60
            return method_name, method_config

        manager._reoptimization_request_for_method = (
            managed_request_for_method
        )
        event_counts = Counter()
        original_handle_event = simulator.handleEvent

        def handle_event(event):
            event_counts[type(event).__name__] += 1
            return original_handle_event(event)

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
        state = {"inserted_order_id": None}
        self._run_scenario(
            manager,
            config,
            state,
            reoptimization_calls,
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
            "event_counts": dict(event_counts),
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
        raw_text, additional_text, delivery_text = (
            self._build_merged_instance(manager)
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
            if method_name == "HLS":
                num_jobs = len(manager.simulator.jobs)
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
                        "total_time_seconds": 60,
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
                applied_method_config["total_time_seconds"] = 60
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
                        "timeout": 60,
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
                applied_method_config["timeout"] = 60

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
                reoptimization = manager.simulator.applyModelSchedule(
                    model_result.get("schedule", [])
                )
            else:
                self._unblock_all_stages(manager.simulator)
                reoptimization = (
                    manager.simulator.reoptimizeUnfinishedOperations(
                        assignments,
                        current_time=_current_event_timestamp(manager),
                        stage_ids=None,
                    )
                )
            with manager.state.lock:
                manager.state.plan = [
                    asdict(operation)
                    for operation in manager.simulator.planned_operations
                ]
                manager.state.plan_revision += 1
                manager.state.status = "running"
                manager.state._update_simulator(manager.simulator)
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
            if job.is_canceled:
                continue
            for task in job.tasks:
                if task.status == "blocked":
                    task.status = "pending"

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
                    str(value)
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
    ):
        simulator = manager.simulator
        scenario = config["scenario"]
        seed = int(config["seed"])
        pending = []
        order_config = scenario["order_anomaly"]
        equipment_config = scenario["equipment_anomaly"]
        material_config = scenario["material_anomaly"]
        if order_config["insert_enabled"]:
            pending.append(
                (order_config["insert_time"], "order_insert")
            )
        if order_config["cancel_enabled"]:
            pending.append(
                (order_config["cancel_time"], "order_cancel")
            )
        if equipment_config["enabled"]:
            pending.append(
                (equipment_config["trigger_time"], "equipment_anomaly")
            )
        if material_config["enabled"]:
            pending.append(
                (material_config["trigger_time"], "material_anomaly")
            )
        pending.sort(key=lambda item: item[0])
        pending_index = 0
        max_time = config.get("max_simulation_time")
        max_time = (
            None
            if max_time in {None, ""}
            else float(max_time)
        )
        simulator.updateEventQueue()
        steps = 0
        while simulator.event_queue and steps < MAX_SIMULATION_EVENTS:
            if max_time is not None and simulator.curr_time > max_time:
                break
            event = simulator.event_queue.pop(0)
            simulator.curr_time = max(simulator.curr_time, event.timestamp)
            simulator.handleEvent(event)
            simulator.updateEventQueue()
            while (
                pending_index < len(pending)
                and pending[pending_index][0]
                <= simulator.curr_time + 1e-9
            ):
                _, action = pending[pending_index]
                self._inject_event(
                    manager,
                    config,
                    action,
                    state,
                    seed,
                    reoptimization_calls,
                )
                pending_index += 1
            steps += 1

    def _inject_event(
        self,
        manager,
        config,
        action,
        state,
        seed,
        reoptimization_calls,
    ):
        simulator = manager.simulator
        scenario = config["scenario"]
        if action == "order_insert":
            result = manager.submit_random_jobs(
                seed=seed + 1000,
                order_source="manual",
                process_id=1,
            )
            state["inserted_order_id"] = result.get("order_id")
            return
        if action == "order_cancel":
            cancel_kind = scenario["order_anomaly"]["cancel_kind"]
            if cancel_kind == "order":
                order_id = state.get("inserted_order_id")
                if order_id:
                    manager.cancel_orders([order_id], process_id=1)
                else:
                    manager.cancel_job(
                        self._first_cancelable_job(simulator),
                        process_id=1,
                    )
            else:
                manager.cancel_job(
                    self._first_cancelable_job(simulator),
                    process_id=1,
                )
            return
        if action == "equipment_anomaly":
            equipment = scenario["equipment_anomaly"]
            machine_id = _choose_machine(
                simulator,
                equipment["process_id"],
                equipment["machine_id"],
            )
            if equipment.get(
                "use_detection_model_results_for_equipment_anomaly",
                True,
            ):
                machine = simulator.machines[machine_id]
                manager.handle_prediction_alarms(
                    simulator.curr_time,
                    [
                        {
                            "machine_id": int(
                                getattr(
                                    machine,
                                    "local_machine_id",
                                    machine_id + 1,
                                )
                            )
                            - 1,
                            "is_alarm": True,
                            "anomaly_type": equipment["anomaly_type"],
                            "recommended_duration": equipment["duration"],
                            "fault_event_id": (
                                f"comparison-{machine_id}-"
                                f"{simulator.curr_time}"
                            ),
                        }
                    ],
                    process_id=equipment["process_id"],
                )
            else:
                manager.handle_machine_anomaly(
                    machine_id,
                    equipment["anomaly_type"],
                    equipment["duration"],
                    insert_source="comparison",
                )
            return
        if action == "material_anomaly":
            material = scenario["material_anomaly"]
            machine_id = _choose_material_machine(
                simulator,
                material["process_id"],
                material["machine_id"],
            )
            machine = simulator.machines[machine_id]
            if isinstance(getattr(machine, "materials", None), dict):
                machine.materials = {
                    material_id: 0
                    for material_id in machine.materials
                }
            return
        raise ValueError(f"Unknown scenario action: {action}")

    @staticmethod
    def _first_cancelable_job(simulator):
        for job in simulator.jobs:
            if job.is_canceled:
                continue
            if any(
                task.status not in {"completed", "canceled"}
                for task in job.tasks
            ):
                return job.job_id
        raise ValueError("No cancelable job is available.")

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


def _choose_material_machine(simulator, process_id, machine_id=None):
    if machine_id is not None:
        return _choose_machine(simulator, process_id, machine_id)
    for machine in simulator.machines:
        if getattr(machine, "stage_id", 1) != int(process_id):
            continue
        if not getattr(machine, "pending_operations", None):
            continue
        if isinstance(getattr(machine, "materials", None), dict):
            return machine.machine_id
    return _choose_machine(simulator, process_id, machine_id)
