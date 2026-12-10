"""Reoptimization functions shared by the dashboard APIs."""

import copy
from dataclasses import asdict
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from simulator.dataset import (
    load_model_additional_text,
    load_multi_objective_dataset,
)
from simulator.drl_lns import (
    DRL_LNS_CONFIG_FIELDS,
    LNS_OPTION_FIELDS,
    load_lns_runner_settings,
    solve_drl_lns,
)
from simulator.nsga_solver import NSGA_CONFIG_FIELDS, solve_nsga
from simulator.baseline_solver import solve_baseline
from simulator.nco_solver import solve_nco
from simulator.objective_metrics import (
    deduplicate_points,
    drl_hv_single_norm01,
    non_dominated_points,
    objective_mapping,
)


HLS_OPTION_FIELDS = (
    "total_time_seconds",
    "search_mode",
    "random_strategy",
    "max_repeat_count",
    "max_iter_count",
    "population_size",
    "tabu_length",
)
HYPERVOLUME_REFERENCE_RATIO = 2.0
MODEL_TEST_LNS_DELIVERY_COST_DIR = "delivery_cost1"
LNS_MODEL_TEST_RUNS = 1
LNS_MODEL_TEST_METHODS = {
    "lns",
    "drl",
    "nco",
    "nsga2",
    "nsga3",
}
OBJECTIVE_ALIASES = {
    "makespan": ("makespan",),
    "energy": (
        "energy",
        "total_energy",
        "energy_consumption",
    ),
    "penalty": (
        "penalty",
        "delivery_cost",
        "earliness_tardiness_cost",
    ),
}


def _model_test_process_source(
    manager,
    process_source,
    delivery_cost_dir=None,
):
    """Optionally replace a model-test process source for one test suite."""
    if not delivery_cost_dir:
        return process_source
    raw_name = Path(process_source["raw_file"]).name
    delivery_path = (
        Path(manager.dataset_root)
        / delivery_cost_dir
        / raw_name
    )
    if not delivery_path.is_file():
        raise FileNotFoundError(
            "Model-test delivery-cost dataset not found: "
            f"{delivery_path}"
        )
    return {
        **process_source,
        "delivery_cost_file": str(delivery_path),
    }


def _lns_model_test_options(manager, options):
    """Use DRL-LNS-code defaults, with explicit request values taking priority."""
    _, runner_config = load_lns_runner_settings(
        config_path=manager.drl_lns_config.get("config_path"),
        solver_root=manager.drl_lns_config.get("solver_root"),
    )
    lns_options = copy.deepcopy(runner_config.get("lns_paras", {}))
    lns_options.pop("time_limit_sec", None)
    normalized = {
        "num_samples": int(runner_config.get("num_sample", 1)),
        "seed": int(runner_config.get("global_seed", 42)),
        "allow_cross_scale": bool(
            runner_config.get("allow_cross_scale", True)
        ),
        "lns_options": lns_options,
    }
    for key, value in options.items():
        if key == "lns_options":
            if not isinstance(value, dict):
                raise ValueError("lns_options must be a JSON object.")
            normalized["lns_options"].update(copy.deepcopy(value))
        elif key in LNS_OPTION_FIELDS and key != "seed":
            normalized["lns_options"][key] = copy.deepcopy(value)
        else:
            normalized[key] = copy.deepcopy(value)
    return normalized


def _objective_tuple(values):
    if not isinstance(values, dict):
        return None
    result = []
    for key in ("makespan", "energy", "penalty"):
        value = next(
            (
                values[alias]
                for alias in OBJECTIVE_ALIASES[key]
                if alias in values
            ),
            None,
        )
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        result.append(value)
    return tuple(result)


def compute_hypervolume(
    objectives,
    fifo_objectives,
    reference_ratio=HYPERVOLUME_REFERENCE_RATIO,
):
    """Compute normalized single-point HV in FIFO-ratio objective space.

    Each objective is divided by the FIFO baseline. The reference point is
    ``(reference_ratio, reference_ratio, reference_ratio)``. The result is
    normalized to ``[0, 1]`` by
    ``DRL-LNS-code/eval/moo_metrics.hv_single_norm01``.
    """
    point = _objective_tuple(objectives)
    reference = _objective_tuple(fifo_objectives)
    if point is None or reference is None:
        return None
    if not math.isfinite(float(reference_ratio)) or reference_ratio <= 0:
        raise ValueError("reference_ratio must be a positive number")
    return drl_hv_single_norm01(
        point,
        reference,
        reference_ratio=reference_ratio,
    )


def ensure_hypervolume(model_result):
    """Attach a consistent FIFO-normalized HV to one model result."""
    if not isinstance(model_result, dict):
        return model_result
    hypervolume = compute_hypervolume(
        model_result.get("objectives"),
        model_result.get("fifo_objectives"),
    )
    if hypervolume is not None:
        model_result["hypervolume"] = round(hypervolume, 12)
        model_result["hypervolume_method"] = "hv_single_norm01"
        model_result["hypervolume_normalization"] = "fifo_spt_ratio"
        model_result["hypervolume_reference"] = "fifo_spt"
        model_result["hypervolume_reference_ratio"] = (
            HYPERVOLUME_REFERENCE_RATIO
        )
        return model_result
    existing = model_result.get("hypervolume")
    try:
        existing = float(existing)
    except (TypeError, ValueError):
        existing = None
    if existing is not None and math.isfinite(existing):
        model_result["hypervolume"] = existing
    return model_result


def _nested_model_result(batch_result):
    nested = batch_result.get("result")
    return nested if isinstance(nested, dict) else batch_result


def _feasible_points_from_result(batch_result):
    if not batch_result.get("success", False):
        return []
    model_result = _nested_model_result(batch_result)
    if model_result.get("feasible") is False:
        return []
    candidates = []
    for key in (
        "feasible_solutions",
        "pareto_front",
        "pareto_objectives",
        "elite_objectives",
    ):
        values = model_result.get(key)
        if not isinstance(values, (list, tuple)):
            continue
        for value in values:
            point = _objective_tuple(value)
            if point is not None:
                candidates.append(point)
    selected = _objective_tuple(model_result.get("objectives"))
    if selected is not None:
        candidates.append(selected)
    return deduplicate_points(candidates)


def _feasible_front_from_result(batch_result):
    return non_dominated_points(
        _feasible_points_from_result(batch_result)
    )


def _entry_hv_single_norm01(batch_result):
    model_result = _nested_model_result(batch_result)
    objectives = _objective_tuple(model_result.get("objectives"))
    fifo_objectives = _objective_tuple(model_result.get("fifo_objectives"))
    if objectives is None or fifo_objectives is None:
        return None
    return drl_hv_single_norm01(objectives, fifo_objectives)


def _expand_lns_model_test_tasks(tasks):
    expanded = []
    for task in tasks:
        method = str(task.get("method") or "").strip().lower()
        if method not in LNS_MODEL_TEST_METHODS:
            raise ValueError(
                "LNS model-test methods must be one of: "
                + ", ".join(sorted(LNS_MODEL_TEST_METHODS))
            )
        options = copy.deepcopy(task.get("options") or {})
        base_seed = options.get("seed", 50 if method == "nco" else 42)
        try:
            base_seed = int(base_seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("seed must be an integer.") from exc
        if base_seed < 0:
            raise ValueError("seed must be non-negative.")
        for run_index in range(LNS_MODEL_TEST_RUNS):
            run_options = copy.deepcopy(options)
            run_options["seed"] = base_seed + run_index
            expanded.append(
                {
                    **task,
                    "method": method,
                    "options": run_options,
                    "run_index": run_index,
                    "base_seed": base_seed,
                }
            )
    return expanded


def _run_summary(entry, evaluated_run=None, hypervolume=None):
    model_result = _nested_model_result(entry)
    objectives = _objective_tuple(model_result.get("objectives"))
    summary = {
        "run_index": int(entry.get("run_index", 0)),
        "seed": model_result.get("seed", entry.get("seed")),
        "success": bool(entry.get("success", False)),
        "objectives": (
            objective_mapping(objectives)
            if objectives is not None
            else None
        ),
    }
    if not summary["success"]:
        summary["error"] = entry.get("error")
    if evaluated_run is not None:
        summary["hypervolume"] = evaluated_run["hypervolume"]
        summary["raw_front"] = [
            objective_mapping(point)
            for point in evaluated_run["raw_front"]
        ]
        summary["normalized_front"] = [
            objective_mapping(point)
            for point in evaluated_run["normalized_front"]
        ]
    elif hypervolume is not None:
        summary["hypervolume"] = hypervolume
    return summary


def _finalize_lns_batch_results(tasks, expanded_tasks, run_results):
    entries_by_group = {}
    entries_by_dataset = {}
    for task, result in zip(expanded_tasks, run_results):
        entry = {
            **result,
            "run_index": int(task.get("run_index", 0)),
            "seed": (task.get("options") or {}).get("seed"),
        }
        key = (str(task["dataset_id"]), str(task["method"]))
        entries_by_group.setdefault(key, []).append(entry)
        entries_by_dataset.setdefault(str(task["dataset_id"]), []).append(
            (task, entry)
        )

    finalized_by_group = {}
    completed_runs = 0
    failed_runs = 0
    incomplete_groups = 0
    for dataset_id, dataset_entries in entries_by_dataset.items():
        dataset_entries.sort(
            key=lambda item: (
                str(item[0]["method"]),
                int(item[0].get("run_index", 0)),
            )
        )
        run_hypervolumes = {}
        for task, entry in dataset_entries:
            if not entry.get("success", False):
                failed_runs += 1
                continue
            hypervolume = _entry_hv_single_norm01(entry)
            if hypervolume is None:
                failed_runs += 1
                continue
            completed_runs += 1
            run_hypervolumes[id(entry)] = hypervolume

        for task in tasks:
            if str(task["dataset_id"]) != dataset_id:
                continue
            method = str(task["method"])
            entries = sorted(
                entries_by_group.get((dataset_id, method), []),
                key=lambda entry: entry["run_index"],
            )
            successful_entries = [
                entry for entry in entries
                if bool(entry.get("success", False))
                and _feasible_front_from_result(entry)
                and id(entry) in run_hypervolumes
            ]
            if not successful_entries:
                error_messages = [
                    str(entry.get("error"))
                    for entry in entries
                    if entry.get("error")
                ]
                finalized_by_group[(dataset_id, method)] = {
                    "success": False,
                    "dataset_id": dataset_id,
                    "method": method,
                    "runs_requested": LNS_MODEL_TEST_RUNS,
                    "runs_completed": len(successful_entries),
                    "runs": [
                        _run_summary(entry)
                        for entry in entries
                    ],
                    "error": (
                        "No feasible objectives were returned."
                        if not error_messages
                        else "; ".join(error_messages)
                    ),
                }
                continue

            if len(successful_entries) < LNS_MODEL_TEST_RUNS:
                incomplete_groups += 1
            representative = max(
                successful_entries,
                key=lambda entry: run_hypervolumes[id(entry)],
            )
            method_hypervolume = run_hypervolumes[id(representative)]
            method_front = non_dominated_points(
                point
                for entry in successful_entries
                for point in _feasible_front_from_result(entry)
            )
            merged = copy.deepcopy(representative)
            model_result = _nested_model_result(merged)
            model_result.update(
                {
                    "hypervolume": method_hypervolume,
                    "hypervolume_method": "hv_single_norm01",
                    "hypervolume_normalization": "fifo_spt_ratio",
                    "hypervolume_reference": "fifo_spt",
                    "hypervolume_reference_ratio": (
                        HYPERVOLUME_REFERENCE_RATIO
                    ),
                    "hypervolume_method_front": [
                        objective_mapping(point)
                        for point in method_front
                    ],
                    "hypervolume_runs": [
                        _run_summary(
                            entry,
                            hypervolume=run_hypervolumes[id(entry)],
                        )
                        for entry in successful_entries
                    ],
                }
            )
            merged.update(
                {
                    "success": True,
                    "runs_requested": LNS_MODEL_TEST_RUNS,
                    "runs_completed": len(successful_entries),
                    "runs": [
                        _run_summary(
                            entry,
                            hypervolume=run_hypervolumes.get(id(entry)),
                        )
                        for entry in entries
                    ],
                }
            )
            finalized_by_group[(dataset_id, method)] = merged

    results = [
        finalized_by_group.get(
            (str(task["dataset_id"]), str(task["method"])),
            {
                "success": False,
                "dataset_id": task["dataset_id"],
                "method": task["method"],
                "error": "LNS model-test group was not evaluated.",
            },
        )
        for task in tasks
    ]
    completed_groups = sum(result.get("success", False) for result in results)
    execution = {
        "requested_jobs": len(tasks),
        "completed_jobs": completed_groups,
        "failed_jobs": len(tasks) - completed_groups,
        "run_attempts": len(expanded_tasks),
        "completed_runs": completed_runs,
        "failed_runs": failed_runs,
        "incomplete_groups": incomplete_groups,
    }
    return results, execution


def _lns_portfolio_seeds(configured_seeds):
    if not isinstance(configured_seeds, (list, tuple)):
        raise ValueError(
            "portfolio_seeds must be a list of non-negative integers."
        )
    seeds = []
    for value in configured_seeds:
        if isinstance(value, bool):
            raise ValueError(
                "portfolio_seeds must be a list of non-negative integers."
            )
        try:
            seed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "portfolio_seeds must be a list of non-negative integers."
            ) from exc
        if seed < 0:
            raise ValueError(
                "portfolio_seeds must be a list of non-negative integers."
            )
        if seed not in seeds:
            seeds.append(seed)
    if not seeds:
        raise ValueError("portfolio_seeds must not be empty.")
    return seeds


def _lns_portfolio_weight_sets(configured_sets):
    if configured_sets is None:
        return None
    if not isinstance(configured_sets, (list, tuple)) or not configured_sets:
        raise ValueError(
            "portfolio_weight_sets must be a non-empty list of "
            "three-value weight objects."
        )
    normalized = []
    for item in configured_sets:
        if isinstance(item, dict):
            values = (
                item.get("makespan"),
                item.get("energy"),
                item.get("penalty"),
            )
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            values = item
        else:
            raise ValueError(
                "portfolio_weight_sets must contain three numeric weights."
            )
        try:
            values = tuple(float(value) for value in values)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "portfolio_weight_sets must contain three numeric weights."
            ) from exc
        if any(value <= 0 for value in values):
            raise ValueError(
                "portfolio_weight_sets weights must be positive."
            )
        normalized.append(
            {
                "makespan": values[0],
                "energy": values[1],
                "penalty": values[2],
            }
        )
    return normalized


def _lns_portfolio_num_samples(configured_values):
    if configured_values is None:
        return None
    if not isinstance(configured_values, (list, tuple)) or not configured_values:
        raise ValueError(
            "portfolio_num_samples must be a non-empty list of "
            "positive integers."
        )
    normalized = []
    for value in configured_values:
        if isinstance(value, bool):
            raise ValueError(
                "portfolio_num_samples must be positive integers."
            )
        try:
            value = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "portfolio_num_samples must be positive integers."
            ) from exc
        if value < 1:
            raise ValueError(
                "portfolio_num_samples must be positive integers."
            )
        normalized.append(value)
    return normalized
REOPTIMIZATION_API_ENDPOINTS = {
    "greedy": "/api/reoptimize/greedy",
    "drl": "/api/reoptimize/drl",
    "hls": "/api/reoptimize/hls",
    "iac": "/api/reoptimize/iac",
    "lns": "/api/reoptimize/lns",
}


def _current_event_timestamp(manager):
    return max(
        manager.simulator.curr_time,
        manager.simulator.clock.current_simulation_time,
        manager.simulator.pending_event_timestamp
        or manager.simulator.curr_time,
    )


def _serialize_plan(planned_operations):
    return [asdict(operation) for operation in planned_operations]


def _enter_reoptimization(manager, process_id):
    with manager.state.lock:
        if manager.simulator is None:
            raise ValueError("Simulation has not been started.")
        if manager.state.status != "running":
            raise ValueError(
                "Simulation must be running to reoptimize."
            )
        try:
            process_id = int(process_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("process_id must be an integer.") from exc
        manager.state.status = "reoptimizing"
    manager.simulator.pause()
    return process_id


def _leave_reoptimization_failed(manager, log_request, exc):
    with manager.state.lock:
        manager.state.status = "running"
    manager.simulator.resume()
    if manager.run_logger is not None:
        manager.run_logger.record_reoptimization(
            {
                **log_request,
                "simulation_time": manager.simulator.curr_time,
            },
            {
                "success": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
            manager.simulator,
        )


def _apply_assignments(manager, assignments, process_id):
    reoptimization = manager.simulator.reoptimizeUnfinishedOperations(
        assignments,
        current_time=_current_event_timestamp(manager),
        stage_ids={int(process_id)},
    )
    with manager.state.lock:
        manager.state.plan = _serialize_plan(
            manager.simulator.planned_operations
        )
        manager.state.plan_revision += 1
        manager.state._update_simulator(manager.simulator)
    return reoptimization


def _defer_resume(manager, reoptimization, wait_for_animation):
    return manager._defer_resume_for_reoptimization_animation(
        reoptimization,
        wait_for_animation,
    )


def _record_success(manager, log_request, response):
    if manager.run_logger is not None:
        manager.run_logger.record_reoptimization(
            {
                **log_request,
                "simulation_time": manager.simulator.curr_time,
            },
            response,
            manager.simulator,
        )


def _select_process_source(manager, process_id):
    source = manager.selected_source
    if source is None:
        raise ValueError("No dataset has been selected.")
    process_source = next(
        (
            item
            for item in source.get("processes", [])
            if int(item["id"]) == process_id
        ),
        None,
    )
    if process_source is None:
        if process_id != 1:
            raise ValueError(f"Unknown process_id: {process_id}")
        process_source = source
    return source, process_source


def _unfinished_operation_map(manager, process_id):
    return {
        (
            job.job_id,
            task.stage_operation_id,
        ): task.operation_id
        for job in manager.simulator.jobs
        for task in job.tasks
        if (
            task.status in {"pending", "scheduled"}
            and task.stage_id == process_id
        )
    }


def build_transport_aware_gantt(
    schedule,
    raw_file,
    additional_file,
    delivery_cost_file=None,
):
    """Return schedule rows with transport-adjusted times and segments."""
    dataset = load_multi_objective_dataset(
        raw_file,
        additional_file,
        delivery_cost_file,
    )
    rows = [dict(row) for row in schedule]
    if not rows:
        return rows, {
            "makespan": 0,
            "transport_time": 0,
            "transport_segments": 0,
        }

    jobs_by_id = {
        int(job.job_id): job
        for job in dataset.jobs
    }
    rows_by_job = {}
    for row in rows:
        job_id = int(row["job_id"])
        operation_index = int(
            row.get("operation_index", row.get("operation_id", -1))
        )
        if job_id not in jobs_by_id:
            raise ValueError(f"Unknown job in schedule: {job_id}")
        job = jobs_by_id[job_id]
        if not 0 <= operation_index < job.operation_count:
            raise ValueError(
                f"Invalid operation {operation_index} for job {job_id}"
            )
        machine_id = int(row["machine_id"])
        processing_time = float(
            row.get(
                "processing_time",
                job.tasks[operation_index].processing_times[machine_id],
            )
        )
        row["job_id"] = job_id
        row["operation_index"] = operation_index
        row["machine_id"] = machine_id
        row["processing_time"] = processing_time
        row.pop("operation_id", None)
        rows_by_job.setdefault(job_id, {})[operation_index] = row

    nodes = []
    processing = {}
    machine_id_by_node = {}
    rows_by_node = {}
    initial_start = {}
    for job_id, operations in rows_by_job.items():
        job = jobs_by_id[job_id]
        if set(operations) != set(range(job.operation_count)):
            raise ValueError(
                f"Schedule is incomplete for job {job_id}."
            )
        for operation_index, row in operations.items():
            node = (job_id, operation_index)
            nodes.append(node)
            rows_by_node[node] = row
            processing[node] = row["processing_time"]
            machine_id_by_node[node] = row["machine_id"]
            if operation_index == 0:
                initial_start[node] = float(job.ready_time)

    edges = {node: {} for node in nodes}
    indegree = {node: 0 for node in nodes}

    def add_edge(source, target, lag):
        existing = edges[source].get(target)
        if existing is None:
            indegree[target] += 1
            edges[source][target] = float(lag)
        else:
            edges[source][target] = max(existing, float(lag))

    for job_id, operations in rows_by_job.items():
        ordered = sorted(operations)
        for previous_index, current_index in zip(
            ordered,
            ordered[1:],
        ):
            previous = (job_id, previous_index)
            current = (job_id, current_index)
            source_machine = machine_id_by_node[previous]
            target_machine = machine_id_by_node[current]
            transport_time = (
                float(
                    dataset.transport_time[
                        source_machine
                    ][target_machine]
                )
                if source_machine != target_machine
                else 0.0
            )
            add_edge(
                previous,
                current,
                processing[previous] + transport_time,
            )

    rows_by_machine = {}
    for row in rows:
        rows_by_machine.setdefault(row["machine_id"], []).append(row)
    for machine_rows in rows_by_machine.values():
        machine_rows.sort(
            key=lambda row: (
                float(row.get("start_time", 0)),
                int(row.get("sequence", 0)),
                int(row["job_id"]),
                int(row["operation_index"]),
            )
        )
        for previous_row, current_row in zip(
            machine_rows,
            machine_rows[1:],
        ):
            previous = (
                int(previous_row["job_id"]),
                int(previous_row["operation_index"]),
            )
            current = (
                int(current_row["job_id"]),
                int(current_row["operation_index"]),
            )
            add_edge(previous, current, processing[previous])

    start_times = {
        node: initial_start.get(node, 0.0)
        for node in nodes
    }
    ready = sorted(
        (
            node
            for node in nodes
            if indegree[node] == 0
        ),
        key=lambda node: (start_times[node], node),
    )
    visited = 0
    while ready:
        node = ready.pop(0)
        visited += 1
        for target, lag in edges[node].items():
            start_times[target] = max(
                start_times[target],
                start_times[node] + lag,
            )
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort(
                    key=lambda item: (start_times[item], item)
                )
    if visited != len(nodes):
        raise ValueError(
            "Transport-aware schedule contains a precedence cycle."
        )

    result = []
    total_transport_time = 0.0
    transport_segments = 0
    for node in nodes:
        row = rows_by_node[node]
        row["solver_start_time"] = row.get("start_time")
        row["solver_end_time"] = row.get("end_time")
        row["start_time"] = start_times[node]
        row["end_time"] = start_times[node] + processing[node]
        row["processing_time"] = processing[node]
        result.append(row)

    for job_id, operations in rows_by_job.items():
        ordered = sorted(operations)
        for previous_index, current_index in zip(
            ordered,
            ordered[1:],
        ):
            previous = (job_id, previous_index)
            current = (job_id, current_index)
            source_machine = machine_id_by_node[previous]
            target_machine = machine_id_by_node[current]
            if source_machine == target_machine:
                continue
            transport_time = float(
                dataset.transport_time[
                    source_machine
                ][target_machine]
            )
            transport_start = (
                start_times[previous] + processing[previous]
            )
            row = rows_by_node[current]
            row["transport_source_machine_id"] = source_machine
            row["transport_target_machine_id"] = target_machine
            row["transport_start_time"] = transport_start
            row["transport_end_time"] = (
                transport_start + transport_time
            )
            row["transport_time"] = transport_time
            total_transport_time += transport_time
            transport_segments += 1

    result.sort(
        key=lambda row: (
            row["start_time"],
            row["machine_id"],
            row["job_id"],
            row["operation_index"],
        )
    )
    makespan = max(
        (float(row["end_time"]) for row in result),
        default=0.0,
    )
    return result, {
        "makespan": makespan,
        "transport_time": total_transport_time,
        "transport_segments": transport_segments,
    }


def greedy_reoptimize(
    manager,
    process_id=1,
    wait_for_animation=False,
):
    """Reassign unfinished operations to the fastest available machine."""
    with manager.mutation_lock:
        process_id = _enter_reoptimization(manager, process_id)
        log_request = {
            "optimizer": "greedy",
            "process_id": process_id,
        }
        try:
            reoptimization = (
                manager.simulator._greedyRescheduleUnfinished(
                    _current_event_timestamp(manager),
                    stage_ids={process_id},
                )
            )
            with manager.state.lock:
                manager.state.plan = _serialize_plan(
                    manager.simulator.planned_operations
                )
                manager.state.plan_revision += 1
                manager.state._update_simulator(manager.simulator)
        except Exception as exc:
            _leave_reoptimization_failed(
                manager,
                log_request,
                exc,
            )
            raise

        animation_state = _defer_resume(
            manager,
            reoptimization,
            wait_for_animation,
        )
        response = {
            "success": True,
            "optimizer": "greedy",
            "algorithm": "fastest_available_machine",
            "assignment_scope": "pending_and_scheduled_operations",
            "transport_time_recalculated": True,
            "process_ids": [process_id],
            **reoptimization,
            **animation_state,
        }
        _record_success(manager, log_request, response)
        return response


def drl_reoptimize(
    manager,
    num_samples=1,
    seed=0,
    process_id=1,
    wait_for_animation=False,
):
    """Use the MOFJSP DRL scheduler to reassign unfinished operations."""
    try:
        num_samples = int(num_samples)
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "num_samples and seed must be integers."
        ) from exc
    with manager.mutation_lock:
        process_id = _enter_reoptimization(manager, process_id)
        log_request = {
            "optimizer": "drl",
            "num_samples": num_samples,
            "seed": seed,
            "process_id": process_id,
        }
        try:
            model_result, assignments = manager._request_drl_assignments(
                num_samples=num_samples,
                seed=seed,
                process_id=process_id,
            )
            reoptimization = _apply_assignments(
                manager,
                assignments,
                process_id,
            )
        except Exception as exc:
            _leave_reoptimization_failed(
                manager,
                log_request,
                exc,
            )
            raise

        animation_state = _defer_resume(
            manager,
            reoptimization,
            wait_for_animation,
        )
        response = {
            "success": True,
            "optimizer": "drl",
            "model": model_result.get("model"),
            "num_samples": model_result.get("num_samples"),
            "model_objectives": model_result.get("objectives"),
            "process_ids": [process_id],
            **reoptimization,
            **animation_state,
        }
        _record_success(manager, log_request, response)
        return response


def _build_lns_request(manager, source, process_id, options):
    configured = dict(manager.drl_lns_config)
    unknown = sorted(
        set(options) - DRL_LNS_CONFIG_FIELDS
    )
    if unknown:
        raise ValueError(
            "Unsupported LNS config fields: "
            + ", ".join(unknown)
        )

    lns_options = dict(configured.get("lns_options", {}))
    for key, value in configured.items():
        if key in LNS_OPTION_FIELDS and key != "seed":
            lns_options[key] = value
    nested_options = options.get("lns_options")
    if nested_options is not None:
        if not isinstance(nested_options, dict):
            raise ValueError("lns_options must be a JSON object.")
        lns_options.update(nested_options)

    for key, value in options.items():
        if key == "lns_options":
            continue
        if key in LNS_OPTION_FIELDS and key != "seed":
            lns_options[key] = value
        else:
            configured[key] = value
    configured["lns_options"] = lns_options
    configured.update(
        {
            "raw_file": source["raw_file"],
            "additional_file": source["additional_file"],
            "delivery_cost_file": source.get("delivery_cost_file"),
            "dataset_root": str(manager.dataset_root),
            "process_id": int(process_id),
        }
    )
    return configured


def lns_reoptimize(
    manager,
    process_id=1,
    wait_for_animation=False,
    **options,
):
    """Use DRL construction plus large-neighborhood search."""
    with manager.mutation_lock:
        process_id = _enter_reoptimization(manager, process_id)
        try:
            _, process_source = _select_process_source(
                manager,
                process_id,
            )
        except Exception:
            with manager.state.lock:
                manager.state.status = "running"
            manager.simulator.resume()
            raise

        log_request = {
            "optimizer": "drl_lns",
            "process_id": process_id,
            "options": dict(options),
        }
        try:
            request = _build_lns_request(
                manager,
                process_source,
                process_id,
                options,
            )
            if manager.drl_lns_solver_factory is not None:
                model_result = manager.drl_lns_solver_factory(
                    **request
                )
            else:
                model_result = solve_drl_lns(**request)

            unfinished_key_map = _unfinished_operation_map(
                manager,
                process_id,
            )
            assignments = {}
            for row in model_result.get("schedule", []):
                stage_key = (
                    int(row["job_id"]),
                    int(row["operation_index"]),
                )
                operation_id = unfinished_key_map.get(stage_key)
                if operation_id is None:
                    continue
                assignments[(stage_key[0], operation_id)] = (
                    int(row["machine_id"])
                    + int(process_source.get("machine_offset", 0))
                )
            assignments = manager._completeUnfinishedAssignments(
                assignments,
                stage_ids={process_id},
            )
            reoptimization = _apply_assignments(
                manager,
                assignments,
                process_id,
            )
        except Exception as exc:
            _leave_reoptimization_failed(
                manager,
                log_request,
                exc,
            )
            raise

        animation_state = _defer_resume(
            manager,
            reoptimization,
            wait_for_animation,
        )
        response = {
            "success": True,
            "optimizer": "drl_lns",
            "method": model_result.get("method", "DRL-LNS"),
            "model": model_result.get("model"),
            "lns_policy": model_result.get("lns_policy"),
            "drl_lns_objectives": model_result.get(
                "objectives",
                {},
            ),
            "drl_lns_delivery_cost": model_result.get(
                "delivery_cost"
            ),
            "drl_lns_runtime_seconds": model_result.get(
                "runtime_seconds"
            ),
            "drl_lns_schedule_times_used": False,
            "delivery_cost_used": model_result.get(
                "delivery_cost_used",
                bool(process_source.get("delivery_cost_file")),
            ),
            "transport_time_recalculated": True,
            "assignment_scope": (
                "pending_and_scheduled_operations"
            ),
            "process_ids": [process_id],
            "drl_lns_assignment_count": len(assignments),
            **reoptimization,
            **animation_state,
        }
        _record_success(manager, log_request, response)
        return response


def test_lns_model(
    manager,
    dataset_id=None,
    process_id=1,
    **options,
):
    """Run LNS inference for one dataset without changing simulation state."""
    source = (
        manager.datasets_by_id.get(dataset_id)
        if dataset_id
        else manager.selected_source
    )
    if dataset_id and source is None:
        raise ValueError(f"Unknown dataset ID: {dataset_id}")
    if source is None:
        source = manager.datasets_by_id[manager.default_dataset_id]

    try:
        process_id = int(process_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("process_id must be an integer.") from exc
    process_source = next(
        (
            item
            for item in source.get("processes", [])
            if int(item["id"]) == process_id
        ),
        None,
    )
    if process_source is None:
        if process_id != 1:
            raise ValueError(f"Unknown process_id: {process_id}")
        process_source = source
    process_source = _model_test_process_source(
        manager,
        process_source,
        MODEL_TEST_LNS_DELIVERY_COST_DIR,
    )
    options = _lns_model_test_options(
        manager,
        options,
    )

    request = _build_lns_request(
        manager,
        process_source,
        process_id,
        options,
    )
    if manager.drl_lns_solver_factory is not None:
        model_result = manager.drl_lns_solver_factory(**request)
        portfolio_seeds = [request["seed"]]
    else:
        portfolio_weight_sets = _lns_portfolio_weight_sets(
            request.get("portfolio_weight_sets")
        )
        portfolio_num_samples = _lns_portfolio_num_samples(
            request.get("portfolio_num_samples")
        )
        solver_request = {
            key: value
            for key, value in request.items()
            if key not in {
                "portfolio_seeds",
                "portfolio_weight_sets",
                "portfolio_num_samples",
            }
        }
        configured_portfolio_seeds = request.get("portfolio_seeds")
        if configured_portfolio_seeds is None:
            portfolio_seeds = [request["seed"]]
        else:
            portfolio_seeds = _lns_portfolio_seeds(
                configured_portfolio_seeds
            )

        def run_seed(seed, portfolio_index):
            seed_lns_options = dict(request.get("lns_options", {}))
            if portfolio_weight_sets:
                seed_lns_options["weights"] = dict(
                    portfolio_weight_sets[
                        portfolio_index % len(portfolio_weight_sets)
                    ]
                )
            seed_request = {
                **solver_request,
                "seed": seed,
                "lns_options": seed_lns_options,
            }
            if portfolio_num_samples:
                seed_request["num_samples"] = portfolio_num_samples[
                    portfolio_index % len(portfolio_num_samples)
                ]
            candidate = ensure_hypervolume(
                solve_drl_lns(**seed_request)
            )
            candidate["portfolio_weight_set"] = dict(
                seed_lns_options.get("weights", {})
            )
            candidate["portfolio_num_sample"] = int(
                seed_request["num_samples"]
            )
            return candidate

        candidates = []
        errors = []
        with ThreadPoolExecutor(
            max_workers=len(portfolio_seeds)
        ) as executor:
            futures = {
                executor.submit(run_seed, seed, index): seed
                for index, seed in enumerate(portfolio_seeds)
            }
            for future in as_completed(futures):
                try:
                    candidates.append(future.result())
                except Exception as exc:
                    errors.append(
                        f"seed {futures[future]}: {exc}"
                    )
        if not candidates:
            raise RuntimeError(
                "All LNS portfolio runs failed: "
                + "; ".join(errors)
            )
        model_result = max(
            candidates,
            key=lambda item: (
                float(item.get("hypervolume", 0.0)),
                -float(item["objectives"]["makespan"]),
            ),
        )
    model_result = ensure_hypervolume(model_result)
    model_result["portfolio_seeds"] = portfolio_seeds
    model_result["schedule"], gantt_objectives = (
        build_transport_aware_gantt(
            model_result.get("schedule", []),
            process_source["raw_file"],
            process_source["additional_file"],
            process_source.get("delivery_cost_file"),
        )
    )
    model_result["gantt_objectives"] = gantt_objectives
    return {
        "success": True,
        "test_type": "lns",
        "dataset_id": source["id"],
        "process_id": process_id,
        "parameters": {
            "num_samples": request.get("num_samples"),
            "seed": request.get("seed"),
            "allow_cross_scale": request.get("allow_cross_scale"),
            "timeout": request.get("timeout"),
            "lns_options": request.get("lns_options", {}),
            "portfolio_seeds": portfolio_seeds,
        },
        "result": model_result,
    }


def test_nsga_model(
    manager,
    dataset_id=None,
    process_id=1,
    method="nsga2",
    **options,
):
    """Run NSGA-II or NSGA-III without changing the active schedule."""
    source = (
        manager.datasets_by_id.get(dataset_id)
        if dataset_id
        else manager.selected_source
    )
    if dataset_id and source is None:
        raise ValueError(f"Unknown dataset ID: {dataset_id}")
    if source is None:
        source = manager.datasets_by_id[manager.default_dataset_id]

    try:
        process_id = int(process_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("process_id must be an integer.") from exc
    process_source = next(
        (
            item
            for item in source.get("processes", [])
            if int(item["id"]) == process_id
        ),
        None,
    )
    if process_source is None:
        if process_id != 1:
            raise ValueError(f"Unknown process_id: {process_id}")
        process_source = source
    process_source = _model_test_process_source(
        manager,
        process_source,
        options.get("delivery_cost_dir"),
    )

    request_options = {
        key: options[key]
        for key in NSGA_CONFIG_FIELDS
        if key in options
    }
    request = {
        "raw_file": process_source["raw_file"],
        "additional_file": process_source["additional_file"],
        "delivery_cost_file": process_source.get("delivery_cost_file"),
        "dataset_root": manager.config_path.parent,
        "process_id": process_id,
        "solver_root": options.get("solver_root"),
        "config_path": options.get("config_path"),
        "python_executable": options.get("python_executable"),
        "timeout": options.get("timeout"),
        "allow_first_feasible_overrun": options.get(
            "allow_first_feasible_overrun",
            False,
        ),
        "method": method,
        "nsga_options": {
            key: value
            for key, value in request_options.items()
            if key != "timeout"
        },
    }
    model_result = solve_nsga(**request)
    model_result = ensure_hypervolume(model_result)
    model_result["schedule"], gantt_objectives = (
        build_transport_aware_gantt(
            model_result.get("schedule", []),
            process_source["raw_file"],
            process_source["additional_file"],
            process_source.get("delivery_cost_file"),
        )
    )
    model_result["gantt_objectives"] = gantt_objectives
    return {
        "success": True,
        "test_type": "nsga",
        "dataset_id": source["id"],
        "process_id": process_id,
        "method": method,
        "parameters": {
            "method": method,
            "timeout": request.get("timeout"),
            "nsga_options": request.get("nsga_options", {}),
        },
        "result": model_result,
    }


def test_baseline_model(
    manager,
    dataset_id=None,
    process_id=1,
    method="fifo_spt",
    **options,
):
    """Run FIFO+SPT or DRL-construction baseline without changing state."""
    source = (
        manager.datasets_by_id.get(dataset_id)
        if dataset_id
        else manager.selected_source
    )
    if dataset_id and source is None:
        raise ValueError(f"Unknown dataset ID: {dataset_id}")
    if source is None:
        source = manager.datasets_by_id[manager.default_dataset_id]

    try:
        process_id = int(process_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("process_id must be an integer.") from exc
    process_source = next(
        (
            item
            for item in source.get("processes", [])
            if int(item["id"]) == process_id
        ),
        None,
    )
    if process_source is None:
        if process_id != 1:
            raise ValueError(f"Unknown process_id: {process_id}")
        process_source = source
    process_source = _model_test_process_source(
        manager,
        process_source,
        options.get("delivery_cost_dir"),
    )

    request = {
        "raw_file": process_source["raw_file"],
        "additional_file": process_source["additional_file"],
        "delivery_cost_file": process_source.get("delivery_cost_file"),
        "dataset_root": manager.config_path.parent,
        "process_id": process_id,
        "solver_root": options.get("solver_root"),
        "config_path": options.get("config_path"),
        "python_executable": options.get("python_executable"),
        "timeout": options.get("timeout"),
        "allow_first_feasible_overrun": options.get(
            "allow_first_feasible_overrun",
            False,
        ),
        "method": method,
        "num_samples": options.get("num_samples", 1),
        "seed": options.get("seed", 42),
        "model_path": options.get("model_path"),
    }
    model_result = solve_baseline(**request)
    model_result = ensure_hypervolume(model_result)
    model_result["schedule"], gantt_objectives = (
        build_transport_aware_gantt(
            model_result.get("schedule", []),
            process_source["raw_file"],
            process_source["additional_file"],
            process_source.get("delivery_cost_file"),
        )
    )
    model_result["gantt_objectives"] = gantt_objectives
    return {
        "success": True,
        "test_type": "baseline",
        "dataset_id": source["id"],
        "process_id": process_id,
        "method": method,
        "parameters": {
            "method": method,
            "timeout": request.get("timeout"),
            "num_samples": request.get("num_samples"),
            "seed": request.get("seed"),
        },
        "result": model_result,
    }


def test_nco_model(
    manager,
    dataset_id=None,
    process_id=1,
    **options,
):
    """Run NCO inference without changing simulation state."""
    source = (
        manager.datasets_by_id.get(dataset_id)
        if dataset_id
        else manager.selected_source
    )
    if dataset_id and source is None:
        raise ValueError(f"Unknown dataset ID: {dataset_id}")
    if source is None:
        source = manager.datasets_by_id[manager.default_dataset_id]
    process_id = int(process_id)
    process_source = next(
        (
            item
            for item in source.get("processes", [])
            if int(item["id"]) == process_id
        ),
        None,
    )
    if process_source is None:
        if process_id != 1:
            raise ValueError(f"Unknown process_id: {process_id}")
        process_source = source
    process_source = _model_test_process_source(
        manager,
        process_source,
        options.get("delivery_cost_dir"),
    )

    request = {
        "raw_file": process_source["raw_file"],
        "additional_file": process_source["additional_file"],
        "delivery_cost_file": process_source.get("delivery_cost_file"),
        "dataset_root": manager.config_path.parent,
        "process_id": process_id,
        "solver_root": options.get("solver_root"),
        "model_path": options.get("model_path"),
        "device": options.get("device", "cpu"),
        "num_candidates": options.get("num_candidates", 105),
        "seed": options.get("seed", 50),
        "python_executable": options.get("python_executable"),
        "timeout": options.get("timeout", 60),
        "allow_first_feasible_overrun": options.get(
            "allow_first_feasible_overrun",
            False,
        ),
    }
    model_result = solve_nco(**request)
    model_result = ensure_hypervolume(model_result)
    model_result["schedule"], gantt_objectives = (
        build_transport_aware_gantt(
            model_result.get("schedule", []),
            process_source["raw_file"],
            process_source["additional_file"],
            process_source.get("delivery_cost_file"),
        )
    )
    model_result["gantt_objectives"] = gantt_objectives
    return {
        "success": True,
        "test_type": "nco",
        "dataset_id": source["id"],
        "process_id": process_id,
        "method": "nco",
        "parameters": {
            "device": request["device"],
            "num_candidates": request["num_candidates"],
            "seed": request["seed"],
            "timeout": request.get("timeout"),
        },
        "result": model_result,
    }


def hls_reoptimize(
    manager,
    seed=0,
    process_id=1,
    wait_for_animation=False,
    **hls_options,
):
    """Use HLS machine assignments and rebuild transport-aware timings."""
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed must be an integer.") from exc
    with manager.mutation_lock:
        process_id = _enter_reoptimization(manager, process_id)
        try:
            _, process_source = _select_process_source(
                manager,
                process_id,
            )
        except Exception:
            with manager.state.lock:
                manager.state.status = "running"
            manager.simulator.resume()
            raise

        log_request = {
            "optimizer": "hls",
            "seed": seed,
            "process_id": process_id,
            "options": dict(hls_options),
        }
        try:
            request = {
                "raw_lines": Path(process_source["raw_file"]).read_text(
                    encoding="utf-8"
                ),
                "additional_lines": load_model_additional_text(
                    process_source["raw_file"],
                    process_source["additional_file"],
                    process_source.get("delivery_cost_file"),
                ),
                "instance_name": process_source["id"],
                "seed": seed,
            }
            request.update(
                {
                    key: hls_options[key]
                    for key in HLS_OPTION_FIELDS
                    if key in hls_options
                }
            )
            scheduler = manager._get_hls_scheduler()
            model_result = scheduler.predict(request)
            unfinished_key_map = _unfinished_operation_map(
                manager,
                process_id,
            )
            assignments = {
                (
                    row["job_id"],
                    unfinished_key_map[
                        (
                            row["job_id"],
                            row["operation_index"],
                        )
                    ],
                ): int(row["machine_id"])
                + int(process_source.get("machine_offset", 0))
                for row in model_result["schedule"]
                if (
                    row["job_id"],
                    row["operation_index"],
                )
                in unfinished_key_map
            }
            assignments = manager._completeUnfinishedAssignments(
                assignments,
                stage_ids={process_id},
            )
            reoptimization = _apply_assignments(
                manager,
                assignments,
                process_id,
            )
        except Exception as exc:
            _leave_reoptimization_failed(
                manager,
                log_request,
                exc,
            )
            raise

        animation_state = _defer_resume(
            manager,
            reoptimization,
            wait_for_animation,
        )
        response = {
            "success": True,
            "optimizer": "hls",
            "model": model_result.get("model"),
            "hls_objectives": model_result.get("objectives"),
            "hls_runtime_seconds": model_result.get("runtime_seconds"),
            "hls_seed": model_result.get("seed"),
            "hls_schedule_times_used": False,
            "transport_time_recalculated": True,
            "assignment_scope": "pending_and_scheduled_operations",
            "process_ids": [process_id],
            "hls_assignment_count": len(assignments),
            "additional_data_used": model_result.get(
                "additional_data_used",
                False,
            ),
            **reoptimization,
            **animation_state,
        }
        _record_success(manager, log_request, response)
        return response


def iac_reoptimize(
    manager,
    method="InfluenceAwareConstruct",
    process_id=1,
    wait_for_animation=False,
):
    """Use an InfluenceAwareConstruct method for unfinished work."""
    with manager.mutation_lock:
        process_id = _enter_reoptimization(manager, process_id)
        try:
            dataset_source, process_source = _select_process_source(
                manager,
                process_id,
            )
        except Exception:
            with manager.state.lock:
                manager.state.status = "running"
            manager.simulator.resume()
            raise

        log_request = {
            "optimizer": "construction",
            "method": str(method),
            "process_id": process_id,
        }
        try:
            model_result = manager.construct_schedule(
                dataset_id=dataset_source["id"],
                process_id=process_id,
                method=method,
            )
            schedule_operations = (
                model_result.get("schedule", {}).get(
                    "operations",
                    [],
                )
            )
            unfinished_key_map = _unfinished_operation_map(
                manager,
                process_id,
            )
            assignments = {}
            for row in schedule_operations:
                stage_key = (
                    int(row["job_id"]),
                    int(row["operation_id"]),
                )
                operation_id = unfinished_key_map.get(stage_key)
                if operation_id is None:
                    continue
                assignments[(stage_key[0], operation_id)] = (
                    int(row["machine_id"])
                    + int(process_source.get("machine_offset", 0))
                )
            assignments = manager._completeUnfinishedAssignments(
                assignments,
                stage_ids={process_id},
            )
            reoptimization = _apply_assignments(
                manager,
                assignments,
                process_id,
            )
        except Exception as exc:
            _leave_reoptimization_failed(
                manager,
                log_request,
                exc,
            )
            raise

        animation_state = _defer_resume(
            manager,
            reoptimization,
            wait_for_animation,
        )
        response = {
            "success": True,
            "optimizer": "construction",
            "construction_method": model_result.get(
                "method",
                method,
            ),
            "construction_objectives": model_result.get(
                "objectives",
                {},
            ),
            "construction_objective_breakdown": (
                model_result.get("objective_breakdown", {})
            ),
            "construction_schedule_times_used": False,
            "transport_time_recalculated": True,
            "assignment_scope": (
                "pending_and_scheduled_operations"
            ),
            "process_ids": [process_id],
            "construction_assignment_count": len(assignments),
            **reoptimization,
            **animation_state,
        }
        log_request["method"] = response["construction_method"]
        _record_success(manager, log_request, response)
        return response
