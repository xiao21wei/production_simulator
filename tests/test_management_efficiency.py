import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import threading
import time

from simulator.config import DEFAULT_CONFIG_PATH
from simulator.model_test_controller import ModelTestParallelController
from simulator.management_efficiency import (
    DEFAULT_BRANDIMARTE_INSTANCES,
    ManagementEfficiencyRunner,
    default_comparison_config,
    default_management_hls_options,
    validate_comparison_config,
)
from simulator.simulator import Simulator
from web_app import SimulationManager


class ManagementEfficiencyTest(unittest.TestCase):
    def test_default_comparison_config_is_valid(self):
        config = default_comparison_config("fjsp.brandimarte.Mk03.m8j15c5")
        validated = validate_comparison_config(config)

        self.assertEqual(validated["seed"], 42)
        self.assertEqual(
            validated["test_mode"],
            "cached_anomaly_replay",
        )
        self.assertEqual(validated["max_simulation_time"], 5000)
        self.assertEqual(validated["anomaly_seed"], 42)
        self.assertEqual(
            validated["initial_schedule_strategy"],
            "merged",
        )
        self.assertFalse(
            validated["scenario"]["order_anomaly"]["insert_enabled"]
        )
        self.assertNotIn(
            "cancel_enabled",
            validated["scenario"]["order_anomaly"],
        )
        self.assertTrue(
            validated["scenario"]["equipment_anomaly"]["enabled"]
        )
        self.assertFalse(
            validated["scenario"]["equipment_anomaly"][
                "use_detection_model_results_for_equipment_anomaly"
            ]
        )
        self.assertEqual(
            validated["scenario"]["equipment_anomaly"][
                "prediction_interval"
            ],
            5,
        )
        self.assertEqual(
            validated["random_anomaly"]["order_event_count_min"],
            1,
        )
        self.assertFalse(
            validated["scenario"]["material_anomaly"][
                "automatic_handling"
            ]
        )
        self.assertEqual(
            set(validated["closed_loop"].values()),
            {"Greedy", "HLS"},
        )
        self.assertEqual(
            validated["method_options"]["HLS"][
                "total_time_seconds"
            ],
            30,
        )
        self.assertEqual(
            validated["closed_loop"][
                "initial_scheduling_method"
            ],
            "HLS",
        )
        self.assertEqual(
            validated["closed_loop"][
                "equipment_anomaly_method"
            ],
            "HLS",
        )
        self.assertEqual(
            set(validated["closed_loop"]),
            {
                "initial_scheduling_method",
                "order_anomaly_method",
                "equipment_anomaly_method",
            },
        )

    def test_default_datasets_are_all_brandimarte_instances(self):
        validated = validate_comparison_config(
            default_comparison_config()
        )

        self.assertEqual(len(DEFAULT_BRANDIMARTE_INSTANCES), 10)
        self.assertEqual(
            validated["dataset_ids"],
            list(DEFAULT_BRANDIMARTE_INSTANCES),
        )
        self.assertEqual(
            validated["initial_schedule_strategy"],
            "merged",
        )

    def test_invalid_closed_loop_method_is_rejected(self):
        config = default_comparison_config()
        config["closed_loop"][
            "order_anomaly_method"
        ] = "UNKNOWN"

        with self.assertRaises(ValueError):
            validate_comparison_config(config)

    def test_invalid_test_mode_is_rejected(self):
        config = default_comparison_config()
        config["test_mode"] = "unknown"

        with self.assertRaises(ValueError):
            validate_comparison_config(config)

    def test_initial_strategy_is_always_merged(self):
        config = default_comparison_config()
        config["initial_schedule_strategy"] = "split"

        validated = validate_comparison_config(config)

        self.assertEqual(
            validated["initial_schedule_strategy"],
            "merged",
        )

    def test_cached_long_failure_event_is_single_and_deterministic(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
        )
        config["anomaly_seed"] = 19
        validated = validate_comparison_config(config)

        first, first_summary = (
            runner._build_cached_long_failure_event(validated, 100)
        )
        second, second_summary = (
            runner._build_cached_long_failure_event(validated, 100)
        )

        self.assertEqual(first, second)
        self.assertEqual(first_summary, second_summary)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["type"], "cached_equipment_anomaly")
        self.assertEqual(first[0]["time"], 100.0)
        self.assertEqual(first[0]["process_id"], 3)
        self.assertEqual(first[0]["anomaly_type"], "long_failure")
        self.assertEqual(first[0]["duration"], 40)
        self.assertEqual(
            first[0]["recovery_time"],
            140.0,
        )
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=10,
        )
        source = manager.datasets_by_id[
            "fjsp.brandimarte.Mk01.m6j10c3"
        ]
        process_three = next(
            process
            for process in source["processes"]
            if int(process["id"]) == 3
        )
        self.assertEqual(
            first[0]["machine_id"],
            int(process_three.get("machine_offset", 0)) + 1,
        )
        self.assertEqual(first[0]["local_machine_id"], 2)
        self.assertEqual(first_summary["local_machine_id"], 2)
        self.assertEqual(first_summary["check_count"], 0)
        self.assertEqual(first_summary["process_checks"], [])
        self.assertEqual(first_summary["alarm_count"], 1)

    def test_baseline_horizon_and_same_plan_drive_both_modes(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
        )
        config["seed"] = 11
        config["anomaly_seed"] = 23
        config["closed_loop"] = {
            "initial_scheduling_method": "LNS",
            "order_anomaly_method": "HLS",
            "equipment_anomaly_method": "IAC",
        }
        calls = []

        def fake_run_mode(
            mode_config,
            mode,
            methods,
            long_failure_method,
            event_plan=None,
            include_schedule=True,
            **progress_options,
        ):
            calls.append(
                {
                    "mode": mode,
                    "event_plan": copy.deepcopy(event_plan),
                    "methods": dict(methods),
                    "long_failure_method": long_failure_method,
                }
            )
            makespan = 150 if mode == "manual" else 140
            initial_makespan = 120 if mode == "manual" else 90
            return {
                "mode": mode,
                "makespan": makespan,
                "initial_schedule_makespan": initial_makespan,
                "energy": 200,
                "penalty": 50,
                "finished_jobs": 10,
                "total_jobs": 12,
                "canceled_jobs": 0,
                "reoptimization_count": 3,
                "runtime_seconds": 0.1,
                "schedule": [],
            }

        with patch.object(
            runner,
            "_run_mode",
            side_effect=fake_run_mode,
        ):
            result = runner.run(config)

        self.assertEqual(result["baseline"]["makespan"], 90)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["event_plan"], calls[1]["event_plan"])
        self.assertEqual(calls[0]["event_plan"][0]["time"], 100.0)
        self.assertEqual(calls[0]["event_plan"][0]["duration"], 40)
        self.assertEqual(
            calls[0]["methods"]["initial_scheduling_method"],
            "Greedy",
        )
        self.assertEqual(
            calls[0]["methods"]["manual_job_insertion_method"],
            "Greedy",
        )
        self.assertEqual(
            calls[1]["methods"]["initial_scheduling_method"],
            "HLS",
        )
        self.assertEqual(
            calls[1]["methods"]["manual_job_insertion_method"],
            "Greedy",
        )
        self.assertEqual(
            calls[1]["methods"]["equipment_long_failure_method"],
            "HLS",
        )

    def test_cached_long_failure_replays_identically_without_detection(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
        )
        config["anomaly_seed"] = 4

        def fake_merged_schedule(
            manager,
            method_name,
            seed,
            reoptimization_calls,
            phase,
            method_config=None,
        ):
            runner._unblock_all_stages(manager.simulator)
            assignments = (
                manager.simulator._greedyUnfinishedAssignments()
            )
            reoptimized = runner._apply_all_process_assignments(
                manager,
                assignments,
                current_time=manager._current_event_timestamp(),
            )
            transport = runner._transport_adjusted_schedule_summary(
                manager.simulator,
                reoptimized,
                None,
            )
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config or {}),
                    "process_id": 0,
                    "process_ids": [1, 2, 3, 4],
                    "merged": True,
                    "phase": phase,
                    "objectives": {},
                    "transport_recalculation": transport,
                }
            )
            return {
                "success": True,
                "reschedule_method": method_name,
                "transport_recalculation": transport,
                **reoptimized,
            }

        with (
            patch.object(
                SimulationManager,
                "detection_data_for_process",
                side_effect=AssertionError(
                    "model detection must not run"
                ),
            ),
            patch.object(
                runner,
                "_apply_merged_schedule",
                side_effect=fake_merged_schedule,
            ),
        ):
            result = runner.run(config)

        self.assertEqual(len(result["cached_anomaly_events"]), 1)
        cached_event = result["cached_anomaly_events"][0]
        self.assertEqual(cached_event["anomaly_type"], "long_failure")
        self.assertEqual(cached_event["time"], 100.0)
        self.assertEqual(cached_event["duration"], 40)
        self.assertEqual(
            result["anomaly_cache_summary"]["check_count"],
            0,
        )
        for mode in ("manual", "closed_loop"):
            self.assertEqual(result[mode]["order_insert_count"], 0)
            self.assertEqual(result[mode]["equipment_model_checks"], [])
            self.assertEqual(result[mode]["machine_anomaly_count"], 1)
            self.assertEqual(result[mode]["machine_recovery_count"], 1)
            self.assertEqual(
                result[mode]["material_replenishment_count"],
                0,
            )
            applications = result[mode][
                "cached_anomaly_applications"
            ]
            self.assertEqual(len(applications), 1)
            self.assertEqual(
                applications[0]["machine_id"],
                cached_event["machine_id"],
            )
            self.assertEqual(
                applications[0]["time"],
                cached_event["time"],
            )
            self.assertEqual(
                applications[0]["duration"],
                cached_event["duration"],
            )
            timeline = result[mode]["event_timeline"]
            triggered = {
                event["trigger"]
                for event in timeline
                if event["triggered_reoptimization"]
            }
            self.assertEqual(
                triggered,
                {"equipment_anomaly", "equipment_recovery"},
            )
            calls = [
                call
                for event in timeline
                for call in event["reoptimization_calls"]
            ]
            self.assertEqual(len(calls), 2)
            expected_method = (
                "Greedy" if mode == "manual" else "HLS"
            )
            self.assertTrue(all(
                call["method"] == expected_method for call in calls
            ))
            self.assertTrue(all(
                call["process_ids"] == [1, 2, 3, 4]
                for call in calls
            ))

    def test_long_failure_calls_configured_hls_for_all_processes(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
        )
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        }

        def fake_merged_schedule(
            manager,
            method_name,
            seed,
            reoptimization_calls,
            phase,
            method_config=None,
        ):
            runner._unblock_all_stages(manager.simulator)
            assignments = (
                manager.simulator._greedyUnfinishedAssignments()
            )
            result = runner._apply_all_process_assignments(
                manager,
                assignments,
                current_time=manager._current_event_timestamp(),
            )
            transport = runner._transport_adjusted_schedule_summary(
                manager.simulator,
                result,
                None,
            )
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config or {}),
                    "process_id": 0,
                    "process_ids": [1, 2, 3, 4],
                    "merged": True,
                    "phase": phase,
                    "objectives": {},
                    "transport_recalculation": transport,
                }
            )
            return {
                "success": True,
                "reschedule_method": method_name,
                "transport_recalculation": transport,
                **result,
            }

        with patch.object(
            runner,
            "_apply_merged_schedule",
            side_effect=fake_merged_schedule,
        ):
            result = runner.run(config)

        calls = [
            call
            for call in result["closed_loop"]["reoptimization_calls"]
            if call.get("phase") in {"failure", "recovery"}
        ]
        self.assertEqual(len(calls), 2)
        self.assertTrue(any(
            call["method"] == "HLS"
            and call["process_ids"] == [1, 2, 3, 4]
            and call["merged"]
            for call in calls
        ))
        self.assertEqual(
            result["closed_loop"]["equipment_model_checks"],
            [],
        )
        self.assertTrue(all(
            call["transport_recalculation"]["transport_considered"]
            for call in calls
        ))

    def test_cached_anomaly_replay_has_no_model_scan(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
        )

        def fake_merged_schedule(
            manager,
            method_name,
            seed,
            reoptimization_calls,
            phase,
            method_config=None,
        ):
            runner._unblock_all_stages(manager.simulator)
            assignments = (
                manager.simulator._greedyUnfinishedAssignments()
            )
            reoptimized = runner._apply_all_process_assignments(
                manager,
                assignments,
                current_time=manager._current_event_timestamp(),
            )
            transport = runner._transport_adjusted_schedule_summary(
                manager.simulator,
                reoptimized,
                None,
            )
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config or {}),
                    "process_id": 0,
                    "process_ids": [1, 2, 3, 4],
                    "merged": True,
                    "phase": phase,
                    "objectives": {},
                    "transport_recalculation": transport,
                }
            )
            return {
                "success": True,
                "reschedule_method": method_name,
                "transport_recalculation": transport,
                **reoptimized,
            }

        with (
            patch.object(
                SimulationManager,
                "detection_data_for_process",
                side_effect=AssertionError(
                    "model detection must not run"
                ),
            ),
            patch.object(
                runner,
                "_apply_merged_schedule",
                side_effect=fake_merged_schedule,
            ),
        ):
            result = runner.run(config)

        self.assertEqual(
            result["test_mode"],
            "cached_anomaly_replay",
        )
        self.assertEqual(
            result["anomaly_cache_summary"]["alarm_count"],
            1,
        )
        self.assertEqual(
            len(result["cached_anomaly_events"]),
            1,
        )
        self.assertEqual(result["anomaly_cache_summary"]["check_count"], 0)
        self.assertEqual(
            result["manual"]["equipment_model_checks"],
            [],
        )
        self.assertEqual(
            result["closed_loop"]["equipment_model_checks"],
            [],
        )
        for mode in ("manual", "closed_loop"):
            applications = result[mode][
                "cached_anomaly_applications"
            ]
            self.assertEqual(len(applications), 1)
            self.assertTrue(applications[0]["applied"])
            self.assertTrue(
                applications[0]["reoptimization_triggered"]
            )
            self.assertFalse(applications[0]["time_recalculated"])

    def test_merged_instance_contains_all_process_operations(self):
        task = SimpleNamespace(
            eligible_machines=(0, 1),
            processing_times={0: 4, 1: 6},
            processing_energies={0: 2, 1: 3},
            operation_id=0,
        )
        job = SimpleNamespace(
            operation_count=1,
            tasks=[task],
            priority=1,
            ready_time=0.4,
            due_time=20.6,
            earliness_cost=1.2,
            tardiness_cost=2.4,
        )
        manager = SimpleNamespace(
            simulator=SimpleNamespace(
                jobs=[job],
                machines=[object(), object()],
                transport_time=[[0, 1], [1, 0]],
                transport_energy=[[0, 2], [2, 0]],
            )
        )

        raw_text, additional_text, delivery_text = (
            ManagementEfficiencyRunner._build_merged_instance(manager)
        )

        self.assertEqual(raw_text.splitlines()[0], "1 2 0")
        self.assertIn("1 2 1 4 2 6", raw_text)
        self.assertIn("1 2 1 2 2 3", additional_text)
        self.assertIn("1 0 21 1 2", delivery_text)

    def test_transport_adjusted_summary_uses_transport_segments(self):
        operation = SimpleNamespace(
            job_id=0,
            operation_id=0,
            stage_id=1,
            machine_id=0,
            source_machine=None,
            start_time=13.0,
            end_time=18.0,
            status="scheduled",
            transport_time=5.0,
            transport_segments=[
                {"transport_time": 3.0},
                {"transport_time": 2.0},
            ],
        )
        simulator = SimpleNamespace(
            planned_operations=[operation],
            transport_adjusted_makespan=0,
        )

        summary = (
            ManagementEfficiencyRunner
            ._transport_adjusted_schedule_summary(
                simulator,
                {"transport_time_added": 5.0},
                model_makespan=12.0,
            )
        )

        self.assertTrue(summary["transport_considered"])
        self.assertEqual(summary["model_makespan"], 12.0)
        self.assertEqual(summary["projected_makespan"], 18.0)
        self.assertEqual(summary["transport_time"], 5.0)
        self.assertEqual(summary["recalculated_operation_count"], 1)
        self.assertEqual(simulator.transport_adjusted_makespan, 18.0)

    def test_preferred_initial_machine_is_used_by_stage_batch_scheduling(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        task = simulator.jobs[0].tasks[0]
        preferred_machine = task.eligible_machines[-1]
        simulator.preferred_machine_assignments[
            (task.job_id, task.operation_id)
        ] = preferred_machine

        selected = simulator._estimateBatchMachine(
            task.job_id,
            task.operation_id,
            fallback_time=0,
            not_before=0,
        )

        self.assertEqual(selected, preferred_machine)

    def test_combined_initial_schedule_obeys_processing_and_transport_times(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        for job in simulator.jobs:
            for task in job.tasks:
                if task.status == "blocked":
                    task.status = "pending"
        assignments = simulator._greedyUnfinishedAssignments()
        simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=0,
            stage_ids=None,
        )

        checked_transport = False
        for job in simulator.jobs:
            for predecessor, successor in zip(
                job.tasks,
                job.tasks[1:],
            ):
                if (
                    predecessor.planned_end is None
                    or successor.planned_start is None
                    or predecessor.assigned_machine
                    == successor.assigned_machine
                ):
                    continue
                transport_time = simulator._jobTransportTime(
                    job.job_id,
                    predecessor.assigned_machine,
                    successor.assigned_machine,
                )
                self.assertGreaterEqual(
                    successor.planned_start + 1e-9,
                    predecessor.planned_end + transport_time,
                )
                checked_transport = True
        self.assertTrue(checked_transport)

    def test_greedy_raw_schedule_does_not_read_transport_times(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        for job in simulator.jobs:
            for task in job.tasks:
                if task.status == "blocked":
                    task.status = "pending"
        manager = SimpleNamespace(simulator=simulator)

        with patch.object(
            simulator,
            "_jobTransportTime",
            side_effect=AssertionError(
                "Greedy input must not read transport times"
            ),
        ):
            assignments = (
                ManagementEfficiencyRunner
                ._build_greedy_raw_schedule(
                    manager,
                    current_time=0.0,
                )
            )

        expected_count = sum(
            job.operation_count
            for job in simulator.jobs
            if not job.is_canceled
        )
        self.assertEqual(len(assignments), expected_count)
        self.assertEqual(
            len(simulator.preferred_start_times),
            expected_count,
        )

    def test_wait_anomaly_recalculates_unfinished_start_and_end_times(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        for job in simulator.jobs:
            for task in job.tasks:
                if task.status == "blocked":
                    task.status = "pending"
        simulator.reoptimizeUnfinishedOperations(
            simulator._greedyUnfinishedAssignments(),
            current_time=0,
            stage_ids=None,
        )
        simulator.machines[0].machine_status = "repairing"
        simulator.machines[0].recovery_time = 30.0
        manager = SimpleNamespace(
            simulator=simulator,
            state=SimpleNamespace(
                lock=threading.RLock(),
                plan=[],
                plan_revision=0,
                status="running",
                _update_simulator=lambda value: None,
            ),
        )

        result = ManagementEfficiencyRunner._recalculate_unfinished_times(
            manager,
            current_time=10.0,
            injected_events=[
                {
                    "machine_id": 0,
                    "disposal_method": "wait",
                    "recovery_time": 30.0,
                }
            ],
        )

        self.assertTrue(result["applied"])
        machine_tasks = [
            task
            for job in simulator.jobs
            for task in job.tasks
            if (
                task.status in {"pending", "scheduled"}
                and task.assigned_machine == 0
            )
        ]
        self.assertTrue(machine_tasks)
        self.assertTrue(all(
            (
                simulator._isDeferredTask(
                    (task.job_id, task.operation_id)
                )
                and task.ready_not_before is not None
                and task.ready_not_before + 1e-9 >= 30.0
            )
            or (
                task.planned_start is not None
                and task.planned_end is not None
                and task.planned_start + 1e-9 >= 30.0
                and task.planned_end >= task.planned_start
            )
            for task in machine_tasks
        ))

    def test_management_defers_task_when_all_eligible_machines_are_unavailable(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        for job in simulator.jobs:
            for task in job.tasks:
                if task.status == "blocked":
                    task.status = "pending"
        simulator.reoptimizeUnfinishedOperations(
            simulator._greedyUnfinishedAssignments(),
            current_time=0,
            stage_ids=None,
        )
        job = simulator.jobs[0]
        task = next(
            item
            for item in job.tasks
            if item.status in {"pending", "scheduled"}
        )
        for machine_id in task.eligible_machines:
            machine = simulator.machines[machine_id]
            machine.machine_status = "repairing"
            machine.recovery_time = 30.0
        manager = SimpleNamespace(
            simulator=simulator,
            state=SimpleNamespace(
                lock=threading.RLock(),
                plan=[],
                plan_revision=0,
                status="running",
                _update_simulator=lambda value: None,
            ),
        )

        result = ManagementEfficiencyRunner._recalculate_unfinished_times(
            manager,
            current_time=10.0,
            injected_events=[],
        )

        self.assertTrue(result["applied"])
        self.assertTrue(
            simulator._isDeferredTask(
                (job.job_id, task.operation_id)
            )
        )
        self.assertEqual(task.ready_not_before, 30.0)

    def test_invalid_model_machine_is_replaced_with_eligible_machine(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        assignments = simulator._greedyUnfinishedAssignments(
            stage_ids={1}
        )
        key = next(iter(assignments))
        invalid_machine = next(
            machine_id
            for machine_id in range(len(simulator.machines))
            if machine_id
            not in simulator.jobs[key[0]].tasks[key[1]].eligible_machines
        )
        assignments[key] = invalid_machine

        simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=0,
            stage_ids={1},
        )

        task = simulator.jobs[key[0]].tasks[key[1]]
        self.assertIn(task.assigned_machine, task.eligible_machines)
        self.assertNotEqual(task.assigned_machine, invalid_machine)

    def test_multiple_datasets_run_in_parallel_and_are_aggregated(self):
        active = 0
        maximum_active = 0
        lock = threading.Lock()

        class FakeRunner:
            def run(self, request, progress_callback=None):
                nonlocal active, maximum_active
                with lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
                if progress_callback is not None:
                    for index, mode in enumerate(
                        ("manual", "closed_loop")
                    ):
                        progress_callback(
                            {
                                "stage": "运行异常场景",
                                "progress": 50 + index * 20,
                                "mode": mode,
                                "current_time": 40 + index * 10,
                                "horizon": 100,
                                "job_state_counts": {
                                    "waiting_jobs": 3,
                                    "process_jobs": [
                                        {
                                            "process_id": process_id,
                                            "process_name": (
                                                f"工艺 {process_id}"
                                            ),
                                            "job_count": process_id,
                                        }
                                        for process_id in range(1, 5)
                                    ],
                                    "completed_jobs": 7,
                                },
                            }
                        )
                time.sleep(0.08)
                with lock:
                    active -= 1
                dataset_id = request["dataset_id"]
                manual_makespan = 100 if dataset_id == "d1" else 300
                closed_makespan = 90 if dataset_id == "d1" else 330
                return {
                    "success": True,
                    "dataset_id": dataset_id,
                    "manual": {
                        "mode": "manual",
                        "makespan": manual_makespan,
                        "energy": 200,
                        "penalty": 50,
                        "finished_jobs": 10,
                        "total_jobs": 10,
                        "canceled_jobs": 0,
                        "reoptimization_count": 4,
                    },
                    "closed_loop": {
                        "mode": "closed_loop",
                        "makespan": closed_makespan,
                        "energy": 180,
                        "penalty": 40,
                        "finished_jobs": 10,
                        "total_jobs": 10,
                        "canceled_jobs": 0,
                        "reoptimization_count": 4,
                    },
                    "comparison": {
                        "makespan_optimization_rate": 10,
                        "energy_optimization_rate": 10,
                        "penalty_optimization_rate": 20,
                        "makespan_change_percent": -10,
                        "energy_change_percent": -10,
                        "penalty_change_percent": -20,
                        "finished_jobs_delta": 0,
                        "reoptimization_count_delta": 0,
                        "runtime_delta_seconds": 0,
                    },
                }

        manager = object.__new__(SimulationManager)
        manager.default_dataset_id = "d1"
        manager.datasets_by_id = {"d1": {}, "d2": {}}
        manager.management_efficiency_runner = FakeRunner()
        manager.management_efficiency_progress_lock = threading.RLock()
        manager.management_efficiency_progress = {
            "active": False,
            "started_at": None,
            "updated_at": None,
            "requested": 0,
            "completed": 0,
            "failed": 0,
            "datasets": [],
        }
        manager.model_test_controller = ModelTestParallelController(
            max_workers=2
        )

        result = manager.run_management_efficiency_comparison(
            {
                "dataset_ids": ["d1", "d2"],
                "scenario": {},
                "closed_loop": {},
            }
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["requested_datasets"], 2)
        self.assertEqual(result["completed_datasets"], 2)
        self.assertEqual(result["parallel_workers"], 2)
        self.assertGreaterEqual(maximum_active, 2)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(
            result["comparison"]["makespan_optimization_rate"],
            -5.0,
        )
        self.assertEqual(result["anomaly_trigger_time"], 100.0)
        self.assertEqual(result["anomaly_duration"], 40)
        self.assertEqual(result["recovery_time"], 140.0)
        self.assertEqual(
            result["reschedule_times"],
            [0.0, 100.0, 140.0],
        )
        self.assertEqual(
            result["fixed_anomaly"],
            {
                "process_id": 3,
                "local_machine_id": 2,
                "trigger_time": 100.0,
                "duration": 40,
                "recovery_time": 140.0,
            },
        )
        self.assertEqual(result["progress"]["completed"], 2)
        self.assertEqual(result["progress"]["overall_progress"], 100.0)
        mode_progress = result["progress"]["datasets"][0][
            "mode_progress"
        ]
        self.assertEqual(set(mode_progress), {"manual", "closed_loop"})
        self.assertEqual(
            mode_progress["manual"]["job_state_counts"]["waiting_jobs"],
            3,
        )
        self.assertEqual(
            mode_progress["manual"]["job_state_counts"][
                "process_jobs"
            ][3]["job_count"],
            4,
        )

    def test_web_default_config_uses_all_ten_brandimarte_instances(self):
        manager = object.__new__(SimulationManager)
        manager.datasets = [
            {"id": dataset_id}
            for dataset_id in DEFAULT_BRANDIMARTE_INSTANCES
        ] + [{"id": "fjsp.barnes.mt10c1"}]
        manager.default_dataset_id = "fjsp.barnes.mt10c1"

        config = manager.management_efficiency_config()

        self.assertEqual(
            config["dataset_ids"],
            list(DEFAULT_BRANDIMARTE_INSTANCES),
        )
        self.assertEqual(
            config["initial_schedule_strategy"],
            "merged",
        )

    def test_manual_uses_greedy_and_closed_loop_uses_hls(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config()

        def fake_merged_schedule(
            manager,
            method_name,
            seed,
            reoptimization_calls,
            phase,
            method_config=None,
        ):
            runner._unblock_all_stages(manager.simulator)
            assignments = (
                manager.simulator._greedyUnfinishedAssignments()
            )
            reoptimized = runner._apply_all_process_assignments(
                manager,
                assignments,
                current_time=manager._current_event_timestamp(),
            )
            transport = runner._transport_adjusted_schedule_summary(
                manager.simulator,
                reoptimized,
                None,
            )
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config or {}),
                    "process_id": 0,
                    "process_ids": [1, 2, 3, 4],
                    "merged": True,
                    "phase": phase,
                    "objectives": {},
                    "transport_recalculation": transport,
                }
            )
            return {
                "success": True,
                "reschedule_method": method_name,
                "transport_recalculation": transport,
                **reoptimized,
            }

        with patch.object(
            runner,
            "_apply_merged_schedule",
            side_effect=fake_merged_schedule,
        ):
            result = runner.run(config)

        self.assertTrue(result["success"])
        self.assertEqual(
            set(
                result["manual"]["reoptimization_methods"]
            ),
            {"Greedy"},
        )
        self.assertEqual(
            set(
                result["closed_loop"]["reoptimization_methods"]
            ),
            {"HLS"},
        )
        self.assertEqual(
            result["manual"]["initial_scheduling_process_ids"],
            [1, 2, 3, 4],
        )
        self.assertEqual(
            result["closed_loop"]["initial_scheduling_process_ids"],
            [1, 2, 3, 4],
        )
        self.assertEqual(
            result["manual"]["reoptimization_count"],
            2,
        )
        self.assertEqual(
            result["closed_loop"]["reoptimization_count"],
            2,
        )
        self.assertTrue(result["manual"]["schedule"])
        self.assertTrue(result["closed_loop"]["schedule"])
        self.assertEqual(
            [item["id"] for item in result["manual"]["process_definitions"]],
            [1, 2, 3, 4],
        )
        closed_hls_calls = [
            call
            for call in result["closed_loop"]["reoptimization_calls"]
            if call["method"] == "HLS"
        ]
        self.assertEqual(len(closed_hls_calls), 3)
        self.assertEqual(
            [call["phase"] for call in closed_hls_calls],
            ["initial", "failure", "recovery"],
        )
        self.assertEqual(
            [
                call["phase"]
                for call in result["manual"]["reoptimization_calls"]
            ],
            ["initial", "failure", "recovery"],
        )
        self.assertTrue(all(
            call["config"]["total_time_seconds"] == 30
            for call in closed_hls_calls
        ))
        self.assertEqual(
            result["closed_loop"]["reschedule_count"],
            3,
        )
        self.assertEqual(
            [
                step["time"]
                for step in result["closed_loop"]["reschedule_steps"]
            ],
            [0.0, 100.0, 140.0],
        )
        self.assertEqual(
            [
                step["phase"]
                for step in result["closed_loop"]["reschedule_steps"]
            ],
            ["initial", "failure", "recovery"],
        )

    def test_hls_uses_30_second_budget(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config()
        config["method_options"]["HLS"].update(
            {
                "seed": 17,
                "total_time_seconds": 17,
                "search_mode": 0.1,
                "random_strategy": 0.9,
                "max_repeat_count": 1,
                "max_iter_count": 1,
                "population_size": 2,
                "tabu_length": 1,
            }
        )
        validated = validate_comparison_config(config)

        self.assertEqual(
            validated["method_options"]["HLS"],
            default_management_hls_options(),
        )
        self.assertEqual(
            validated["method_options"]["HLS"],
            {
                "seed": 2,
                "total_time_seconds": 30,
                "search_mode": 0.75,
                "random_strategy": 0.3,
                "max_repeat_count": 100000,
                "max_iter_count": 200,
                "population_size": 96,
                "tabu_length": 60,
            },
        )
        self.assertEqual(
            validated["closed_loop"]["equipment_anomaly_method"],
            "HLS",
        )


if __name__ == "__main__":
    unittest.main()
