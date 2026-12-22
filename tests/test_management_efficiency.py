import copy
import json
import importlib.util
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import threading
import time
from pathlib import Path

from simulator.config import DEFAULT_CONFIG_PATH
from simulator.event import BaseEvent, TransportFinishEvent
from simulator.model_test_controller import ModelTestParallelController
from simulator.management_efficiency import (
    DEFAULT_BRANDIMARTE_INSTANCES,
    ManagementEfficiencyRunner,
    aggregate_comparison_results,
    default_comparison_config,
    validate_comparison_config,
)
from simulator.simulator import Simulator
from web_app import SimulationManager


class ManagementEfficiencyTest(unittest.TestCase):
    def test_default_comparison_config_is_valid(self):
        config = default_comparison_config("AMJS.T2.003")
        validated = validate_comparison_config(config)

        self.assertEqual(validated["seed"], 42)
        self.assertEqual(validated["test_mode"], "event_driven")
        self.assertEqual(validated["max_simulation_time"], 5000)
        self.assertEqual(validated["anomaly_seed"], 42)
        self.assertEqual(
            validated["initial_schedule_strategy"],
            "merged",
        )
        self.assertTrue(
            validated["scenario"]["order_anomaly"]["insert_enabled"]
        )
        self.assertNotIn(
            "cancel_enabled",
            validated["scenario"]["order_anomaly"],
        )
        self.assertTrue(
            validated["scenario"]["equipment_anomaly"]["enabled"]
        )
        self.assertTrue(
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
            validated["scenario"]["equipment_anomaly"][
                "reoptimization_cooldown"
            ],
            0.0,
        )
        self.assertEqual(
            validated["scenario"]["equipment_anomaly"][
                "anomaly_types"
            ],
            [
                "short_failure",
                "medium_failure",
                "long_failure",
                "degraded",
            ],
        )
        self.assertEqual(
            validated["random_anomaly"]["order_event_count_min"],
            1,
        )
        self.assertTrue(
            validated["scenario"]["material_anomaly"][
                "automatic_handling"
            ]
        )
        self.assertTrue(
            validated["scenario"]["material_anomaly"]["enabled"]
        )
        self.assertNotIn(
            "replenishment_target_factor",
            validated["scenario"]["material_anomaly"],
        )
        self.assertEqual(
            set(validated["closed_loop"].values()),
            {"HLS"},
        )
        self.assertEqual(
            validated["closed_loop"][
                "initial_scheduling_method"
            ],
            "HLS",
        )
        self.assertEqual(
            validated["closed_loop"]["order_anomaly_method"],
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

        config["initial_schedule_strategy"] = "merged"
        validated = validate_comparison_config(config)
        self.assertEqual(
            validated["initial_schedule_strategy"],
            "merged",
        )

    def test_greedy_initial_schedule_uses_four_processes_and_one_global_apply(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["enabled"] = False
        config["initial_schedule_strategy"] = "merged"
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        result = runner.run(config)
        calls = [
            call
            for call in result["closed_loop"][
                "reoptimization_calls"
            ]
            if call.get("phase") == "initial"
        ]

        self.assertEqual(len(calls), 4)
        self.assertTrue(all(call["split_four_process"] for call in calls))
        self.assertTrue(all(not call["merged"] for call in calls))
        self.assertEqual(
            calls[0]["process_ids"],
            [1, 2, 3, 4],
        )

    def test_random_plan_inserts_orders_and_schedules_model_checks_only(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["scenario"]["order_anomaly"][
            "insert_enabled"
        ] = True
        config["anomaly_seed"] = 19
        config["random_anomaly"].update(
            {
                "order_event_count_min": 2,
                "order_event_count_max": 3,
                "jobs_per_order_min": 2,
                "jobs_per_order_max": 4,
            }
        )
        validated = validate_comparison_config(config)

        first = runner._build_random_event_plan(validated, 100)
        second = runner._build_random_event_plan(validated, 100)

        self.assertEqual(first, second)
        self.assertTrue(2 <= sum(
            event["type"] == "order_insert"
            for event in first
        ) <= 3)
        self.assertEqual(sum(
            event["type"] == "equipment_detection"
            for event in first
        ), 76)
        detection_times = {
            event["time"]
            for event in first
            if event["type"] == "equipment_detection"
        }
        self.assertEqual(
            detection_times,
            {float(value) for value in range(5, 100, 5)},
        )
        self.assertFalse(any(
            event["type"] in {
                "order_cancel",
                "equipment_anomaly",
                "material_anomaly",
            }
            for event in first
        ))
        self.assertTrue(all(
            0 <= event["time"] < 100
            for event in first
        ))
        self.assertTrue(all(
            2 <= event["job_count"] <= 4
            for event in first
            if event["type"] == "order_insert"
        ))
        self.assertTrue(all(
            "anomaly_type" not in event
            for event in first
            if event["type"] == "equipment_detection"
        ))

    def test_baseline_horizon_and_same_plan_drive_both_modes(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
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
                    "scenario": copy.deepcopy(
                        mode_config["scenario"]
                    ),
                }
            )
            if event_plan is None:
                makespan = 120 if mode == "manual" else 90
            else:
                makespan = 150 if mode == "manual" else 140
            return {
                "mode": mode,
                "completed": True,
                "termination_reason": "completed",
                "makespan": makespan,
                "energy": 200,
                "penalty": 50,
                "finished_jobs": 10,
                "total_jobs": 10,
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
        self.assertEqual(calls[0]["event_plan"], None)
        self.assertEqual(calls[1]["event_plan"], None)
        for baseline_call in calls[:2]:
            self.assertFalse(
                baseline_call["scenario"]["order_anomaly"][
                    "insert_enabled"
                ]
            )
            self.assertFalse(
                baseline_call["scenario"]["equipment_anomaly"]["enabled"]
            )
            self.assertFalse(
                baseline_call["scenario"]["material_anomaly"]["enabled"]
            )
        self.assertEqual(calls[2]["event_plan"], calls[3]["event_plan"])
        self.assertTrue(calls[2]["event_plan"])
        self.assertEqual(
            calls[2]["methods"]["initial_scheduling_method"],
            "Greedy",
        )
        self.assertEqual(
            calls[2]["methods"]["manual_job_insertion_method"],
            "Greedy",
        )
        self.assertEqual(
            calls[3]["methods"]["initial_scheduling_method"],
            "LNS",
        )
        self.assertEqual(
            calls[3]["methods"]["manual_job_insertion_method"],
            "HLS",
        )
        self.assertEqual(
            calls[3]["methods"]["equipment_long_failure_method"],
            "IAC",
        )

    def test_random_orders_and_model_detection_use_existing_paths(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["scenario"]["order_anomaly"][
            "insert_enabled"
        ] = True
        config["anomaly_seed"] = 4
        config["random_anomaly"].update(
            {
                "order_event_count_max": 1,
                "jobs_per_order_min": 1,
                "jobs_per_order_max": 1,
            }
        )
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        class FakeDetectionProvider:
            def predict(self, t, machine_count=None):
                is_alarm = int(t) == 40
                return {
                    "t": int(t),
                    "predictions": [
                        {
                            "machine_id": 0,
                            "is_alarm": is_alarm,
                            "anomaly_type": "long_failure",
                            "recommended_duration": 30,
                            "fault_event_id": f"fake-{t}",
                        }
                    ],
                    "machine_count": machine_count,
                }

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            side_effect=lambda self, *args: FakeDetectionProvider(),
        ):
            result = runner.run(config)

        self.assertEqual(result["manual"]["order_insert_count"], 1)
        self.assertEqual(result["closed_loop"]["order_insert_count"], 1)
        self.assertGreater(result["manual"]["total_jobs"], 10)
        self.assertEqual(
            result["manual"]["inserted_orders"],
            result["closed_loop"]["inserted_orders"],
        )
        for mode in ("manual", "closed_loop"):
            injected = result[mode]["injected_events"]
            self.assertEqual(len(injected["orders"]), 1)
            self.assertNotIn("equipment", injected)
            self.assertNotIn("material", injected)
            self.assertGreater(
                len(result[mode]["equipment_model_checks"]),
                4,
            )
            self.assertTrue(any(
                check["alarm_count"] == 1
                for check in result[mode]["equipment_model_checks"]
            ))
            self.assertGreaterEqual(
                result[mode]["machine_anomaly_count"],
                1,
            )
            timeline = result[mode]["event_timeline"]
            order_events = [
                event
                for event in timeline
                if event["trigger"] == "order_insert"
            ]
            self.assertEqual(len(order_events), 1)
            self.assertTrue(order_events[0]["triggered_reoptimization"])
            order_calls = order_events[0]["reoptimization_calls"]
            self.assertEqual(len(order_calls), 4)
            self.assertTrue(all(
                call["method"] == "Greedy"
                and not call["merged"]
                for call in order_calls
            ))
            self.assertTrue(all(not call["merged"] for call in order_calls))
            self.assertEqual(
                order_events[0]["reoptimization_calls"][0][
                    "process_ids"
                ],
                [1, 2, 3, 4],
            )
            self.assertTrue(any(
                event["trigger"] == "equipment_anomaly"
                and event["triggered_reoptimization"]
                for event in timeline
            ))
            equipment_calls = [
                call
                for event in timeline
                if event["trigger"] == "equipment_anomaly"
                for call in event["reoptimization_calls"]
            ]
            self.assertTrue(equipment_calls)
            self.assertTrue(all(
                call.get("legacy_greedy_global_assignment")
                and not call.get("split_four_process")
                and not call.get("merged")
                and call.get("process_ids") == [1, 2, 3, 4]
                for call in equipment_calls
            ))
            for event in timeline:
                for call in event["reoptimization_calls"]:
                    self.assertGreaterEqual(
                        call["timestamp"],
                        event["timestamp"],
                    )
                    self.assertEqual(
                        call["trigger_event_id"],
                        event["event_id"],
                    )

    def test_short_failure_waits_recalculates_times_and_detection_continues(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "short_failure",
        ]
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        }

        class FakeDetectionProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                alarm = self.process_id == 1 and int(t) == 5
                return {
                    "t": int(t),
                    "predictions": [{
                        "machine_id": 0,
                        "is_alarm": alarm,
                        "anomaly_type": "short_failure",
                        "recommended_duration": 10,
                        "fault_event_id": f"fake-{self.process_id}-{t}",
                    }],
                    "machine_count": machine_count,
                }

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            new=lambda self, process_id=1:
            FakeDetectionProvider(process_id),
        ):
            result = runner.run(config)

        manual_calls = [
            call
            for call in result["manual"]["reoptimization_calls"]
            if call.get("trigger") == "equipment_anomaly"
        ]
        closed_calls = [
            call
            for call in result["closed_loop"]["reoptimization_calls"]
            if call.get("trigger") == "equipment_anomaly"
        ]
        self.assertEqual(manual_calls, [])
        self.assertEqual(closed_calls, [])
        self.assertTrue(any(
            check["alarm_count"] == 1
            and not check["reoptimization_triggered"]
            and check["time_recalculated"]
            for check in result["closed_loop"][
                "equipment_model_checks"
            ]
        ))
        detection_times = sorted({
            check["time"]
            for check in result["closed_loop"][
                "equipment_model_checks"
            ]
        })
        self.assertIn(5.0, detection_times)
        self.assertTrue(any(time > 5.0 for time in detection_times))
        checks_by_time = {}
        for check in result["closed_loop"]["equipment_model_checks"]:
            checks_by_time.setdefault(check["time"], set()).add(
                check["process_id"]
            )
        self.assertTrue(all(
            process_ids == {1, 2, 3, 4}
            for process_ids in checks_by_time.values()
        ))

    def test_non_long_anomalies_use_identical_disposals_without_rescheduling(
        self,
    ):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "short_failure",
            "medium_failure",
            "degraded",
        ]
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        }
        anomaly_by_process = {
            1: ("short_failure", 10),
            2: ("medium_failure", 20),
            3: ("degraded", 15),
        }

        class FakeDetectionProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                anomaly_type, duration = anomaly_by_process.get(
                    self.process_id,
                    ("normal", 0),
                )
                return {
                    "t": int(t),
                    "predictions": [{
                        "machine_id": 0,
                        "is_alarm": (
                            int(t) == 5
                            and self.process_id in anomaly_by_process
                        ),
                        "anomaly_type": anomaly_type,
                        "recommended_duration": duration,
                        "fault_event_id": (
                            f"non-long-{self.process_id}"
                        ),
                    }],
                    "machine_count": machine_count,
                }

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            new=lambda self, process_id=1:
            FakeDetectionProvider(process_id),
        ):
            result = runner.run(config)

        def applications(mode):
            return result[mode]["cached_anomaly_applications"]

        manual_applications = applications("manual")
        closed_applications = applications("closed_loop")
        self.assertEqual(
            [
                (
                    item["process_id"],
                    item["machine_id"],
                    item["anomaly_type"],
                    item["duration"],
                    item["disposal_method"],
                )
                for item in manual_applications
            ],
            [
                (
                    item["process_id"],
                    item["machine_id"],
                    item["anomaly_type"],
                    item["duration"],
                    item["disposal_method"],
                )
                for item in closed_applications
            ],
        )
        self.assertEqual(
            [
                (
                    item["process_id"],
                    item["anomaly_type"],
                    item["duration"],
                    item["disposal_method"],
                )
                for item in manual_applications
            ],
            [
                (1, "short_failure", 10, "wait"),
                (2, "medium_failure", 20, "migrate"),
                (3, "degraded", 15, "degraded_continue"),
            ],
        )
        self.assertTrue(all(
            not item["reoptimization_triggered"]
            for item in manual_applications + closed_applications
        ))
        self.assertTrue(
            all(item["time_recalculated"] for item in closed_applications)
        )
        self.assertTrue(
            result["manual"]["manual_workflow"]["episodes"]
        )
        self.assertEqual(result["manual"]["reoptimization_count"], 0)
        self.assertEqual(
            result["closed_loop"]["reoptimization_count"],
            0,
        )
        for mode in ("manual", "closed_loop"):
            self.assertEqual(
                result[mode]["machine_anomaly_count"],
                3,
            )
            self.assertEqual(
                result[mode]["machine_recovery_count"],
                3,
            )

    def test_long_failure_calls_configured_hls_for_all_processes(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "long_failure",
        ]
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        }

        class FakeDetectionProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                alarm = self.process_id == 1 and int(t) == 5
                return {
                    "t": int(t),
                    "predictions": [{
                        "machine_id": 0,
                        "is_alarm": alarm,
                        "anomaly_type": "long_failure",
                        "recommended_duration": 30,
                        "fault_event_id": f"long-{self.process_id}-{t}",
                    }],
                    "machine_count": machine_count,
                }

        def fake_process_assignments(
            manager,
            method_name,
            method_config,
            process_id,
        ):
            return {
                (job.job_id, task.operation_id): min(
                    task.eligible_machines,
                    key=lambda machine_id: (
                        task.processing_times[machine_id],
                        machine_id,
                    ),
                )
                for job in manager.simulator.jobs
                if not job.is_canceled
                for task in job.tasks
                if task.stage_id == int(process_id)
            }

        with (
            patch.object(
                SimulationManager,
                "detection_data_for_process",
                new=lambda self, process_id=1:
                FakeDetectionProvider(process_id),
            ),
            patch.object(
                runner,
                "_compute_initial_process_assignments",
                side_effect=fake_process_assignments,
            ),
        ):
            result = runner.run(config)

        calls = [
            call
            for call in result["closed_loop"]["reoptimization_calls"]
            if call.get("phase") == "anomaly"
        ]
        manual_calls = [
            call
            for call in result["manual"]["reoptimization_calls"]
            if call.get("phase") == "anomaly"
        ]
        self.assertTrue(calls)
        self.assertEqual(len(calls), 2)
        self.assertTrue(manual_calls)
        self.assertEqual(len(manual_calls), 8)
        self.assertEqual(
            [call["trigger"] for call in manual_calls],
            [
                "equipment_anomaly",
                "equipment_anomaly",
                "equipment_anomaly",
                "equipment_anomaly",
                "equipment_recovery",
                "equipment_recovery",
                "equipment_recovery",
                "equipment_recovery",
            ],
        )
        self.assertEqual(
            [call["trigger"] for call in calls],
            [
                "equipment_anomaly",
                "equipment_recovery",
            ],
        )
        self.assertTrue(any(
            call["method"] == "Greedy"
            and call["process_ids"] == [1, 2, 3, 4]
            and call["legacy_greedy_global_assignment"]
            and not call["split_four_process"]
            and not call["merged"]
            for call in manual_calls
        ))
        self.assertTrue(any(
            call["method"] == "HLS"
            and call["process_ids"] == [1, 2, 3, 4]
            and call["merged"]
            and not call.get("split_four_process")
            for call in calls
        ))
        self.assertTrue(any(
            check["alarm_count"] == 1
            and check["reoptimization_triggered"]
            for check in result["closed_loop"][
                "equipment_model_checks"
            ]
        ))

    def test_cached_anomaly_replay_scans_once_and_reuses_same_events(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "short_failure",
        ]
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        }
        provider_calls = []

        class FakeDetectionProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                provider_calls.append((self.process_id, int(t)))
                alarm = (
                    self.process_id == 1
                    and int(t) in {5, 10, 15}
                )
                return {
                    "t": int(t),
                    "predictions": [{
                        "machine_id": 0,
                        "is_alarm": alarm,
                        "anomaly_type": "short_failure",
                        "recommended_duration": 10,
                        "fault_event_id": "cache-reused-fault",
                    }],
                    "machine_count": machine_count,
                }

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            new=lambda self, process_id=1:
            FakeDetectionProvider(process_id),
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
            result["anomaly_cache_summary"]["raw_alarm_count"],
            3,
        )
        self.assertEqual(
            result["anomaly_cache_summary"][
                "duplicate_report_count"
            ],
            2,
        )
        self.assertEqual(
            len(result["cached_anomaly_events"]),
            1,
        )
        self.assertEqual(
            len(provider_calls),
            result["anomaly_cache_summary"]["check_count"],
        )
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
            self.assertFalse(
                applications[0]["reoptimization_triggered"]
            )
            self.assertEqual(
                applications[0]["time_recalculated"],
                mode == "closed_loop",
            )

    def test_cached_replay_respects_disabled_equipment_anomalies(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["enabled"] = False
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        with patch.object(
            runner,
            "_collect_cached_anomaly_events",
            side_effect=AssertionError("cache must not be scanned"),
        ):
            result = runner.run(config)

        self.assertEqual(result["cached_anomaly_events"], [])
        self.assertEqual(result["anomaly_cache_summary"], {})
        for mode in ("manual", "closed_loop"):
            self.assertEqual(
                result[mode]["machine_anomaly_count"],
                0,
            )
            self.assertEqual(
                result[mode]["cached_anomaly_applications"],
                [],
            )

    def test_cached_same_time_long_failures_use_one_reoptimization(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"][
            "reoptimization_cooldown"
        ] = 60
        config["scenario"]["equipment_anomaly"][
            "reoptimize_on_recovery"
        ] = False
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        }
        hls_calls = []

        class FakeDetectionProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                alarm = (
                    self.process_id in {1, 2}
                    and int(t) in {5, 40}
                )
                return {
                    "t": int(t),
                    "predictions": [{
                        "machine_id": 0,
                        "is_alarm": alarm,
                        "anomaly_type": "long_failure",
                        "recommended_duration": 30,
                        "fault_event_id": f"batch-{self.process_id}-{t}",
                    }],
                    "machine_count": machine_count,
                }

        def fake_process_assignments(
            manager,
            method_name,
            method_config,
            process_id,
        ):
            if method_name == "HLS":
                hls_calls.append((method_name, "anomaly"))
            return {
                (job.job_id, task.operation_id): min(
                    task.eligible_machines,
                    key=lambda machine_id: (
                        task.processing_times[machine_id],
                        machine_id,
                    ),
                )
                for job in manager.simulator.jobs
                if not job.is_canceled
                for task in job.tasks
                if task.stage_id == int(process_id)
            }

        with (
            patch.object(
                SimulationManager,
                "detection_data_for_process",
                new=lambda self, process_id=1:
                FakeDetectionProvider(process_id),
            ),
            patch.object(
                runner,
                "_compute_initial_process_assignments",
                side_effect=fake_process_assignments,
            ),
        ):
            result = runner.run(config)

        self.assertEqual(
            result["anomaly_cache_summary"]["alarm_count"],
            4,
        )
        self.assertEqual(hls_calls, [])
        reoptimization_calls = result["closed_loop"][
            "reoptimization_calls"
        ]
        anomaly_calls = [
            call
            for call in reoptimization_calls
            if call.get("phase") == "anomaly"
        ]
        self.assertEqual(len(anomaly_calls), 1)
        self.assertTrue(
            all(
                call["method"] == "HLS"
                and call["merged"]
                and call["process_ids"] == [1, 2, 3, 4]
                for call in anomaly_calls
            )
        )
        applications = result["closed_loop"][
            "cached_anomaly_applications"
        ]
        self.assertEqual(len(applications), 4)
        self.assertEqual(
            sum(event["reoptimization_triggered"] for event in applications),
            2,
        )
        self.assertEqual(
            sum(
                event["reoptimization_deferred_by_cooldown"]
                for event in applications
            ),
            2,
        )

    def test_anomaly_hls_uses_four_independent_process_solves(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "AMJS.T2.001"
        )
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "HLS",
        }

        class FakeDetectionProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                alarm = self.process_id == 1 and int(t) == 5
                return {
                    "t": int(t),
                    "predictions": [{
                        "machine_id": 0,
                        "is_alarm": alarm,
                        "anomaly_type": "long_failure",
                        "recommended_duration": 30,
                        "fault_event_id": f"slow-{self.process_id}-{t}",
                    }],
                    "machine_count": machine_count,
                }

        hls_requests = []

        class FakeHlsScheduler:
            def predict(self, request):
                hls_requests.append(copy.deepcopy(request))
                manager = current_manager[0]
                schedule = []
                for job in manager.simulator.jobs:
                    for task in job.tasks:
                        machine_id = max(
                            task.eligible_machines,
                            key=lambda candidate: (
                                task.processing_times[candidate],
                                candidate,
                            ),
                        )
                        schedule.append(
                            {
                                "job_id": job.job_id,
                                "operation_index": task.operation_id,
                                "machine_id": machine_id,
                                "start_time": 0,
                                "end_time": task.processing_times[
                                    machine_id
                                ],
                            }
                        )
                return {
                    "schedule": schedule,
                    "objectives": {"makespan": 0},
                }

        current_manager = [None]
        original_get_hls = SimulationManager._get_hls_scheduler

        def get_fake_hls(self):
            current_manager[0] = self
            return FakeHlsScheduler()

        with (
            patch.object(
                SimulationManager,
                "detection_data_for_process",
                new=lambda self, process_id=1:
                FakeDetectionProvider(process_id),
            ),
            patch.object(
                SimulationManager,
                "_get_hls_scheduler",
                new=get_fake_hls,
            ),
        ):
            result = runner.run(config)

        anomaly_calls = [
            call
            for call in result["closed_loop"]["reoptimization_calls"]
            if call.get("phase") == "anomaly"
        ]
        self.assertTrue(anomaly_calls)
        self.assertEqual(len(anomaly_calls), 2)
        self.assertEqual(
            {call["process_id"] for call in anomaly_calls},
            {0},
        )
        self.assertTrue(all(
            not call.get("split_four_process")
            for call in anomaly_calls
        ))
        self.assertTrue(all(call["merged"] for call in anomaly_calls))
        self.assertEqual(len(hls_requests), 2)
        self.assertTrue(
            all(
                request["total_time_seconds"] == 60
                for request in hls_requests
            )
        )
        request_text = json.dumps(
            hls_requests[0],
            ensure_ascii=False,
        ).lower()
        self.assertNotIn("anomaly", request_text)
        self.assertNotIn("fault_event", request_text)
        self.assertNotIn("disposal_method", request_text)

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

    def test_merged_reoptimization_instance_excludes_completed_operations(
        self,
    ):
        completed = SimpleNamespace(
            eligible_machines=(0,),
            processing_times={0: 3},
            processing_energies={0: 2},
            operation_id=0,
        )
        pending = SimpleNamespace(
            eligible_machines=(0, 1),
            processing_times={0: 4, 1: 6},
            processing_energies={0: 2, 1: 3},
            operation_id=1,
        )
        job = SimpleNamespace(
            operation_count=2,
            tasks=[completed, pending],
            is_canceled=False,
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

        raw_text, _, delivery_text = (
            ManagementEfficiencyRunner._build_merged_instance(
                manager,
                schedule_jobs=[(job, [pending])],
            )
        )

        self.assertEqual(raw_text.splitlines()[0], "1 2 0")
        self.assertIn("1 2 1 4 2 6", raw_text)
        self.assertNotIn("1 3", raw_text)
        self.assertIn("1 0 21 1 2", delivery_text)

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
        assignments = simulator._greedyUnfinishedAssignments()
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

        ManagementEfficiencyRunner._apply_all_process_assignments(
            manager, assignments, current_time=10.0,
        )
        self.assertTrue(
            simulator._isDeferredTask(
                (job.job_id, task.operation_id)
            )
        )
        self.assertEqual(task.ready_not_before, 30.0)

    def test_wait_recalculation_retains_concurrent_fault_and_new_task_assignments(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        ManagementEfficiencyRunner._unblock_all_stages(simulator)
        simulator.reoptimizeUnfinishedOperations(
            simulator._greedyUnfinishedAssignments(), current_time=0,
        )
        concurrent = simulator.jobs[2].tasks[0]
        concurrent.assigned_machine = 2
        concurrent.ready_not_before = 60.0
        new_task = simulator.jobs[8].tasks[0]
        self.assertEqual(new_task.eligible_machines, (0,))
        new_task.assigned_machine = None
        new_task.status = "pending"
        for machine_id, recovery_time in ((0, 30.0), (2, 45.0)):
            machine = simulator.machines[machine_id]
            machine.machine_status = "repairing"
            machine.recovery_time = recovery_time
        manager = SimpleNamespace(simulator=simulator, state=SimpleNamespace(
            lock=threading.RLock(), plan=[], plan_revision=0, status="running",
            _update_simulator=lambda value: None,
        ))
        with (
            patch.object(simulator, "deferUnavailableTasks", wraps=simulator.deferUnavailableTasks) as defer,
            patch.object(simulator, "reoptimizeUnfinishedOperations", wraps=simulator.reoptimizeUnfinishedOperations) as reopt,
        ):
            result = ManagementEfficiencyRunner._recalculate_unfinished_times(
                manager, current_time=10.0, injected_events=[{
                    "machine_id": 0, "disposal_method": "wait", "recovery_time": 20.0,
                }],
            )
        self.assertTrue(result["applied"])
        defer.assert_not_called()
        self.assertFalse(reopt.call_args.kwargs["defer_unavailable"])
        self.assertTrue(reopt.call_args.kwargs["preserve_unavailable_assignments"])
        self.assertEqual(concurrent.assigned_machine, 2)
        self.assertEqual(concurrent.ready_not_before, 60.0)
        self.assertEqual(new_task.assigned_machine, 0)
        self.assertEqual(new_task.ready_not_before, 30.0)
        self.assertFalse(simulator.deferred_anomaly_tasks)
        self.assertFalse(simulator.deferred_process_stage_tasks)
        for job in simulator.jobs:
            for task in job.tasks:
                if task.status == "scheduled" and task.assigned_machine in {0, 2}:
                    recovery_time = simulator.machines[task.assigned_machine].recovery_time
                    self.assertGreaterEqual(task.ready_not_before, recovery_time)
                    self.assertGreaterEqual(task.planned_start, recovery_time)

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
                closed_makespan = 90 if dataset_id == "d1" else 240
                makespan_rate = 10 if dataset_id == "d1" else 20
                return {
                    "success": True,
                    "dataset_id": dataset_id,
                    "eval_track_summary": {"truth_count": 1, "l2_mode_active": True},
                    "manual": {
                        "mode": "manual",
                        "completed": True,
                        "termination_reason": "completed",
                        "anomaly_records": [{"category": "equipment_anomaly", "outcome": "tp"}],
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
                        "completed": True,
                        "termination_reason": "completed",
                        "anomaly_records": [{"category": "equipment_anomaly", "outcome": "tp"}],
                        "makespan": closed_makespan,
                        "energy": 180,
                        "penalty": 40,
                        "finished_jobs": 10,
                        "total_jobs": 10,
                        "canceled_jobs": 0,
                        "reoptimization_count": 4,
                    },
                    "comparison": {
                        "makespan_optimization_rate": makespan_rate,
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
        manager.management_efficiency_artifact_lock = threading.RLock()
        manager._management_efficiency_progress_last_write = 0.0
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

        with tempfile.TemporaryDirectory() as temp_dir:
            manager.management_efficiency_history_root = Path(temp_dir)
            result = manager.run_management_efficiency_comparison(
                {
                    "dataset_ids": ["d1", "d2"],
                    "scenario": {},
                    "closed_loop": {},
                }
            )
            artifact = result["artifact"]
            latest_dir = Path(artifact["latest_dir"])
            archive_dir = Path(artifact["archive_dir"])
            self.assertTrue((latest_dir / "request.json").is_file())
            self.assertTrue((latest_dir / "progress.json").is_file())
            self.assertTrue((latest_dir / "result.json").is_file())
            self.assertTrue((latest_dir / "summary.json").is_file())
            self.assertTrue((archive_dir / "result.json").is_file())
            persisted = json.loads(
                (latest_dir / "result.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                persisted["artifact"]["run_id"],
                artifact["run_id"],
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["requested_datasets"], 2)
        self.assertEqual(result["completed_datasets"], 2)
        self.assertEqual(result["parallel_workers"], 2)
        self.assertGreaterEqual(maximum_active, 2)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(
            result["comparison"]["makespan_optimization_rate"],
            15.0,
        )
        self.assertEqual(
            result["comparison"]["makespan_optimization_target"],
            25.0,
        )
        self.assertFalse(
            result["comparison"]["makespan_target_met"],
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
        from simulator import management_efficiency_feat_1c66547 as feat_me

        manager = object.__new__(SimulationManager)
        manager.datasets = [
            {"id": dataset_id}
            for dataset_id in feat_me.DEFAULT_BRANDIMARTE_INSTANCES
        ] + [{"id": "AMJS.T1.001"}]
        manager.default_dataset_id = "AMJS.T1.001"

        config = manager.management_efficiency_config()

        self.assertEqual(
            config["dataset_ids"],
            list(feat_me.DEFAULT_BRANDIMARTE_INSTANCES),
        )
        self.assertEqual(
            config["closed_loop"],
            {
                "initial_scheduling_method": "HLS",
                "order_anomaly_method": "HLS",
                "equipment_anomaly_method": "HLS",
            },
        )
        self.assertEqual(
            config["initial_schedule_strategy"],
            "merged",
        )

    def test_runner_uses_greedy_for_manual_mode(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config()
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["enabled"] = False
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "LNS",
            "equipment_anomaly_method": "HLS",
        }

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
            {"Greedy"},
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
            0,
        )
        self.assertEqual(
            result["closed_loop"]["reoptimization_count"],
            0,
        )
        self.assertTrue(result["manual"]["schedule"])
        self.assertTrue(result["closed_loop"]["schedule"])
        self.assertEqual(
            [item["id"] for item in result["manual"]["process_definitions"]],
            [1, 2, 3, 4],
        )

    def test_hls_and_lns_use_management_config_options(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        for method, config_key in (
            ("HLS", "total_time_seconds"),
            ("LNS", "timeout"),
        ):
            with self.subTest(method=method):
                if method == "LNS":
                    missing = [name for name in ("gym", "openpyxl")
                               if importlib.util.find_spec(name) is None]
                    if missing:
                        self.skipTest("LNS runtime dependencies missing: " + ", ".join(missing))
                config = default_comparison_config("AMJS.T2.001")
                config["scenario"]["order_anomaly"][
                    "insert_enabled"
                ] = False
                config["scenario"]["equipment_anomaly"]["enabled"] = False
                config["closed_loop"][
                    "initial_scheduling_method"
                ] = method
                config["method_options"][method][config_key] = 17
                if method == "HLS":
                    config["method_options"][method][
                        "max_iter_count"
                    ] = 321
                else:
                    config["method_options"][method]["max_iters"] = 777

                split_calls = []

                def fake_process_solve(
                    manager,
                    method_name,
                    method_config,
                    process_id,
                ):
                    split_calls.append(
                        (
                            method_name,
                            dict(method_config or {}),
                            process_id,
                        )
                    )
                    if method_name == "Greedy":
                        return {
                            (job.job_id, task.operation_id): min(
                                task.eligible_machines,
                                key=lambda machine_id: (
                                    task.processing_times[machine_id],
                                    machine_id,
                                ),
                            )
                            for job in manager.simulator.jobs
                            if not job.is_canceled
                            for task in job.tasks
                            if task.stage_id == int(process_id)
                        }
                    return {}

                with patch.object(
                    runner,
                    "_compute_initial_process_assignments",
                    side_effect=fake_process_solve,
                ):
                    result = runner.run(config)

                initial_calls = [
                    call
                    for call in result["closed_loop"][
                        "reoptimization_calls"
                    ]
                    if call.get("phase") == "initial"
                ]
                method_calls = [
                    call for call in split_calls
                    if call[0] == method
                ]
                self.assertEqual(method_calls, [])
                self.assertEqual(len(initial_calls), 1)
                self.assertEqual(
                    {call["process_id"] for call in initial_calls},
                    {0},
                )
                self.assertTrue(all(call["merged"] for call in initial_calls))
                if method == "HLS":
                    self.assertTrue(
                        all(
                            call["config"][config_key] == 30
                            for call in initial_calls
                        )
                    )
                    self.assertTrue(
                        all(
                            call["config"]["max_iter_count"] == 321
                            for call in initial_calls
                        )
                    )
                    self.assertTrue(
                        all(call["config"]["seed"] == 2 for call in initial_calls)
                    )
                else:
                    self.assertTrue(
                        all(
                            call["config"][config_key] == 30
                            for call in initial_calls
                        )
                    )
                    self.assertTrue(
                        all(
                            call["config"]["max_iters"] == 777
                            for call in initial_calls
                        )
                    )
                    self.assertTrue(
                        all(call["config"]["seed"] == 42 for call in initial_calls)
                    )


class DetectionMachineIdValidationTest(unittest.TestCase):
    PROCESSES = [
        {"id": 1, "machine_offset": 0, "machine_count": 6},
        {"id": 2, "machine_offset": 6, "machine_count": 5},
        {"id": 3, "machine_offset": 11, "machine_count": 3},
    ]

    def _invalid_alarms(self, machine_count):
        return [
            {"is_alarm": True},
            *[
                {"is_alarm": True, "machine_id": raw_id}
                for raw_id in (
                    -1, machine_count, True, False, None, "bad", "1.5",
                    1.5, 1.0, float("inf"), [], {}, object(),
                )
            ],
        ]

    def _scan(self, predictions_by_process, processes=None):
        config = default_comparison_config("machine-id-test")
        manager = SimpleNamespace(
            datasets_by_id={
                "machine-id-test": {
                    "processes": self.PROCESSES if processes is None else processes,
                },
            },
            detection_data_for_process=lambda process_id: SimpleNamespace(
                predict=lambda *args, **kwargs: {
                    "predictions": predictions_by_process.get(process_id, []),
                },
            ),
        )
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        with patch("web_app.SimulationManager", return_value=manager):
            return runner._collect_cached_anomaly_events(config, horizon=10)

    def _inject(self, predictions, process_id=2, processes=None, total_count=14):
        workflow = Mock()
        simulator = SimpleNamespace(
            curr_time=5,
            process_definitions=self.PROCESSES if processes is None else processes,
            machines=[
                SimpleNamespace(anomaly_type=None, machine_status="idle")
                for _ in range(total_count)
            ],
            manual_control_workflow=workflow,
            newEventId=Mock(side_effect=range(1, 100)),
            handleEvent=Mock(),
        )
        manager = SimpleNamespace(
            simulator=simulator,
            detection_data_for_process=Mock(return_value=SimpleNamespace(
                predict=Mock(return_value={"t": 5, "predictions": predictions}),
            )),
        )
        state = {"equipment_model_checks": []}
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        with patch.object(
            runner, "_recalculate_unfinished_times", return_value={"applied": False},
        ):
            runner._inject_event(
                manager, default_comparison_config(), state, [],
                {"type": "equipment_detection", "process_id": process_id},
            )
        return simulator, state["equipment_model_checks"][0]

    def test_cached_scan_rejects_invalid_local_machine_ids(self):
        for process in self.PROCESSES[:2]:
            for alarm in self._invalid_alarms(process["machine_count"]):
                with self.subTest(process_id=process["id"], alarm=alarm):
                    events, summary = self._scan({process["id"]: [alarm]})
                    self.assertEqual(events, [])
                    self.assertEqual(summary["check_count"], 3)
                    self.assertEqual(summary["alarm_count"], 0)
                    self.assertEqual(summary["skipped_alarm_count"], 1)
                    process_check = next(
                        item for item in summary["process_checks"]
                        if item["process_id"] == process["id"]
                    )
                    self.assertEqual(process_check["check_count"], 1)
                    self.assertEqual(process_check["alarm_count"], 0)
                    self.assertEqual(process_check["skipped_alarm_count"], 1)

    def test_cached_scan_preserves_valid_local_machine_mapping(self):
        events, summary = self._scan({
            2: [
                {
                    "is_alarm": True,
                    "machine_id": raw_id,
                    "anomaly_type": "long_failure",
                }
                for raw_id in (0, "2", " 3 ", 4)
            ] + self._invalid_alarms(5),
        })
        self.assertEqual([event["machine_id"] for event in events], [6, 8, 9, 10])
        self.assertEqual([event["process_id"] for event in events], [2] * 4)
        self.assertEqual(summary["check_count"], 3)
        self.assertEqual(summary["alarm_count"], 4)
        self.assertEqual(summary["skipped_alarm_count"], len(self._invalid_alarms(5)))

    def test_cached_scan_supports_single_process_machine_count_fallback(self):
        events, summary = self._scan(
            {
                1: [
                    {
                        "is_alarm": True,
                        "machine_id": raw_id,
                        "anomaly_type": "long_failure",
                    }
                    for raw_id in (0, "2", 4)
                ]
            },
            processes=[{"id": 1, "num_machines": 5}],
        )
        self.assertEqual([event["machine_id"] for event in events], [0, 2, 4])
        self.assertEqual(summary["check_count"], 1)
        self.assertEqual(summary["alarm_count"], 3)
        self.assertEqual(summary["skipped_alarm_count"], 0)

    def test_manual_detection_rejects_invalid_local_machine_ids(self):
        for process in self.PROCESSES[:2]:
            for alarm in self._invalid_alarms(process["machine_count"]):
                with self.subTest(process_id=process["id"], alarm=alarm):
                    simulator, check = self._inject([alarm], process_id=process["id"])
                    simulator.handleEvent.assert_not_called()
                    simulator.manual_control_workflow.on_machine_anomaly.assert_not_called()
                    self.assertEqual(check["injected_machine_ids"], [])
                    self.assertEqual(check["prediction_count"], 1)
                    self.assertEqual(check["alarm_count"], 1)
                    self.assertEqual(check["skipped_alarm_count"], 1)

    def test_manual_detection_preserves_valid_local_machine_mapping(self):
        predictions = self._invalid_alarms(5) + [
            {
                "is_alarm": True,
                "machine_id": raw_id,
                "anomaly_type": "long_failure",
            }
            for raw_id in (0, "2", " 3 ", 4)
        ]
        simulator, check = self._inject(predictions)
        self.assertEqual(check["injected_machine_ids"], [6, 8, 9, 10])
        self.assertEqual(
            [call.args[0].machine_id for call in simulator.handleEvent.call_args_list],
            [6, 8, 9, 10],
        )
        self.assertEqual(simulator.manual_control_workflow.on_machine_anomaly.call_count, 4)
        self.assertEqual(check["alarm_count"], len(predictions))
        self.assertEqual(check["skipped_alarm_count"], len(self._invalid_alarms(5)))

    def test_manual_detection_rejects_global_machine_ids_outside_simulator(self):
        for machine_offset in (-1, 14):
            with self.subTest(machine_offset=machine_offset):
                simulator, check = self._inject(
                    [{"is_alarm": True, "machine_id": 0}],
                    processes=[{"id": 2, "machine_offset": machine_offset, "machine_count": 5}],
                )
                simulator.handleEvent.assert_not_called()
                self.assertEqual(check["injected_machine_ids"], [])
                self.assertEqual(check["skipped_alarm_count"], 1)


class DetectionFaultDedupTest(unittest.TestCase):
    def _alarm(self, machine_id=0, **extra):
        return {
            "machine_id": machine_id, "is_alarm": True,
            "anomaly_type": "short_failure", "recommended_duration": 10,
            "disposal_method": "wait", **extra,
        }

    def test_cached_anomaly_dedup_across_polls_preserves_first_valid_time(self):
        processes = DetectionMachineIdValidationTest.PROCESSES
        by_time = {
            5: [self._alarm(-1, fault_event_id="same")],
            10: [self._alarm(fault_event_id=" same ")],
            15: [self._alarm(fault_event_id="same"),
                 self._alarm(1, fault_event_id="same"),
                 self._alarm(fault_event_id="other"),
                 self._alarm(fault_event_id=None), self._alarm(),
                 self._alarm(fault_event_id=" ")],
        }
        manager = SimpleNamespace(
            datasets_by_id={"dedup": {"processes": processes}},
            detection_data_for_process=lambda pid: SimpleNamespace(
                predict=lambda t, **kwargs: {"predictions": (
                    by_time[t] if pid == 1 else
                    [self._alarm(fault_event_id="same")] if pid == 2 else []
                )},
            ),
        )
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config("dedup")
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "short_failure",
        ]
        with patch("web_app.SimulationManager", return_value=manager):
            events, _ = runner._collect_cached_anomaly_events(
                config, horizon=20,
            )
            again, _ = runner._collect_cached_anomaly_events(
                config, horizon=20,
            )
        self.assertEqual(events, again)
        self.assertEqual(len(events), 7)
        self.assertEqual(
            [(ev["process_id"], ev["machine_id"], ev["time"])
             for ev in events if str(ev["fault_event_id"]).strip() == "same"],
            [(2, 6, 5.0), (1, 0, 10.0), (1, 1, 15.0)],
        )

    def test_manual_detection_dedup_survives_recovery_and_scopes_fault_identity(self):
        simulator = SimpleNamespace(
            curr_time=5, process_definitions=DetectionMachineIdValidationTest.PROCESSES,
            machines=[SimpleNamespace(anomaly_type=None, machine_status="idle")
                      for _ in range(14)],
            manual_control_workflow=Mock(), newEventId=Mock(side_effect=range(100)),
            handleEvent=Mock(),
        )
        provider = Mock()
        manager = SimpleNamespace(
            simulator=simulator,
            detection_data_for_process=Mock(return_value=provider),
        )
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        state = {"equipment_model_checks": []}
        config = default_comparison_config()
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "short_failure",
        ]

        def poll(now, alarms, process_id=1):
            simulator.curr_time = now
            provider.predict.return_value = {"predictions": alarms}
            runner._inject_event(manager, config, state, [], {
                "type": "equipment_detection", "process_id": process_id,
            })
            return state["equipment_model_checks"][-1]["injected_machine_ids"]

        with patch.object(runner, "_recalculate_unfinished_times", return_value={}):
            self.assertEqual(poll(5, [self._alarm(-1, fault_event_id="same")]), [])
            simulator.machines[0].anomaly_type = "short_failure"
            self.assertEqual(poll(5, [self._alarm(fault_event_id="same")]), [])
            simulator.machines[0].anomaly_type = None
            self.assertEqual(poll(10, [self._alarm(fault_event_id=" same ")]), [0])
            simulator.machines[0].machine_status = "repairing"
            self.assertEqual(poll(15, [self._alarm(fault_event_id="same")]), [])
            simulator.machines[0].machine_status = "idle"
            self.assertEqual(poll(25, [self._alarm(fault_event_id="same")]), [])
            self.assertEqual(poll(30, [self._alarm(1, fault_event_id="same")]), [1])
            self.assertEqual(poll(30, [self._alarm(fault_event_id="same")], 2), [6])
            self.assertEqual(poll(35, [self._alarm(fault_event_id="other")]), [0])
            for now, extra in ((40, {}), (45, {"fault_event_id": None}),
                               (50, {"fault_event_id": " "}), (55, {})):
                self.assertEqual(poll(now, [self._alarm(**extra)]), [0])
            state = {"equipment_model_checks": []}
            self.assertEqual(poll(5, [self._alarm(fault_event_id="same")]), [0])
        self.assertEqual(simulator.handleEvent.call_count, 9)

    def test_manual_detection_dedup_state_starts_empty_for_each_run(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        observed = []

        def scenario(manager, config, state, *args, **kwargs):
            observed.append(set(state["handled_fault_event_ids"]))
            state["handled_fault_event_ids"].add((1, 0, "same"))
            return {"completed": True}

        with (
            patch.object(runner, "_apply_initial_schedule", return_value=([], 0)),
            patch.object(Simulator, "updateEventQueue"),
            patch.object(runner, "_run_scenario", side_effect=scenario),
        ):
            for _ in range(2):
                runner._run_mode(
                    default_comparison_config("AMJS.T2.001"),
                    "manual", {"initial_scheduling_method": "Greedy"}, "Greedy",
                    use_manual_workflow=True,
                )
        self.assertEqual(observed, [set(), set()])

    def test_detection_model_timeout_is_recorded_and_does_not_fail_instance(self):
        workflow = Mock()
        simulator = SimpleNamespace(
            curr_time=5,
            process_definitions=DetectionMachineIdValidationTest.PROCESSES,
            machines=[
                SimpleNamespace(
                    anomaly_type=None,
                    machine_status="idle",
                )
                for _ in range(14)
            ],
            manual_control_workflow=workflow,
            newEventId=Mock(side_effect=range(1, 20)),
            handleEvent=Mock(),
        )
        provider = SimpleNamespace(
            base_url="http://detection.test:8079",
            timeout=10,
            predict=Mock(side_effect=TimeoutError("timed out")),
        )
        manager = SimpleNamespace(
            simulator=simulator,
            detection_data_for_process=Mock(return_value=provider),
        )
        state = {
            "equipment_model_checks": [],
            "equipment_model_failures": [],
        }
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config()
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "short_failure",
        ]

        runner._inject_event(
            manager,
            config,
            state,
            [],
            {
                "type": "equipment_detection",
                "process_id": 3,
            },
        )

        self.assertEqual(simulator.handleEvent.call_count, 0)
        self.assertEqual(len(state["equipment_model_failures"]), 1)
        self.assertEqual(
            state["equipment_model_failures"][0]["fallback"],
            "skip_detection_event",
        )
        self.assertEqual(
            state["equipment_model_checks"][0]["model_error"],
            "timed out",
        )
        self.assertEqual(provider.timeout, 10)

    def test_management_detection_requests_are_serialized_per_process_service(self):
        active = 0
        max_active = 0
        requested_timeouts = []
        active_lock = threading.Lock()

        def predict(detection_time, machine_count):
            nonlocal active, max_active
            with active_lock:
                active += 1
                max_active = max(max_active, active)
                requested_timeouts.append(provider.timeout)
            time.sleep(0.02)
            with active_lock:
                active -= 1
            return {
                "t": detection_time,
                "predictions": [],
            }

        provider = SimpleNamespace(
            base_url="http://detection.test:8079",
            timeout=10,
            predict=predict,
        )
        manager = SimpleNamespace(
            detection_data_for_process=Mock(return_value=provider),
        )
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        results = []

        def request() -> None:
            results.append(
                runner._detection_prediction(
                    manager,
                    3,
                    5,
                    3,
                )
            )

        threads = [threading.Thread(target=request) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)

        self.assertEqual(len(results), 4)
        self.assertEqual(max_active, 1)
        self.assertEqual(requested_timeouts, [30.0] * 4)
        self.assertEqual(provider.timeout, 10)


class CompletionGuardTest(unittest.TestCase):
    def _runner(self):
        return ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)

    def _config(self):
        config = default_comparison_config("AMJS.T2.001")
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["enabled"] = False
        config["closed_loop"] = {
            key: "Greedy" for key in config["closed_loop"]
        }
        return config

    def _simulator(self, status="scheduled"):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.jobs = [SimpleNamespace(
            job_id=0,
            is_canceled=False,
            tasks=[SimpleNamespace(
                operation_id=0, status=status, assigned_machine=0,
            )],
        )]
        simulator.updateEventQueue = Mock()
        simulator.handleEvent = Mock()
        return simulator

    def _mode_result(self, completed=True):
        return {
            "completed": completed,
            "termination_reason": (
                "completed" if completed else "incomplete_queue_exhausted"
            ),
            "incomplete_count": 0 if completed else 1,
            "incomplete_operations": [] if completed else [{
                "job_id": 0, "operation_id": 0, "status": "blocked",
                "machine_id": 0,
            }],
            "pending_manual_order_jobs": [],
            "terminated_at": 100.0,
            "makespan": 100,
            "energy": 200,
            "penalty": 50,
            "finished_jobs": 10 if completed else 9,
            "total_jobs": 10,
            "canceled_jobs": 0,
            "reoptimization_count": 0,
            "runtime_seconds": 0,
        }

    def _comparison(self):
        return {
            "success": True,
            "manual": self._mode_result(),
            "closed_loop": self._mode_result(),
            "comparison": {},
        }

    def test_max_time_rejects_next_simulator_and_scenario_events_before_dispatch(self):
        for scenario_event in (False, True):
            with self.subTest(scenario_event=scenario_event):
                runner = self._runner()
                simulator = self._simulator()
                event = BaseEvent(1, 101)
                simulator.event_queue = [] if scenario_event else [event]
                plan = [{"type": "order_insert", "time": 101}] if scenario_event else []
                with patch.object(runner, "_inject_event") as inject:
                    result = runner._run_scenario(
                        SimpleNamespace(simulator=simulator),
                        {"max_simulation_time": 100}, {}, [], event_plan=plan,
                    )
                self.assertFalse(result["completed"])
                self.assertEqual(result["termination_reason"], "max_time_exceeded")
                self.assertEqual(result["terminated_at"], 0.0)
                simulator.handleEvent.assert_not_called()
                inject.assert_not_called()
                self.assertEqual(simulator.event_queue, [] if scenario_event else [event])

    def test_max_time_allows_boundary_and_discards_stale_transport(self):
        simulator = self._simulator(status="completed")
        boundary = BaseEvent(1, 100)
        stale = TransportFinishEvent(2, 101, 999, 0, 0)
        simulator.event_queue = [boundary, stale]
        result = self._runner()._run_scenario(
            SimpleNamespace(simulator=simulator),
            {"max_simulation_time": 100}, {}, [],
        )
        self.assertTrue(result["completed"])
        self.assertEqual(result["termination_reason"], "completed")
        self.assertEqual(result["terminated_at"], 100.0)
        simulator.handleEvent.assert_called_once_with(boundary)
        self.assertEqual(simulator.event_queue, [])

    def test_current_time_past_limit_is_rejected_even_without_events(self):
        simulator = self._simulator(status="completed")
        simulator.curr_time = 101
        result = self._runner()._run_scenario(
            SimpleNamespace(simulator=simulator),
            {"max_simulation_time": 100}, {}, [],
        )
        self.assertFalse(result["completed"])
        self.assertEqual(result["termination_reason"], "max_time_exceeded")

    def test_event_limit_rejects_remaining_events_injections_or_operations(self):
        for remaining in ("simulator", "scenario", "operations"):
            with self.subTest(remaining=remaining):
                runner = self._runner()
                simulator = self._simulator(
                    status="scheduled" if remaining == "operations" else "completed"
                )
                simulator.event_queue = [BaseEvent(1, 1)]
                if remaining == "simulator":
                    simulator.event_queue.append(BaseEvent(2, 2))
                plan = [{"type": "order_insert", "time": 2}] if remaining == "scenario" else []
                with (
                    patch("simulator.management_efficiency.MAX_SIMULATION_EVENTS", 1),
                    patch.object(runner, "_inject_event") as inject,
                ):
                    result = runner._run_scenario(
                        SimpleNamespace(simulator=simulator),
                        {"max_simulation_time": 100}, {}, [], event_plan=plan,
                    )
                self.assertFalse(result["completed"])
                self.assertEqual(result["termination_reason"], "max_events_exceeded")
                self.assertEqual(simulator.handleEvent.call_count, 1)
                inject.assert_not_called()

    def test_event_limit_allows_completed_run_with_only_stale_transport_left(self):
        simulator = self._simulator(status="completed")
        simulator.event_queue = [
            BaseEvent(1, 1), TransportFinishEvent(2, 101, 999, 0, 0),
        ]
        with patch("simulator.management_efficiency.MAX_SIMULATION_EVENTS", 1):
            result = self._runner()._run_scenario(
                SimpleNamespace(simulator=simulator), {}, {}, [],
            )
        self.assertTrue(result["completed"])
        self.assertEqual(result["terminated_at"], 1.0)

    def test_validation_rejects_blocked_and_unreleased_jobs_but_exempts_canceled(self):
        simulator = self._simulator(status="blocked")
        with self.assertRaisesRegex(RuntimeError, r"count=1.*0-0\(blocked\)"):
            simulator._validateSimulationCompletion()
        self.assertEqual(simulator.jobs[0].tasks[0].status, "blocked")
        simulator.jobs[0].tasks[0].status = "completed"
        simulator.pending_manual_order_jobs.add(999)
        with self.assertRaisesRegex(RuntimeError, r"pending_manual_order_jobs=\[999\]"):
            simulator._validateSimulationCompletion()
        self.assertEqual(simulator.pending_manual_order_jobs, {999})
        simulator.pending_manual_order_jobs = {0}
        simulator.jobs[0].is_canceled = True
        simulator.jobs[0].tasks[0].status = "processing"
        simulator._validateSimulationCompletion()
        self.assertEqual(simulator.collectCompletionDiagnostics(), {
            "incomplete_count": 0, "incomplete_operations": [],
            "pending_manual_order_jobs": [],
        })

    def test_run_mode_reports_all_queue_exhaustion_cases(self):
        for status in ("pending", "scheduled", "processing", "blocked", "pending_approval", "missing_job"):
            with self.subTest(status=status):
                runner = self._runner()
                original_run_scenario = runner._run_scenario
                observed = {}

                def empty_queue(manager, *args, **kwargs):
                    simulator = manager.simulator
                    simulator.event_queue.clear()
                    for job in simulator.jobs:
                        for task in job.tasks:
                            task.status = status if status not in {"pending_approval", "missing_job"} else "completed"
                    if status == "pending_approval":
                        simulator.pending_manual_order_jobs.add(0)
                        for task in simulator.jobs[0].tasks:
                            task.status = "pending"
                    elif status == "missing_job":
                        simulator.pending_manual_order_jobs.add(999)
                    observed.update(simulator.collectCompletionDiagnostics())
                    return original_run_scenario(manager, *args, **kwargs)

                with (
                    patch.object(runner, "_apply_initial_schedule", return_value=([], 0)),
                    patch.object(Simulator, "updateEventQueue"),
                    patch.object(runner, "_run_scenario", side_effect=empty_queue),
                ):
                    result = runner._run_mode(
                        self._config(), "manual", {"initial_scheduling_method": "Greedy"}, "Greedy",
                    )
                self.assertFalse(result["completed"])
                self.assertEqual(result["termination_reason"], "incomplete_queue_exhausted")
                self.assertIn("incomplete_queue_exhausted", result["error"])
                for key, value in observed.items():
                    self.assertEqual(result[key], value)
                if status in {"pending_approval", "missing_job"}:
                    self.assertEqual(result["pending_manual_order_jobs"], [0 if status == "pending_approval" else 999])
                else:
                    self.assertGreater(result["incomplete_count"], 0)
                    self.assertEqual({item["status"] for item in result["incomplete_operations"]}, {status})

    def test_baseline_failure_stops_before_scan_plan_and_anomaly_runs(self):
        for failed_baseline in ("manual", "closed_loop"):
            with self.subTest(failed_baseline=failed_baseline):
                runner = self._runner()
                config = self._config()
                config["test_mode"] = "cached_anomaly_replay"
                results = [self._mode_result(False)]
                if failed_baseline == "closed_loop":
                    results.insert(0, self._mode_result())
                with (
                    patch.object(runner, "_run_mode", side_effect=results) as run_mode,
                    patch.object(runner, "_collect_cached_anomaly_events") as scan,
                    patch.object(runner, "_build_random_event_plan") as plan,
                    patch.object(runner, "_compare") as compare,
                ):
                    result = runner.run(config)
                self.assertFalse(result["success"])
                self.assertIn(f"baseline_{failed_baseline}", result["error"])
                self.assertEqual(result["termination_reason"], "incomplete_queue_exhausted")
                self.assertFalse(result["baseline"][failed_baseline]["completed"])
                self.assertEqual(run_mode.call_count, len(results))
                self.assertNotIn("anomaly_horizon", result)
                self.assertEqual(result["comparison"], {})
                scan.assert_not_called()
                plan.assert_not_called()
                compare.assert_not_called()

    def test_anomaly_failure_keeps_both_diagnostics_and_rejects_comparison(self):
        for manual_ok, closed_ok in ((False, True), (True, False), (False, False)):
            with self.subTest(manual_ok=manual_ok, closed_ok=closed_ok):
                runner = self._runner()
                results = [self._mode_result(), self._mode_result(),
                           self._mode_result(manual_ok), self._mode_result(closed_ok)]
                plan = [{"time": 5, "type": "test_event"}]
                with (
                    patch.object(runner, "_run_mode", side_effect=results),
                    patch.object(runner, "_build_random_event_plan", return_value=plan),
                    patch.object(runner, "_compare") as compare,
                ):
                    result = runner.run(self._config())
                self.assertFalse(result["success"])
                self.assertEqual(result["manual"]["completed"], manual_ok)
                self.assertEqual(result["closed_loop"]["completed"], closed_ok)
                self.assertEqual(result["termination_reason"], "incomplete_queue_exhausted")
                self.assertIn("blocked", result["error"])
                self.assertEqual(result["anomaly_plan"], plan)
                self.assertTrue(result["baseline"]["manual"]["completed"])
                self.assertEqual(result["comparison"], {})
                compare.assert_not_called()

    def test_mk01_single_short_failure_wait_completes_both_modes(self):
        runner = self._runner()
        plan = [{
            "type": "cached_equipment_anomaly", "time": 5.0,
            "process_id": 1, "machine_id": 0,
            "anomaly_type": "short_failure", "duration": 10,
            "disposal_method": "wait",
        }]
        with patch.object(runner, "_build_random_event_plan", return_value=plan):
            result = runner.run(self._config())
        self.assertTrue(result["success"])
        self.assertEqual(result["anomaly_plan"], plan)
        for mode in ("manual", "closed_loop"):
            self.assertTrue(result[mode]["completed"])
            self.assertEqual(result[mode]["finished_jobs"], 10)
            self.assertEqual(result[mode]["total_jobs"], 10)
            self.assertEqual(result[mode]["incomplete_count"], 0)
            self.assertEqual(result[mode]["incomplete_operations"], [])

    def test_aggregate_excludes_explicit_and_legacy_incomplete_pairs(self):
        legacy = self._comparison()
        for mode in ("manual", "closed_loop"):
            for key in ("completed", "termination_reason", "incomplete_count", "incomplete_operations", "pending_manual_order_jobs"):
                legacy[mode].pop(key)
        for mode in ("manual", "closed_loop"):
            for field, value in (
                ("completed", False), ("termination_reason", "max_time_exceeded"),
                ("incomplete_count", 1), ("finished_jobs", 9),
                ("pending_manual_order_jobs", [999]),
            ):
                with self.subTest(mode=mode, field=field):
                    invalid = self._comparison()
                    invalid[mode][field] = value
                    invalid[mode]["makespan"] = 9999
                    failed = aggregate_comparison_results([invalid, {"success": False}])
                    self.assertFalse(failed["success"])
                    for key in ("manual", "closed_loop", "comparison"):
                        self.assertEqual(failed[key], {})
                    partial = aggregate_comparison_results([invalid, legacy])
                    self.assertTrue(partial["success"])
                    self.assertEqual(partial["dataset_count"], 1)
                    self.assertEqual(partial["manual"]["makespan"], 100)
                    self.assertEqual(partial["closed_loop"]["makespan"], 100)

    def test_aggregate_averages_raw_per_instance_rates(self):
        first = self._comparison()
        first["dataset_id"] = "d1"
        first["manual"]["makespan"] = 100
        first["closed_loop"]["makespan"] = 90
        second = self._comparison()
        second["dataset_id"] = "d2"
        second["manual"]["makespan"] = 300
        second["closed_loop"]["makespan"] = 240
        for result in (first, second):
            result["manual"]["energy"] = 200
            result["closed_loop"]["energy"] = 180
            result["manual"]["penalty"] = 50
            result["closed_loop"]["penalty"] = 40
            # The aggregate must derive rates from raw objectives rather than
            # trusting potentially rounded or legacy comparison values.
            result["comparison"] = {
                "makespan_optimization_rate": 999,
                "energy_optimization_rate": 999,
                "penalty_optimization_rate": 999,
            }

        aggregate = aggregate_comparison_results([first, second])

        self.assertEqual(
            aggregate["comparison"]["makespan_optimization_rate"],
            15.0,
        )
        self.assertEqual(
            aggregate["comparison"]["energy_optimization_rate"],
            10.0,
        )
        self.assertEqual(
            aggregate["comparison"]["penalty_optimization_rate"],
            20.0,
        )
        self.assertEqual(
            aggregate["comparison"]["rate_aggregation"],
            "mean_of_per_instance_rates_from_raw_objectives",
        )

    def test_batch_counts_returned_and_raised_failures_and_progress_consistently(self):
        for failure in (
            "returned", "raised", "incomplete", "truncated",
            "missing_mode", "invalid_mode", "non_object",
        ):
            for partial in (False, True):
                with self.subTest(failure=failure, partial=partial):
                    manager = object.__new__(SimulationManager)
                    manager.default_dataset_id = "d1"
                    manager.datasets_by_id = {"d1": {}, "d2": {}}
                    manager.management_efficiency_progress_lock = threading.RLock()
                    manager.management_efficiency_progress = {"active": False}
                    manager.model_test_controller = ModelTestParallelController(max_workers=2)

                    def run(request, progress_callback=None):
                        if partial and request["dataset_id"] == "d1":
                            return self._comparison()
                        if failure == "raised":
                            raise RuntimeError("test failure")
                        if failure == "returned":
                            return {"success": False, "error": "test failure"}
                        if failure == "non_object":
                            return None
                        result = self._comparison()
                        result["closed_loop"]["makespan"] = 9999
                        if failure == "incomplete":
                            result["closed_loop"]["completed"] = False
                        elif failure == "truncated":
                            result["closed_loop"]["termination_reason"] = "max_events_exceeded"
                        elif failure == "missing_mode":
                            result["closed_loop"] = {}
                        else:
                            result["closed_loop"] = ["invalid mode result"]
                        return result

                    manager.management_efficiency_runner = SimpleNamespace(run=run)
                    result = manager.run_management_efficiency_comparison({
                        "dataset_ids": ["d1", "d2"], "scenario": {},
                    })
                    self.assertEqual(result["success"], partial)
                    self.assertEqual(result["partial_failure"], partial)
                    self.assertEqual(result["completed_datasets"], 1 if partial else 0)
                    self.assertEqual(result["failed_datasets"], 1 if partial else 2)
                    self.assertEqual(result["progress"]["completed"], result["completed_datasets"])
                    self.assertEqual(result["progress"]["failed"], result["failed_datasets"])
                    self.assertTrue(all(
                        item["error"] for item in result["progress"]["datasets"]
                        if item["status"] == "failed"
                    ))
                    if partial:
                        self.assertEqual(result["manual"]["makespan"], 100)
                        self.assertEqual(result["closed_loop"]["makespan"], 100)
                        self.assertEqual(result["dataset_count"], 1)
                    else:
                        for key in ("manual", "closed_loop", "comparison"):
                            self.assertEqual(result[key], {})

    def _prepare_manager_for_initial_schedule(self, dataset_id="AMJS.T2.001"):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=10,
            realtime=False,
        )
        source = manager.datasets_by_id[dataset_id]
        manager.selected_source = source
        manager.state.prepare(manager.speed)
        manager.management_initial_schedule_strategy = "merged"
        manager.management_method_options = default_comparison_config()["method_options"]
        simulator = Simulator(
            config_path=DEFAULT_CONFIG_PATH,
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
        manager.simulator = simulator
        manager.state.selected_dataset = {
            "id": source["id"],
            "name": source["name"],
            "label": source["label"],
        }
        manager.state.set_running(simulator)
        return manager

    def test_greedy_initial_schedule_uses_legacy_per_process_apply(self):
        manager = self._prepare_manager_for_initial_schedule()

        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        reoptimization_calls = []
        revision_before = manager.state.plan_revision
        with patch.object(
            manager.simulator,
            "reoptimizeUnfinishedOperations",
            wraps=manager.simulator.reoptimizeUnfinishedOperations,
        ) as reopt_spy:
            process_ids, _ = runner._apply_initial_schedule(
                manager,
                "Greedy",
                42,
                reoptimization_calls,
            )

        self.assertEqual(process_ids, [1, 2, 3, 4])
        self.assertEqual(reopt_spy.call_count, 4)
        self.assertGreater(manager.state.plan_revision, revision_before)
        self.assertTrue(all(
            call.get("legacy_greedy_per_process_apply")
            for call in reoptimization_calls
        ))
        all_tasks = [
            task for job in manager.simulator.jobs if not job.is_canceled for task in job.tasks
        ]
        self.assertTrue(all(
            task.status in {"scheduled", "completed", "blocked"}
            for task in all_tasks
        ))
        self.assertEqual(
            {task.stage_id for task in all_tasks if task.status == "scheduled"},
            {1},
        )

    def test_initial_global_schedule_fills_missing_drl_and_iac_assignments_safely(self):
        for method_name in ("DRL", "IAC"):
            with self.subTest(method=method_name):
                manager = self._prepare_manager_for_initial_schedule()

                # Add one held dynamic order that must remain isolated during initial scheduling
                staged = manager.simulator.stageOrderInsertForManualApproval(
                    current_time=0.0,
                    seed=99,
                    order_source="manual",
                    job_count=1,
                )
                held_job_ids = set(staged["job_ids"])

                runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
                reoptimization_calls = []

                def incomplete_assignments(*args, **kwargs):
                    return {}

                with patch.object(
                    runner,
                    "_compute_initial_process_assignments",
                    side_effect=incomplete_assignments,
                ):
                    runner._apply_initial_schedule(
                        manager,
                        method_name,
                        42,
                        reoptimization_calls,
                    )

                for job in manager.simulator.jobs:
                    if job.job_id in held_job_ids:
                        self.assertIn(job.job_id, manager.simulator.pending_manual_order_jobs)
                        self.assertTrue(
                            any(task.status == "blocked" for task in job.tasks)
                        )
                    else:
                        self.assertTrue(
                            all(
                                task.status == "scheduled"
                                and task.assigned_machine in task.eligible_machines
                                for task in job.tasks
                            )
                        )

    def test_mk08_zero_anomaly_legacy_manual_greedy_completes(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        cfg = default_comparison_config("AMJS.T2.008")
        cfg["seed"] = 42
        cfg["anomaly_seed"] = 42
        cfg["scenario"]["order_anomaly"]["insert_enabled"] = False
        cfg["scenario"]["equipment_anomaly"]["enabled"] = False
        cfg["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }
        manual_methods = {
            field: "Greedy"
            for field in (
                "initial_scheduling_method",
                "manual_job_insertion_method",
                "auto_job_insertion_method",
                "job_cancellation_method",
                "order_cancellation_method",
                "equipment_long_failure_method",
            )
        }
        result = runner._run_mode(
            cfg,
            "manual",
            manual_methods,
            "Greedy",
            include_schedule=False,
        )
        self.assertTrue(result["completed"])
        self.assertEqual(result["termination_reason"], "completed")
        self.assertLess(result["makespan"], 2500.0)


if __name__ == "__main__":
    unittest.main()
