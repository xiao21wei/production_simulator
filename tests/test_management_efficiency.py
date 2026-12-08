import copy
import json
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import threading
import time
from pathlib import Path

from simulator.config import DEFAULT_CONFIG_PATH
from simulator.model_test_controller import ModelTestParallelController
from simulator.management_efficiency import (
    DEFAULT_BRANDIMARTE_INSTANCES,
    ManagementEfficiencyRunner,
    default_comparison_config,
    validate_comparison_config,
)
from simulator.simulator import Simulator
from web_app import SimulationManager


class ManagementEfficiencyTest(unittest.TestCase):
    def test_default_comparison_config_is_valid(self):
        config = default_comparison_config("fjsp.brandimarte.Mk03.m8j15c5")
        validated = validate_comparison_config(config)

        self.assertEqual(validated["seed"], 42)
        self.assertEqual(validated["test_mode"], "event_driven")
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
            240.0,
        )
        self.assertEqual(
            validated["scenario"]["equipment_anomaly"][
                "anomaly_types"
            ],
            ["medium_failure", "long_failure"],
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
        self.assertFalse(
            validated["scenario"]["material_anomaly"]["enabled"]
        )
        self.assertEqual(
            validated["scenario"]["material_anomaly"][
                "replenishment_target_factor"
            ],
            10.0,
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

    def test_initial_strategy_supports_split_and_merged(self):
        config = default_comparison_config()
        config["initial_schedule_strategy"] = "split"

        validated = validate_comparison_config(config)

        self.assertEqual(
            validated["initial_schedule_strategy"],
            "split",
        )

        config["initial_schedule_strategy"] = "merged"
        validated = validate_comparison_config(config)
        self.assertEqual(
            validated["initial_schedule_strategy"],
            "merged",
        )

    def test_merged_greedy_uses_one_combined_initial_schedule(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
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

        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["merged"])
        self.assertEqual(
            calls[0]["process_ids"],
            [1, 2, 3, 4],
        )

    def test_random_plan_inserts_orders_and_schedules_model_checks_only(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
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
            if event_plan is None:
                makespan = 120 if mode == "manual" else 90
            else:
                makespan = 150 if mode == "manual" else 140
            return {
                "mode": mode,
                "makespan": makespan,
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
        self.assertEqual(calls[0]["event_plan"], None)
        self.assertEqual(calls[1]["event_plan"], None)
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
            "fjsp.brandimarte.Mk01.m6j10c3"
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
            self.assertTrue(
                order_events[0]["reoptimization_calls"][0]["merged"]
            )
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
                call.get("merged")
                and call.get("process_ids") == [1, 2, 3, 4]
                for call in equipment_calls
            ))
            for event in timeline:
                for call in event["reoptimization_calls"]:
                    self.assertEqual(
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
            "fjsp.brandimarte.Mk01.m6j10c3"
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
            "fjsp.brandimarte.Mk01.m6j10c3"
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
            item["time_recalculated"]
            and not item["reoptimization_triggered"]
            for item in manual_applications + closed_applications
        ))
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
            "fjsp.brandimarte.Mk01.m6j10c3"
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
            reoptimization_calls.append(
                {
                    "method": method_name,
                    "config": dict(method_config or {}),
                    "process_id": 0,
                    "process_ids": [1, 2, 3, 4],
                    "merged": True,
                    "phase": phase,
                    "objectives": {},
                }
            )
            return {
                "success": True,
                "reschedule_method": method_name,
                **result,
            }

        with (
            patch.object(
                SimulationManager,
                "detection_data_for_process",
                side_effect=(
                    lambda self, *args:
                    FakeDetectionProvider(args[0] if args else 1)
                ),
            ),
            patch.object(
                runner,
                "_apply_merged_schedule",
                side_effect=fake_merged_schedule,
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
        self.assertEqual(len(calls), 8)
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
                "equipment_anomaly",
                "equipment_anomaly",
                "equipment_anomaly",
                "equipment_recovery",
                "equipment_recovery",
                "equipment_recovery",
                "equipment_recovery",
            ],
        )
        self.assertTrue(any(
            call["method"] == "Greedy"
            and call["process_ids"] == [1, 2, 3, 4]
            and call["merged"]
            for call in manual_calls
        ))
        self.assertTrue(any(
            call["method"] == "HLS"
            and call["process_ids"] == [1, 2, 3, 4]
            and call["merged"]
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
            "fjsp.brandimarte.Mk01.m6j10c3"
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
            self.assertTrue(applications[0]["time_recalculated"])

    def test_cached_replay_respects_disabled_equipment_anomalies(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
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
            "fjsp.brandimarte.Mk01.m6j10c3"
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

        def fake_merged_schedule(
            manager,
            method_name,
            seed,
            reoptimization_calls,
            phase,
            method_config=None,
        ):
            hls_calls.append((method_name, phase))
            runner._unblock_all_stages(manager.simulator)
            assignments = (
                manager.simulator._greedyUnfinishedAssignments()
            )
            result = runner._apply_all_process_assignments(
                manager,
                assignments,
                current_time=manager._current_event_timestamp(),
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
                }
            )
            return {
                "success": True,
                "reschedule_method": method_name,
                **result,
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
                "_apply_merged_schedule",
                side_effect=fake_merged_schedule,
            ),
        ):
            result = runner.run(config)

        self.assertEqual(
            result["anomaly_cache_summary"]["alarm_count"],
            4,
        )
        self.assertEqual(hls_calls, [("HLS", "anomaly")])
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

    def test_anomaly_model_candidate_selects_better_estimated_plan(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config(
            "fjsp.brandimarte.Mk01.m6j10c3"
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
        selection = anomaly_calls[0].get("candidate_selection")
        self.assertIsNotNone(selection)
        self.assertEqual(selection["selected"], "model")
        self.assertEqual(
            selection["selection_metric"],
            "configured_model",
        )
        self.assertIsNone(selection["greedy_estimate"])
        self.assertEqual(
            selection["selected_estimate"],
            selection["model_estimate"],
        )
        self.assertTrue(hls_requests)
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
            -5.0,
        )
        self.assertEqual(
            result["comparison"]["makespan_optimization_target"],
            30.0,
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
                config = default_comparison_config()
                config["scenario"]["order_anomaly"][
                    "insert_enabled"
                ] = False
                config["scenario"]["equipment_anomaly"]["enabled"] = False
                config["closed_loop"][
                    "initial_scheduling_method"
                ] = method
                config["initial_schedule_strategy"] = "merged"
                config["method_options"][method][config_key] = 17
                if method == "HLS":
                    config["method_options"][method][
                        "max_iter_count"
                    ] = 321
                else:
                    config["method_options"][method]["max_iters"] = 777

                merged_calls = []

                def fake_merged(
                    manager,
                    method_name,
                    seed,
                    reoptimization_calls,
                    phase,
                    method_config=None,
                ):
                    merged_calls.append(
                        (
                            method_name,
                            seed,
                            phase,
                            dict(method_config or {}),
                        )
                    )
                    reoptimization_calls.append(
                        {
                            "method": method_name,
                            "config": dict(method_config or {}),
                            "process_id": 0,
                            "process_ids": [1, 2, 3, 4],
                            "merged": True,
                            "phase": phase,
                        }
                    )
                    return {"success": True}

                with patch.object(
                    runner,
                    "_apply_merged_schedule",
                    side_effect=fake_merged,
                ):
                    result = runner.run(config)

                initial_calls = [
                    call
                    for call in result["closed_loop"][
                        "reoptimization_calls"
                    ]
                    if call.get("phase") == "initial"
                ]
                self.assertEqual(len(merged_calls), 2)
                self.assertEqual(len(initial_calls), 1)
                self.assertEqual(
                    initial_calls[0]["process_ids"],
                    [1, 2, 3, 4],
                )
                self.assertEqual(
                    initial_calls[0]["config"][config_key],
                    30,
                )
                if method == "HLS":
                    self.assertEqual(
                        initial_calls[0]["config"]["max_iter_count"],
                        321,
                    )
                    self.assertEqual(
                        initial_calls[0]["config"]["seed"],
                        2,
                    )
                else:
                    self.assertEqual(
                        initial_calls[0]["config"]["max_iters"],
                        777,
                    )
                    self.assertEqual(
                        initial_calls[0]["config"]["seed"],
                        42,
                    )


if __name__ == "__main__":
    unittest.main()
