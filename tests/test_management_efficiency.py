import unittest
from unittest.mock import patch
from types import SimpleNamespace
import threading
import time

from simulator.config import DEFAULT_CONFIG_PATH
from simulator.model_test_controller import ModelTestParallelController
from simulator.management_efficiency import (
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
        self.assertEqual(validated["max_simulation_time"], 5000)
        self.assertEqual(
            validated["initial_schedule_strategy"],
            "merged",
        )
        self.assertFalse(
            validated["scenario"]["order_anomaly"]["insert_enabled"]
        )
        self.assertFalse(
            validated["scenario"]["order_anomaly"]["cancel_enabled"]
        )
        self.assertFalse(
            validated["scenario"]["equipment_anomaly"]["enabled"]
        )
        self.assertFalse(
            validated["scenario"]["equipment_anomaly"][
                "use_detection_model_results_for_equipment_anomaly"
            ]
        )
        self.assertFalse(
            validated["scenario"]["material_anomaly"]["enabled"]
        )
        self.assertEqual(
            set(validated["closed_loop"].values()),
            {"Greedy"},
        )
        self.assertEqual(
            validated["closed_loop"][
                "initial_scheduling_method"
            ],
            "Greedy",
        )

    def test_invalid_closed_loop_method_is_rejected(self):
        config = default_comparison_config()
        config["closed_loop"][
            "manual_job_insertion_method"
        ] = "UNKNOWN"

        with self.assertRaises(ValueError):
            validate_comparison_config(config)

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
            ready_time=0,
            due_time=20,
            earliness_cost=1,
            tardiness_cost=2,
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
        self.assertIn("1 0 20 1 2", delivery_text)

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
            def run(self, request):
                nonlocal active, maximum_active
                with lock:
                    active += 1
                    maximum_active = max(maximum_active, active)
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

    def test_runner_uses_greedy_for_manual_mode(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config()
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["order_anomaly"]["cancel_enabled"] = False
        config["scenario"]["equipment_anomaly"]["enabled"] = False
        config["scenario"]["material_anomaly"]["enabled"] = False
        config["closed_loop"] = {
            "manual_job_insertion_method": "Greedy",
            "auto_job_insertion_method": "LNS",
            "job_cancellation_method": "DRL",
            "order_cancellation_method": "IAC",
            "equipment_long_failure_method": "HLS",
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

    def test_hls_and_lns_use_model_test_default_options(self):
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
                config["scenario"]["order_anomaly"][
                    "cancel_enabled"
                ] = False
                config["scenario"]["equipment_anomaly"]["enabled"] = False
                config["scenario"]["material_anomaly"]["enabled"] = False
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
                self.assertEqual(len(merged_calls), 1)
                self.assertEqual(len(initial_calls), 1)
                self.assertEqual(
                    initial_calls[0]["process_ids"],
                    [1, 2, 3, 4],
                )
                self.assertEqual(
                    initial_calls[0]["config"][config_key],
                    60,
                )
                if method == "HLS":
                    self.assertEqual(
                        initial_calls[0]["config"]["max_iter_count"],
                        200,
                    )
                    self.assertEqual(
                        initial_calls[0]["config"]["seed"],
                        2,
                    )
                else:
                    self.assertEqual(
                        initial_calls[0]["config"]["max_iters"],
                        5000,
                    )
                    self.assertEqual(
                        initial_calls[0]["config"]["seed"],
                        42,
                    )


if __name__ == "__main__":
    unittest.main()
