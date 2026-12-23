import tempfile
import threading
import time
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import web_app
from simulator import management_efficiency
from simulator import management_efficiency_feat_1c66547
from simulator.config import DEFAULT_CONFIG_PATH, load_simulator_config


class ManagementEfficiencyFeatCompatibilityTest(unittest.TestCase):
    def test_web_management_runner_is_isolated_feat_snapshot(self):
        expected_iterations = load_simulator_config(
            DEFAULT_CONFIG_PATH
        )["management_efficiency"]["hls_max_iterations"]
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = web_app.SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=10,
                realtime=False,
                log_dir=temp_dir,
            )

        self.assertEqual(
            manager.management_efficiency_profile,
            "feat_1c66547",
        )
        self.assertIs(
            type(manager.management_efficiency_runner),
            management_efficiency_feat_1c66547.ManagementEfficiencyRunner,
        )
        self.assertIsNot(
            type(manager.management_efficiency_runner),
            management_efficiency.ManagementEfficiencyRunner,
        )
        self.assertEqual(
            manager.management_efficiency_controller.profile().parallel_workers,
            5,
        )
        self.assertEqual(
            manager.management_hls_iterations,
            expected_iterations,
        )
        self.assertEqual(
            manager.management_efficiency_runner.hls_iterations,
            expected_iterations,
        )
        self.assertEqual(
            manager.management_efficiency_config()["method_options"]["HLS"][
                "max_iter_count"
            ],
            expected_iterations,
        )
        self.assertLessEqual(
            manager.model_test_controller.profile().parallel_workers,
            8,
        )

    def test_management_controller_runs_five_jobs_concurrently(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = web_app.SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=10,
                realtime=False,
                log_dir=temp_dir,
            )

        lock = threading.Lock()
        active = 0
        maximum_active = 0

        def runner(job):
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return {"success": True, "value": job["value"]}

        results, execution = manager.management_efficiency_controller.run(
            [
                {"dataset_id": f"d{index}", "value": index}
                for index in range(5)
            ],
            runner,
        )
        manager.model_test_controller.close()
        manager.management_efficiency_controller.close()

        self.assertEqual(len(results), 5)
        self.assertEqual(execution["parallel_workers"], 5)
        self.assertEqual(maximum_active, 5)

    def test_management_interface_reports_five_parallel_workers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = web_app.SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=10,
                realtime=False,
                log_dir=temp_dir,
            )

        dataset_ids = [f"d{index}" for index in range(5)]
        manager.datasets_by_id = {
            dataset_id: {}
            for dataset_id in dataset_ids
        }
        manager.default_dataset_id = dataset_ids[0]
        lock = threading.Lock()
        active = 0
        maximum_active = 0

        def run(request, progress_callback=None):
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            mode = {
                "completed": True,
                "termination_reason": "completed",
                "incomplete_count": 0,
                "finished_jobs": 1,
                "total_jobs": 1,
                "canceled_jobs": 0,
                "makespan": 10.0,
                "energy": 20.0,
                "penalty": 30.0,
                "reoptimization_count": 1,
                "runtime_seconds": 0.05,
                "schedule": [],
            }
            return {
                "success": True,
                "dataset_id": request["dataset_id"],
                "manual": dict(mode),
                "closed_loop": dict(mode),
                "comparison": {},
            }

        manager.management_efficiency_runner = SimpleNamespace(run=run)
        result = manager.run_management_efficiency_comparison(
            {
                "dataset_ids": dataset_ids,
                "scenario": {},
                "closed_loop": {},
            }
        )
        manager.model_test_controller.close()
        manager.management_efficiency_controller.close()

        self.assertEqual(result["parallel_workers"], 5)
        self.assertEqual(result["completed_datasets"], 5)
        self.assertEqual(maximum_active, 5)

    def test_feat_hls_parameters_are_frozen(self):
        hls = management_efficiency_feat_1c66547.default_comparison_config()[
            "method_options"
        ]["HLS"]

        self.assertEqual(
            hls,
            {
                "seed": 42,
                "total_time_seconds": 5,
                "search_mode": 0.75,
                "random_strategy": 0.3,
                "max_repeat_count": 100000,
                "max_iter_count": 1000,
                "population_size": 96,
                "tabu_length": 60,
                "deterministic_mode": True,
            },
        )

    def test_management_hls_fixed_seed_and_iterations_cannot_be_overridden(self):
        config = management_efficiency_feat_1c66547.default_comparison_config(
            "AMJS.T2.001"
        )
        config["method_options"]["HLS"].update(
            {
                "seed": 7,
                "max_iter_count": 5,
                "deterministic_mode": False,
            }
        )

        validated = management_efficiency_feat_1c66547.validate_comparison_config(
            config
        )

        hls = validated["method_options"]["HLS"]
        self.assertEqual(hls["seed"], 42)
        self.assertEqual(hls["max_iter_count"], 1000)
        self.assertTrue(hls["deterministic_mode"])

    def test_management_hls_iterations_are_loaded_from_simulator_config(self):
        source = json.loads(
            Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8")
        )
        source_root = Path(DEFAULT_CONFIG_PATH).resolve().parent
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            source["paths"]["dataset_root"] = str(
                source_root / source["paths"]["dataset_root"]
            )
            source["paths"]["log_dir"] = str(temp_root / "log")
            source["paths"]["input_file"] = str(
                source_root / source["paths"]["input_file"]
            )
            source["paths"]["additional_file"] = str(
                source_root / source["paths"]["additional_file"]
            )
            source["management_efficiency"]["hls_max_iterations"] = 321
            config_path = temp_root / "simulator_config.json"
            config_path.write_text(
                json.dumps(source, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            manager = web_app.SimulationManager(
                config_path=config_path,
                speed=10,
                realtime=False,
            )
            try:
                self.assertEqual(manager.management_hls_iterations, 321)
                self.assertEqual(
                    manager.management_efficiency_runner.hls_iterations,
                    321,
                )
                self.assertEqual(
                    manager.management_efficiency_config()["method_options"][
                        "HLS"
                    ]["max_iter_count"],
                    321,
                )
            finally:
                manager.model_test_controller.close()
                manager.management_efficiency_controller.close()

    def test_detection_timeout_is_recorded_without_failing_instance(self):
        provider = SimpleNamespace(
            base_url="http://detection.test:8079",
            timeout=10,
            predict=Mock(side_effect=TimeoutError("timed out")),
        )
        simulator = SimpleNamespace(
            curr_time=5,
            process_definitions=[
                {
                    "id": 3,
                    "machine_offset": 0,
                    "machine_count": 2,
                }
            ],
            machines=[
                SimpleNamespace(
                    anomaly_type=None,
                    machine_status="idle",
                )
                for _ in range(2)
            ],
            manual_control_workflow=Mock(),
        )
        manager = SimpleNamespace(
            simulator=simulator,
            detection_data_for_process=Mock(return_value=provider),
        )
        state = {
            "equipment_model_checks": [],
            "equipment_model_failures": [],
        }
        runner = management_efficiency_feat_1c66547.ManagementEfficiencyRunner(
            DEFAULT_CONFIG_PATH
        )

        runner._inject_event(
            manager,
            management_efficiency_feat_1c66547.default_comparison_config(),
            state,
            [],
            {
                "type": "equipment_detection",
                "process_id": 3,
            },
        )

        self.assertEqual(len(state["equipment_model_failures"]), 1)
        self.assertEqual(
            state["equipment_model_failures"][0]["fallback"],
            "skip_detection_event",
        )
        self.assertEqual(provider.timeout, 10)

    def test_detection_requests_are_serialized_per_service(self):
        active = 0
        maximum_active = 0
        request_timeouts = []
        lock = threading.Lock()

        def predict(detection_time, machine_count):
            nonlocal active, maximum_active
            with lock:
                active += 1
                maximum_active = max(maximum_active, active)
                request_timeouts.append(provider.timeout)
            time.sleep(0.02)
            with lock:
                active -= 1
            return {"predictions": []}

        provider = SimpleNamespace(
            base_url="http://detection.test:8079",
            timeout=10,
            predict=predict,
        )
        manager = SimpleNamespace(
            detection_data_for_process=Mock(return_value=provider),
        )
        runner = management_efficiency_feat_1c66547.ManagementEfficiencyRunner(
            DEFAULT_CONFIG_PATH
        )

        threads = [
            threading.Thread(
                target=runner._detection_prediction,
                args=(manager, 3, 5, 2),
            )
            for _ in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)

        self.assertEqual(maximum_active, 1)
        self.assertEqual(request_timeouts, [30.0] * 4)
        self.assertEqual(provider.timeout, 10)

    def test_realtime_and_model_test_imports_remain_on_master(self):
        self.assertEqual(
            web_app.run_drl_reoptimization.__module__,
            "simulator.reoptimization",
        )
        self.assertEqual(
            web_app.run_hls_reoptimization.__module__,
            "simulator.reoptimization",
        )
        self.assertEqual(
            web_app.run_test_lns_model.__module__,
            "simulator.reoptimization",
        )
        self.assertEqual(
            management_efficiency.ManagementEfficiencyRunner.__module__,
            "simulator.management_efficiency",
        )


if __name__ == "__main__":
    unittest.main()
