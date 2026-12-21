import os
import threading
import time
import unittest
from unittest.mock import patch

from simulator.model_test_controller import (
    ModelTestParallelController,
    detect_resource_profile,
)
from web_app import SimulationManager


class ModelTestParallelControllerTest(unittest.TestCase):
    def test_resource_profile_is_bounded_by_cpu_and_memory(self):
        with (
            patch(
                "simulator.model_test_controller._available_cpu_count",
                return_value=16,
            ),
            patch(
                "simulator.model_test_controller._available_memory_gb",
                return_value=20.0,
            ),
            patch(
                "simulator.model_test_controller._gpu_count",
                return_value=2,
            ),
            patch.dict(
                os.environ,
                {
                    "MODEL_TEST_CPU_PER_RUN": "4",
                    "MODEL_TEST_MEMORY_PER_RUN_GB": "2",
                },
                clear=True,
            ),
        ):
            profile = detect_resource_profile()

        self.assertEqual(profile.cpu_count, 16)
        self.assertEqual(profile.available_memory_gb, 20.0)
        self.assertEqual(profile.gpu_count, 2)
        self.assertEqual(profile.parallel_workers, 3)
        self.assertEqual(profile.parallelism_source, "detected")

    def test_environment_can_cap_parallel_workers(self):
        with (
            patch(
                "simulator.model_test_controller._available_cpu_count",
                return_value=64,
            ),
            patch(
                "simulator.model_test_controller._available_memory_gb",
                return_value=128.0,
            ),
            patch(
                "simulator.model_test_controller._gpu_count",
                return_value=0,
            ),
            patch.dict(
                os.environ,
                {"MODEL_TEST_MAX_PARALLEL": "12"},
                clear=True,
            ),
        ):
            profile = detect_resource_profile()

        self.assertEqual(profile.parallel_workers, 8)
        self.assertEqual(profile.parallelism_source, "environment")

    def test_jobs_run_concurrently_and_keep_submission_order(self):
        controller = ModelTestParallelController(max_workers=3)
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

        with (
            patch(
                "simulator.model_test_controller._available_cpu_count",
                return_value=16,
            ),
            patch(
                "simulator.model_test_controller._available_memory_gb",
                return_value=32.0,
            ),
            patch(
                "simulator.model_test_controller._gpu_count",
                return_value=0,
            ),
            patch.dict(
                os.environ,
                {
                    "MODEL_TEST_CPU_PER_RUN": "4",
                    "MODEL_TEST_MEMORY_PER_RUN_GB": "2",
                },
                clear=True,
            ),
        ):
            results, execution = controller.run(
                [
                    {"dataset_id": "d1", "method": "m1", "value": 1},
                    {"dataset_id": "d2", "method": "m2", "value": 2},
                    {"dataset_id": "d3", "method": "m3", "value": 3},
                    {"dataset_id": "d4", "method": "m4", "value": 4},
                ],
                runner,
            )

        self.assertGreaterEqual(maximum_active, 2)
        self.assertLessEqual(maximum_active, 3)
        self.assertEqual(
            [result["value"] for result in results],
            [1, 2, 3, 4],
        )
        self.assertEqual(execution["requested_jobs"], 4)
        self.assertEqual(execution["completed_jobs"], 4)
        self.assertEqual(execution["failed_jobs"], 0)

    def test_explicit_higher_limit_is_isolated_from_model_test_default(self):
        controller = ModelTestParallelController(
            max_workers=5,
            max_parallel_limit=5,
        )

        self.assertEqual(controller.profile().parallel_workers, 5)
        self.assertEqual(
            ModelTestParallelController().profile().parallel_workers,
            detect_resource_profile().parallel_workers,
        )
        controller.close()

    def test_manager_batch_returns_tasks_and_execution_metadata(self):
        manager = object.__new__(SimulationManager)
        manager.model_test_controller = ModelTestParallelController(
            max_workers=2
        )
        manager._run_model_test_batch_task = (
            lambda suite, task: {
                "success": True,
                "suite": suite,
                "dataset_id": task["dataset_id"],
                "method": task["method"],
                "result": {"objectives": {"makespan": 10}},
            }
        )

        with (
            patch(
                "simulator.model_test_controller._available_cpu_count",
                return_value=16,
            ),
            patch(
                "simulator.model_test_controller._available_memory_gb",
                return_value=32.0,
            ),
            patch(
                "simulator.model_test_controller._gpu_count",
                return_value=0,
            ),
            patch.dict(
                os.environ,
                {
                    "MODEL_TEST_CPU_PER_RUN": "4",
                    "MODEL_TEST_MEMORY_PER_RUN_GB": "2",
                },
                clear=True,
            ),
        ):
            response = manager.run_model_test_batch(
                "hls",
                [
                    {"dataset_id": "d1", "method": "hls", "options": {}},
                    {
                        "dataset_id": "d2",
                        "method": "nsga2",
                        "options": {},
                    },
                ],
            )

        self.assertTrue(response["success"])
        self.assertEqual(response["parallel_workers"], 2)
        self.assertEqual(response["completed_jobs"], 2)
        self.assertEqual(
            [item["dataset_id"] for item in response["results"]],
            ["d1", "d2"],
        )


if __name__ == "__main__":
    unittest.main()
