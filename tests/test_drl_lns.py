import csv
import json
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from simulator.drl_lns import (
    DEFAULT_DATASET_ROOT,
    DRLLNSError,
    solve_drl_lns,
)


INSTANCE_NAME = "AMJS.T2.003.fjs"


class DRLLNSSolverTest(unittest.TestCase):
    def test_solver_merges_delivery_cost_and_returns_schedule(self):
        captured = {}

        def fake_run(command, **kwargs):
            captured["command"] = command
            captured["options"] = kwargs
            raw_dir = Path(command[command.index("--raw_dir") + 1])
            add_dir = Path(command[command.index("--add_dir") + 1])
            output_dir = Path(command[command.index("--output_dir") + 1])
            config_path = Path(command[command.index("--config") + 1])
            captured["add_text"] = (
                add_dir / INSTANCE_NAME
            ).read_text(encoding="utf-8")
            captured["runner_config"] = json.loads(
                config_path.read_text(encoding="utf-8")
            )
            self.assertTrue((raw_dir / INSTANCE_NAME).is_file())

            solution_dir = output_dir / "solution"
            solution_dir.mkdir(parents=True)
            (solution_dir / "AMJS.T2.003_lns.txt").write_text(
                "2\n"
                "2 0 0 0 1\n"
                "0\n"
                "SEQUENCE\n"
                "0 1\n",
                encoding="utf-8",
            )
            (solution_dir / "AMJS.T2.003_lns_schedule.json").write_text(
                json.dumps(
                    {
                        "objectives": {
                            "makespan": 120,
                            "energy": 200,
                            "penalty": 30,
                        },
                        "schedule": [
                            {
                                "job_id": 0,
                                "operation_index": 0,
                                "operation_id": 0,
                                "machine_id": 0,
                                "start_time": 0,
                                "end_time": 10,
                                "processing_time": 10,
                            },
                            {
                                "job_id": 0,
                                "operation_index": 1,
                                "operation_id": 1,
                                "machine_id": 0,
                                "start_time": 10,
                                "end_time": 25,
                                "processing_time": 15,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            csv_path = output_dir / "ml_lns_test.csv"
            row = {
                "num_jobs": 15,
                "num_mas": 8,
                "lns_mk": 120,
                "lns_ene": 200,
                "lns_pen": 30,
                "init_mk": 130,
                "init_ene": 210,
                "init_pen": 35,
                "fifo_mk": 140,
                "fifo_ene": 220,
                "fifo_pen": 40,
                "total_time_sec": 1.5,
                "lns_time_sec": 0.5,
                "lns_iters": 2,
                "lns_improvements": 1,
                "hv_final": 1.2345,
            }
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            return SimpleNamespace(
                returncode=0,
                stdout="",
                stderr="",
            )

        with (
            patch(
                "simulator.drl_lns.resolve_python_executable",
                return_value="/fake/python",
            ),
            patch("simulator.drl_lns.subprocess.run", side_effect=fake_run),
        ):
            result = solve_drl_lns(
                DEFAULT_DATASET_ROOT / "raw" / INSTANCE_NAME,
                config_path="DRL-LNS-code/config_lns_benchmark.json",
                num_samples=1,
                seed=7,
                lns_options={
                    "max_iters": 2,
                    "weights": [1, 2, 3],
                },
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["method"], "DRL-LNS")
        self.assertEqual(result["seed"], 7)
        self.assertEqual(result["objectives"]["makespan"], 120)
        self.assertEqual(result["delivery_cost"], 30)
        self.assertEqual(result["hypervolume"], 1.2345)
        self.assertTrue(result["delivery_cost_used"])
        self.assertEqual(
            result["schedule"],
            [
                {
                    "job_id": 0,
                    "operation_index": 0,
                    "operation_id": 0,
                    "machine_id": 0,
                    "start_time": 0,
                    "end_time": 10,
                    "processing_time": 10,
                },
                {
                    "job_id": 0,
                    "operation_index": 1,
                    "operation_id": 1,
                    "machine_id": 0,
                    "start_time": 10,
                    "end_time": 25,
                    "processing_time": 15,
                },
            ],
        )
        self.assertEqual(
            captured["runner_config"]["lns_paras"]["weights"],
            {"makespan": 1.0, "energy": 2.0, "penalty": 3.0},
        )
        self.assertEqual(
            captured["runner_config"]["num_sample"],
            1,
        )
        self.assertEqual(
            captured["runner_config"]["total_time_limit_sec"],
            60,
        )
        self.assertEqual(
            captured["runner_config"]["lns_paras"]["time_limit_sec"],
            0,
        )
        self.assertEqual(
            captured["options"]["env"]["PYTHONHASHSEED"],
            "7",
        )
        self.assertEqual(
            len(captured["add_text"].splitlines()),
            46,
        )
        self.assertIn(
            "2\t18\t631\t4\t3",
            captured["add_text"],
        )

    def test_process_timeout_returns_persisted_incumbent(self):
        captured = {}

        def fake_timeout_run(command, **kwargs):
            captured["timeout"] = kwargs["timeout"]
            output_dir = Path(command[command.index("--output_dir") + 1])
            solution_dir = output_dir / "solution"
            solution_dir.mkdir(parents=True)
            (solution_dir / "AMJS.T2.003_lns.txt").write_text(
                "2\n"
                "2 0 0 0 1\n"
                "0\n"
                "SEQUENCE\n"
                "0 1\n",
                encoding="utf-8",
            )
            (solution_dir / "AMJS.T2.003_lns_schedule.json").write_text(
                json.dumps(
                    {
                        "objectives": {
                            "makespan": 118,
                            "energy": 190,
                            "penalty": 25,
                        },
                        "time_limit_reached": True,
                        "lns_iterations": 37,
                        "lns_improvements": 4,
                        "schedule": [
                            {
                                "job_id": 0,
                                "operation_index": 0,
                                "operation_id": 0,
                                "machine_id": 0,
                                "start_time": 0,
                                "end_time": 10,
                                "processing_time": 10,
                            },
                            {
                                "job_id": 0,
                                "operation_index": 1,
                                "operation_id": 1,
                                "machine_id": 0,
                                "start_time": 10,
                                "end_time": 25,
                                "processing_time": 15,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])

        with (
            patch(
                "simulator.drl_lns.resolve_python_executable",
                return_value="/fake/python",
            ),
            patch(
                "simulator.drl_lns.subprocess.run",
                side_effect=fake_timeout_run,
            ),
        ):
            result = solve_drl_lns(
                DEFAULT_DATASET_ROOT / "raw" / INSTANCE_NAME,
                config_path="DRL-LNS-code/config_lns_benchmark.json",
                num_samples=1,
                seed=7,
                timeout=60,
            )

        self.assertTrue(result["success"])
        self.assertTrue(result["time_limit_reached"])
        self.assertEqual(result["objectives"]["makespan"], 118)
        self.assertEqual(result["lns_iterations"], 37)
        self.assertEqual(captured["timeout"], 70)

    def test_first_feasible_overrun_disables_process_timeout(self):
        captured = {}

        def fake_timeout_run(command, **kwargs):
            captured["timeout"] = kwargs["timeout"]
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])

        with (
            patch(
                "simulator.drl_lns.resolve_python_executable",
                return_value="/fake/python",
            ),
            patch(
                "simulator.drl_lns.subprocess.run",
                side_effect=fake_timeout_run,
            ),
            self.assertRaises(DRLLNSError),
        ):
            solve_drl_lns(
                DEFAULT_DATASET_ROOT / "raw" / INSTANCE_NAME,
                config_path="DRL-LNS-code/config_lns_benchmark.json",
                num_samples=1,
                seed=7,
                timeout=60,
                allow_first_feasible_overrun=True,
            )

        self.assertIsNone(captured["timeout"])

    def test_unknown_lns_option_is_rejected(self):
        with self.assertRaises(ValueError):
            solve_drl_lns(
                DEFAULT_DATASET_ROOT / "raw" / INSTANCE_NAME,
                lns_options={"unsupported": 1},
            )

if __name__ == "__main__":
    unittest.main()
