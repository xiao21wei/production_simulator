import json
import tempfile
import unittest
from pathlib import Path

from simulator.config import DEFAULT_CONFIG_PATH, load_simulator_config


class SimulatorConfigTest(unittest.TestCase):
    def test_default_config_contains_scheduling_environment(self):
        config = load_simulator_config()

        self.assertEqual(
            Path(DEFAULT_CONFIG_PATH).resolve(),
            Path("simulator_config.json").resolve(),
        )
        self.assertEqual(config["time"]["speed"], 10.0)
        self.assertTrue(
            config["anomaly_handling"]["enabled"]
        )
        self.assertEqual(
            config["management_efficiency"]["hls_max_iterations"],
            1000,
        )
        self.assertEqual(
            config["anomaly_handling"][
                "long_failure_reoptimization_method"
            ],
            "Greedy",
        )
        self.assertEqual(
            config["rescheduling"],
            {
                "manual_job_insertion_method": "Greedy",
                "auto_job_insertion_method": "Greedy",
                "job_cancellation_method": "Greedy",
                "order_cancellation_method": "Greedy",
            },
        )
        self.assertEqual(
            config["drl_lns"]["num_samples"],
            1,
        )
        self.assertEqual(
            config["drl_lns"]["timeout"],
            60,
        )
        self.assertFalse(
            config["model_test"]["reuse_latest_results"]
        )
        self.assertNotIn(
            "time_limit_sec",
            config["drl_lns"]["lns_options"],
        )
        self.assertFalse(
            config["drl_lns"]["lns_options"]["use_drl_accept"]
        )
        self.assertEqual(
            config["drl_lns"]["lns_options"]["accept_mode"],
            "scalarized",
        )
        self.assertEqual(
            config["drl_lns"]["lns_options"]["weights"]["makespan"],
            100.0,
        )
        self.assertEqual(config["visualization"]["speed"], 2.0)
        self.assertEqual(
            config["visualization"]["display_percent"], 100
        )
        self.assertEqual(config["visualization"]["host"], "0.0.0.0")
        self.assertNotIn("public_host", config["visualization"])
        self.assertEqual(config["visualization"]["port"], 8000)
        self.assertEqual(
            config["detection_data"]["base_url"],
            "http://127.0.0.1:8076",
        )
        self.assertTrue(
            config["detection_data"][
                "use_model_results_for_equipment_anomaly"
            ]
        )
        self.assertEqual(
            config["detection_data"]["process_base_urls"],
            {
                "1": "http://127.0.0.1:8076",
                "2": "http://127.0.0.1:8078",
                "3": "http://127.0.0.1:8079",
                "4": "http://127.0.0.1:8080",
            },
        )
        self.assertEqual(
            config["detection_data"]["process_protocols"],
            {
                "1": "mfddt",
                "2": "mfddt",
                "3": "mfddt",
                "4": "mfddt",
            },
        )
        self.assertTrue(config["knowledge_graph"]["enabled"])
        self.assertEqual(
            config["knowledge_graph"]["base_url"],
            "http://127.0.0.1:8081",
        )
        self.assertEqual(
            config["detection_data"]["history_points"],
            60,
        )
        self.assertEqual(
            config["detection_data"]["poll_interval_ms"],
            1000,
        )
        self.assertEqual(
            config["detection_data"]["prediction_interval"],
            5,
        )
        self.assertIn("dataset_root", config["paths"])
        self.assertIn("input_file", config["paths"])
        self.assertIn("additional_file", config["paths"])
        self.assertTrue(config["paths"]["input_file"].startswith("datasets/raw/"))
        self.assertTrue(config["paths"]["additional_file"].startswith("datasets/add/"))
        self.assertIn("schedule_file", config["paths"])
        self.assertIn("gantt_file", config["paths"])
        self.assertIn("seed", config["simulation"])
        self.assertEqual(
            config["simulation"]["process_stage_batch_window"],
            10.0,
        )
        self.assertEqual(
            config["simulation"][
                "material_replenishment_lead_time"
            ],
            20.0,
        )
        self.assertEqual(
            config["simulation"][
                "material_replenishment_target_factor"
            ],
            3.0,
        )
        self.assertNotIn("model", config)

    def test_custom_config_path_is_loaded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "custom.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["time"]["speed"] = 25
            custom_path.write_text(
                json.dumps(config, ensure_ascii=False),
                encoding="utf-8",
            )

            loaded = load_simulator_config(custom_path)

        self.assertEqual(loaded["time"]["speed"], 25)

    def test_invalid_speed_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["time"]["speed"] = 0
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_detection_history_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-detection.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["detection_data"]["history_points"] = 301
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_detection_prediction_interval_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-prediction.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["detection_data"]["prediction_interval"] = 0
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_detection_anomaly_usage_flag_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-detection-flag.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["detection_data"][
                "use_model_results_for_equipment_anomaly"
            ] = "false"
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_anomaly_handling_flag_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-anomaly.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["anomaly_handling"]["enabled"] = "false"
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_long_failure_reoptimization_method_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = (
                Path(temp_dir) / "invalid-long-failure-method.json"
            )
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["anomaly_handling"][
                "long_failure_reoptimization_method"
            ] = "UNKNOWN"
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_all_supported_long_failure_methods_are_accepted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "long-failure-method.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            for method in ("DRL", "LNS", "HLS", "IAC", "Greedy"):
                config["anomaly_handling"][
                    "long_failure_reoptimization_method"
                ] = method
                custom_path.write_text(json.dumps(config), encoding="utf-8")
                self.assertEqual(
                    load_simulator_config(custom_path)["anomaly_handling"][
                        "long_failure_reoptimization_method"
                    ],
                    method,
                )

    def test_invalid_rescheduling_method_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-rescheduling.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["rescheduling"][
                "manual_job_insertion_method"
            ] = "UNKNOWN"
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_all_supported_rescheduling_methods_are_accepted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "rescheduling-methods.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            for method in ("DRL", "LNS", "HLS", "IAC", "Greedy"):
                config["rescheduling"] = {
                    key: method
                    for key in config["rescheduling"]
                }
                custom_path.write_text(json.dumps(config), encoding="utf-8")
                loaded = load_simulator_config(custom_path)
                self.assertEqual(
                    set(loaded["rescheduling"].values()),
                    {method},
                )

    def test_invalid_process_stage_batch_window_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-batch-window.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["simulation"]["process_stage_batch_window"] = -1
            custom_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_material_replenishment_lead_time_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-material-time.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["simulation"][
                "material_replenishment_lead_time"
            ] = -1
            custom_path.write_text(
                json.dumps(config),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_material_replenishment_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-material-target.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["simulation"][
                "material_replenishment_target_factor"
            ] = 0.9
            custom_path.write_text(
                json.dumps(config),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)

    def test_invalid_drl_lns_num_samples_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_path = Path(temp_dir) / "invalid-drl-lns.json"
            config = json.loads(Path(DEFAULT_CONFIG_PATH).read_text("utf-8"))
            config["drl_lns"]["num_samples"] = 0
            custom_path.write_text(
                json.dumps(config),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_simulator_config(custom_path)


if __name__ == "__main__":
    unittest.main()
