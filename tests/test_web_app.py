import csv
import json
import re
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from simulator.anomaly import (
    MACHINE_ANOMALY_DEFAULT_DURATIONS,
    MachineAnomalyType,
)
from simulator.construction import (
    CONSTRUCTION_METHODS,
    DEFAULT_EXECUTABLE,
    construct_schedule,
)
from simulator.event import MachineRecoveryEvent, OperationStartEvent
from simulator.config import DEFAULT_CONFIG_PATH
from simulator.model_test_controller import ModelTestParallelController
from simulator.reoptimization import (
    _lns_model_test_options,
    build_transport_aware_gantt,
    compute_hypervolume,
    ensure_hypervolume,
)
from simulator.simulator import Simulator
from system.schedule import PlannedOperation
from web_app import (
    DashboardState,
    HLS_MODEL_TEST_FIXED_SEED,
    LNS_MODEL_TEST_FIXED_SEED,
    SimulationManager,
    LOCAL_INFERENCE_SPECS,
    MODEL_TEST_LNS_METHOD_SOURCES,
    annotate_local_model_method_years,
    create_dashboard_server,
    local_model_method_display_name,
    resolve_dashboard_host,
    run_local_inference_case,
    run_local_inference_suite,
    serialize_event,
    serialize_plan,
)


class WebAppTest(unittest.TestCase):
    def test_hls_batch_forces_one_seed_for_every_comparison_method(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=5,
                realtime=False,
                log_dir=temp_dir,
            )
            calls = []

            def fake_hls_test(**kwargs):
                calls.append(kwargs)
                return {
                    "success": True,
                    "dataset_id": kwargs["dataset_id"],
                    "method": kwargs["method"],
                    "result": {"objectives": {"makespan": 100}},
                }

            manager.test_hls_model = fake_hls_test
            manager._persist_model_test_batch = (
                lambda *args, **kwargs: None
            )
            manager.model_test_controller = ModelTestParallelController(
                max_workers=2
            )
            response = manager.run_model_test_batch(
                "hls",
                [
                    {
                        "dataset_id": manager.default_dataset_id,
                        "method": "hls",
                        "options": {
                            "seed": 7,
                            "total_time_seconds": 1,
                        },
                    },
                    {
                        "dataset_id": manager.default_dataset_id,
                        "method": "nsga2",
                        "options": {
                            "seed": 42,
                            "total_time_seconds": 1,
                        },
                    },
                    {
                        "dataset_id": manager.default_dataset_id,
                        "method": "DRL",
                        "options": {
                            "seed": 99,
                            "total_time_seconds": 1,
                        },
                    },
                ],
            )

        self.assertTrue(response["success"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            {call["seed"] for call in calls},
            {HLS_MODEL_TEST_FIXED_SEED},
        )

    def test_lns_suite_waits_beyond_budget_for_first_feasible_result(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        calls = {}

        def fake_result(name):
            def run(**kwargs):
                key = (
                    kwargs.get("method", name)
                    if name == "nsga"
                    else name
                )
                calls[key] = kwargs
                return {"success": True}

            return run

        with (
            patch.object(
                manager,
                "test_lns_model",
                side_effect=fake_result("lns"),
            ),
            patch.object(
                manager,
                "test_nco_model",
                side_effect=fake_result("nco"),
            ),
            patch.object(
                manager,
                "test_nsga_model",
                side_effect=fake_result("nsga"),
            ),
        ):
            for method in ("lns", "nco", "nsga2", "nsga3"):
                with self.subTest(method=method):
                    manager.test_lns_suite_model(
                        dataset_id=manager.default_dataset_id,
                        method=method,
                        timeout=120,
                    )

        for name in ("lns", "nco", "nsga2", "nsga3"):
            self.assertIs(
                calls[name]["allow_first_feasible_overrun"],
                True,
            )
            expected = MODEL_TEST_LNS_METHOD_SOURCES[name]
            for key, value in expected.items():
                self.assertEqual(calls[name][key], value)
        self.assertEqual(calls["lns"]["max_iters"], 4)
        self.assertEqual(calls["nco"]["num_candidates"], 50)
        self.assertEqual(calls["nsga2"]["time_limit_sec"], 0)
        self.assertEqual(calls["nsga2"]["max_iters"], 4)
        self.assertEqual(calls["nsga3"]["time_limit_sec"], 0)
        self.assertEqual(calls["nsga3"]["max_iters"], 4)
        with self.assertRaises(ValueError):
            manager.test_lns_suite_model(
                dataset_id=manager.default_dataset_id,
                method="drl",
                timeout=120,
            )

    def test_lns_model_test_defaults_follow_drl_lns_config(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        options = _lns_model_test_options(
            manager,
            {},
        )

        self.assertEqual(options["num_samples"], 20)
        self.assertEqual(options["seed"], 42)
        self.assertTrue(options["allow_cross_scale"])
        self.assertNotIn("portfolio_seeds", options)
        self.assertNotIn("timeout", options)
        self.assertEqual(
            options["lns_options"]["selection_mode"],
            "hypervolume",
        )
        self.assertEqual(
            options["lns_options"]["accept_mode"],
            "hypervolume",
        )
        self.assertEqual(
            options["lns_options"]["weights"],
            {
                "makespan": 1.0,
                "energy": 2.0,
                "penalty": 1.0,
            },
        )
        self.assertTrue(options["lns_options"]["polish"])

        overridden = _lns_model_test_options(
            manager,
            {
                "timeout": 17.5,
                "max_iters": 25,
            },
        )
        self.assertEqual(overridden["timeout"], 17.5)
        self.assertEqual(overridden["lns_options"]["max_iters"], 25)

    def test_local_model_comparison_years_are_display_only(self):
        self.assertEqual(
            local_model_method_display_name("ConvTimeNet"),
            "ConvTimeNet（2025）",
        )
        self.assertEqual(
            local_model_method_display_name("HDTCNet"),
            "HDTCNet（2025）",
        )
        self.assertEqual(
            local_model_method_display_name("ConvTimeNet (2025)"),
            "ConvTimeNet（2025）",
        )
        self.assertEqual(
            local_model_method_display_name("TabM"),
            "TabM（2025）",
        )
        self.assertEqual(
            local_model_method_display_name("ConvTran"),
            "ConvTran（2023）",
        )
        self.assertEqual(
            local_model_method_display_name("Trompt"),
            "Trompt（2023）",
        )
        self.assertEqual(
            local_model_method_display_name("FreConvNet"),
            "FreConvNet（2025）",
        )
        self.assertEqual(
            local_model_method_display_name("PRISM"),
            "PRISM（2026）",
        )
        annotated = annotate_local_model_method_years(
            {
                "predictions": [{"model_name": "TabM"}],
                "methods": [{"name": "PRISM", "method": "prism"}],
            }
        )
        self.assertEqual(
            annotated["predictions"][0]["model_display_name"],
            "TabM（2025）",
        )
        self.assertEqual(
            annotated["methods"][0]["method"],
            "prism",
        )
        self.assertEqual(
            annotated["methods"][0]["display_name"],
            "PRISM（2026）",
        )

    def test_hypervolume_uses_shared_fifo_normalized_reference(self):
        fifo = {
            "makespan": 200,
            "energy": 400,
            "penalty": 80,
        }
        self.assertAlmostEqual(
            compute_hypervolume(fifo, fifo),
            0.0,
        )
        self.assertAlmostEqual(
            compute_hypervolume(
                {
                    "makespan": 100,
                    "energy": 200,
                    "penalty": 40,
                },
                fifo,
            ),
            (3.375 - 1.0) / 7.0,
        )
        self.assertAlmostEqual(
            compute_hypervolume(
                {
                    "makespan": 400,
                    "energy": 200,
                    "penalty": 40,
                },
                fifo,
            ),
            0.0,
        )

        result = ensure_hypervolume(
            {
                "objectives": {
                    "makespan": 100,
                    "energy": 200,
                    "penalty": 40,
                },
                "fifo_objectives": fifo,
                "hypervolume": -1,
            }
        )
        self.assertAlmostEqual(
            result["hypervolume"],
            (3.375 - 1.0) / 7.0,
        )
        self.assertEqual(
            result["hypervolume_method"],
            "hv_single_norm01",
        )
        self.assertEqual(
            result["hypervolume_normalization"],
            "fifo_spt_ratio",
        )
        self.assertEqual(result["hypervolume_reference"], "fifo_spt")
        self.assertEqual(result["hypervolume_reference_ratio"], 2.0)

    def test_all_lns_comparison_wrappers_attach_hypervolume(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        model_result = {
            "success": True,
            "objectives": {
                "makespan": 100,
                "energy": 200,
                "penalty": 40,
            },
            "fifo_objectives": {
                "makespan": 200,
                "energy": 400,
                "penalty": 80,
            },
            "schedule": [{
                "job_id": 0,
                "operation_index": 0,
                "machine_id": 0,
                "start_time": 0,
                "end_time": 1,
            }],
        }
        cases = (
            (
                "lns",
                manager.test_lns_model,
                {
                    "dataset_id": manager.default_dataset_id,
                    "num_samples": 1,
                },
                "simulator.reoptimization.solve_drl_lns",
            ),
            (
                "nsga",
                manager.test_nsga_model,
                {
                    "dataset_id": manager.default_dataset_id,
                    "method": "nsga2",
                },
                "simulator.reoptimization.solve_nsga",
            ),
            (
                "baseline",
                manager.test_baseline_model,
                {
                    "dataset_id": manager.default_dataset_id,
                    "method": "fifo_spt",
                },
                "simulator.reoptimization.solve_baseline",
            ),
            (
                "nco",
                manager.test_nco_model,
                {
                    "dataset_id": manager.default_dataset_id,
                },
                "simulator.reoptimization.solve_nco",
            ),
        )
        requests = {}

        def fake_solver(label):
            def run(**request):
                requests[label] = request
                return dict(model_result)

            return run

        expected_delivery_name = Path(
            manager.datasets_by_id[
                manager.default_dataset_id
            ]["raw_file"]
        ).name
        with patch(
            "simulator.reoptimization.build_transport_aware_gantt",
            side_effect=lambda schedule, *args, **kwargs: (
                schedule,
                {"makespan": 1},
            ),
        ):
            for label, runner, kwargs, solver_path in cases:
                with (
                    self.subTest(method=label),
                    patch(
                        solver_path,
                        side_effect=fake_solver(label),
                    ),
                ):
                    response = runner(**kwargs)
                    self.assertAlmostEqual(
                        response["result"]["hypervolume"],
                        (3.375 - 1.0) / 7.0,
                    )
                    self.assertEqual(
                        response["result"]["hypervolume_reference"],
                        "fifo_spt",
                    )
                    delivery_path = Path(
                        requests[label]["delivery_cost_file"]
                    )
                    self.assertEqual(
                        delivery_path.parent.name,
                        (
                            "delivery_cost1"
                            if label == "lns"
                            else "delivery_cost"
                        ),
                    )
                    self.assertEqual(
                        delivery_path.name,
                        expected_delivery_name,
                    )
                    self.assertTrue(delivery_path.is_file())

    def test_hls_default_uses_native_seed_portfolio_without_cpsat(self):
        from HLS_test.hls_engine import HLSDeploymentEngine

        config = {
            "inference": {
                "default_total_time_seconds": 1,
                "max_total_time_seconds": 300,
                "max_input_chars": 2000000,
                "cpsat_enabled": False,
                "portfolio_seeds": [2, 49, 97],
                "max_parallel_runs": 3,
            },
            "search_defaults": {
                "seed": 2,
                "search_mode": 0.75,
                "random_strategy": 0.3,
                "max_repeat_count": 100,
                "max_iter_count": 20,
                "population_size": 16,
                "tabu_length": 10,
            },
        }
        schedule = [
            {
                "job_id": 0,
                "operation_index": 0,
                "operation_id": 0,
                "machine_id": 0,
                "start_time": 0,
                "end_time": 1,
                "processing_time": 1,
            },
            {
                "job_id": 0,
                "operation_index": 1,
                "operation_id": 1,
                "machine_id": 0,
                "start_time": 1,
                "end_time": 2,
                "processing_time": 1,
            },
        ]

        with patch.object(
            HLSDeploymentEngine,
            "_prepare_executable",
            return_value=Path("/bin/true"),
        ):
            engine = HLSDeploymentEngine(config, Path("/bin/true"))
        calls = []

        def fake_native(*args):
            seed = args[-1]
            calls.append(seed)
            return {
                "makespan": 100 - seed,
                "seed": seed,
                "schedule": schedule,
            }

        with (
            patch.object(engine, "_run_native", side_effect=fake_native),
            patch.object(engine, "_solve_cpsat") as cpsat,
        ):
            result = engine.predict(
                {
                    "raw_lines": "1 1 0\n2 1 1 1 1 1 1\n",
                    "instance_name": "portfolio",
                    "total_time_seconds": 1,
                }
            )

        self.assertEqual(sorted(calls), [2, 49, 97])
        self.assertFalse(result["cpsat_enabled"])
        self.assertEqual(result["objectives"]["makespan"], 3)
        cpsat.assert_not_called()

    def test_iac_refinement_beats_rule_baselines_with_valid_schedule(self):
        if not DEFAULT_EXECUTABLE.is_file():
            self.skipTest("InfluenceAwareConstruct executable is not built")

        instance = "AMJS.T3.004.fjs"
        iac = construct_schedule(
            instance=instance,
            method="InfluenceAwareConstruct",
        )
        operations = iac["schedule"]["operations"]
        by_machine = {}
        for operation in operations:
            by_machine.setdefault(operation["machine_id"], []).append(
                operation
            )
        for machine_operations in by_machine.values():
            machine_operations.sort(key=lambda item: item["sequence"])
            for previous, current in zip(
                machine_operations,
                machine_operations[1:],
            ):
                self.assertGreaterEqual(
                    current["start_time"],
                    previous["end_time"],
                )

        iac_objective = iac["objectives"]["combined_objective"]
        for method in CONSTRUCTION_METHODS:
            if method == "InfluenceAwareConstruct":
                continue
            baseline = construct_schedule(
                instance=instance,
                method=method,
            )
            self.assertLess(
                iac_objective,
                baseline["objectives"]["combined_objective"],
            )

    def test_transport_aware_gantt_uses_add_transport_matrix(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_path = root / "instance.fjs"
            add_path = root / "instance-add.fjs"
            delivery_path = root / "instance-delivery.fjs"
            raw_path.write_text(
                "1 2 0\n"
                "2 1 1 1 1 2 2\n",
                encoding="utf-8",
            )
            add_path.write_text(
                "2 1 1 1 1 2 1\n"
                "0 3\n"
                "3 0\n"
                "0 5\n"
                "5 0\n",
                encoding="utf-8",
            )
            delivery_path.write_text(
                "1 0 20 1 1\n",
                encoding="utf-8",
            )
            schedule, objectives = build_transport_aware_gantt(
                [
                    {
                        "job_id": 0,
                        "operation_index": 0,
                        "machine_id": 0,
                        "processing_time": 1,
                        "start_time": 0,
                        "end_time": 1,
                    },
                    {
                        "job_id": 0,
                        "operation_index": 1,
                        "machine_id": 1,
                        "processing_time": 2,
                        "start_time": 1,
                        "end_time": 3,
                    },
                ],
                raw_path,
                add_path,
                delivery_path,
            )

        self.assertEqual(schedule[1]["start_time"], 4)
        self.assertEqual(schedule[1]["end_time"], 6)
        self.assertEqual(schedule[1]["transport_source_machine_id"], 0)
        self.assertEqual(schedule[1]["transport_target_machine_id"], 1)
        self.assertEqual(schedule[1]["transport_start_time"], 1)
        self.assertEqual(schedule[1]["transport_end_time"], 4)
        self.assertEqual(schedule[1]["transport_time"], 3)
        self.assertEqual(objectives["makespan"], 6)
        self.assertEqual(objectives["transport_time"], 3)
        self.assertEqual(objectives["transport_segments"], 1)

    def test_dashboard_host_uses_explicit_bind_address(self):
        self.assertEqual(
            resolve_dashboard_host("192.168.1.68"),
            "192.168.1.68",
        )

    def test_dashboard_host_detects_server_address_for_wildcard_bind(self):
        probe = SimpleNamespace(
            connect=lambda _target: None,
            getsockname=lambda: ("192.168.1.68", 50000),
            close=lambda: None,
        )

        with patch("web_app.socket.socket", return_value=probe):
            self.assertEqual(
                resolve_dashboard_host("0.0.0.0"),
                "192.168.1.68",
            )

    def test_dashboard_host_falls_back_when_detection_fails(self):
        with (
            patch("web_app.socket.socket", side_effect=OSError),
            patch(
                "web_app.socket.gethostbyname",
                return_value="127.0.1.1",
            ),
        ):
            self.assertEqual(
                resolve_dashboard_host("0.0.0.0"),
                "127.0.0.1",
            )

    def test_initial_dashboard_speed_uses_configured_speed(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
        )

        self.assertEqual(manager.state.snapshot()["speed"], 2)

    def test_anomaly_handling_is_enabled_by_default(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
        )

        snapshot = manager.state.snapshot()
        result = manager.handle_prediction_alarms(
            5,
            [{"machine_id": 0, "is_alarm": True}],
        )

        self.assertTrue(snapshot["anomaly_handling"]["enabled"])
        self.assertEqual(
            result["reason"],
            "simulation_not_running",
        )
        with self.assertRaises(ValueError):
            manager.handle_machine_anomaly(0, "short_failure", 10)
        auto_result = manager.set_auto_machine_anomaly(True)
        self.assertTrue(
            auto_result["auto_machine_anomaly"]["enabled"]
        )

    def test_detection_alarm_injection_can_be_disabled(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
        )
        manager.use_detection_results_for_equipment_anomaly = False

        result = manager.handle_prediction_alarms(
            5,
            [{"machine_id": 0, "is_alarm": True}],
        )

        self.assertEqual(result["injected_machine_ids"], [])
        self.assertEqual(
            result["reason"],
            "detection_model_equipment_anomaly_handling_disabled",
        )

    def test_detection_proxy_endpoints(self):
        prediction_calls = []

        class FakeDetectionData:
            def meta(self):
                return {
                    "history_points": 60,
                    "poll_interval_ms": 1000,
                    "selected_features": [{"name": "TP2"}],
                }

            def machines(self):
                return {"machines": [{"machine_id": 0, "T": 100}]}

            def overview(self, t, machine_count=None):
                return {
                    "t": t,
                    "machine_count": machine_count,
                    "prediction_horizon": 20,
                    "machines": [{
                        "machine_id": 0,
                        "T": 100,
                        "t_effective": t,
                        "label": 0,
                        "warn": 0,
                        "values": {"TP2": 1.5},
                    }],
                }

            def predict(self, t, machine_count=1):
                prediction_calls.append((t, machine_count))
                return {
                    "t": t,
                    "prediction_interval": 5,
                    "predictions": [{
                        "machine_id": 0,
                        "t": t,
                        "is_alarm": True,
                    }],
                }

        alarm_calls = []

        class FakeManager:
            state = SimpleNamespace()

            def __init__(self):
                provider = FakeDetectionData()
                self.detection_data = provider
                self.detection_data_by_process = {1: provider, 2: provider}
                self.detection_process_ids = {1, 2}

            def detection_data_for_process(self, process_id=1):
                return self.detection_data_by_process[int(process_id)]

            def handle_prediction_alarms(
                self,
                t,
                predictions,
                process_id=1,
            ):
                alarm_calls.append(
                    (t, predictions, process_id)
                )
                return {
                    "success": True,
                    "t": t,
                    "process_id": process_id,
                    "injected_machine_ids": [0],
                }

        manager = FakeManager()
        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            manager,
        )
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(
                f"{base}/api/detection/meta",
                timeout=5,
            ) as response:
                meta = json.loads(response.read().decode("utf-8"))
            with urllib.request.urlopen(
                f"{base}/api/detection/machines",
                timeout=5,
            ) as response:
                machines = json.loads(response.read().decode("utf-8"))
            with urllib.request.urlopen(
                f"{base}/api/detection/overview?t=87&machine_count=3",
                timeout=5,
            ) as response:
                overview = json.loads(response.read().decode("utf-8"))
            with urllib.request.urlopen(
                (
                    f"{base}/api/detection/predict"
                    "?t=85&machine_count=3"
                ),
                timeout=5,
            ) as response:
                prediction = json.loads(
                    response.read().decode("utf-8")
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(meta["poll_interval_ms"], 1000)
        self.assertEqual(machines["machines"][0]["machine_id"], 0)
        self.assertEqual(overview["t"], 87)
        self.assertEqual(overview["machine_count"], 3)
        self.assertEqual(overview["machines"][0]["values"]["TP2"], 1.5)
        self.assertEqual(prediction["t"], 85)
        self.assertEqual(prediction["injected_machine_ids"], [0])
        self.assertEqual(prediction_calls, [(85, 3)])
        self.assertEqual(alarm_calls[0][0], 85)
        self.assertTrue(alarm_calls[0][1][0]["is_alarm"])
        self.assertEqual(alarm_calls[0][2], 1)

    def test_dashboard_contains_anomaly_list_and_injection_control(self):
        manager = SimpleNamespace(state=SimpleNamespace())
        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            manager,
        )
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{server.server_address[1]}/",
                timeout=5,
            ) as response:
                html = response.read().decode("utf-8")
            with urllib.request.urlopen(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/app.js"
                ),
                timeout=5,
            ) as response:
                javascript = response.read().decode("utf-8")
                javascript_cache_control = response.headers.get(
                    "Cache-Control"
                )
            with urllib.request.urlopen(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/styles.css"
                ),
                timeout=5,
            ) as response:
                stylesheet = response.read().decode("utf-8")
            with urllib.request.urlopen(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/theme-light.css"
                ),
                timeout=5,
            ) as response:
                light_theme = response.read().decode("utf-8")
            with urllib.request.urlopen(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/monitor-layout.css"
                ),
                timeout=5,
            ) as response:
                monitor_layout = response.read().decode("utf-8")
            with urllib.request.urlopen(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/management-efficiency.css"
                ),
                timeout=5,
            ) as response:
                management_stylesheet = response.read().decode("utf-8")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertIn("异常列表", html)
        self.assertEqual(
            javascript_cache_control,
            "no-store, max-age=0",
        )
        self.assertIn(
            "<title>全流程生产调度与异常闭环管控平台</title>",
            html,
        )
        self.assertNotIn(
            "<title>生产调度实时仿真</title>",
            html,
        )
        self.assertNotIn(
            "Production Scheduling Real-time Monitoring",
            html,
        )
        self.assertNotIn("仿真", html)
        self.assertNotIn("仿真", javascript)
        self.assertNotIn(
            "Production Scheduling Digital Twin",
            html,
        )
        self.assertNotIn("ORDER / JOB STATUS", html)
        self.assertNotIn("ANOMALY MONITOR", html)
        self.assertIn(
            'class="metrics" role="group" aria-label="关键指标"',
            html,
        )
        self.assertIn('id="monitor-view-button"', html)
        self.assertIn('id="model-test-view-button"', html)
        self.assertIn('id="monitor-page"', html)
        self.assertIn('id="model-test-page"', html)
        self.assertIn('id="job-detail-panel"', html)
        self.assertIn('id="job-detail-body"', html)
        self.assertIn('id="job-detail-toggle"', html)
        self.assertIn('id="job-list-toggle"', html)
        self.assertIn('id="order-list-toggle"', html)
        self.assertIn('id="anomaly-model-tab"', html)
        self.assertIn('id="hls-model-tab"', html)
        self.assertIn('id="lns-model-tab"', html)
        self.assertIn('id="construction-model-tab"', html)
        self.assertIn('id="anomaly-model-panel"', html)
        self.assertIn('id="hls-model-panel"', html)
        self.assertIn('id="lns-model-panel"', html)
        self.assertIn('id="construction-model-panel"', html)
        self.assertLess(
            html.index('id="anomaly-model-tab"'),
            html.index('id="construction-model-tab"'),
        )
        self.assertLess(
            html.index('id="construction-model-tab"'),
            html.index('id="hls-model-tab"'),
        )
        self.assertLess(
            html.index('id="hls-model-tab"'),
            html.index('id="lns-model-tab"'),
        )
        self.assertIn("LNS 调度模型", html)
        self.assertIn("IAC 调度模型", html)
        self.assertIn('id="anomaly-test-dataset-select"', html)
        self.assertIn('id="anomaly-test-machine-select"', html)
        self.assertIn('id="anomaly-test-model-name"', html)
        self.assertIn('id="anomaly-model-contract"', html)
        self.assertIn('id="anomaly-test-visualization"', html)
        self.assertIn('id="anomaly-window-heatmap"', html)
        self.assertIn('id="anomaly-key-signals-chart"', html)
        self.assertIn('id="anomaly-future-labels"', html)
        self.assertIn('id="anomaly-event-timeline"', html)
        self.assertIn('id="hls-test-dataset-options"', html)
        self.assertIn('id="hls-test-method-options"', html)
        self.assertIn('id="hls-test-search-mode"', html)
        self.assertIn('id="hls-test-random-strategy"', html)
        self.assertIn('id="hls-test-max-repeat"', html)
        self.assertIn('id="hls-test-max-iter"', html)
        self.assertIn('id="hls-test-population"', html)
        self.assertIn('id="hls-test-tabu-length"', html)
        self.assertIn('id="lns-test-dataset-options"', html)
        self.assertIn('id="lns-test-method-options"', html)
        self.assertNotIn('id="lns-test-num-samples"', html)
        self.assertIn('id="lns-test-seed"', html)
        self.assertIn('id="lns-test-time"', html)
        self.assertIn('id="lns-test-max-iters"', html)
        self.assertIn('id="construction-test-dataset-options"', html)
        self.assertNotIn('id="construction-test-process-select"', html)
        self.assertIn('id="construction-test-method-options"', html)
        self.assertNotIn('id="hls-test-process-select"', html)
        self.assertIn("范围：0–4294967295 · 默认：0", html)
        self.assertIn("范围：1–300 · 默认：60", html)
        self.assertIn("范围：0–1 · 默认：0.75", html)
        self.assertIn("范围：≥2 · 默认：96", html)
        self.assertIn('class="model-test-actions"', html)
        self.assertIn('id="run-anomaly-model-test-button"', html)
        self.assertIn('id="run-motor-model-test-button"', html)
        self.assertIn('id="run-motor-suite-test-button"', html)
        self.assertIn('id="run-screw-model-test-button"', html)
        self.assertIn('id="run-screw-suite-test-button"', html)
        self.assertIn('id="motor-model-tab"', html)
        self.assertIn('id="screw-model-tab"', html)
        self.assertIn('id="stamping-model-tab"', html)
        self.assertIn('id="welding-model-tab"', html)
        self.assertIn('id="coating-model-tab"', html)
        self.assertIn('id="final-assembly-model-tab"', html)
        self.assertIn('id="run-stamping-suite-test-button"', html)
        self.assertIn('id="run-welding-suite-test-button"', html)
        self.assertIn('id="run-coating-suite-test-button"', html)
        self.assertIn('id="run-final-assembly-suite-test-button"', html)
        visible_html = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)
        for hidden_id in (
            "anomaly-model-tab",
            "motor-model-tab",
            "screw-model-tab",
            "kg-model-tab",
        ):
            self.assertNotIn(f'id="{hidden_id}"', visible_html)
        for visible_id in (
            "stamping-model-tab",
            "welding-model-tab",
            "coating-model-tab",
            "final-assembly-model-tab",
            "construction-model-tab",
            "hls-model-tab",
            "lns-model-tab",
        ):
            self.assertIn(f'id="{visible_id}"', visible_html)
        self.assertIn('id="run-hls-model-test-button"', html)
        self.assertIn('id="run-lns-model-test-button"', html)
        self.assertIn('id="run-construction-model-test-button"', html)
        self.assertIn('id="model-test-summary"', html)
        self.assertNotIn('id="model-test-history-select"', html)
        self.assertNotIn('id="model-test-history-round-select"', html)
        self.assertNotIn('id="load-model-test-history-button"', html)
        self.assertIn('id="local-inference-visualization"', html)
        self.assertIn('id="local-inference-accuracy-chart"', html)
        self.assertIn(
            "app.js?v=20261217-iac-combined-cost",
            html,
        )
        self.assertIn(
            "styles.css?v=20261211-no-web-history",
            html,
        )
        self.assertIn("冲压异常检测", html)
        self.assertNotIn("冲压液压异常诊断", html)
        self.assertIn("焊装异常检测", html)
        self.assertIn("涂装异常检测", html)
        self.assertIn("总装异常检测", html)
        self.assertIn(
            "对比模型：ConvTimeNet（2025）/ "
            "ConvTran（2023）/ LightGBM",
            html,
        )
        self.assertIn(
            "对比模型：TabM（2025）/ "
            "Trompt（2023）/ Random Forest",
            html,
        )
        self.assertIn(
            "对比模型：ConvTran（2023）/ "
            "FreConvNet（2025）/ SVM",
            html,
        )
        self.assertIn(
            'elements.monitorPage.classList.toggle("hidden", normalized !== "monitor");',
            javascript,
        )
        self.assertEqual(
            html.count("选择需要测试的完整调度数据集"),
            0,
        )
        self.assertIn(
            'const LNS_TEST_METHOD_OPTIONS = [\n  ["lns", "LNS"],',
            javascript,
        )
        lns_method_options = javascript.split(
            "const LNS_TEST_METHOD_OPTIONS = [",
            1,
        )[1].split("];", 1)[0]
        self.assertNotIn('["drl", "DRL"]', lns_method_options)
        self.assertIn(
            'const IAC_TEST_METHOD_OPTIONS = [\n'
            '  ["InfluenceAwareConstruct", "IAC"],',
            javascript,
        )
        self.assertIn(
            'if (key === "influenceawareconstruct" || key === "iac") {',
            javascript,
        )
        self.assertIn(
            'JSON.stringify(value).replaceAll("InfluenceAwareConstruct", "IAC")',
            javascript,
        )
        self.assertIn("const OUR_MODEL_TEST_METHOD_KEYS = new Set([", javascript)
        self.assertIn("const MODEL_TEST_METHOD_YEARS = {", javascript)
        self.assertIn("drl: 2023,", javascript)
        self.assertIn("hcpga: 2025,", javascript)
        self.assertIn("nco: 2026,", javascript)
        self.assertIn("function modelTestMethodYear(method)", javascript)
        self.assertIn(
            "text.textContent = year ? `${label}（${year}）` : label;",
            javascript,
        )
        self.assertNotIn("model-method-year-badge", javascript)
        self.assertIn('"drl-lns",', javascript)
        self.assertIn("function isOurModelTestMethod(method)", javascript)
        self.assertIn(
            'option.classList.toggle("our-method-option", isOurMethod);',
            javascript,
        )
        self.assertIn("ourMethodBadge|${OUR_MODEL_TEST_METHOD_BADGE}", javascript)
        self.assertIn("function modelTestMethodChartValue(method, value)", javascript)
        self.assertIn(
            "ourMethod: isOurModelTestMethod(result.method)",
            javascript,
        )
        self.assertIn("const LOCAL_INFERENCE_OUR_METHOD_NAMES = {", javascript)
        self.assertIn('stamping: "HPF",', javascript)
        self.assertIn('welding: "MotorFusionNet",', javascript)
        self.assertIn('coating: "ThermoFlow-Net",', javascript)
        self.assertIn('final_assembly: "StageFusionNet",', javascript)
        self.assertIn(
            "function isOurLocalInferenceMethod(kind, method)",
            javascript,
        )
        self.assertIn(
            "ourMethodFlags[index]",
            javascript,
        )
        self.assertIn("function renderLocalInferenceResult", javascript)
        self.assertIn("topCandidates", javascript)
        self.assertIn("local-inference-top5-list", javascript)
        self.assertIn('"模型 Top-5 诊断结果"', javascript)
        self.assertIn('"Top-5 命中"', javascript)
        self.assertEqual(html.count('class="our-method-badge"'), 4)
        self.assertEqual(
            html.count('class="our-method-badge">自研方法</span>'),
            4,
        )
        self.assertNotIn("本文方法", html)
        self.assertIn(
            'const OUR_MODEL_TEST_METHOD_BADGE = "自研方法";',
            javascript,
        )
        self.assertNotIn("本文方法", javascript)
        for method_name in (
            "HPF",
            "MotorFusionNet",
            "ThermoFlow-Net",
            "StageFusionNet",
        ):
            self.assertIn(
                f'class="local-model-method-name">{method_name}</span>',
                html,
            )
        self.assertIn(".model-test-checkbox-list label.our-method-option", stylesheet)
        self.assertIn(
            ".batch-comparison-table td.our-method-highlight",
            stylesheet,
        )
        self.assertIn(".model-test-gantt.our-method-chart", stylesheet)
        self.assertIn(
            ".model-test-readonly-field .local-model-method-name",
            stylesheet,
        )
        self.assertIn(".local-inference-top5-item", stylesheet)
        self.assertIn(".local-inference-top5-rank", stylesheet)
        self.assertNotIn("model-method-year-badge", stylesheet)
        self.assertIn(
            "#model-test-page .local-inference-parameters {",
            stylesheet,
        )
        self.assertIn("flex: 2 1 360px;", stylesheet)
        self.assertIn(
            "#model-test-page .model-test-readonly-field > span,",
            stylesheet,
        )
        self.assertIn(
            ".model-test-checkbox-list label.our-method-option",
            light_theme,
        )
        self.assertIn(
            ".model-test-summary-card.our-method-highlight",
            light_theme,
        )
        self.assertIn(
            ".model-test-readonly-field .local-model-method-name",
            light_theme,
        )
        self.assertNotIn("model-method-year-badge", light_theme)
        self.assertIn("appendModelTestSummarySection", javascript)
        self.assertIn('"测试概览"', javascript)
        self.assertIn('"模型指标"', javascript)
        self.assertIn(".model-test-summary-section.model-results", stylesheet)
        self.assertIn("model-test-summary-card-structured", javascript)
        self.assertIn(
            "model-test-summary-metric",
            javascript,
        )
        self.assertIn(
            "grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));",
            stylesheet,
        )
        self.assertIn("container.dataset.checkboxSignature", javascript)
        self.assertIn(
            "selectedCheckboxValues(container).filter(",
            javascript,
        )
        self.assertIn(
            "const MODEL_TEST_CHART_FONT_SCALE = 1.8;",
            javascript,
        )
        self.assertIn(
            "font: `700 ${10 * MODEL_TEST_CHART_FONT_SCALE}px",
            javascript,
        )
        self.assertIn(
            "theme-light.css?v=20261207-local-top5-results",
            html,
        )
        self.assertIn(
            "monitor-layout.css?v=20261205-panel-focus-xl",
            html,
        )
        self.assertIn("--font-scale: 1.25", stylesheet)
        self.assertIn(
            "font-size: calc(16px * var(--font-scale))",
            stylesheet,
        )
        self.assertIn(
            "#model-test-page {\n"
            "  --font-scale: 1.6;",
            stylesheet,
        )
        self.assertIn(
            "#monitor-page .job-panel,\n"
            "#monitor-page .event-panel {\n"
            "  --panel-label-font-scale: 2;\n"
            "  --font-scale: var(--panel-label-font-scale);",
            stylesheet,
        )
        self.assertIn(
            "#monitor-page .job-controls {\n"
            "  grid-template-columns: auto minmax(0, 1fr) minmax(0, 1fr);",
            stylesheet,
        )
        self.assertIn(
            "#monitor-page .anomaly-controls {\n"
            "  grid-template-columns: auto minmax(320px, 1fr);",
            stylesheet,
        )
        self.assertIn(
            "minmax(220px, 1.8fr) auto 150px",
            stylesheet,
        )
        self.assertIn(
            "grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr);",
            stylesheet,
        )
        self.assertIn(
            "#hls-test-method-options,\n"
            "#hls-test-dataset-options,\n"
            "#lns-test-method-options,",
            stylesheet,
        )
        self.assertIn(
            "grid-template-columns: minmax(0, 1fr);\n"
            "  align-content: start;",
            stylesheet,
        )
        self.assertIn(
            ".model-test-field:has(.checkbox-select-all-button)",
            stylesheet,
        )
        self.assertIn(
            ".model-test-field\n"
            "  .checkbox-select-all-button {\n"
            "  position: static;",
            stylesheet,
        )
        self.assertIn(
            "#construction-test-method-options,\n"
            "#hls-test-method-options,\n"
            "#lns-test-method-options {\n"
            "  max-height: 340px;",
            stylesheet,
        )
        self.assertIn('content: "主方法"', stylesheet)
        self.assertIn(
            "#monitor-page .run-toolbar .anomaly-controls {\n"
            "  grid-template-columns: repeat(2, minmax(0, 1fr));",
            stylesheet,
        )
        self.assertIn('id="toggle-global-controls"', html)
        self.assertIn('aria-expanded="false"', html)
        self.assertIn('aria-label="展开操作"', html)
        self.assertIn('class="toolbar-disclosure-icon"', html)
        self.assertIn(
            'class="global-operation-controls collapsed"',
            html,
        )
        self.assertIn(
            ".global-operation-controls {\n"
            "  grid-column: 1 / -1;",
            stylesheet,
        )
        self.assertIn("function setGlobalControlsExpanded(expanded)", javascript)
        self.assertIn(
            'elements.runToolbar?.classList.toggle("actions-expanded", isExpanded)',
            javascript,
        )
        self.assertIn(
            'elements.toggleGlobalControls.setAttribute("aria-label", label)',
            javascript,
        )
        self.assertIn(
            "#monitor-page .order-card {\n"
            "  --font-scale: 2.2;",
            stylesheet,
        )
        self.assertIn(
            "#monitor-page .job-detail-panel {\n"
            "  --font-scale: 2.3;",
            stylesheet,
        )
        self.assertIn("color-scheme: light", light_theme)
        self.assertIn("--bg: #eef4f8", light_theme)
        self.assertIn(
            '"schedule schedule"\n    "jobs events"',
            monitor_layout,
        )
        self.assertIn(
            "--monitor-upper-height: 80dvh",
            monitor_layout,
        )
        self.assertIn(
            "--monitor-lower-height: 80dvh",
            monitor_layout,
        )
        self.assertIn(
            "minmax(0, 1fr)\n    minmax(0, 2fr)",
            monitor_layout,
        )
        self.assertIn(
            "height: var(--monitor-lower-height)",
            monitor_layout,
        )
        self.assertIn('id="hls-gantt-section"', html)
        self.assertIn('id="hls-gantt-chart"', html)
        self.assertIn('id="model-test-raw-details"', html)
        self.assertIn('id="model-test-output"', html)
        self.assertNotIn("模型验证", html)
        self.assertNotIn("运行异常检测", html)
        self.assertNotIn("运行 HLS 调度测试", html)
        self.assertEqual(html.count("运行测试"), 10)
        self.assertIn("function setActivePage", javascript)
        self.assertIn("function runLocalInferenceModelTest", javascript)
        self.assertIn("function runLocalInferenceSuiteTest", javascript)
        self.assertIn(
            "function renderLocalInferenceAccuracyChart",
            javascript,
        )
        self.assertIn(
            "elements.localInferenceVisualization.scrollIntoView",
            javascript,
        )
        self.assertIn('completeDiagnosisMode ? "完整诊断" : "Top-1"', javascript)
        self.assertIn(
            'completeDiagnosisMode ? "Top5 全覆盖" : "Top-5"',
            javascript,
        )
        self.assertIn("完整诊断目标 75%", javascript)
        self.assertIn("Top5 全覆盖目标 95%", javascript)
        self.assertIn("`/api/model-test/${kind}`", javascript)
        self.assertIn("`/api/model-test/${kind}/batch`", javascript)
        self.assertIn("function loadJobDetail", javascript)
        self.assertIn("function renderJobDetail", javascript)
        self.assertIn("function setJobDetailExpanded", javascript)
        self.assertIn("function setJobListExpanded", javascript)
        self.assertIn("function syncJobPanelLayout", javascript)
        self.assertIn('classList.toggle("orders-fill"', javascript)
        self.assertIn('"job-list-fill"', javascript)
        self.assertIn("const payload = { job_ids: jobIds };", javascript)
        self.assertIn("if (orderIds.length > 0)", javascript)
        self.assertIn("`/api/jobs/${encodeURIComponent", javascript)
        self.assertIn("function setModelTestTab", javascript)
        self.assertIn("function runAnomalyModelTest", javascript)
        self.assertIn("function renderAnomalyWindowHeatmap", javascript)
        self.assertIn("function renderAnomalySignalChart", javascript)
        self.assertIn("function renderAnomalyEvents", javascript)
        self.assertIn("events[params.dataIndex]", javascript)
        self.assertIn("function runHlsModelTest", javascript)
        self.assertIn("function runLnsModelTest", javascript)
        self.assertNotIn('["fifo_spt", "FIFO+SPT"]', javascript)
        self.assertIn("function runConstructionModelTest", javascript)
        self.assertIn("const processId = 1;", javascript)
        self.assertIn("function showHlsModelResult", javascript)
        self.assertIn("Math.round(runtimeSeconds)", javascript)
        self.assertIn("function showLnsModelResult", javascript)
        self.assertIn('title: "LNS 调度甘特图"', javascript)
        self.assertIn('"优化后 Makespan"', javascript)
        self.assertIn('"优化后总能耗"', javascript)
        self.assertIn('"优化后交付成本"', javascript)
        self.assertIn('"HV"', javascript)
        self.assertIn("hypervolume.toFixed(4)", javascript)
        self.assertIn("function modelTestMetricValue", javascript)
        self.assertIn("function modelTestMetricKeys", javascript)
        self.assertIn('keys.push("hypervolume")', javascript)
        self.assertIn('hypervolume: "HV"', javascript)
        self.assertGreaterEqual(
            javascript.count(
                'combined_objective: "多目标综合成本"'
            ),
            3,
        )
        self.assertNotIn('combined_objective: "联合"', javascript)
        self.assertNotIn(
            'combined_objective: "联合优化目标"',
            javascript,
        )
        self.assertIn("Math.round(runtimeSeconds)", javascript)
        self.assertIn("橙黄色条为跨机运输", javascript)
        self.assertIn("transport_start_time", javascript)
        self.assertIn("function showConstructionModelResult", javascript)
        self.assertIn(
            'modelTestMethodSummaryItem("对比方法", result.method)',
            javascript,
        )
        self.assertIn('label: "作业 / 机器 / 工序"', javascript)
        self.assertNotIn("甘特图 Makespan（含运输）", javascript)
        self.assertIn("function renderHlsGantt", javascript)
        self.assertIn("function eventDescription", javascript)
        self.assertIn("function formatAffectedOperationActions", javascript)
        self.assertIn("function formatReoptimizationMoves", javascript)
        self.assertIn("function reoptimizationMethodDisplay", javascript)
        self.assertIn("emphasis: { disabled: true }", javascript)
        self.assertIn("silent: true", javascript)
        self.assertIn("tooltip: { show: false }", javascript)
        self.assertIn("function handleHlsGanttMouseMove", javascript)
        self.assertIn("chartNote,\n    severityBadge,", javascript)
        self.assertIn('type: "scroll"', javascript)
        self.assertIn("top: 38 * scale,", javascript)
        self.assertIn('id="hls-gantt-tooltip"', html)
        self.assertIn(".hls-gantt-tooltip {", stylesheet)
        self.assertIn("pointer-events: none;", stylesheet)
        self.assertIn(".page-switch-button.active", stylesheet)
        self.assertIn(
            "grid-auto-columns: 132px;",
            stylesheet,
        )
        self.assertIn(
            "#model-test-page .model-test-shell {\n"
            "  width: 92%;",
            stylesheet,
        )
        self.assertIn(
            "padding: 34px 42px 48px;",
            stylesheet,
        )
        self.assertIn(".model-test-page {", stylesheet)
        kg_panel_stylesheet = Path("web/kg_panel.css").read_text(
            encoding="utf-8"
        )
        self.assertIn(".kg-board-view.hidden {", kg_panel_stylesheet)
        self.assertIn("display: none;", kg_panel_stylesheet)
        self.assertIn(".model-test-summary-card", stylesheet)
        self.assertIn(".anomaly-kpi-grid {", stylesheet)
        self.assertIn(".anomaly-window-heatmap,", stylesheet)
        self.assertIn(".model-test-gantt-chart", stylesheet)
        self.assertIn(".local-inference-accuracy-chart", stylesheet)
        self.assertIn("topbar.classList.toggle(\"model-test-mode\"", javascript)
        self.assertIn(".topbar.model-test-mode .metrics", stylesheet)
        self.assertIn(".topbar.model-test-mode .controls", stylesheet)
        self.assertIn("工序调度", html)
        self.assertIn("设备状态看板", html)
        self.assertIn('id="schedule-tab"', html)
        self.assertIn('id="machine-board-tab"', html)
        self.assertIn('id="kg-board-tab"', html)
        self.assertIn('id="kg-board-view"', html)
        self.assertNotIn('id="knowledge-graph-tab"', html)
        self.assertNotIn('id="knowledge-graph-view"', html)
        self.assertNotIn("案例知识图谱", html)
        self.assertIn('id="process-tabs"', html)
        self.assertNotIn('id="schedule-process-tabs"', html)
        self.assertNotIn('id="machine-board-process-tabs"', html)
        self.assertIn(
            '<option value="greedy" selected>Greedy</option>',
            html,
        )
        self.assertIn(
            '<option value="influence_aware">IAC</option>',
            html,
        )
        self.assertIn(
            '<option value="lns">LNS</option>',
            html,
        )
        self.assertIn(
            'endpoint: "/api/reoptimize/greedy"',
            javascript,
        )
        self.assertIn(
            'endpoint: "/api/reoptimize/drl"',
            javascript,
        )
        self.assertIn(
            'endpoint: "/api/reoptimize/hls"',
            javascript,
        )
        self.assertIn(
            'endpoint: "/api/reoptimize/iac"',
            javascript,
        )
        self.assertIn(
            'endpoint: "/api/reoptimize/lns"',
            javascript,
        )
        self.assertIn(
            'buttonLabel: "LNS 重调度"',
            javascript,
        )
        self.assertIn(
            "timeout: 30",
            javascript,
        )
        self.assertIn(
            "total_time_seconds: 20",
            javascript,
        )
        self.assertIn('buttonLabel: "IAC 重调度"', javascript)
        self.assertNotIn("refreshModelTestHistoryOptions", javascript)
        self.assertNotIn("loadSelectedModelTestHistory", javascript)
        self.assertNotIn("/api/model-test/history", javascript)
        self.assertIn(
            "function reoptimizationAnimationMethod(payload)",
            javascript,
        )
        self.assertIn(
            "${reoptimizationAnimationMethod(payload)} 重调度",
            javascript,
        )
        self.assertNotIn(
            'hudTitle.textContent = "IAC 重调度',
            javascript,
        )
        self.assertIn(
            'function constructionMethodDisplayName',
            javascript,
        )
        self.assertIn(
            'function datasetDisplayLabel',
            javascript,
        )
        self.assertIn(
            'function datasetFamily',
            javascript,
        )
        self.assertIn("/api/model-test/batch", javascript)
        self.assertIn(
            "parallel_execution: displayModelTestMethodName(executionSummary)",
            javascript,
        )
        self.assertIn(
            'payload: { method: "InfluenceAwareConstruct" },',
            javascript,
        )
        self.assertIn(
            "function animateReoptimizationMoves",
            javascript,
        )
        self.assertIn(
            "/api/reoptimization-animation-complete",
            javascript,
        )
        self.assertIn("wait_for_animation: true", javascript)
        self.assertIn(".reoptimization-move-ghost {", stylesheet)
        self.assertIn(".reoptimization-move-hud {", stylesheet)
        self.assertIn(
            ".pending-queue.reoptimization-queue-source {",
            stylesheet,
        )
        self.assertIn("function pendingQueueSlotPoint", javascript)
        self.assertIn("animating: \"队列调整动画 · 已暂停\"", javascript)
        self.assertIn("|| REOPTIMIZERS.greedy", javascript)
        self.assertLess(
            html.index('id="process-tabs"'),
            html.index('id="schedule-tab"'),
        )
        self.assertIn('id="machine-card-grid"', html)
        self.assertIn('/vendor/echarts.min.js', html)
        self.assertIn('id="order-list"', html)
        self.assertIn('id="order-count"', html)
        self.assertIn('id="order-list-panel"', html)
        self.assertIn('id="job-list-panel"', html)
        self.assertIn('id="cancel-order-options"', html)
        self.assertIn('<option value="1">1x</option>', html)
        self.assertIn('<option value="2" selected>2x</option>', html)
        self.assertIn('<option value="5">5x</option>', html)
        self.assertNotIn('<option value="10">10x</option>', html)
        self.assertIn('id="stop-button"', html)
        self.assertIn('id="insert-anomaly-button"', html)
        self.assertIn('id="auto-machine-anomaly"', html)
        self.assertIn('id="anomaly-process-select"', html)
        self.assertIn('id="anomaly-machine-select"', html)
        self.assertNotIn('id="auto-anomaly-process-select"', html)
        self.assertNotIn('id="auto-anomaly-machine-select"', html)
        self.assertNotIn('id="anomaly-type-select"', html)
        self.assertNotIn('id="anomaly-duration"', html)
        self.assertIn("知识图谱根据工艺、设备和现场上下文确定", html)
        self.assertIn("OrderInsertEvent", javascript)
        self.assertIn("OrderCancelEvent", javascript)
        self.assertIn("MachineAnomalyEvent", javascript)
        self.assertIn("MachineRecoveryEvent", javascript)
        self.assertIn("function handleMaterialAnomalyEvent", javascript)
        self.assertIn(">异常检测</span>", javascript)
        self.assertIn(">知识图谱</span>", javascript)
        self.assertIn(">异常处置</span>", javascript)
        self.assertIn("function refreshMaterialAnomalyLanes", javascript)
        self.assertIn("material-alert-badge", javascript)
        self.assertIn("machine-alert-badge", javascript)
        self.assertIn('id="management-efficiency-page"', html)
        self.assertIn("管控效率对比", html)
        self.assertIn(
            'id="run-management-efficiency-button"',
            html,
        )
        self.assertNotIn(
            'id="management-use-detection-results"',
            html,
        )
        self.assertNotIn(
            'id="management-material-anomaly-enabled"',
            html,
        )
        self.assertIn('id="management-anomaly-seed"', html)
        self.assertNotIn('id="management-test-mode"', html)
        self.assertIn(
            'id="management-initial-schedule-strategy"',
            html,
        )
        self.assertNotIn(
            'value="cached_anomaly_replay"',
            html,
        )
        self.assertIn('test_mode: "event_driven"', javascript)
        self.assertIn(
            'id="management-order-event-count-min"',
            html,
        )
        self.assertIn(
            'id="management-jobs-per-order-min"',
            html,
        )
        self.assertNotIn('data-closed-loop-method=', html)
        self.assertNotIn("闭环管控固定使用 HLS", html)
        self.assertNotIn("自动异常处置", html)
        self.assertIn(
            'initial_scheduling_method: "HLS"',
            javascript,
        )
        self.assertIn(
            'order_anomaly_method: "HLS"',
            javascript,
        )
        self.assertIn(
            'equipment_anomaly_method: "HLS"',
            javascript,
        )
        self.assertNotIn(
            'data-closed-loop-method="manual_job_insertion_method"',
            html,
        )
        self.assertIn(
            'id="management-open-datasets"',
            html,
        )
        self.assertIn('id="management-datasets-dialog"', html)
        self.assertIn(
            'id="management-dataset-results"',
            html,
        )
        self.assertIn('id="management-progress-details"', html)
        self.assertIn(
            'id="management-instance-progress-list"',
            html,
        )
        self.assertIn('id="management-gantt-manual"', html)
        self.assertIn('id="management-gantt-closed"', html)
        self.assertIn("method_options: {", javascript)
        self.assertIn('initial_schedule_strategy: "merged"', javascript)
        self.assertIn("total_time_seconds:", javascript)
        self.assertIn("max_iters:", javascript)
        self.assertIn("management-efficiency", management_stylesheet)
        self.assertIn(
            "/api/management-efficiency/run",
            javascript,
        )
        self.assertIn(
            "/api/management-efficiency/progress",
            javascript,
        )
        self.assertIn("renderManagementProgress", javascript)
        self.assertIn("runManagementEfficiencyComparison", javascript)
        self.assertIn(
            "managementAverageOptimizationRate",
            javascript,
        )
        self.assertIn("management-efficiency-mode", javascript)
        self.assertIn('short_failure: "短故障"', javascript)
        self.assertIn("function refreshProcessTabAlerts", javascript)
        self.assertIn("process-alert-pill material-alert-pill", javascript)
        self.assertIn("process-alert-pill machine-alert-pill", javascript)
        self.assertIn(
            ".machine-lane.has-active-material-anomaly .machine-lane-track",
            stylesheet,
        )
        self.assertIn(
            ".machine-lane.has-active-machine-anomaly .machine-lane-track",
            stylesheet,
        )
        self.assertIn(".process-tab.material-alert", stylesheet)
        self.assertIn(".process-tab.machine-alert", stylesheet)
        self.assertIn(
            ".process-tab.material-alert.machine-alert",
            stylesheet,
        )
        self.assertIn(
            "option.textContent = `M${machine.local_id ?? machine.id}`",
            javascript,
        )
        self.assertIn("app.planRevision !== snapshot.plan_revision", javascript)
        self.assertIn("TIMELINE_REBUILD_EVENT_TYPES", javascript)
        self.assertIn(
            "function snapshotRequiresTimelineRebuild",
            javascript,
        )
        self.assertIn(
            "const timelineRebuildRequired =\n"
            "    snapshotRequiresTimelineRebuild(snapshot);",
            javascript,
        )
        self.assertIn('insert_source: "manual"', javascript)
        self.assertIn("/api/auto-machine-anomaly", javascript)
        self.assertIn("syncAnomalyHandling", javascript)
        self.assertIn("renderMachineDetectionBoard", javascript)
        self.assertIn("function formatMachineDisplayId", javascript)
        self.assertIn("function processLocalMachineDisplayId", javascript)
        self.assertIn("设备降频继续加工，加工时间延长", javascript)
        self.assertIn(
            "Number(process.machine_offset || 0) + 1",
            javascript,
        )
        self.assertIn(
            "Number(detection.machine_id) + 1",
            javascript,
        )
        self.assertIn('id="material-board-tab"', html)
        self.assertIn('id="material-board-view"', html)
        self.assertIn("物料库存看板", html)
        self.assertIn("renderMaterialInventoryBoard", javascript)
        self.assertIn("function createMaterialInventoryCard", javascript)
        self.assertIn(
            'MaterialReplenishmentEvent: "物料异常 · 补料"',
            javascript,
        )
        self.assertIn(
            'MaterialRecoveryEvent: "物料异常 · 恢复"',
            javascript,
        )
        self.assertIn(
            '"MaterialReplenishmentEvent",\n'
            '  "MaterialRecoveryEvent",\n'
            "]);",
            javascript,
        )
        self.assertIn("function formatMaterialEventMap", javascript)
        self.assertIn('row.classList.add("material-event")', javascript)
        self.assertIn(".event-row.material-event .event-dot", stylesheet)
        self.assertIn(
            "--pending-column-width: 35%",
            stylesheet,
        )
        self.assertIn(
            "--timeline-column-width: 57%",
            stylesheet,
        )
        self.assertIn(
            "Math.min(12, Math.floor((railWidth - 24) / chipWidth))",
            javascript,
        )
        self.assertIn(
            'elements.playhead.style.left = "var(--playhead-position, 50%)";',
            javascript,
        )
        self.assertIn('"job-detail-fill"', javascript)
        self.assertIn(
            'document.createElement(isMachineAnomaly ? "details" : "div")',
            javascript,
        )
        self.assertIn('class="machine-anomaly-summary"', javascript)
        self.assertIn(
            "${escapeHtml(processName)} / 设备 ${escapeHtml(machineLabel)} / ${escapeHtml(anomalyType)}",
            javascript,
        )
        self.assertIn(".machine-anomaly-summary", stylesheet)
        self.assertIn(
            "setOrderListExpanded(false);\n"
            "  setJobDetailExpanded(true);",
            javascript,
        )
        self.assertIn('setDashboardTab("material-board")', javascript)
        self.assertIn(
            'root.style.setProperty("--board-scale", String(scale))',
            javascript,
        )
        self.assertIn(
            "--board-scale: 1;",
            stylesheet,
        )
        self.assertIn(".metrics {\n  display: grid;", stylesheet)
        self.assertIn(
            "height: calc(190px * var(--board-scale));",
            stylesheet,
        )
        self.assertIn(
            "minmax(calc(300px * var(--board-scale)), 1fr)",
            stylesheet,
        )
        self.assertIn(
            ".process-navigation-row .process-tab {\n"
            "  padding: 6px 11px;\n"
            "  font-size: calc(12px * var(--font-scale));\n"
            "}",
            stylesheet,
        )
        self.assertIn(
            ".view-tab {\n"
            "  padding: 4px 9px;\n"
            "  border-color: transparent;\n"
            "  background: transparent;\n"
            "  color: var(--muted);\n"
            "  font-size: calc(12px * var(--font-scale));\n"
            "  font-weight: 700;\n"
            "}",
            stylesheet,
        )
        self.assertIn("renderProcessTabs", javascript)
        self.assertIn(
            'processTabs: document.querySelector("#process-tabs")',
            javascript,
        )
        self.assertIn(
            "syncDetectionWithSimulation(app.status)",
            javascript,
        )
        self.assertIn("renderActiveProcessSchedule", javascript)
        self.assertIn("process_id=${app.detectionProcessId || 1}", javascript)
        self.assertIn(
            "`/api/detection/meta?process_id=${Number(processId)}`",
            javascript,
        )
        self.assertIn(
            "&process_id=${app.detectionProcessId || 1}",
            javascript,
        )
        self.assertIn("detection_available === false", javascript)
        self.assertIn(
            'if (status !== "running") {\n    pauseDetectionPolling();',
            javascript,
        )
        self.assertIn(
            "process_id: Number(app.activeProcessId)",
            javascript,
        )
        self.assertIn("renderOrderBatches", javascript)
        self.assertIn("createOrderCard", javascript)
        for job_group_label in (
            "冲压中",
            "焊装中",
            "涂装中",
            "总装中",
            "已完成",
            "已取消",
        ):
            self.assertIn(f'label: "{job_group_label}"', javascript)
        self.assertIn("function jobGroupKey", javascript)
        self.assertNotIn("waiting-segment", javascript)
        self.assertIn("function operationDisplayName", javascript)
        self.assertIn(
            "bar.textContent = operationDisplayName(operation)",
            javascript,
        )
        self.assertIn(
            "chip.textContent = operationDisplayName(operation)",
            javascript,
        )
        self.assertIn("transportPlanSignature", javascript)
        self.assertIn("syncTransportPlan(activePlan)", javascript)
        self.assertIn(
            "renderPendingQueues(plan, app.serverTime, true)",
            javascript,
        )
        self.assertIn(
            "for (const operation of plan || []) {\n"
            "    if (TIMELINE_OPERATION_STATUSES.has(operation.status)) {\n"
            "      ensureBar(operation);\n"
            "    }\n"
            "  }\n"
            "  syncTransportPlan(plan);",
            javascript,
        )
        self.assertIn(
            'const TIMELINE_OPERATION_STATUSES = new Set([\n'
            '  "processing",\n'
            '  "completed",\n'
            "]);",
            javascript,
        )
        self.assertIn(
            "renderNow - app.lastPendingQueueRenderAt < 450",
            javascript,
        )
        self.assertNotIn(
            "chip.textContent = `J${operation.job_id}-O${operation.operation_id}`",
            javascript,
        )
        self.assertIn("cancel-order-checkbox", javascript)
        self.assertIn("selectedCancelOrderIds", javascript)
        self.assertIn("const payload = { job_ids: jobIds };", javascript)
        self.assertIn("if (orderIds.length > 0)", javascript)
        self.assertIn("payload.order_ids = orderIds", javascript)
        self.assertIn('setDashboardTab("machine-board")', javascript)
        self.assertIn("initializeMachineDetection", javascript)
        self.assertIn("pollDetectionOverview", javascript)
        self.assertIn("syncDetectionWithSimulation", javascript)
        self.assertIn("pauseDetectionPolling", javascript)
        self.assertIn("clearDetectionStream", javascript)
        self.assertIn(
            "Math.round(Number(app.speed || 1))",
            javascript,
        )
        self.assertIn("/api/detection/overview", javascript)
        self.assertIn("/api/detection/predict", javascript)
        self.assertIn("maybeRequestDetectionPrediction", javascript)
        self.assertIn(
            "numericTimestamp % interval !== 0",
            javascript,
        )
        self.assertIn(
            "maybeRequestDetectionPrediction(payload.t)",
            javascript,
        )
        self.assertIn("machine_count=", javascript)
        self.assertNotIn("/api/v1/stream", javascript)
        self.assertNotIn(
            "app.detectionMachines.length === 0",
            javascript,
        )
        self.assertIn("normalizedSeries", javascript)
        self.assertIn("animationDurationUpdate: 320", javascript)
        self.assertIn("visibleSlotLabels", javascript)
        self.assertIn("/api/stop", javascript)

    def test_prediction_alarms_inject_only_healthy_machines_once(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
            anomaly_handling_enabled=True,
        )
        manager.simulator = SimpleNamespace(
            seed=42,
            machines=[
                SimpleNamespace(
                    machine_id=0,
                    machine_status="idle",
                    anomaly_type=None,
                ),
                SimpleNamespace(
                    machine_id=1,
                    machine_status="repairing",
                    anomaly_type="short_failure",
                ),
            ],
        )
        manager.state.status = "running"
        manager.state.generation = 1
        calls = []

        def inject(machine_id, anomaly_type, duration):
            calls.append((machine_id, anomaly_type, duration))
            machine = manager.simulator.machines[machine_id]
            machine.machine_status = "repairing"
            machine.anomaly_type = anomaly_type
            return {
                "machine_id": machine_id,
                "machine_status": "repairing",
                "event_id": machine_id + 10,
                "event_type": "MachineAnomalyEvent",
                "event_timestamp": 85,
                "recovery_time": 88,
            }

        manager.handle_machine_anomaly = inject
        predictions = [
            {"machine_id": 0, "is_alarm": True},
            {"machine_id": 0, "is_alarm": True},
            {"machine_id": 1, "is_alarm": True},
            {"machine_id": 9, "is_alarm": True},
            {"machine_id": 1, "is_alarm": False},
        ]

        first = manager.handle_prediction_alarms(85, predictions)
        second = manager.handle_prediction_alarms(85, predictions)

        selections = {
            manager._choose_prediction_anomaly(machine_id, 85)[0]
            for machine_id in range(8)
        }
        expected_anomaly, expected_duration = (
            manager._choose_prediction_anomaly(0, 85)
        )
        self.assertEqual(first["injected_machine_ids"], [0])
        self.assertEqual(
            calls,
            [(0, expected_anomaly.value, expected_duration)],
        )
        self.assertEqual(
            expected_duration,
            MACHINE_ANOMALY_DEFAULT_DURATIONS[expected_anomaly],
        )
        self.assertEqual(selections, set(MachineAnomalyType))
        self.assertEqual(
            first["injected_events"][0]["anomaly_type"],
            expected_anomaly.value,
        )
        self.assertTrue(second["duplicate"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            {
                item["reason"]
                for item in first["skipped_machines"]
            },
            {"active_anomaly", "unknown_machine"},
        )

    def test_prediction_alarm_updates_real_machine_and_creates_events(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
            anomaly_handling_enabled=True,
        )
        manager.simulator = simulator
        manager.state.prepare(2)
        manager.state.selected_dataset = {
            "id": manager.default_dataset_id,
        }
        manager.state.set_running(simulator)

        expected_anomaly, expected_duration = (
            manager._choose_prediction_anomaly(0, 85)
        )
        result = manager.handle_prediction_alarms(
            85,
            [{"machine_id": 0, "is_alarm": True}],
        )

        machine = simulator.machines[0]
        self.assertEqual(result["injected_machine_ids"], [0])
        self.assertEqual(machine.anomaly_type, expected_anomaly.value)
        self.assertEqual(
            machine.recovery_time,
            machine.anomaly_started_at + expected_duration,
        )
        self.assertTrue(
            any(
                isinstance(event, MachineRecoveryEvent)
                and event.machine_id == 0
                for event in simulator.event_queue
            )
        )
        machine_state = next(
            state
            for state in manager.state.snapshot()["machine_states"]
            if state["id"] == 0
        )
        self.assertEqual(machine_state["status"], machine.machine_status)
        self.assertEqual(
            machine_state["anomaly_type"],
            expected_anomaly.value,
        )
        self.assertIn("materials", machine_state)
        self.assertTrue(machine_state["materials"])
        snapshot = manager.state.snapshot()
        self.assertTrue(snapshot["material_catalog"])

    def test_drl_scheduler_can_be_preloaded_and_reused(self):
        created = []

        class FakeScheduler:
            def __init__(self):
                created.append(self)

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
            scheduler_factory=FakeScheduler,
        )

        preloaded = manager.preload_scheduler()

        self.assertIs(preloaded, created[0])
        self.assertIs(manager._get_scheduler(), preloaded)
        self.assertEqual(len(created), 1)

    def test_reoptimization_requires_running_simulation(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )

        with self.assertRaises(ValueError):
            manager.reoptimize(num_samples=1, seed=0)
        with self.assertRaises(ValueError):
            manager.greedy_reoptimize(process_id=1)

    def test_greedy_reoptimization_rebuilds_with_fastest_machine(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        target = next(
            task
            for job in simulator.jobs
            for task in job.tasks
            if (
                task.status in {"pending", "scheduled"}
                and len(task.eligible_machines) > 1
            )
        )
        fastest = min(
            target.eligible_machines,
            key=lambda machine_id: (
                target.processing_times[machine_id],
                machine_id,
            ),
        )
        previous_machine = next(
            machine_id
            for machine_id in reversed(target.eligible_machines)
            if machine_id != fastest
        )
        target.assigned_machine = previous_machine

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        manager.simulator = simulator
        manager.selected_source = manager.datasets_by_id[
            manager.default_dataset_id
        ]
        manager.state.prepare(5)
        manager.state.selected_dataset = {
            "id": manager.default_dataset_id,
        }
        manager.state.set_running(simulator)
        lifecycle = []
        simulator.pause = lambda: lifecycle.append("pause")
        simulator.resume = lambda: lifecycle.append("resume")

        result = manager.greedy_reoptimize(process_id=1)
        command_result = manager.reoptimize_command("Greedy", {})

        self.assertTrue(result["success"])
        self.assertEqual(result["optimizer"], "greedy")
        self.assertEqual(
            result["algorithm"],
            "fastest_available_machine",
        )
        self.assertTrue(result["applied"])
        self.assertIn("moved_operations", result)
        self.assertEqual(
            target.assigned_machine,
            fastest,
        )
        self.assertEqual(command_result["optimizer"], "greedy")
        self.assertEqual(
            lifecycle,
            ["pause", "resume", "pause", "resume"],
        )

    def test_operation_event_contains_animation_data(self):
        simulator = SimpleNamespace(
            jobs=[
                SimpleNamespace(
                    operation_times=[[17.0, 11.0]],
                )
            ]
        )
        event = OperationStartEvent(7, 12, 0, 0, 1)

        payload = serialize_event(event, simulator)

        self.assertEqual(payload["job_id"], 0)
        self.assertEqual(payload["machine_id"], 1)
        self.assertEqual(payload["processing_time"], 11.0)

    def test_display_percent_is_persisted_in_state(self):
        state = DashboardState(display_percent=100)

        state.set_display_percent(150)

        self.assertEqual(state.snapshot()["display_percent"], 150)

    def test_display_percent_range_is_validated(self):
        state = DashboardState()

        with self.assertRaises(ValueError):
            state.set_display_percent(301)

    def test_selected_dataset_starts_simulation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=50,
                realtime=False,
                log_dir=temp_dir,
            )
            started = manager.start(manager.default_dataset_id)
            manager.thread.join(timeout=30)

        self.assertTrue(started)
        self.assertFalse(manager.thread.is_alive())
        self.assertEqual(manager.state.status, "finished")
        self.assertEqual(
            manager.state.selected_dataset["id"],
            manager.default_dataset_id,
        )
        self.assertTrue(
            any(
                operation.get("transport_time", 0) > 0
                for operation in manager.state.plan
            )
        )

    def test_stop_terminates_active_simulation_thread(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=1,
                realtime=True,
                log_dir=temp_dir,
            )
            self.assertTrue(manager.start(manager.default_dataset_id))
            deadline = time.monotonic() + 10
            while (
                manager.state.status != "running"
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            self.assertEqual(manager.state.status, "running")

            result = manager.stop()

            self.assertEqual(result["status"], "stopped")
            self.assertFalse(manager.thread.is_alive())
            self.assertTrue(manager.simulator.stop_event.is_set())

    def test_finished_status_is_published_after_logger_finish(self):
        order = []

        class FakeLogger:
            def __init__(self, log_dir):
                self.log_dir = log_dir

            def start(self, metadata):
                return None

            def record_event(self, event, simulator):
                return None

            def record_reoptimization(self, request, response, simulator):
                return None

            def finish(self, simulator):
                order.append("logger_finish")

            def fail(self, error):
                return None

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=50,
            realtime=False,
        )
        manager.selected_source = manager.datasets_by_id[
            manager.default_dataset_id
        ]
        original_state_finish = manager.state.finish

        def record_state_finish(simulator):
            order.append("state_finish")
            original_state_finish(simulator)

        manager.state.finish = record_state_finish
        with patch("web_app.SimulationRunLogger", FakeLogger):
            manager._run()

        self.assertEqual(order[-2:], ["logger_finish", "state_finish"])
        self.assertEqual(manager.state.status, "finished")

    def test_plan_serializes_transport_fields(self):
        operation = PlannedOperation(
            job_id=2,
            operation_id=3,
            machine_id=4,
            start_time=12,
            end_time=20,
            source_machine=1,
            transport_start=8,
            transport_end=11,
            transport_time=3,
            transport_energy=7,
            transport_segments=[
                {
                    "source_machine": 1,
                    "target_machine": 4,
                    "transport_start": 8,
                    "transport_end": 11,
                    "transport_time": 3,
                    "transport_energy": 7,
                    "completed": False,
                }
            ],
            waiting_time=1,
        )

        payload = serialize_plan([operation])[0]

        self.assertEqual(payload["source_machine"], 1)
        self.assertEqual(payload["transport_start"], 8)
        self.assertEqual(payload["transport_end"], 11)
        self.assertEqual(payload["transport_energy"], 7)
        self.assertEqual(payload["transport_segments"][0]["target_machine"], 4)
        self.assertEqual(payload["waiting_time"], 1)
        self.assertEqual(payload["status"], "scheduled")

    def test_model_reoptimization_updates_remaining_plan(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        schedule = [
            {
                "job_id": job.job_id,
                "operation_index": task.operation_id,
                "operation_id": task.task_id,
                "machine_id": task.eligible_machines[-1],
            }
            for job in simulator.jobs
            for task in job.tasks
        ]

        class FakeScheduler:
            def predict(self, request):
                return {
                    "model": "fake.pt",
                    "num_samples": request["num_samples"],
                    "objectives": {
                        "makespan": 1,
                        "energy": 1,
                        "penalty": 1,
                    },
                    "schedule": schedule,
                }

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
            scheduler_factory=FakeScheduler,
        )
        manager.simulator = simulator
        manager.selected_source = manager.datasets_by_id[
            manager.default_dataset_id
        ]
        manager.state.prepare(5)
        manager.state.selected_dataset = {
            "id": manager.default_dataset_id,
        }
        manager.state.set_running(simulator)
        lifecycle = []
        simulator.pause = lambda: lifecycle.append("pause")
        simulator.resume = lambda: lifecycle.append("resume")

        result = manager.reoptimize_command(
            "DRL",
            {"num_samples": 1, "seed": 0},
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["optimizer"], "drl")
        self.assertEqual(
            result["command_config"],
            {"num_samples": 1, "seed": 0},
        )
        self.assertEqual(result["model"], "fake.pt")
        self.assertGreater(result["unfinished_task_count"], 0)
        self.assertTrue(manager.state.plan)
        self.assertEqual(lifecycle, ["pause", "resume"])

    def test_hls_reoptimization_uses_only_machine_assignments(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        simulator.updateEventQueue()
        while simulator.event_queue and simulator.event_queue[0].timestamp <= 15:
            event = simulator.event_queue.pop(0)
            simulator.curr_time = event.timestamp
            simulator.handleEvent(event)
            simulator.updateEventQueue()

        processing_before = {
            (job.job_id, task.operation_id): task.assigned_machine
            for job in simulator.jobs
            for task in job.tasks
            if task.status == "processing"
        }
        schedule = [
            {
                "job_id": job.job_id,
                "operation_index": task.operation_id,
                "operation_id": task.task_id,
                "machine_id": task.eligible_machines[-1],
                "start_time": 50_000,
                "end_time": 50_010,
                "processing_time": 10,
            }
            for job in simulator.jobs
            for task in job.tasks
        ]
        requests = []

        class FakeHlsScheduler:
            def predict(self, request):
                requests.append(request)
                return {
                    "success": True,
                    "model": "production_scheduling",
                    "device": "cpu",
                    "objectives": {"makespan": 231},
                    "runtime_seconds": 0.01,
                    "seed": request["seed"],
                    "additional_data_used": False,
                    "additional_data_valid": True,
                    "feasible": True,
                    "schedule": schedule,
                }

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
            hls_scheduler_factory=FakeHlsScheduler,
        )
        manager.simulator = simulator
        manager.selected_source = manager.datasets_by_id[
            manager.default_dataset_id
        ]
        manager.state.prepare(5)
        manager.state.selected_dataset = {
            "id": manager.default_dataset_id,
        }
        manager.state.set_running(simulator)
        lifecycle = []
        simulator.pause = lambda: lifecycle.append("pause")
        simulator.resume = lambda: lifecycle.append("resume")

        result = manager.reoptimize_command(
            "HLS",
            {
                "seed": 17,
                "total_time_seconds": 1,
                "population_size": 8,
            },
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["optimizer"], "hls")
        self.assertFalse(result["hls_schedule_times_used"])
        self.assertTrue(result["transport_time_recalculated"])
        self.assertEqual(result["hls_objectives"], {"makespan": 231})
        self.assertEqual(requests[0]["seed"], 17)
        self.assertEqual(requests[0]["total_time_seconds"], 1)
        self.assertEqual(requests[0]["population_size"], 8)
        self.assertTrue(requests[0]["raw_lines"])
        self.assertTrue(requests[0]["additional_lines"])
        self.assertGreater(result["unfinished_task_count"], 0)
        self.assertEqual(
            result["hls_assignment_count"],
            result["unfinished_task_count"],
        )
        self.assertEqual(lifecycle, ["pause", "resume"])

        processing_after = {
            (job.job_id, task.operation_id): task.assigned_machine
            for job in simulator.jobs
            for task in job.tasks
            if task.status == "processing"
        }
        self.assertEqual(processing_after, processing_before)
        planned_times = {
            operation.start_time
            for operation in simulator.planned_operations
        }
        self.assertNotIn(50_000, planned_times)
        self.assertTrue(
            any(
                operation.transport_time > 0
                for operation in simulator.planned_operations
            )
        )

    def test_hls_model_test_runs_without_active_simulation(self):
        requests = []

        class FakeHlsScheduler:
            def predict(self, request):
                requests.append(request)
                return {
                    "success": True,
                    "objectives": {"makespan": 222},
                    "schedule": [],
                }

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
            hls_scheduler_factory=FakeHlsScheduler,
        )

        result = manager.test_hls_model(
            dataset_id=manager.default_dataset_id,
            seed=9,
            total_time_seconds=1,
            search_mode=0.4,
            random_strategy=0.7,
            max_repeat_count=100,
            max_iter_count=12,
            population_size=8,
            tabu_length=5,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["test_type"], "hls")
        self.assertEqual(result["result"]["objectives"]["makespan"], 222)
        self.assertEqual(requests[0]["seed"], 9)
        self.assertEqual(requests[0]["total_time_seconds"], 1)
        self.assertEqual(requests[0]["search_mode"], 0.4)
        self.assertEqual(requests[0]["random_strategy"], 0.7)
        self.assertEqual(requests[0]["max_repeat_count"], 100)
        self.assertEqual(requests[0]["max_iter_count"], 12)
        self.assertEqual(requests[0]["population_size"], 8)
        self.assertEqual(requests[0]["tabu_length"], 5)
        self.assertTrue(requests[0]["raw_lines"].startswith("15\t8\t5"))
        self.assertIsNone(manager.simulator)

    def test_drl_hls_model_test_runs_in_isolated_process(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        worker_result = {
            "success": True,
            "instance_name": manager.default_dataset_id,
            "model": "DRL",
            "objectives": {"makespan": 123},
            "schedule": [],
            "feasible": True,
        }
        completed = SimpleNamespace(
            returncode=0,
            stdout=json.dumps(worker_result),
            stderr="",
        )
        with patch(
            "web_app.subprocess.run",
            return_value=completed,
        ) as run:
            result = manager.test_hls_model(
                dataset_id=manager.default_dataset_id,
                seed=7,
                method="drl",
                total_time_seconds=2,
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["result"]["objectives"]["makespan"], 123)
        command = run.call_args.args[0]
        self.assertIn("model_test_worker.py", command[-1])
        self.assertEqual(
            json.loads(run.call_args.kwargs["input"])["method"],
            "drl",
        )

    def test_lns_model_test_runs_without_active_simulation(self):
        requests = []

        def fake_lns_solver(**request):
            requests.append(request)
            return {
                "success": True,
                "method": "DRL-LNS",
                "delivery_cost": 30,
                "runtime_seconds": 1.2,
                "n_jobs": 15,
                "n_machines": 8,
                "n_operations": 150,
                "objectives": {
                    "makespan": 222,
                    "energy": 1000,
                    "penalty": 30,
                },
                "initial_objectives": {
                    "makespan": 240,
                },
                "lns_iterations": 2,
                "lns_improvements": 1,
                "hypervolume": 1.2345,
                "schedule": [{
                    "job_id": 0,
                    "operation_index": 0,
                    "machine_id": 0,
                    "start_time": 0,
                    "end_time": 10,
                }],
            }

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
            drl_lns_solver_factory=fake_lns_solver,
        )

        with patch(
            "simulator.reoptimization.build_transport_aware_gantt",
            side_effect=lambda schedule, *args, **kwargs: (
                schedule,
                {
                    "makespan": 235,
                    "transport_time": 13,
                    "transport_segments": 1,
                },
            ),
        ):
            result = manager.test_lns_model(
                dataset_id=manager.default_dataset_id,
                process_id=1,
                num_samples=2,
                seed=9,
                timeout=60,
                max_iters=2,
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["test_type"], "lns")
        self.assertEqual(result["process_id"], 1)
        self.assertEqual(result["result"]["objectives"]["makespan"], 222)
        self.assertEqual(requests[0]["seed"], 9)
        self.assertEqual(requests[0]["num_samples"], 2)
        self.assertEqual(requests[0]["timeout"], 60)
        self.assertNotIn(
            "time_limit_sec",
            requests[0]["lns_options"],
        )
        self.assertEqual(requests[0]["lns_options"]["max_iters"], 2)
        self.assertTrue(requests[0]["raw_file"].endswith(".fjs"))
        self.assertEqual(
            result["result"]["gantt_objectives"]["makespan"],
            235,
        )
        self.assertIsNone(manager.simulator)

    def test_lns_batch_runs_each_method_once_per_instance(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        seeds = []

        def fake_task(suite, task):
            seeds.append(task["options"]["seed"])
            run_index = int(task["run_index"])
            objectives = {
                "makespan": 100.0 - run_index,
                "energy": 200.0 + run_index,
                "penalty": 300.0 - run_index,
            }
            return {
                "success": True,
                "dataset_id": task["dataset_id"],
                "method": task["method"],
                "result": {
                    "feasible": True,
                    "seed": task["options"]["seed"],
                    "objectives": objectives,
                    "fifo_objectives": {
                        "makespan": 120.0,
                        "energy": 220.0,
                        "penalty": 320.0,
                    },
                    "pareto_front": [
                        objectives,
                        {
                            "makespan": objectives["makespan"] + 1.0,
                            "energy": objectives["energy"] - 2.0,
                            "penalty": objectives["penalty"],
                        },
                    ],
                },
            }

        manager._run_model_test_batch_task = fake_task
        manager._persist_model_test_batch = lambda *args, **kwargs: None
        manager.model_test_controller = ModelTestParallelController(
            max_workers=2
        )
        response = manager.run_model_test_batch(
            "lns",
            [
                {
                    "dataset_id": manager.default_dataset_id,
                    "method": "lns",
                    "options": {"timeout": 5},
                },
                {
                    "dataset_id": manager.default_dataset_id,
                    "method": "nco",
                    "options": {"timeout": 5},
                },
            ],
        )

        self.assertTrue(response["success"])
        self.assertEqual(response["parallel_workers"], 2)
        self.assertEqual(response["requested_jobs"], 2)
        self.assertEqual(response["run_attempts"], 2)
        self.assertEqual(response["completed_runs"], 2)
        self.assertEqual(
            seeds,
            [LNS_MODEL_TEST_FIXED_SEED] * 2,
        )
        self.assertEqual(len(response["results"]), 2)
        for result in response["results"]:
            self.assertEqual(result["runs_requested"], 1)
            self.assertEqual(result["runs_completed"], 1)
            payload = result["result"]
            self.assertEqual(len(payload["hypervolume_runs"]), 1)
            self.assertEqual(
                payload["hypervolume_method"],
                "hv_single_norm01",
            )
            self.assertEqual(
                payload["hypervolume_normalization"],
                "fifo_spt_ratio",
            )
            self.assertEqual(
                payload["hypervolume_reference"],
                "fifo_spt",
            )
            self.assertTrue(payload["hypervolume_method_front"])
            self.assertGreaterEqual(payload["hypervolume"], 0.0)

    def test_lns_batch_rejects_fifo_spt(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        manager._persist_model_test_batch = lambda *args, **kwargs: None
        with self.assertRaisesRegex(ValueError, "methods must be one of"):
            manager.run_model_test_batch(
                "lns",
                [{
                    "dataset_id": manager.default_dataset_id,
                    "method": "fifo_spt",
                    "options": {},
                }],
            )

    def test_lns_batch_reuses_latest_instance_method_result(self):
        calls = []

        def fake_task(suite, task):
            calls.append((suite, task["dataset_id"], task["method"]))
            return {
                "success": True,
                "dataset_id": task["dataset_id"],
                "method": task["method"],
                "result": {
                    "feasible": True,
                    "objectives": {
                        "makespan": 100.0,
                        "energy": 200.0,
                        "penalty": 50.0,
                    },
                    "fifo_objectives": {
                        "makespan": 100.0,
                        "energy": 200.0,
                        "penalty": 50.0,
                    },
                    "pareto_front": [{
                        "makespan": 100.0,
                        "energy": 200.0,
                        "penalty": 50.0,
                    }],
                },
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=5,
                realtime=False,
                log_dir=temp_dir,
            )
            manager._run_model_test_batch_task = fake_task
            tasks = [{
                "dataset_id": manager.default_dataset_id,
                "method": "lns",
                "options": {"timeout": 5},
            }]
            first = manager.run_model_test_batch("lns", tasks)
            second = manager.run_model_test_batch("lns", tasks)

        self.assertEqual(len(calls), 1)
        self.assertEqual(first["executed_jobs"], 1)
        self.assertEqual(first["reused_jobs"], 0)
        self.assertEqual(second["executed_jobs"], 0)
        self.assertEqual(second["reused_jobs"], 1)
        self.assertNotIn("cache_reused", second["results"][0])

    def test_local_inference_case_runs_packaged_predict_script(self):
        missing_scripts = []
        for kind in ("motor", "screw", "stamping"):
            spec = LOCAL_INFERENCE_SPECS[kind]
            script = spec["root"] / spec["predict_script"]
            if not script.is_file():
                missing_scripts.append(str(script))
        if missing_scripts:
            self.skipTest(
                "Legacy packaged model scripts are unavailable: "
                + ", ".join(missing_scripts)
            )
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            payload = {
                "id": int(command[command.index("--id") + 1]),
                "true_diagnosis": "测试诊断",
                "predictions": [{
                    "model_name": "StageNet",
                    "diagnosis": "测试诊断",
                    "score": 0.9,
                }],
            }
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(payload, ensure_ascii=False),
                stderr="",
            )

        with patch("web_app.subprocess.run", side_effect=fake_run):
            motor = run_local_inference_case(
                "motor",
                1,
                mode="control",
                impact="local_hold",
            )
            screw = run_local_inference_case(
                "screw",
                97,
                mode="model",
            )
            stamping = run_local_inference_case(
                "stamping",
                1,
            )

        self.assertEqual(motor["test_type"], "motor")
        self.assertEqual(motor["case_id"], 1)
        self.assertEqual(motor["result"]["predictions"][0]["score"], 0.9)
        self.assertEqual(screw["test_type"], "screw")
        self.assertEqual(stamping["test_type"], "stamping")
        self.assertIn("--impact", calls[0][0])
        self.assertEqual(
            calls[0][0][calls[0][0].index("--impact") + 1],
            "local_hold",
        )
        self.assertNotIn("--impact", calls[1][0])
        self.assertNotIn("--mode", calls[2][0])
        self.assertNotIn("--impact", calls[2][0])
        self.assertTrue(
            calls[0][0][1].endswith(
                "电机_本地推理/app/run_predict.py"
            )
        )
        self.assertTrue(
            calls[1][0][1].endswith(
                "拧螺丝_本地推理/app/run_predict.py"
            )
        )
        self.assertTrue(
            calls[2][0][1].endswith(
                "冲压液压模型性能测试_20261206/run_predict.py"
            )
        )

    def test_new_local_inference_roots_are_used_for_cases_and_suites(self):
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            if "--id" in command:
                payload = {
                    "id": int(command[command.index("--id") + 1]),
                    "predictions": [],
                }
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(payload, ensure_ascii=False),
                    stderr="",
                )
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "MotorFusionNet: Top-1 656/768 (85.42%) | "
                    "Top-5 737/768 (95.96%) | 两项达标"
                ),
                stderr="",
            )

        expected_roots = {
            "welding": "焊装_本地推理1",
            "coating": "涂装_本地推理1",
            "final_assembly": "总装_本地推理1",
        }
        with patch("web_app.subprocess.run", side_effect=fake_run):
            for kind in expected_roots:
                case_result = run_local_inference_case(
                    kind,
                    LOCAL_INFERENCE_SPECS[kind]["default_case_id"],
                    mode="model",
                )
                self.assertEqual(case_result["test_type"], kind)
                result = run_local_inference_suite(kind)
                self.assertEqual(result["test_type"], f"{kind}_suite")

        for index, (kind, directory) in enumerate(expected_roots.items()):
            case_command, case_kwargs = calls[index * 2]
            suite_command, suite_kwargs = calls[index * 2 + 1]
            self.assertTrue(
                case_command[1].endswith(f"{directory}/run_predict.py")
            )
            self.assertEqual(Path(case_kwargs["cwd"]).name, directory)
            self.assertTrue(
                suite_command[1].endswith(f"{directory}/run_test.py")
            )
            self.assertEqual(Path(suite_kwargs["cwd"]).name, directory)

    def test_stamping_case_runs_all_delivery_methods(self):
        spec = LOCAL_INFERENCE_SPECS["stamping"]
        script = spec["root"] / spec["predict_script"]
        if not script.is_file():
            self.skipTest("Stamping model package is unavailable")
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            top_k = [
                {
                    "code": "cooler_3",
                    "name": "冷却器接近完全失效（3%）",
                    "score": 0.9 - index * 0.1,
                }
                for index in range(5)
            ]
            payload = {
                "true_fault_types": [{
                    "code": "cooler_3",
                    "name": "冷却器接近完全失效（3%）",
                }],
                "predictions": [
                    {
                        "model_name": name,
                        "fault_type_top1": "cooler_3",
                        "top_k": top_k,
                    }
                    for name in (
                        "HPF",
                        "Random Forest",
                        "ConvTimeNet (2025)",
                        "HDTCNet (2025)",
                    )
                ],
            }
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(payload, ensure_ascii=False),
                stderr="",
            )

        with patch("web_app.subprocess.run", side_effect=fake_run):
            result = run_local_inference_case("stamping", 1)

        command = calls[0][0]
        self.assertIn("--method", command)
        self.assertEqual(command[command.index("--method") + 1], "all")
        self.assertEqual(result["result"]["true_label"], "cooler_3")
        self.assertEqual(len(result["result"]["predictions"]), 4)
        self.assertEqual(
            [
                item["model_display_name"]
                for item in result["result"]["predictions"]
            ],
            [
                "HPF",
                "Random Forest",
                "ConvTimeNet（2025）",
                "HDTCNet（2025）",
            ],
        )

    def test_local_inference_suite_parses_full_test_metrics(self):
        completed = SimpleNamespace(
            returncode=0,
            stdout=(
                "训练种子 42 | 完整测试样本 768 | Top-1 ≥75%，Top-5 ≥95%\n"
                "Model-A: Top-1 548/768 (71.35%) | "
                "Top-5 734/768 (95.57%) | 未同时达标\n"
                "Model-B: Top-1 664/768 (86.46%) | "
                "Top-5 741/768 (96.48%) | 两项达标\n"
            ),
            stderr="",
        )
        with patch("web_app.subprocess.run", return_value=completed) as run:
            result = run_local_inference_suite("welding")

        metrics = result["result"]["methods"]
        self.assertEqual(result["test_type"], "welding_suite")
        self.assertEqual(result["result"]["sample_count"], 768)
        self.assertEqual(len(metrics), 2)
        self.assertEqual(metrics[0]["name"], "Model-A")
        self.assertAlmostEqual(metrics[0]["top1_accuracy"], 71.35)
        self.assertFalse(metrics[0]["passed"])
        self.assertTrue(metrics[1]["passed"])
        self.assertTrue(
            run.call_args.args[0][1].endswith(
                "焊装_本地推理1/run_test.py"
            )
        )

    def test_stamping_suite_parses_structured_hydraulic_metrics(self):
        def fake_run(command, **kwargs):
            output_path = Path(
                command[command.index("--output") + 1]
            )
            output_path.write_text(
                json.dumps(
                    {
                        "metric_version": (
                            "complete-diagnosis-top5-full-coverage-v3"
                        ),
                        "thresholds": {
                            "diagnosis_accuracy": 0.75,
                            "top5_full_coverage": 0.95,
                        },
                        "conditions": {
                            "10db": {
                                "ours": {
                                    "name": "HPF",
                                    "method": "ours",
                                    "original_test_cycles": 422,
                                    "abnormal_cycles": 412,
                                    "diagnosis_hits": 394,
                                    "diagnosis_accuracy": 0.9563,
                                    "top5_full_coverage_hits": 411,
                                    "top5_full_coverage": 0.9977,
                                    "top5_accuracy": 0.9977,
                                    "meets_thresholds": True,
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(
                returncode=0,
                stdout="structured suite complete",
                stderr="",
            )

        with patch("web_app.subprocess.run", side_effect=fake_run):
            result = run_local_inference_suite("stamping")

        self.assertEqual(result["test_type"], "stamping_suite")
        self.assertEqual(result["result"]["sample_count"], 422)
        self.assertEqual(result["result"]["condition"], "10db")
        self.assertEqual(result["result"]["seed"], 31001)
        self.assertEqual(result["result"]["seed_label"], "噪声种子")
        self.assertEqual(result["result"]["methods"][0]["name"], "HPF")
        self.assertEqual(
            result["result"]["metric_mode"],
            "complete_diagnosis_top5_full_coverage",
        )
        self.assertAlmostEqual(
            result["result"]["methods"][0]["diagnosis_accuracy"],
            95.63,
        )
        self.assertAlmostEqual(
            result["result"]["methods"][0]["top5_full_coverage"],
            99.77,
        )
        self.assertEqual(
            result["result"]["methods"][0]["diagnosis_count"],
            394,
        )
        self.assertTrue(result["result"]["methods"][0]["passed"])

    def test_local_inference_model_http_endpoint(self):
        calls = []
        suite_calls = []

        class FakeManager:
            state = SimpleNamespace()

            def test_local_inference_model(
                self,
                kind,
                case_id,
                mode="control",
                impact=None,
            ):
                calls.append((kind, case_id, mode, impact))
                return {
                    "success": True,
                    "test_type": kind,
                    "case_id": case_id,
                    "result": {"predictions": []},
                }

            def test_local_inference_suite(self, kind):
                suite_calls.append(kind)
                return {
                    "success": True,
                    "test_type": f"{kind}_suite",
                    "result": {"methods": []},
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            payloads = []
            inference_cases = (
                ("motor", 1, "control", "local_hold"),
                ("screw", 97, "control", "local_hold"),
                ("stamping", 1, None, None),
                ("welding", 1, "model", None),
                ("coating", 25, "model", None),
                ("final_assembly", 98, "model", None),
            )
            for kind, case_id, mode, impact in inference_cases:
                body = {"case_id": case_id}
                if mode is not None:
                    body["mode"] = mode
                if impact is not None:
                    body["impact"] = impact
                request = urllib.request.Request(
                    (
                        "http://127.0.0.1:"
                        f"{server.server_address[1]}/api/model-test/{kind}"
                    ),
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    payloads.append(
                        json.loads(response.read().decode("utf-8"))
                    )
            for kind, _, _, _ in inference_cases:
                request = urllib.request.Request(
                    (
                        "http://127.0.0.1:"
                        f"{server.server_address[1]}"
                        f"/api/model-test/{kind}/batch"
                    ),
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    payloads.append(
                        json.loads(response.read().decode("utf-8"))
                    )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(
            [item["test_type"] for item in payloads],
            [
                "motor",
                "screw",
                "stamping",
                "welding",
                "coating",
                "final_assembly",
                "motor_suite",
                "screw_suite",
                "stamping_suite",
                "welding_suite",
                "coating_suite",
                "final_assembly_suite",
            ],
        )
        self.assertEqual(calls, [
            ("motor", 1, "control", "local_hold"),
            ("screw", 97, "control", "local_hold"),
            ("stamping", 1, "control", None),
            ("welding", 1, "model", None),
            ("coating", 25, "model", None),
            ("final_assembly", 98, "model", None),
        ])
        self.assertEqual(
            suite_calls,
            [
                "motor",
                "screw",
                "stamping",
                "welding",
                "coating",
                "final_assembly",
            ],
        )

    def test_hls_model_test_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def test_hls_model(self, **kwargs):
                calls.append(kwargs)
                return {
                    "success": True,
                    "test_type": "hls",
                    "result": {"objectives": {"makespan": 123}},
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/model-test/hls"
                ),
                data=json.dumps(
                    {
                        "dataset_id": "demo",
                        "seed": 7,
                        "total_time_seconds": 2,
                        "search_mode": 0.4,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["success"])
        self.assertEqual(payload["result"]["objectives"]["makespan"], 123)
        self.assertEqual(
            calls,
            [{
                "dataset_id": "demo",
                "method": "hls",
                "seed": 7,
                "total_time_seconds": 2,
                "search_mode": 0.4,
            }],
        )

    def test_parallel_model_test_batch_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def run_model_test_batch(self, **kwargs):
                calls.append(kwargs)
                return {
                    "success": True,
                    "suite": kwargs["suite"],
                    "parallel_workers": 4,
                    "completed_jobs": 2,
                    "failed_jobs": 0,
                    "results": [
                        {"success": True, "method": "hls"},
                        {"success": True, "method": "nsga2"},
                    ],
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        tasks = [
            {
                "dataset_id": "demo",
                "method": "hls",
                "options": {"total_time_seconds": 2},
            },
            {
                "dataset_id": "demo",
                "method": "nsga2",
                "options": {"total_time_seconds": 2},
            },
        ]
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/model-test/batch"
                ),
                data=json.dumps(
                    {
                        "suite": "hls",
                        "tasks": tasks,
                        "process_id": 1,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["success"])
        self.assertEqual(payload["parallel_workers"], 4)
        self.assertEqual(len(payload["results"]), 2)
        self.assertEqual(
            calls,
            [{
                "suite": "hls",
                "tasks": tasks,
                "process_id": 1,
            }],
        )

    def test_model_test_batch_persists_latest_result_per_model(self):
        class FakeController:
            def run(self, tasks, runner):
                results = []
                for task in tasks:
                    failed = task["method"] == "drl"
                    results.append(
                        {
                            "success": not failed,
                            "dataset_id": task["dataset_id"],
                            "method": task["method"],
                            "error": "DRL test failure" if failed else None,
                            "result": {
                                "model": task["method"],
                                "objectives": {"makespan": 100},
                            },
                        }
                    )
                return results, {
                    "requested_jobs": len(tasks),
                    "completed_jobs": sum(
                        result["success"] for result in results
                    ),
                    "failed_jobs": sum(
                        not result["success"] for result in results
                    ),
                    "elapsed_seconds": 0.1,
                    "parallel_workers": 2,
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=5,
                realtime=False,
                log_dir=temp_dir,
                model_test_controller=FakeController(),
            )
            result = manager.run_model_test_batch(
                "hls",
                [
                    {
                        "dataset_id": "d1",
                        "method": "hls",
                        "options": {"seed": 1},
                    },
                    {
                        "dataset_id": "d2",
                        "method": "hls",
                        "options": {"seed": 1},
                    },
                    {
                        "dataset_id": "d1",
                        "method": "drl",
                        "options": {"seed": 1},
                    },
                ],
            )

            latest = Path(result["persistence"]["root"])
            index = json.loads(
                (latest / "index.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(index["models"]),
                {"hls__hls__p1", "hls__drl__p1"},
            )
            hls_payload = json.loads(
                (
                    latest / "models" / "hls__hls__p1.json"
                ).read_text(encoding="utf-8")
            )
            drl_payload = json.loads(
                (
                    latest / "models" / "hls__drl__p1.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(hls_payload["datasets"]),
                {"d1", "d2"},
            )
            self.assertEqual(
                len(hls_payload["latest_run"]["results"]),
                2,
            )
            latest_csv_path = Path(index["latest_csv"])
            self.assertEqual(
                latest_csv_path,
                latest / "hls_latest.csv",
            )
            self.assertTrue(latest_csv_path.is_file())
            with latest_csv_path.open(
                encoding="utf-8-sig",
                newline="",
            ) as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(
                {
                    (row["dataset_id"], row["method"])
                    for row in csv_rows
                },
                {
                    ("d1", "hls"),
                    ("d2", "hls"),
                    ("d1", "drl"),
                },
            )
            self.assertFalse(
                (latest / "models" / "hls__hls__p1.csv").exists()
            )
            self.assertFalse(drl_payload["datasets"]["d1"]["success"])
            self.assertEqual(
                drl_payload["datasets"]["d1"]["error"],
                "DRL test failure",
            )

    def test_model_test_history_csv_is_loaded_for_charts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "model_test"
            history_dir = root / "history_demo"
            history_dir.mkdir(parents=True)
            (history_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "history_id": "history_demo",
                        "suite": "hls",
                        "label": "演示历史测试",
                        "created_at": "2026-12-11",
                        "seed": 42,
                        "budget_seconds": 60,
                        "rounds": [1, 2],
                        "results_csv": "all_runs.csv",
                    }
                ),
                encoding="utf-8",
            )
            with (history_dir / "all_runs.csv").open(
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "round",
                        "instance",
                        "method",
                        "success",
                        "makespan",
                        "seed",
                        "schedule_hash",
                        "runtime_seconds",
                        "error",
                    ],
                )
                writer.writeheader()
                for round_index in (1, 2):
                    for method, makespan in (
                        ("hls", 40),
                        ("drl", 42),
                    ):
                        writer.writerow(
                            {
                                "round": round_index,
                                "instance": "AMJS.T2.001",
                                "method": method,
                                "success": True,
                                "makespan": makespan,
                                "seed": 42,
                                "schedule_hash": f"{method}-hash",
                                "runtime_seconds": 1.0,
                                "error": "",
                            }
                        )

            manager = object.__new__(SimulationManager)
            manager.model_test_history_root = root
            histories = manager.list_model_test_histories("hls")
            self.assertEqual(len(histories), 1)
            self.assertEqual(
                histories[0]["history_id"],
                "history_demo",
            )

            aggregate = manager.load_model_test_history("history_demo")
            self.assertEqual(len(aggregate["results"]), 2)
            self.assertEqual(
                aggregate["execution"]["requested_jobs"],
                2,
            )
            by_method = {
                item["method"]: item
                for item in aggregate["results"]
            }
            self.assertEqual(
                by_method["hls"]["result"]["objectives"]["makespan"],
                40.0,
            )
            self.assertEqual(
                by_method["hls"]["result"]["history_runs"],
                2,
            )
            self.assertTrue(
                by_method["hls"]["result"][
                    "history_schedule_consistent"
                ]
            )

            first_round = manager.load_model_test_history(
                "history_demo",
                round_number=1,
            )
            self.assertEqual(first_round["round"], 1)
            self.assertEqual(len(first_round["results"]), 2)

    def test_model_test_batch_reuses_manifest_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=5,
                realtime=False,
                log_dir=temp_dir,
            )
            history_dir = (
                Path(temp_dir)
                / "model_test"
                / "history"
                / "hls"
            )
            history_dir.mkdir(parents=True)
            (history_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "history_id": "hls_history_test",
                        "suite": "hls",
                        "label": "HLS 测试历史",
                        "rounds": [],
                        "results_csv": "hls_history.csv",
                    }
                ),
                encoding="utf-8",
            )
            with (history_dir / "hls_history.csv").open(
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "round",
                        "instance",
                        "method",
                        "success",
                        "makespan",
                        "seed",
                        "schedule_hash",
                        "runtime_seconds",
                        "error",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "round": 1,
                        "instance": manager.default_dataset_id,
                        "method": "hls",
                        "success": True,
                        "makespan": 123,
                        "seed": HLS_MODEL_TEST_FIXED_SEED,
                        "schedule_hash": "history-schedule",
                        "runtime_seconds": 60,
                        "error": "",
                    }
                )

            calls = []

            def fake_run(suite, task):
                calls.append((suite, task))
                raise AssertionError("history result should be reused")

            manager._run_model_test_batch_task = fake_run
            manager._persist_model_test_batch = (
                lambda *args, **kwargs: None
            )
            response = manager.run_model_test_batch(
                "hls",
                [
                    {
                        "dataset_id": manager.default_dataset_id,
                        "method": "hls",
                        "options": {"seed": 7},
                    }
                ],
            )

        self.assertEqual(calls, [])
        self.assertEqual(response["executed_jobs"], 0)
        self.assertEqual(response["reused_jobs"], 1)
        self.assertEqual(
            response["results"][0]["result"]["objectives"]["makespan"],
            123.0,
        )

    def test_model_test_history_http_endpoints(self):
        class FakeManager:
            state = SimpleNamespace()

            def list_model_test_histories(self, suite=None):
                return [
                    {
                        "history_id": "history_demo",
                        "suite": suite,
                        "label": "演示历史测试",
                        "rounds": [1, 2],
                    }
                ]

            def load_model_test_history(
                self,
                history_id,
                round_number=None,
            ):
                return {
                    "success": True,
                    "history_id": history_id,
                    "round": round_number,
                    "results": [{"success": True, "method": "hls"}],
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(
                f"{base}/api/model-test/history?suite=hls",
                timeout=5,
            ) as response:
                histories = json.loads(
                    response.read().decode("utf-8")
                )
            with urllib.request.urlopen(
                (
                    f"{base}/api/model-test/history/"
                    "history_demo?round=1"
                ),
                timeout=5,
            ) as response:
                loaded = json.loads(
                    response.read().decode("utf-8")
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(histories["success"])
        self.assertEqual(
            histories["histories"][0]["history_id"],
            "history_demo",
        )
        self.assertTrue(loaded["success"])
        self.assertEqual(loaded["round"], "1")

    def test_lns_model_test_http_endpoint_rejects_drl(self):
        manager = SimpleNamespace(state=SimpleNamespace())
        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            manager,
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/model-test/lns"
                ),
                data=json.dumps(
                    {
                        "dataset_id": "demo",
                        "method": "drl",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(caught.exception.code, 400)
        payload = json.loads(
            caught.exception.read().decode("utf-8")
        )
        self.assertIn(
            "method must be one of: lns, nco, nsga2, nsga3",
            payload["error"],
        )

    def test_lns_model_test_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def test_lns_model(self, **kwargs):
                calls.append(kwargs)
                return {
                    "success": True,
                    "test_type": "lns",
                    "result": {
                        "objectives": {
                            "makespan": 123,
                            "energy": 456,
                            "penalty": 7,
                        },
                    },
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/model-test/lns"
                ),
                data=json.dumps(
                    {
                        "dataset_id": "demo",
                        "process_id": 1,
                        "num_samples": 2,
                        "seed": 42,
                        "timeout": 60,
                        "max_iters": 2000,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["success"])
        self.assertEqual(payload["result"]["objectives"]["makespan"], 123)
        self.assertEqual(
            calls,
            [{
                "dataset_id": "demo",
                "process_id": 1,
                "solver_root": (
                    MODEL_TEST_LNS_METHOD_SOURCES["lns"]["solver_root"]
                ),
                "config_path": (
                    MODEL_TEST_LNS_METHOD_SOURCES["lns"]["config_path"]
                ),
                "num_samples": 2,
                "seed": 42,
                "timeout": 60,
                "max_iters": 2000,
            }],
        )

    def test_anomaly_model_test_does_not_inject_events(self):
        calls = []

        class FakeDetectionData:
            def predict(self, t, machine_count=None):
                calls.append((t, machine_count))
                return {
                    "t": t,
                    "machine_count": machine_count,
                    "predictions": [],
                }

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        manager.detection_data_by_process[2] = FakeDetectionData()

        result = manager.test_anomaly_model(
            process_id=2,
            t=85,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["test_type"], "anomaly")
        self.assertEqual(result["process_id"], 2)
        self.assertEqual(result["machine_count"], 6)
        self.assertEqual(calls, [(85, 6)])
        self.assertIsNone(manager.simulator)

    def test_detailed_anomaly_model_test_returns_visualization_bundle(self):
        calls = []

        class FakeDetailedDetectionData:
            protocol = "legacy"

            def meta(self):
                return {
                    "contract": {
                        "window_size": 100,
                        "step": 2,
                        "prediction_horizon": 20,
                        "time_step": 20,
                        "features": ["TP2", "TP3"],
                        "model_input_shape": [1, 2, 100],
                    },
                    "ml": {"threshold": 0.93},
                }

            def machines(self):
                return {
                    "machines": [
                        {"machine_id": 0, "T": 100},
                        {"machine_id": 1, "T": 110},
                    ],
                }

            def predict_one(self, machine_id, t):
                calls.append(("predict", machine_id, t))
                return {
                    "machine_id": machine_id,
                    "t": t,
                    "t_effective": t,
                    "prediction_horizon": 20,
                    "probability": 0.96,
                    "threshold": 0.93,
                    "is_alarm": True,
                    "model": {
                        "loaded": True,
                        "device": "cpu",
                        "error": None,
                    },
                }

            def window(self, machine_id, t):
                calls.append(("window", machine_id, t))
                return {
                    "T": 100,
                    "window": {
                        "features": ["TP2", "TP3"],
                        "data": [[1, 2] for _ in range(100)],
                    },
                }

            def truth(self, machine_id, t):
                calls.append(("truth", machine_id, t))
                return {
                    "label": 0,
                    "warn": 1,
                    "next_anomaly_t": 87,
                }

            def stream(self, machine_id, from_t, count):
                calls.append(("stream", machine_id, from_t, count))
                return {
                    "frames": [
                        {
                            "t": from_t + index,
                            "label": int(index >= 2),
                            "warn": 1,
                        }
                        for index in range(count)
                    ],
                }

            def events(self, machine_id):
                calls.append(("events", machine_id))
                return {
                    "count": 1,
                    "events": [{"start": 87, "end": 98, "duration": 12}],
                }

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        fake_detection = FakeDetailedDetectionData()
        manager.detection_data = fake_detection
        manager.detection_data_by_process[1] = fake_detection

        payload = manager.test_anomaly_model(
            process_id=1,
            t=85,
            machine_id=0,
        )
        result = payload["result"]

        self.assertTrue(payload["success"])
        self.assertEqual(payload["machine_id"], 0)
        self.assertEqual(result["model"]["name"], "MetroPT CNN-LSTM")
        self.assertEqual(result["window"]["window"]["data"][0], [1, 2])
        self.assertEqual(result["summary"]["probability"], 0.96)
        self.assertEqual(result["summary"]["future_fault_count"], 18)
        self.assertEqual(result["summary"]["next_event_delta"], 2)
        self.assertEqual(result["events"]["count"], 1)
        self.assertEqual(
            calls,
            [
                ("predict", 0, 85),
                ("window", 0, 85),
                ("truth", 0, 85),
                ("stream", 0, 85, 20),
                ("events", 0),
            ],
        )
        self.assertIsNone(manager.simulator)

    def test_detection_sources_are_configured_per_process(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )

        self.assertEqual(
            manager.detection_data_for_process(1).base_url,
            "http://127.0.0.1:8076",
        )
        self.assertEqual(
            manager.detection_data_for_process(1).protocol,
            "mfddt",
        )
        self.assertEqual(
            manager.detection_data_for_process(2).base_url,
            "http://127.0.0.1:8078",
        )
        self.assertEqual(
            manager.detection_data_for_process(2).protocol,
            "mfddt",
        )
        self.assertEqual(
            manager.detection_data_for_process(3).base_url,
            "http://127.0.0.1:8079",
        )
        self.assertEqual(
            manager.detection_data_for_process(4).base_url,
            "http://127.0.0.1:8080",
        )
        with self.assertRaises(ValueError):
            manager.detection_data_for_process(5)

    def test_hls_reoptimization_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def hls_reoptimize(
                self,
                seed=0,
                process_id=1,
                wait_for_animation=False,
                **options,
            ):
                calls.append(
                    {
                        "seed": seed,
                        "process_id": process_id,
                        **options,
                    }
                )
                return {"success": True, "optimizer": "hls"}

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/reoptimize/hls"
                ),
                data=json.dumps(
                    {
                        "seed": 9,
                        "process_id": 3,
                        "total_time_seconds": 2,
                        "population_size": 12,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(payload["optimizer"], "hls")
        self.assertEqual(
            calls,
            [
                {
                    "seed": 9,
                    "process_id": 3,
                    "total_time_seconds": 2,
                    "population_size": 12,
                }
            ],
        )

    def test_lns_reoptimization_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def lns_reoptimize(
                self,
                process_id=1,
                wait_for_animation=False,
                **options,
            ):
                calls.append(
                    {
                        "process_id": process_id,
                        "options": options,
                    }
                )
                return {"success": True, "optimizer": "drl_lns"}

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/reoptimize/lns"
                ),
                data=json.dumps(
                    {
                        "process_id": 3,
                        "num_samples": 1,
                        "seed": 11,
                        "max_iters": 2,
                        "timeout": 60,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(payload["optimizer"], "drl_lns")
        self.assertEqual(
            calls,
            [
                {
                    "process_id": 3,
                    "options": {
                        "num_samples": 1,
                        "seed": 11,
                        "max_iters": 2,
                        "timeout": 60,
                    },
                }
            ],
        )

    def test_canonical_reoptimization_http_endpoints(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def greedy_reoptimize(
                self,
                process_id=1,
                wait_for_animation=False,
            ):
                calls.append(("greedy", process_id))
                return {"success": True, "optimizer": "greedy"}

            def reoptimize(
                self,
                process_id=1,
                wait_for_animation=False,
                **options,
            ):
                calls.append(("drl", process_id))
                return {"success": True, "optimizer": "drl"}

            def hls_reoptimize(
                self,
                process_id=1,
                wait_for_animation=False,
                **options,
            ):
                calls.append(("hls", process_id))
                return {"success": True, "optimizer": "hls"}

            def construction_reoptimize(
                self,
                process_id=1,
                wait_for_animation=False,
                **options,
            ):
                calls.append(("iac", process_id))
                return {"success": True, "optimizer": "construction"}

            def lns_reoptimize(
                self,
                process_id=1,
                wait_for_animation=False,
                **options,
            ):
                calls.append(("lns", process_id))
                return {"success": True, "optimizer": "drl_lns"}

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            for method, process_id in (
                ("greedy", 1),
                ("drl", 2),
                ("hls", 3),
                ("iac", 4),
                ("lns", 5),
            ):
                request = urllib.request.Request(
                    f"{base}/api/reoptimize/{method}",
                    data=json.dumps(
                        {"process_id": process_id}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(
                    request,
                    timeout=5,
                ) as response:
                    self.assertEqual(
                        response.status,
                        200,
                    )
            for old_endpoint in (
                "/api/greedy-reoptimize",
                "/api/reoptimize",
                "/api/hls-reoptimize",
                "/api/influence-aware-reoptimize",
                "/api/construction-reoptimize",
                "/api/drl-lns-reoptimize",
            ):
                request = urllib.request.Request(
                    f"{base}{old_endpoint}",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(request, timeout=5)
                self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(
            calls,
            [
                ("greedy", 1),
                ("drl", 2),
                ("hls", 3),
                ("iac", 4),
                ("lns", 5),
            ],
        )

    def test_greedy_reoptimization_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def greedy_reoptimize(
                self,
                process_id=1,
                wait_for_animation=False,
            ):
                calls.append(process_id)
                return {"success": True, "optimizer": "greedy"}

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/reoptimize/greedy"
                ),
                data=json.dumps({"process_id": 3}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(payload["optimizer"], "greedy")
        self.assertEqual(calls, [3])

    def test_reoptimization_command_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def reoptimize_command(
                self,
                method,
                config,
                process_id=1,
            ):
                calls.append(
                    {
                        "method": method,
                        "config": config,
                        "process_id": process_id,
                    }
                )
                return {
                    "success": True,
                    "optimizer": str(method).lower(),
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/reoptimize-command"
                ),
                data=json.dumps(
                    {
                        "method": "DRL",
                        "process_id": 2,
                        "config": {
                            "num_samples": 2,
                            "seed": 5,
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(payload["optimizer"], "drl")
        self.assertEqual(
            calls,
            [
                {
                    "method": "DRL",
                    "config": {"num_samples": 2, "seed": 5},
                    "process_id": 2,
                }
            ],
        )

    def test_reoptimization_command_validates_method_and_config(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )

        with self.assertRaises(ValueError):
            manager.reoptimize_command("unknown", {})
        with self.assertRaises(ValueError):
            manager.reoptimize_command("DRL", {"unsupported": 1})
        with self.assertRaises(ValueError):
            manager.reoptimize_command("HLS", ["invalid"])
        with self.assertRaises(ValueError):
            manager.reoptimize_command("Greedy", {"unsupported": 1})

    def test_drl_lns_reoptimization_command_dispatches_config(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        with patch(
            "web_app.run_lns_reoptimization",
            return_value={
                "success": True,
                "optimizer": "drl_lns",
            },
        ) as reoptimize:
            result = manager.reoptimize_command(
                "DRL-LNS",
                {
                    "num_samples": 1,
                    "seed": 11,
                    "max_iters": 2,
                },
                process_id=2,
            )

        reoptimize.assert_called_once_with(
            manager,
            process_id=2,
            wait_for_animation=False,
            num_samples=1,
            seed=11,
            max_iters=2,
        )
        self.assertEqual(result["optimizer"], "drl_lns")
        self.assertEqual(result["command_config"]["max_iters"], 2)

    def test_long_failure_method_mapping(self):
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        manager.simulator = SimpleNamespace(seed=7)
        expected = {
            "DRL": ("DRL", {"num_samples": 1, "seed": 7}),
            "LNS": ("LNS", {"timeout": 30}),
            "HLS": ("HLS", {"total_time_seconds": 20}),
            "IAC": (
                "IAC",
                {"method": "InfluenceAwareConstruct"},
            ),
            "Greedy": ("Greedy", {}),
        }
        for method, request in expected.items():
            manager.long_failure_reoptimization_method = method
            self.assertEqual(
                manager._long_failure_reoptimization_request(),
                request,
            )

    def test_event_rescheduling_uses_configured_methods(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "rescheduling.json"
            config = json.loads(
                Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8")
            )
            config["paths"]["dataset_root"] = str(
                Path(DEFAULT_CONFIG_PATH).parent
                / config["paths"]["dataset_root"]
            )
            config["rescheduling"] = {
                "manual_job_insertion_method": "HLS",
                "auto_job_insertion_method": "LNS",
                "job_cancellation_method": "DRL",
                "order_cancellation_method": "IAC",
            }
            config_path.write_text(
                json.dumps(config),
                encoding="utf-8",
            )
            cases = (
                (
                    "manual_insert",
                    "HLS",
                    {"total_time_seconds": 20},
                    lambda manager: manager.submit_random_jobs(
                        seed=7,
                        process_id=2,
                    ),
                ),
                (
                    "auto_insert",
                    "LNS",
                    {"timeout": 30},
                    lambda manager: manager.submit_random_jobs(
                        seed=8,
                        order_source="auto",
                        process_id=2,
                    ),
                ),
                (
                    "job_cancel",
                    "DRL",
                    {"num_samples": 1, "seed": 42},
                    lambda manager: manager.cancel_job(
                        0,
                        process_id=2,
                    ),
                ),
                (
                    "order_cancel",
                    "IAC",
                    {"method": "InfluenceAwareConstruct"},
                    lambda manager: manager.cancel_orders(
                        ["T+0"],
                        process_id=2,
                    ),
                ),
                (
                    "single_order_cancel",
                    "IAC",
                    {"method": "InfluenceAwareConstruct"},
                    lambda manager: manager.cancel_order(
                        0,
                        process_id=2,
                    ),
                ),
            )

            for label, method, expected_config, invoke in cases:
                with self.subTest(case=label):
                    simulator = Simulator(realtime=False, speed=50)
                    simulator.log_tag = False
                    simulator.init()
                    simulator.updateEventQueue()
                    manager = SimulationManager(
                        config_path=config_path,
                        speed=50,
                        realtime=False,
                    )
                    manager.simulator = simulator
                    manager.state.prepare(50)
                    manager.state.set_running(simulator)
                    with patch.object(
                        manager,
                        "reoptimize_command",
                        return_value={"success": True},
                    ) as reoptimize:
                        result = invoke(manager)

                    reoptimize.assert_called_once()
                    args, kwargs = reoptimize.call_args
                    self.assertEqual(args[0], method)
                    self.assertEqual(args[1], expected_config)
                    self.assertEqual(kwargs["process_id"], 2)
                    self.assertFalse(kwargs["wait_for_animation"])
                    self.assertEqual(result["success"], True)
                    self.assertEqual(result["reschedule_method"], method)

    def test_job_detail_payload_includes_order_operations_and_machines(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        manager.simulator = simulator
        manager.state.prepare(5)
        manager.state.set_running(simulator)

        payload = manager.get_job_detail(0)
        job = payload["job"]

        self.assertTrue(payload["success"])
        self.assertEqual(job["job_id"], 0)
        self.assertEqual(job["operation_count"], 10)
        self.assertEqual(job["status"], "processing")
        self.assertEqual(len(payload["operations"]), 10)
        self.assertEqual(payload["order"]["order_id"], "T+0")
        self.assertTrue(payload["related_machines"])
        self.assertIn("progress_percent", job)
        self.assertIn("planned_start", payload["operations"][0])
        self.assertIn("actual_start", payload["operations"][0])
        with self.assertRaises(KeyError):
            manager.get_job_detail(len(simulator.jobs))

    def test_job_detail_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def get_job_detail(self, job_id):
                calls.append(job_id)
                return {
                    "success": True,
                    "job": {"job_id": int(job_id)},
                    "operations": [{"operation_id": 0}],
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            with urllib.request.urlopen(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/jobs/7"
                ),
                timeout=5,
            ) as response:
                payload = json.loads(
                    response.read().decode("utf-8")
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["success"])
        self.assertEqual(payload["job"]["job_id"], 7)
        self.assertEqual(calls, ["7"])

    def test_submit_random_job_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def submit_random_jobs(self, seed=0, process_id=1):
                calls.append(seed)
                return {
                    "success": True,
                    "optimizer": "dynamic_job_submit",
                    "new_jobs": [{"job_id": 15}],
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/jobs/submit"
                ),
                data=json.dumps({"seed": 12}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(payload["new_jobs"][0]["job_id"], 15)
        self.assertEqual(calls, [12])

    def test_auto_job_submission_http_endpoint(self):
        calls = []
        auto_state = {
            "enabled": True,
            "triggered": False,
            "count": 0,
            "threshold": 5,
        }

        class FakeManager:
            state = SimpleNamespace(
                snapshot=lambda: {
                    "auto_job_submission": auto_state,
                }
            )

            def set_auto_job_submission(self, enabled):
                calls.append(enabled)
                auto_state["enabled"] = enabled

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/auto-job-submission"
                ),
                data=json.dumps({"enabled": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["ok"])
        self.assertEqual(calls, [True])
        self.assertEqual(
            payload["auto_job_submission"],
            auto_state,
        )

    def test_auto_machine_anomaly_http_endpoint(self):
        calls = []
        auto_state = {
            "enabled": True,
            "interval": 50,
            "count": 0,
            "next_time": 50,
            "last": None,
        }

        class FakeManager:
            def set_auto_machine_anomaly(self, enabled):
                calls.append(enabled)
                auto_state["enabled"] = enabled
                return {
                    "ok": True,
                    "auto_machine_anomaly": auto_state,
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/auto-machine-anomaly"
                ),
                data=json.dumps({"enabled": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["ok"])
        self.assertEqual(calls, [True])
        self.assertEqual(
            payload["auto_machine_anomaly"],
            auto_state,
        )

    def test_pause_and_resume_running_simulation(self):
        calls = []

        class FakeSimulator:
            def pause(self):
                calls.append("pause")

            def resume(self):
                calls.append("resume")

        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
        )
        manager.simulator = FakeSimulator()
        manager.state.status = "running"

        paused = manager.set_paused(True)
        resumed = manager.set_paused(False)

        self.assertTrue(paused["paused"])
        self.assertEqual(paused["status"], "paused")
        self.assertFalse(resumed["paused"])
        self.assertEqual(resumed["status"], "running")
        self.assertEqual(calls, ["pause", "resume"])

    def test_pause_http_endpoint(self):
        calls = []

        class FakeManager:
            state = SimpleNamespace()

            def set_paused(self, paused):
                calls.append(paused)
                return {
                    "success": True,
                    "paused": paused,
                    "status": "paused" if paused else "running",
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/pause"
                ),
                data=json.dumps({"paused": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["success"])
        self.assertTrue(payload["paused"])
        self.assertEqual(calls, [True])

    def test_stop_http_endpoint(self):
        calls = []

        class FakeManager:
            def stop(self):
                calls.append(True)
                return {
                    "success": True,
                    "status": "stopped",
                    "stopped": True,
                }

        server, thread = create_dashboard_server(
            "127.0.0.1",
            0,
            FakeManager(),
        )
        try:
            request = urllib.request.Request(
                (
                    "http://127.0.0.1:"
                    f"{server.server_address[1]}/api/stop"
                ),
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                payload = json.loads(response.read().decode("utf-8"))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertTrue(payload["success"])
        self.assertEqual(payload["status"], "stopped")
        self.assertEqual(calls, [True])


if __name__ == "__main__":
    unittest.main()
