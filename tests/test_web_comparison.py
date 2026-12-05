import json
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.comparison_service import PairedComparisonService
from simulator.config import DEFAULT_CONFIG_PATH
from simulator.scenario_replay import (
    build_scenario,
    run_undisturbed_reference,
    save_scenario_suite,
)
from web_app import SimulationManager, create_dashboard_server


def _http_get(url):
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, dict(resp.headers), resp.read()


def _http_post_json(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class WebComparisonTest(unittest.TestCase):
    def test_static_comparison_assets_and_no_forbidden_word(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=2,
                realtime=False,
                log_dir=tmp,
            )
            server, thread = create_dashboard_server("127.0.0.1", 0, manager)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                st_h, _, raw_h = _http_get(f"{base}/")
                st_a, _, raw_a = _http_get(f"{base}/app.js")
                st_c, _, raw_c = _http_get(f"{base}/control_comparison.js")
                st_s, _, raw_s = _http_get(f"{base}/control_comparison.css")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

        html = raw_h.decode("utf-8")
        app_js = raw_a.decode("utf-8")
        cmp_js = raw_c.decode("utf-8")
        cmp_css = raw_s.decode("utf-8")

        self.assertEqual(st_h, 200)
        self.assertEqual(st_a, 200)
        self.assertEqual(st_c, 200)
        self.assertEqual(st_s, 200)

        for marker in (
            'id="comparison-view-button"',
            'id="comparison-page"',
            'id="control-trace-tab"',
            'id="control-trace-view"',
            'id="control-mode-select"',
            'id="human-time-scale-select"',
            'id="cmp-main-chart"',
            'id="cmp-detail-chart"',
        ):
            self.assertIn(marker, html)
        self.assertIn("window.ControlComparison", app_js)
        self.assertIn("/api/comparison/run", cmp_js)
        self.assertIn(".comparison-page", cmp_css)
        self.assertNotIn("仿真", html)
        self.assertNotIn("仿真", app_js)
        self.assertNotIn("仿真", cmp_js)

    def test_control_config_get_and_post_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=5,
                realtime=False,
                log_dir=tmp,
            )
            server, thread = create_dashboard_server("127.0.0.1", 0, manager)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                status, _, raw = _http_get(f"{base}/api/control/config")
                self.assertEqual(status, 200)
                cfg = json.loads(raw.decode("utf-8"))
                self.assertEqual(cfg["mode"], "closed_loop")

                status, res = _http_post_json(
                    f"{base}/api/control/config",
                    {
                        "mode": "manual",
                        "time_scale": 1.5,
                        "deterministic": True,
                        "planner_count": 2,
                    },
                )
                self.assertEqual(status, 200)
                self.assertTrue(res["success"])
                self.assertEqual(res["mode"], "manual")
                self.assertAlmostEqual(res["human_control"]["time_scale"], 1.5)
                self.assertEqual(res["human_control"]["planner_count"], 2)

                status_bad, bad = _http_post_json(
                    f"{base}/api/control/config",
                    {"mode": "invalid_mode"},
                )
                self.assertEqual(status_bad, 400)
                self.assertFalse(bad["success"])

                status_neg, neg = _http_post_json(
                    f"{base}/api/control/config",
                    {"time_scale": -0.5},
                )
                self.assertEqual(status_neg, 400)
                self.assertFalse(neg["success"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_live_manual_mode_records_5stage_episodes_and_order_ops(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=30.0,
                real_time_step=0.05,
                realtime=True,
                log_dir=tmp,
            )
            mk01_id = next(
                d["id"] for d in manager.datasets if "Mk01" in d["id"]
            )
            started = manager.start(
                dataset_id=mk01_id,
                control_mode="manual",
                time_scale=0.5,
            )
            self.assertTrue(started)
            try:
                deadline = time.monotonic() + 10.0
                while (
                    manager.state.status != "running"
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                self.assertEqual(manager.state.status, "running")

                # Wait briefly so simulation advances past t=0, then inject anomaly, insert, cancel.
                time.sleep(0.25)
                anom_res = manager.handle_machine_anomaly(
                    0,
                    "long_failure",
                    30,
                    disposal_method="reoptimize",
                )
                self.assertEqual(anom_res.get("control_mode"), "manual")
                self.assertTrue(anom_res.get("deferred_to_human_workflow"))

                ins_res = manager.submit_random_jobs(seed=7)
                self.assertEqual(ins_res.get("control_mode"), "manual")
                self.assertTrue(ins_res.get("deferred_to_human_workflow"))

                can_res = manager.cancel_jobs([0])
                self.assertEqual(can_res.get("control_mode"), "manual")
                self.assertTrue(can_res.get("deferred_to_human_workflow"))

                # Accelerate finish to collect complete episode lifecycle.
                manager.set_speed(800.0)
                finish_deadline = time.monotonic() + 15.0
                while (
                    manager.state.status not in {"finished", "failed", "stopped"}
                    and time.monotonic() < finish_deadline
                ):
                    time.sleep(0.05)

                snap = manager.state.snapshot()
                self.assertEqual(snap["status"], "finished", snap.get("error"))
                self.assertEqual(snap["control_mode"], "manual")
                ctrl = snap["control"]
                self.assertEqual(ctrl["mode"], "manual")
                eps = ctrl["episodes"]
                self.assertGreaterEqual(len(eps), 3)
                cats = {ep["category"] for ep in eps}
                self.assertTrue(
                    {"machine_anomaly", "order_insert", "order_cancel"}.issubset(cats),
                    f"Expected anomaly+insert+cancel episodes, got {cats}",
                )
                self.assertGreater(ctrl["summary"]["mean_response_lag"], 0.0)
                self.assertIn("planner_0", ctrl["calendar_bookings"])
            finally:
                manager.stop()

    def test_comparison_suite_run_status_export_and_saved_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref = run_undisturbed_reference("Mk01", work_dir=tmp_path / "ref")
            suite = [
                build_scenario("Mk01", "S0_baseline", seed=42, reference=ref, work_dir=tmp_path / "b0"),
                build_scenario("Mk01", "S1_machine_multi", seed=42, reference=ref, work_dir=tmp_path / "b1"),
            ]
            suite_file = save_scenario_suite(suite, tmp_path / "suite_v1.json")

            manager = SimulationManager(
                config_path=DEFAULT_CONFIG_PATH,
                speed=5,
                realtime=False,
                log_dir=tmp_path / "logs",
            )
            manager.comparison_service = PairedComparisonService(
                DEFAULT_CONFIG_PATH,
                suite_path=suite_file,
                screening_dir=PROJECT_ROOT / "log" / "paired_screening",
            )
            server, thread = create_dashboard_server("127.0.0.1", 0, manager)
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                st, _, raw = _http_get(f"{base}/api/comparison/suite")
                self.assertEqual(st, 200)
                info = json.loads(raw.decode("utf-8"))
                self.assertTrue(info["suite_exists"])
                self.assertEqual(len(info["scenarios"]), 2)
                self.assertEqual(info["config"]["reoptimization_method"], "Greedy")

                st_r, start_res = _http_post_json(
                    f"{base}/api/comparison/run",
                    {
                        "mode": "suite",
                        "time_scale": 1.0,
                        "deterministic": True,
                        "replicates": 1,
                        "include_ablation": True,
                    },
                )
                self.assertEqual(st_r, 200)
                job_id = start_res["job"]["job_id"]

                deadline = time.monotonic() + 30.0
                job = None
                while time.monotonic() < deadline:
                    _, _, sraw = _http_get(
                        f"{base}/api/comparison/status?job_id={job_id}"
                    )
                    job = json.loads(sraw.decode("utf-8"))
                    if job["status"] in {"completed", "failed"}:
                        break
                    time.sleep(0.1)
                self.assertIsNotNone(job)
                self.assertEqual(job["status"], "completed", job.get("error"))
                self.assertEqual(len(job["records"]), 2)
                self.assertEqual(len(job["ablation"]), 1)
                self.assertTrue(all(r["audit_passed"] for r in job["records"]))
                s0 = next(r for r in job["records"] if r["scenario_type"] == "S0_baseline")
                self.assertAlmostEqual(s0["T_H"], s0["T_A"], places=6)
                self.assertAlmostEqual(s0["eta_pct"], 0.0, places=6)

                for fmt in ("json", "csv", "md"):
                    st_e, hdrs, body_e = _http_get(
                        f"{base}/api/comparison/export?job_id={job_id}&format={fmt}"
                    )
                    self.assertEqual(st_e, 200)
                    self.assertIn("attachment;", hdrs.get("Content-Disposition", ""))
                    txt = body_e.decode("utf-8-sig" if fmt == "csv" else "utf-8")
                    self.assertTrue(len(txt) > 50)
                    if fmt == "json":
                        parsed = json.loads(txt)
                        self.assertEqual(parsed["job_id"], job_id)
                    elif fmt == "csv":
                        self.assertIn("scenario_id,dataset_id,scenario_type", txt)
                    else:
                        self.assertIn("eta_pct", txt.replace("η (%)", "eta_pct"))

                # Saved screening loader
                st_sv, _, raw_sv = _http_get(f"{base}/api/comparison/saved-screening")
                self.assertEqual(st_sv, 200)
                sv_job = json.loads(raw_sv.decode("utf-8"))
                self.assertEqual(sv_job["status"], "completed")
                self.assertEqual(len(sv_job["records"]), 130)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
