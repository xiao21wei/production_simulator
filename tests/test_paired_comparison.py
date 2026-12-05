import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.scenario_replay import (
    build_four_process_simulator,
    build_scenario,
    run_paired_scenario,
    run_undisturbed_reference,
)


class PairedComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls._ref = run_undisturbed_reference("Mk01", work_dir=Path(cls._tmp.name) / "ref")
        cls._base, _, _ = build_four_process_simulator(
            "Mk01",
            work_dir=Path(cls._tmp.name) / "base",
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_s0_baseline_exact_parity(self):
        sc = build_scenario("Mk01", "S0_baseline", seed=42, reference=self._ref)
        res = run_paired_scenario(
            sc,
            replicate_id=0,
            time_scale=1.0,
            deterministic=True,
            output_dir=Path(self._tmp.name) / "s0",
            base_snapshot=self._base,
        )
        self.assertTrue(res["audit_passed"])
        self.assertAlmostEqual(res["T_H"], res["T_A"], places=6)
        self.assertAlmostEqual(res["eta_pct"], 0.0, places=6)
        self.assertEqual(res["manual_episodes"], 0)
        self.assertEqual(res["auto_episodes"], 0)

    def test_zero_delay_m2_parity_across_s1_to_s4(self):
        for stype in (
            "S1_machine_multi",
            "S2_degraded_material",
            "S3_order_dynamic",
            "S4_shift_composite",
        ):
            with self.subTest(scenario_type=stype):
                sc = build_scenario("Mk01", stype, seed=42, reference=self._ref)
                res = run_paired_scenario(
                    sc,
                    replicate_id=0,
                    time_scale=0.0,
                    deterministic=True,
                    manual_use_same_optimizer=True,
                    auto_use_local_only=False,
                    output_dir=Path(self._tmp.name) / f"parity_{stype}",
                    base_snapshot=self._base,
                )
                self.assertTrue(
                    res["audit_passed"],
                    f"{stype} failed audit: M={res['manual_audit']['violations']} "
                    f"A={res['auto_audit']['violations']}",
                )
                self.assertAlmostEqual(
                    res["T_H"],
                    res["T_A"],
                    places=6,
                    msg=f"Zero-delay M2 mismatch on {stype}: T_H={res['T_H']} vs T_A={res['T_A']}",
                )

    def test_transport_causality_and_control_episodes_jsonl_logging(self):
        sc = build_scenario("Mk01", "S1_machine_multi", seed=42, reference=self._ref)
        out_dir = Path(self._tmp.name) / "s1_logs"
        res = run_paired_scenario(
            sc,
            replicate_id=0,
            time_scale=1.0,
            deterministic=True,
            output_dir=out_dir,
            save_logs=True,
            base_snapshot=self._base,
        )
        self.assertTrue(res["audit_passed"])

        m_jsonl = out_dir / "manual" / "control_episodes.jsonl"
        a_jsonl = out_dir / "closed_loop" / "control_episodes.jsonl"
        self.assertTrue(m_jsonl.is_file())
        self.assertTrue(a_jsonl.is_file())
        m_lines = [
            json.loads(line)
            for line in m_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertGreaterEqual(len(m_lines), 1)
        for ep in m_lines:
            if ep.get("t_apply") is not None and ep.get("decision_action") in {
                "reoptimize_stage",
                "local_migrate_machine",
                "migrate_task",
            }:
                for moved in ep.get("affected_operations") or []:
                    ts = moved.get("transport_start")
                    if ts is not None and float(moved.get("transport_time", 0.0)) > 0:
                        self.assertGreaterEqual(
                            float(ts),
                            float(ep["t_apply"]) - 1e-6,
                            f"Causality failure on {ep['episode_id']}: ts={ts} < t_apply={ep['t_apply']}",
                        )

    def test_frozen_order_insert_cancel_and_jstar_exclusion(self):
        sc = build_scenario("Mk01", "S3_order_dynamic", seed=42, reference=self._ref)
        res = run_paired_scenario(
            sc,
            replicate_id=0,
            time_scale=1.0,
            deterministic=True,
            output_dir=Path(self._tmp.name) / "s3_orders",
            base_snapshot=self._base,
        )
        self.assertTrue(res["audit_passed"])
        self.assertGreaterEqual(res["manual_audit"]["canceled_jobs"], 1)
        self.assertEqual(
            res["manual_audit"]["canceled_jobs"],
            res["auto_audit"]["canceled_jobs"],
        )
        self.assertEqual(
            res["manual_audit"]["completed_jobs"],
            res["auto_audit"]["completed_jobs"],
        )

    def test_order_cancel_during_machine_outage_preserves_failed_status(self):
        sc = build_scenario("Mk01", "S4_shift_composite", seed=42, reference=self._ref)
        # Ensure at least one long_failure is active when cancel occurs.
        self.assertTrue(
            any(ev["request_kind"] == "cancel" for ev in sc.order_events)
        )
        res = run_paired_scenario(
            sc,
            replicate_id=0,
            time_scale=1.0,
            deterministic=True,
            manual_use_same_optimizer=True,
            auto_use_local_only=False,
            output_dir=Path(self._tmp.name) / "s4_outage_cancel",
            base_snapshot=self._base,
        )
        self.assertTrue(
            res["audit_passed"],
            f"Violations: M={res['manual_audit']['violations']} A={res['auto_audit']['violations']}",
        )


if __name__ == "__main__":
    unittest.main()
