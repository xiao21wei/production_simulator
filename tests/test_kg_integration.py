import json
import unittest
import urllib.error
import urllib.request
from types import SimpleNamespace

from simulator.config import DEFAULT_CONFIG_PATH
from simulator.kg_client import (
    KnowledgeGraphClient,
    normalize_kg_fault_context,
)
from simulator.simulator import Simulator
from web_app import SimulationManager, create_dashboard_server


class FakeKGClient:
    def __init__(self, available=True):
        self.enabled = True
        self.available = available
        self.infer_calls = []

    def health(self):
        return {
            "status": "ok" if self.available else "unavailable",
            "enabled": True,
            "total_cases": 61,
        }

    def overview(self):
        return {"total_cases": 61, "processes": []} if self.available else None

    def catalog(self, process_id=None):
        if not self.available:
            return None
        pid = str(process_id or 1)
        return {
            "processes": {
                pid: [
                    {
                        "fault_class": "Cooler_3",
                        "sample_sensor_summary": {
                            "CE": 20.7,
                            "TS1": 54.6,
                        },
                    }
                ]
            }
        }

    def graph(self, process_id=1, severity="all"):
        if not self.available:
            return None
        return {
            "mode": "panorama",
            "process_id": int(process_id),
            "severity_filter": severity,
            "nodes": [{"id": f"PROC_{process_id}", "name": "工艺中心"}],
            "links": [],
            "categories": [],
        }

    def case(self, case_id):
        if not self.available:
            return None
        return {"case_id": case_id, "name": "示例案例"}

    def infer(self, payload, force=False):
        self.infer_calls.append(payload)
        if not self.available:
            return None
        pid = int(payload["process_id"])
        ctx = payload.get("context", {})
        if pid == 3:
            if ctx.get("has_transferred_workpieces"):
                sev, atype, dur, cid = "L3", "medium_failure", 20, "CASE-20261113-97003"
            elif ctx.get("machine_status") == "idle" and ctx.get("pending_count", 0) == 0:
                sev, atype, dur, cid = "L1", "degraded", 15, "CASE-20261113-97001"
            else:
                sev, atype, dur, cid = "L2", "short_failure", 10, "CASE-20261113-97002"
        else:
            sev, atype, dur, cid = "L3", "medium_failure", 20, "CASE-20261113-98002"

        return {
            "record_id": f"KG-REC-{len(self.infer_calls)}",
            "process_id": pid,
            "process_name": {1: "冲压", 2: "焊装", 3: "涂装", 4: "总装"}.get(pid, "工艺"),
            "machine_id": payload["machine_id"],
            "raw_fault_class": payload["raw_fault_class"],
            "decision": {
                "severity_code": int(sev[1]),
                "severity_level": sev,
                "severity_name": "严重" if sev == "L3" else "一般",
                "anomaly_type": atype,
                "anomaly_type_cn": atype,
                "recommended_duration": dur,
                "disposal_method": "migrate",
                "duration_range": [5, 35],
                "disposal_summary": "知识图谱处置",
            },
            "matched_case": {
                "case_id": cid,
                "case_name": "知识图谱测试案例",
                "fault_class": payload["raw_fault_class"],
                "base_severity": sev,
                "severity_basis": "按现场上下文与图谱基准融合判定",
                "adjustment_reason": "测试调节依据",
            },
            "evidence_checks": [
                {
                    "metric_key": "CE",
                    "label": "冷却效率",
                    "unit": "%",
                    "current_value": 20.7,
                    "reference_value": 47.6,
                    "status": "matched",
                    "matched": True,
                    "note": "显著偏离",
                }
            ],
            "evidence_summary": {
                "matched_count": 1,
                "checked_count": 1,
                "match_ratio": 1.0,
                "verdict": "物理证据完全吻合",
            },
            "sop_steps": [
                {"step": 1, "action_type": "Containment", "measure_name": "隔离与追溯", "description": "隔离工位"},
                {"step": 2, "action_type": "Diagnosis", "measure_name": "故障鉴别", "description": "核查参数"},
                {"step": 3, "action_type": "Correction", "measure_name": "纠正与授权", "description": "更换部件"},
                {"step": 4, "action_type": "Verification", "measure_name": "独立复核", "description": "复核恢复"},
            ],
            "reasoning_subgraph": {
                "mode": "reasoning",
                "nodes": [{"id": "NODE_EQUIPMENT", "name": "M0"}],
                "links": [],
                "categories": [],
                "feedback_node_id": "NODE_FEEDBACK_LOOP",
            },
        }


class KGIntegrationTest(unittest.TestCase):
    def _make_real_manager(self, kg_client):
        sim = Simulator(realtime=False)
        sim.log_tag = False
        sim.init()
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=5,
            realtime=False,
            anomaly_handling_enabled=True,
            kg_client=kg_client,
        )
        manager.simulator = sim
        manager.state.prepare(5)
        manager.state.selected_dataset = {"id": manager.default_dataset_id}
        manager.state.set_running(sim)
        orig_handle = sim.handleEvent

        def _record_handle(event):
            handled = orig_handle(event)
            if handled is not False:
                manager.state.record_event(event, sim)
            return handled

        sim.handleEvent = _record_handle
        return manager, sim

    def test_kg_drives_severity_and_deduplicates_fault_event_id(self):
        fake_kg = FakeKGClient(available=True)
        manager, sim = self._make_real_manager(fake_kg)

        pred = {
            "machine_id": 0,
            "is_alarm": True,
            "anomaly_score": 0.98,
            "anomaly_type": "short_failure",
            "recommended_duration": 10,
            "raw_fault_class": "Cooler_3",
            "active_fault_labels": ["Cooler_3"],
            "sensor_summary": {"CE": 20.7, "TS1": 54.6},
            "fault_event_id": "p1_m0_c0_10_30",
        }
        res1 = manager.handle_prediction_alarms(10, [pred], process_id=1)
        self.assertEqual(res1["injected_machine_ids"], [0])
        ev = res1["injected_events"][0]
        # KG overrides anomaly_type from short_failure to medium_failure (L3, dur=20)
        self.assertEqual(ev["anomaly_type"], "medium_failure")
        self.assertEqual(ev["anomaly_duration"], 20)
        self.assertEqual(ev["disposal_method"], "migrate")
        self.assertEqual(ev["kg_summary"]["case_id"], "CASE-20261113-98002")
        self.assertEqual(ev["kg_summary"]["matched_evidence_count"], 1)
        self.assertEqual(ev["kg_summary"]["disposal_method"], "migrate")
        self.assertEqual(
            ev["knowledge_decision"]["source"],
            "remote_knowledge_graph",
        )
        self.assertEqual(
            ev["knowledge_decision"]["matched_cases"][0]["case_id"],
            "CASE-20261113-98002",
        )

        # Check state.events contains kg_summary for frontend /api/state
        anomaly_evs = [
            e for e in manager.state.events if e.get("id") == ev["event_id"]
        ]
        self.assertEqual(len(anomaly_evs), 1)
        self.assertEqual(anomaly_evs[0]["kg_summary"]["severity_level"], "L3")

        # Simulate machine recovery then query get_kg_event -> feedback_status becomes recovered
        kg_ev_active = manager.get_kg_event(ev["event_id"])
        self.assertEqual(kg_ev_active["feedback_status"], "in_progress")
        sim.machines[0].anomaly_type = None
        sim.machines[0].machine_status = "idle"
        sim.curr_time = float(ev["recovery_time"]) + 1.0
        kg_ev_done = manager.get_kg_event(ev["event_id"])
        self.assertEqual(kg_ev_done["feedback_status"], "recovered")

        # Polling another timestamp inside the same fault_event_id must be skipped
        res2 = manager.handle_prediction_alarms(15, [pred], process_id=1)
        self.assertEqual(res2["injected_machine_ids"], [])
        self.assertEqual(
            res2["skipped_machines"][0]["reason"],
            "duplicate_fault_event",
        )

    def test_kg_unavailable_falls_back_gracefully(self):
        fake_kg = FakeKGClient(available=False)
        manager, _ = self._make_real_manager(fake_kg)

        pred = {
            "machine_id": 0,
            "is_alarm": True,
            "anomaly_score": 0.91,
            "anomaly_type": "short_failure",
            "recommended_duration": 10,
            "raw_fault_class": "Cooler_3",
            "fault_event_id": "p1_m0_c0_40_50",
        }
        res = manager.handle_prediction_alarms(40, [pred], process_id=1)
        self.assertEqual(res["injected_machine_ids"], [0])
        self.assertEqual(res["injected_events"][0]["anomaly_type"], "short_failure")
        self.assertEqual(res["injected_events"][0]["disposal_method"], "wait")
        self.assertIsNone(res["injected_events"][0]["kg_summary"])
        self.assertEqual(
            res["injected_events"][0]["knowledge_decision"]["source"],
            "type_mapping",
        )

    def test_management_kg_context_normalizes_event_and_truth_formats(self):
        self.assertEqual(
            normalize_kg_fault_context(
                "cooler=20,valve=90,pump=2,accum=115",
                ["health"],
            ),
            (
                "Cooler_20+Valve_90+Pump_2+Accumulator_115",
                [
                    "Cooler_20",
                    "Valve_90",
                    "Pump_2",
                    "Accumulator_115",
                ],
            ),
        )
        self.assertEqual(
            normalize_kg_fault_context(
                "303:玻璃纤维含量降低",
                ["303:玻璃纤维含量降低"],
            ),
            ("303", ["303"]),
        )
        self.assertEqual(
            normalize_kg_fault_context(
                "normal",
                ["Normal", "000"],
            ),
            (None, []),
        )
        self.assertEqual(
            normalize_kg_fault_context("FWC_10", ["FWC_10"]),
            ("FWC_10", ["FWC_10"]),
        )

    def test_management_prediction_sends_only_normalized_kg_class(self):
        fake_kg = FakeKGClient(available=True)
        manager, _ = self._make_real_manager(fake_kg)

        result = manager.handle_prediction_alarms(
            55,
            [
                {
                    "machine_id": 0,
                    "is_alarm": True,
                    "anomaly_type": "short_failure",
                    "raw_fault_class": (
                        "cooler=20,valve=90,pump=2,accum=115"
                    ),
                    "active_fault_labels": [
                        "normal",
                        "cooler=20",
                    ],
                }
            ],
            process_id=1,
            normalize_fault_classes=True,
        )

        self.assertEqual(len(fake_kg.infer_calls), 1)
        self.assertEqual(
            fake_kg.infer_calls[0]["raw_fault_class"],
            "Cooler_20+Valve_90+Pump_2+Accumulator_115",
        )
        self.assertEqual(
            fake_kg.infer_calls[0]["active_fault_labels"],
            [
                "Cooler_20",
                "Valve_90",
                "Pump_2",
                "Accumulator_115",
            ],
        )
        self.assertEqual(result["injected_machine_ids"], [0])

    def test_management_healthy_prediction_skips_kg_404(self):
        fake_kg = FakeKGClient(available=True)
        manager, _ = self._make_real_manager(fake_kg)

        result = manager.handle_prediction_alarms(
            55,
            [
                {
                    "machine_id": 0,
                    "is_alarm": True,
                    "anomaly_type": "short_failure",
                    "raw_fault_class": "normal",
                    "active_fault_labels": ["Normal", "000"],
                }
            ],
            process_id=1,
            normalize_fault_classes=True,
        )

        self.assertEqual(fake_kg.infer_calls, [])
        self.assertEqual(result["injected_machine_ids"], [0])
        self.assertEqual(
            result["injected_events"][0]["knowledge_decision"]["source"],
            "type_mapping",
        )

    def test_management_kg_failure_uses_detection_fallback(self):
        fake_kg = FakeKGClient(available=False)
        manager, _ = self._make_real_manager(fake_kg)

        result = manager.handle_prediction_alarms(
            55,
            [
                {
                    "machine_id": 0,
                    "is_alarm": True,
                    "anomaly_type": "short_failure",
                    "recommended_duration": 10,
                    "raw_fault_class": (
                        "cooler=20,valve=90,pump=2,accum=115"
                    ),
                }
            ],
            process_id=1,
            normalize_fault_classes=True,
        )

        self.assertEqual(len(fake_kg.infer_calls), 1)
        self.assertEqual(result["injected_machine_ids"], [0])
        self.assertEqual(
            result["injected_events"][0]["anomaly_type"],
            "short_failure",
        )
        self.assertEqual(
            result["injected_events"][0]["knowledge_decision"]["source"],
            "type_mapping",
        )

    def test_every_detection_alarm_attempts_kg_inference(self):
        fake_kg = FakeKGClient(available=True)
        manager, _ = self._make_real_manager(fake_kg)

        prediction = {
            "machine_id": 0,
            "is_alarm": True,
            "anomaly_type": "short_failure",
            "recommended_duration": 10,
        }
        result = manager.handle_prediction_alarms(
            55,
            [prediction],
            process_id=1,
        )

        self.assertEqual(len(fake_kg.infer_calls), 1)
        injected = result["injected_events"][0]
        self.assertEqual(injected["anomaly_type"], "medium_failure")
        self.assertEqual(injected["anomaly_duration"], 20)
        self.assertEqual(injected["disposal_method"], "migrate")
        self.assertEqual(
            injected["knowledge_decision"]["source"],
            "remote_knowledge_graph",
        )

    def test_kg_decision_controls_type_duration_and_disposal(self):
        class DecisionOverrideClient(FakeKGClient):
            def infer(self, payload, force=False):
                result = super().infer(payload, force=force)
                result["decision"].update(
                    {
                        "anomaly_type": "medium_failure",
                        "recommended_duration": 23,
                        "disposal_method": "wait",
                    }
                )
                return result

        manager, _ = self._make_real_manager(DecisionOverrideClient())
        result = manager.handle_prediction_alarms(
            60,
            [
                {
                    "machine_id": 0,
                    "is_alarm": True,
                    "raw_fault_class": "Cooler_3",
                }
            ],
            process_id=1,
        )

        event = result["injected_events"][0]
        self.assertEqual(event["anomaly_type"], "medium_failure")
        self.assertEqual(event["anomaly_duration"], 23)
        self.assertEqual(event["disposal_method"], "wait")

    def test_manual_machine_anomaly_uses_kg_catalog_decision(self):
        fake_kg = FakeKGClient()
        manager, _ = self._make_real_manager(fake_kg)

        result = manager.insert_machine_anomaly_from_kg(
            1,
            process_id=1,
            insert_source="manual",
        )

        self.assertEqual(fake_kg.infer_calls[0]["raw_fault_class"], "Cooler_3")
        self.assertEqual(result["anomaly_type"], "medium_failure")
        self.assertEqual(result["anomaly_duration"], 20)
        self.assertEqual(result["disposal_method"], "migrate")
        self.assertEqual(
            result["kg_summary"]["severity_level"],
            "L3",
        )

    def test_kg_http_proxy_endpoints(self):
        fake_kg = FakeKGClient(available=True)
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
            kg_client=fake_kg,
        )
        server, thread = create_dashboard_server("127.0.0.1", 0, manager)
        port = server.server_address[1]
        try:
            for path in (
                "/api/kg/health",
                "/api/kg/overview",
                "/api/kg/catalog?process_id=1",
                "/api/kg/graph?process_id=3&severity=all",
                "/api/kg/case?case_id=CASE-20261113-97001",
                "/api/kg/records?process_id=1&limit=5",
            ):
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}{path}", timeout=5
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIsInstance(json.loads(resp.read().decode("utf-8")), dict)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/kg/infer",
                data=json.dumps(
                    {
                        "process_id": 3,
                        "machine_id": 0,
                        "raw_fault_class": "Air leak",
                        "context": {"machine_status": "idle", "pending_count": 0},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["decision"]["severity_level"], "L1")

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/api/kg/event?event_id=9999",
                    timeout=5,
                )
            self.assertEqual(ctx.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_kg_client_circuit_breaker_when_disabled(self):
        client = KnowledgeGraphClient(enabled=False)
        self.assertEqual(client.health()["status"], "disabled")
        self.assertIsNone(client.infer({"process_id": 1, "raw_fault_class": "Cooler_3"}))
