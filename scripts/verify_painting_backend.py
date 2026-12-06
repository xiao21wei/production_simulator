"""Verify production-simulator integration against live painting and KG services."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from urllib.request import Request, urlopen

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledge_graph.visualization import build_process_graph
from simulator.config import DEFAULT_CONFIG_PATH
from simulator.detection_data import MachineDetectionDataProvider
from simulator.kg_client import KnowledgeGraphClient
from simulator.simulator import Simulator
from web_app import SimulationManager, create_dashboard_server


def request_json(base_url, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        base_url + path, data=data,
        headers={} if data is None else {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def verify(detection_url, kg_url):
    provider = MachineDetectionDataProvider(base_url=detection_url, protocol="painting")
    kg = KnowledgeGraphClient(base_url=kg_url, timeout=30)
    manager = SimulationManager(config_path=DEFAULT_CONFIG_PATH, speed=5, realtime=False, kg_client=kg)
    source = manager.datasets_by_id[manager.default_dataset_id]
    manager.selected_source = source
    manager.detection_data_by_process[3] = provider
    server, thread = create_dashboard_server("127.0.0.1", 0, manager)
    dashboard_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        metadata = request_json(dashboard_url, "/api/detection/meta?process_id=3")
        assert metadata["protocol"] == "painting"
        assert len(metadata["selected_features"]) == 40
        assert metadata["contract"]["model_input_shape"] == [12, 40]
        mappings = {item["candidateID"]: item for item in metadata["class_mapping"]}
        assert len(mappings) == 29
        graph = request_json(dashboard_url, "/api/knowledge-graph/graph?process=3")
        graph_cases = {node["data"]["caseID"] for node in graph["nodes"] if node["type"] == "case"}
        assert graph_cases == {item["caseID"] for item in mappings.values() if item["isAnomaly"]}
        catalog = request_json(dashboard_url, "/api/kg/catalog?process_id=3")
        assert {item["fault_class"] for item in catalog["processes"]["3"]} == set(mappings) - {"Normal"}
        assert build_process_graph(3)["statistics"]["caseCount"] == 28

        samples = {"Normal": (0, 0)}
        machine_zero_events = provider.events(0)["events"]
        for machine_id in range(metadata["machines"]["max_machines"]):
            for event in provider.events(machine_id)["events"]:
                samples.setdefault(event["fault_type"], (machine_id, event["start"]))
            if set(samples) == set(mappings):
                break
        assert set(samples) == set(mappings)
        for label, (machine_id, t) in samples.items():
            result = manager.test_anomaly_model(
                process_id=3, machine_id=machine_id, machine_count=50, t=t,
            )["result"]
            prediction = result["predictions"][0]
            assert result["truth"]["label_name"] == label
            assert result["model"]["protocol"] == "painting"
            assert len(result["window"]["window"]["data"]) == 12
            assert len(result["window"]["window"]["data"][0]) == 40
            assert prediction["raw_fault_class"] == ("normal" if label == "Normal" else label)
            inferred = request_json(dashboard_url, "/api/kg/infer", {
                "process_id": 3, "machine_id": machine_id,
                "raw_fault_class": prediction["raw_fault_class"],
                "active_fault_labels": prediction["active_fault_labels"],
                "confidence": prediction["probability"],
                "sensor_summary": prediction["sensor_summary"],
                "fault_event_id": prediction["fault_event_id"],
            })
            assert inferred["matched_case"]["case_id"] == mappings[label]["caseID"]
            assert abs(inferred["confidence"] - prediction["probability"]) < 0.000051
            assert inferred["evidence_summary"]["unavailable_count"] == 0
            for field in ("severity_level", "anomaly_type", "recommended_duration", "duration_range"):
                assert inferred["decision"][field] == prediction[field]

        grades = {}
        for event in machine_zero_events:
            grades.setdefault(event["severity_level"], event)
        assert set(grades) == {"L1", "L2", "L3", "L4"}
        for grade, event in sorted(grades.items()):
            t = event["start"]
            payload = request_json(dashboard_url, "/api/model-test/anomaly", {
                "process_id": 3, "machine_id": 0, "t": t,
            })
            assert payload["result"]["summary"]["severity_level"] == grade
            assert "future" not in payload["result"]
            simulation = Simulator(realtime=False)
            simulation.log_tag = False
            simulation.init(
                file_path=source["raw_file"],
                additional_file_path=source["additional_file"],
                process_sources=source["processes"],
                process_chain=True,
            )
            manager.simulator = simulation
            manager.state.prepare(5)
            manager.state.selected_dataset = {"id": manager.default_dataset_id}
            manager.state.set_running(simulation)
            prediction = provider.predict_one(0, t)
            injected = manager.handle_prediction_alarms(t, [prediction], process_id=3)
            assert len(injected["injected_events"]) == 1, injected
            applied = injected["injected_events"][0]
            assert applied["kg_summary"]["case_id"] == event["case_id"]
            assert applied["kg_summary"]["severity_level"] == grade
            assert applied["anomaly_type"] == event["anomaly_type"]
            assert applied["anomaly_duration"] == prediction["recommended_duration"]
            assert applied["knowledge_decision"]["source"] == "remote_knowledge_graph"
        return {
            "classes_verified": len(samples),
            "painting_graph_cases": len(graph_cases),
            "disposal_grades_verified": sorted(grades),
            "model": metadata["ml"]["model_name"],
            "model_input_shape": metadata["contract"]["model_input_shape"],
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detection-url", default="http://127.0.0.1:8079")
    parser.add_argument("--kg-url", default="http://127.0.0.1:8081")
    args = parser.parse_args()
    print(json.dumps(verify(args.detection_url, args.kg_url), ensure_ascii=False, indent=2))
