import unittest
import json
from pathlib import Path

from knowledge_graph.visualization import build_process_graph


class KnowledgeGraphVisualizationTest(unittest.TestCase):
    def test_graph_contains_display_statistics_and_case_details(self):
        graph = build_process_graph("冲压")

        self.assertEqual(graph["process"]["name"], "冲压")
        self.assertIn("液压机", graph["process"]["description"])
        self.assertEqual(graph["statistics"]["caseCount"], 10)
        self.assertEqual(graph["statistics"]["sourceCount"], 10)
        self.assertEqual(graph["statistics"]["nodeCount"], 26)
        self.assertGreater(graph["statistics"]["edgeCount"], 0)
        self.assertEqual(
            sum(graph["statistics"]["severityDistribution"].values()),
            10,
        )

        case = next(
            node for node in graph["nodes"] if node["type"] == "case"
        )
        self.assertIn("riskPriorityNumber", case["data"])
        self.assertIn("processAssignmentBasis", case["data"])

    def test_process_without_source_labels_uses_assignment_basis(self):
        graph = build_process_graph("总装")

        source_nodes = [
            node for node in graph["nodes"] if node["type"] == "source"
        ]
        self.assertEqual(len(source_nodes), 1)
        self.assertEqual(
            source_nodes[0]["data"]["sourceValue"],
            "总装电机控制器壳体螺钉拧紧",
        )
        self.assertEqual(graph["statistics"]["sourceCount"], 1)

    def test_all_relations_have_display_labels(self):
        graph = build_process_graph("涂装")

        self.assertTrue(graph["edges"])
        self.assertTrue(
            all(edge["relationLabel"] for edge in graph["edges"])
        )

    def test_painting_graph_matches_all_28_model_fault_classes(self):
        root = Path(__file__).resolve().parents[1] / "knowledge_graph" / "涂装"
        mapping = json.loads((root / "模型类别映射.json").read_text(encoding="utf-8"))["mapping"]
        graph = build_process_graph(3)
        cases = {node["data"]["candidateID"]: node for node in graph["nodes"] if node["type"] == "case"}
        self.assertEqual(graph["statistics"]["caseCount"], 28)
        self.assertEqual(graph["statistics"]["severityDistribution"], {"L1": 7, "L2": 13, "L3": 7, "L4": 1})
        self.assertEqual(set(cases), {item["candidateID"] for item in mapping if item["isAnomaly"]})
        for item in mapping:
            if item["isAnomaly"]:
                case = cases[item["candidateID"]]
                self.assertEqual(case["data"]["caseID"], item["caseID"])
                self.assertEqual(case["severityGrade"], item["referenceGrade"])
        self.assertFalse((root / "Anomalydata" / "Anomalydata-UtilityEnvironment.json").exists())
        self.assertTrue((root / "Anomalydata" / "Anomalydata-EquipmentTooling.json").is_file())


if __name__ == "__main__":
    unittest.main()
