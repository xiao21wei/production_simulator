import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from simulator import process_model_client as client


class ProcessModelClientTest(unittest.TestCase):
    def test_specs_point_to_current_process_packages(self):
        expected = {
            "stamping": ("冲压", "HPF", 422, "row"),
            "welding": ("焊装", "MotorFusionNet", 768, "group"),
            "coating": ("涂装", "ThermoFlow-Net", 464, "group"),
            "final_assembly": (
                "总装",
                "StageFusionNet",
                1000,
                "unit",
            ),
        }
        for kind, (directory, model, max_case, mode) in expected.items():
            with self.subTest(kind=kind):
                spec = client.get_process_model_spec(kind)
                self.assertEqual(spec["root"].name, directory)
                self.assertEqual(spec["model_name"], model)
                self.assertEqual(spec["max_case_id"], max_case)
                self.assertEqual(spec["group_mode"], mode)
                self.assertEqual(spec["predict_script"], "模型/run.py")
                self.assertEqual(spec["interface"], "process_package")

    def test_row_case_uses_only_selected_cycle(self):
        arrays = {
            "ix": np.array([10, 11, 12], dtype=np.int64),
            "x": np.arange(12, dtype=np.float32).reshape(3, 4),
        }
        subset, selected_row = client._select_case_arrays(
            client.PROCESS_MODEL_SPECS["stamping"],
            arrays,
            2,
        )
        self.assertEqual(selected_row, 0)
        self.assertEqual(subset["ix"].tolist(), [11])
        np.testing.assert_array_equal(
            subset["x"],
            arrays["x"][1:2],
        )

    def test_group_case_keeps_complete_same_source_group(self):
        arrays = {
            "group": np.array([0, 0, 1, 1], dtype=np.int64),
            "x": np.arange(16, dtype=np.float32).reshape(4, 4),
        }
        subset, selected_row = client._select_case_arrays(
            client.PROCESS_MODEL_SPECS["welding"],
            arrays,
            3,
        )
        self.assertEqual(selected_row, 0)
        self.assertEqual(subset["group"].tolist(), [1, 1])
        np.testing.assert_array_equal(
            subset["x"],
            arrays["x"][2:4],
        )

    def test_assembly_case_keeps_ten_workpiece_unit(self):
        unit = np.array([0] * 10 + [1] * 10, dtype=np.int64)
        pos = np.arange(20, dtype=np.float64)
        part = np.repeat(pos, 2)
        ranges = np.array(
            [
                [operation, 0, operation, operation + 1]
                for operation in range(40)
            ],
            dtype=np.int64,
        )
        arrays = {
            "x": np.arange(160, dtype=np.float32).reshape(40, 4),
            "ranges": ranges,
            "unit": unit,
            "pos": pos,
            "part": part,
        }
        subset, selected_row = client._select_case_arrays(
            client.PROCESS_MODEL_SPECS["final_assembly"],
            arrays,
            5,
        )
        self.assertEqual(selected_row, 4)
        self.assertEqual(subset["unit"].shape, (10,))
        self.assertEqual(subset["pos"].shape, (10,))
        self.assertEqual(subset["part"].shape, (20,))
        self.assertEqual(subset["ranges"].shape, (20, 4))
        self.assertEqual(
            subset["ranges"][:, 0].tolist(),
            list(range(20)),
        )
        self.assertEqual(subset["x"].shape, (20, 4))

    @staticmethod
    def _fake_process_package(root):
        model_root = root / "模型"
        input_dir = model_root / "数据集" / "推理输入"
        graph_dir = root / "知识图谱"
        input_dir.mkdir(parents=True)
        graph_dir.mkdir(parents=True)
        (model_root / "run.py").write_text("", encoding="utf-8")
        np.savez(
            input_dir / "input.npz",
            x=np.zeros((4, 2, 2), dtype=np.float32),
            group=np.array([0, 0, 1, 1], dtype=np.int64),
        )
        np.save(
            input_dir / "truth.npy",
            np.array([[0], [0], [1], [1]], dtype=np.int64),
        )
        (input_dir / "labels.json").write_text(
            json.dumps([["Normal", "Fault"]], ensure_ascii=False),
            encoding="utf-8",
        )
        with (model_root / "类别与图谱.csv").open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "工艺",
                    "模型标签",
                    "图谱类别",
                    "案例编号",
                    "名称",
                    "参考措施数量",
                    "图谱文件",
                ]
            )
            writer.writerow(
                [
                    "涂装",
                    "Fault",
                    "Fault",
                    "CASE-1",
                    "测试故障",
                    1,
                    "知识图谱/test.json",
                ]
            )
        (graph_dir / "工艺与严重等级索引.json").write_text(
            json.dumps(
                {
                    "cases": [
                        {
                            "caseID": "CASE-1",
                            "severityGrade": "L2",
                            "severityLevel": 2,
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return model_root, input_dir

    def test_case_interface_runs_package_and_normalizes_result(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "涂装"
            model_root, _ = self._fake_process_package(root)
            spec = dict(client.PROCESS_MODEL_SPECS["coating"])
            spec["root"] = root
            calls = []

            def fake_run(command, **kwargs):
                calls.append((command, kwargs))
                output_path = Path(
                    command[command.index("--output") + 1]
                )
                output_path.write_text(
                    json.dumps(
                        {
                            "工艺": "涂装",
                            "方案": "D6-CE",
                            "种子": 42,
                            "说明": "测试说明",
                            "结果": [
                                {
                                    "输入行": 0,
                                    "Top1": ["Fault"],
                                    "诊断": [
                                        {
                                            "案例": "CASE-1",
                                            "图谱类别": "Fault",
                                            "名称": "测试故障",
                                            "参考措施": [
                                                {
                                                    "名称": "隔离",
                                                    "说明": "隔离设备",
                                                }
                                            ],
                                        }
                                    ],
                                    "Top5": [
                                        {
                                            "类别": "Fault",
                                            "分数": 0.9,
                                            "案例": "CASE-1",
                                        },
                                        {
                                            "类别": "Normal",
                                            "分数": 0.1,
                                            "案例": None,
                                        },
                                    ],
                                }
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                return SimpleNamespace(
                    returncode=0,
                    stdout="",
                    stderr="",
                )

            with (
                patch.dict(
                    client.PROCESS_MODEL_SPECS,
                    {"coating": spec},
                ),
                patch.object(
                    client.subprocess,
                    "run",
                    side_effect=fake_run,
                ),
            ):
                payload = client.run_process_model_case(
                    "coating",
                    3,
                )

            self.assertTrue(payload["success"])
            self.assertEqual(payload["test_type"], "coating")
            self.assertEqual(payload["case_id"], 3)
            command, kwargs = calls[0]
            self.assertEqual(Path(kwargs["cwd"]), model_root)
            self.assertTrue(command[1].endswith("模型/run.py"))
            self.assertIn("--input", command)
            self.assertEqual(
                command[command.index("--process") + 1],
                "涂装",
            )
            prediction = payload["result"]["predictions"][0]
            self.assertEqual(prediction["top1_display"], "测试故障")
            self.assertEqual(prediction["diagnosis"], "测试故障")
            self.assertEqual(
                prediction["top_k"][0]["diagnosis"],
                "测试故障",
            )
            self.assertTrue(prediction["top1_hit"])
            self.assertTrue(prediction["top5_hit"])
            self.assertEqual(
                prediction["control"]["caseID"],
                "CASE-1",
            )
            self.assertEqual(
                prediction["control"]["severityGrade"],
                "L2",
            )
            self.assertEqual(
                payload["result"]["true_diagnosis"],
                "测试故障",
            )

    def test_suite_interface_runs_evaluate_and_normalizes_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "涂装"
            self._fake_process_package(root)
            spec = dict(client.PROCESS_MODEL_SPECS["coating"])
            spec["root"] = root

            def fake_run(command, **kwargs):
                self.assertIn("--evaluate", command)
                output_path = Path(
                    command[command.index("--output") + 1]
                )
                output_path.write_text(
                    json.dumps(
                        {
                            "工艺": "涂装",
                            "方案": "D6-CE",
                            "种子": 42,
                            "说明": "测试说明",
                            "结果": [
                                {"输入行": 0},
                                {"输入行": 1},
                            ],
                            "评测": {
                                "计分数": 2,
                                "Top1命中": 2,
                                "Top5命中": 2,
                            },
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                return SimpleNamespace(
                    returncode=0,
                    stdout="",
                    stderr="",
                )

            with (
                patch.dict(
                    client.PROCESS_MODEL_SPECS,
                    {"coating": spec},
                ),
                patch.object(
                    client.subprocess,
                    "run",
                    side_effect=fake_run,
                ),
            ):
                payload = client.run_process_model_suite("coating")

            self.assertEqual(payload["test_type"], "coating_suite")
            result = payload["result"]
            self.assertEqual(result["sample_count"], 2)
            self.assertEqual(result["evaluated_count"], 2)
            self.assertEqual(result["metric_mode"], "top1_top5")
            self.assertEqual(result["methods"][0]["name"], "ThermoFlow-Net")
            self.assertEqual(result["methods"][0]["top1_accuracy"], 100.0)
            self.assertEqual(result["methods"][0]["top5_accuracy"], 100.0)
            self.assertTrue(result["methods"][0]["passed"])

    def test_stamping_suite_uses_complete_diagnosis_metric_mode(self):
        payload = client._normalize_suite_payload(
            "stamping",
            client.PROCESS_MODEL_SPECS["stamping"],
            42,
            {
                "工艺": "冲压",
                "方案": "H49-B",
                "种子": 42,
                "结果": [{"输入行": 0}, {"输入行": 1}],
                "评测": {
                    "计分数": 1,
                    "Top1命中": 1,
                    "Top5命中": 1,
                },
            },
        )
        result = payload["result"]
        self.assertEqual(
            result["metric_mode"],
            "complete_diagnosis_top5_full_coverage",
        )
        method = result["methods"][0]
        self.assertEqual(method["diagnosis_count"], 1)
        self.assertEqual(method["diagnosis_hits"], 1)
        self.assertEqual(method["top5_full_coverage_count"], 1)


if __name__ == "__main__":
    unittest.main()
