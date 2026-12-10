import unittest
from pathlib import Path

from datasets.import_model_test_delivery import (
    RAW_ROOT,
    TARGET_ROOT,
    collect_sources,
    delivery_text,
    generated_delivery_text,
)
from simulator.dataset import load_multi_objective_dataset


class ModelTestDeliveryDataTest(unittest.TestCase):
    def test_delivery_cost1_matches_embedded_model_test_rows(self):
        sources = collect_sources()
        self.assertEqual(len(sources), 31)

        for source_path, target_raw in sources:
            with self.subTest(source=source_path.name):
                target_path = TARGET_ROOT / target_raw.name
                self.assertTrue(target_path.is_file())
                expected = delivery_text(source_path, target_raw)
                self.assertEqual(
                    target_path.read_text(encoding="utf-8"),
                    expected,
                )

    def test_delivery_cost1_loads_with_main_raw_and_add(self):
        raw_root = Path("datasets/raw")
        add_root = Path("datasets/add")
        instance_name = "AMJS.T1.001.fjs"

        dataset = load_multi_objective_dataset(
            raw_root / instance_name,
            add_root / instance_name,
            TARGET_ROOT / instance_name,
        )

        self.assertEqual(dataset.num_jobs, 10)
        self.assertEqual(
            [
                (
                    job.weight,
                    job.ready_time,
                    job.due_time,
                    job.earliness_cost,
                    job.tardiness_cost,
                )
                for job in dataset.jobs
            ],
            [
                (4, 8, 600, 2, 4),
                (5, 10, 775, 4, 8),
                (4, 20, 872, 8, 3),
                (3, 4, 986, 4, 9),
                (5, 8, 597, 10, 7),
                (5, 12, 756, 6, 4),
                (2, 16, 640, 8, 2),
                (1, 3, 811, 3, 3),
                (4, 19, 914, 2, 7),
                (4, 19, 829, 8, 9),
            ],
        )

    def test_missing_raw_instances_use_create_ins_delivery_logic(self):
        source_names = {
            target_raw.name
            for _, target_raw in collect_sources()
        }
        raw_paths = sorted(RAW_ROOT.glob("*.fjs"))
        missing_paths = [
            raw_path
            for raw_path in raw_paths
            if raw_path.name not in source_names
        ]

        self.assertEqual(len(raw_paths), 309)
        self.assertEqual(len(source_names), 31)
        self.assertEqual(len(missing_paths), 278)

        for raw_path in missing_paths:
            with self.subTest(raw=raw_path.name):
                target_path = TARGET_ROOT / raw_path.name
                self.assertEqual(
                    target_path.read_text(encoding="utf-8"),
                    generated_delivery_text(raw_path),
                )


if __name__ == "__main__":
    unittest.main()
