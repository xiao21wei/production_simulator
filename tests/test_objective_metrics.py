import unittest

from simulator.objective_metrics import (
    drl_hv_single_norm01,
    evaluate_common_hypervolumes,
    hypervolume_3d,
    non_dominated_points,
)

TEST_REFERENCE = (1.1, 1.1, 1.1)


class ObjectiveMetricsTest(unittest.TestCase):
    def test_drl_hv_single_norm01_bridge(self):
        fifo = (100.0, 200.0, 50.0)
        self.assertAlmostEqual(
            drl_hv_single_norm01((50.0, 100.0, 25.0), fifo),
            0.3392857142913393,
        )
        self.assertEqual(
            drl_hv_single_norm01((120.0, 210.0, 60.0), fifo),
            0.0,
        )

    def test_non_dominated_filter_deduplicates(self):
        self.assertEqual(
            non_dominated_points(
                [
                    (2.0, 3.0, 4.0),
                    (2.0, 3.0, 4.0),
                    (3.0, 2.0, 4.0),
                    (3.0, 3.0, 4.0),
                ]
            ),
            [
                (2.0, 3.0, 4.0),
                (3.0, 2.0, 4.0),
            ],
        )

    def test_hypervolume_uses_common_reference(self):
        self.assertAlmostEqual(
            hypervolume_3d(
                [(0.5, 0.5, 0.5)],
                TEST_REFERENCE,
            ),
            (TEST_REFERENCE[0] - 0.5) ** 3,
        )

    def test_common_front_normalizes_every_run_uniformly(self):
        runs = [
            {
                "method": "lns",
                "run_index": 0,
                "seed": 42,
                "points": [(1.0, 4.0, 4.0), (2.0, 3.0, 4.0)],
            },
            {
                "method": "lns",
                "run_index": 1,
                "seed": 43,
                "points": [(3.0, 2.0, 4.0)],
            },
            {
                "method": "drl",
                "run_index": 0,
                "seed": 42,
                "points": [(4.0, 1.0, 4.0)],
            },
            {
                "method": "drl",
                "run_index": 1,
                "seed": 43,
                "points": [(2.0, 2.0, 2.0)],
            },
        ]

        evaluation = evaluate_common_hypervolumes(runs)

        self.assertEqual(evaluation["ideal_point"], (1.0, 1.0, 2.0))
        self.assertEqual(evaluation["nadir_point"], (4.0, 4.0, 4.0))
        self.assertEqual(
            evaluation["reference_point"],
            [1.0, 1.0, 1.0],
        )
        self.assertEqual(
            evaluation["raw_reference_point"],
            (4.0, 4.0, 4.0),
        )
        self.assertIn(
            (2.0, 2.0, 2.0),
            evaluation["common_front"],
        )
        for method in evaluation["methods"].values():
            self.assertEqual(len(method["runs"]), 2)
            self.assertGreaterEqual(method["common_hypervolume"], 0.0)
            for run in method["runs"]:
                self.assertGreaterEqual(run["hypervolume"], 0.0)
                normalized = run["normalized_front"]
                self.assertTrue(normalized)
                for point in normalized:
                    self.assertTrue(
                        all(0.0 <= value <= 1.0 for value in point)
                    )


if __name__ == "__main__":
    unittest.main()
