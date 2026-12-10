import sys
import unittest
from pathlib import Path


SOLVER_ROOT = Path(__file__).resolve().parents[1] / "DRL-LNS-code"
sys.path.insert(0, str(SOLVER_ROOT))

from eval.moo_metrics import (  # noqa: E402
    best_normalized_scalarized,
    normalized_scalarized_scores,
)


class NSGASelectionTest(unittest.TestCase):
    def test_weighted_selection_normalizes_each_candidate_group(self):
        objectives = [
            (100.0, 1000.0, 10000.0),
            (200.0, 500.0, 10000.0),
            (150.0, 800.0, 5000.0),
        ]
        scores = normalized_scalarized_scores(
            objectives,
            (1.0, 1.0, 1.0),
        )
        index, selected = best_normalized_scalarized(
            objectives,
            (1.0, 1.0, 1.0),
        )

        self.assertEqual(scores, [2.0, 2.0, 1.1])
        self.assertEqual(index, 2)
        self.assertEqual(selected, objectives[2])

    def test_zero_range_objective_does_not_bias_selection(self):
        objectives = [
            (10.0, 20.0, 50.0),
            (20.0, 10.0, 50.0),
        ]
        scores = normalized_scalarized_scores(
            objectives,
            (1.0, 1.0, 1.0),
        )
        self.assertEqual(scores, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
