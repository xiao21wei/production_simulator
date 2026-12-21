import sys
import unittest
from pathlib import Path


HCPGA_ROOT = (
    Path(__file__).resolve().parents[1]
    / "HLS_test"
    / "hcpga"
)
for path in (HCPGA_ROOT, HCPGA_ROOT / "code"):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from code.cpsatc import CPSATC
from code.ga import GA
from code.utils import (
    Instance,
    Task,
    canonical_schedule,
    schedule_signature,
)
from inference import (
    DEFAULT_GA_ARGS,
    DEFAULT_GA_GENERATIONS_PER_MINUTE,
)


class HCPGADeterminismTest(unittest.TestCase):
    @staticmethod
    def instance():
        return Instance(
            name="test",
            num_jobs=1,
            num_machines=1,
            tasks=[[[(0, 1)]]],
        )

    def test_cpsat_uses_single_deterministic_worker_and_work_limit(self):
        solver = CPSATC(
            self.instance(),
            time_limit=1,
            seed=42,
            deterministic_time_limit=1.0,
        )
        parameters = solver.solver.parameters

        self.assertEqual(parameters.random_seed, 42)
        self.assertEqual(parameters.num_search_workers, 1)
        self.assertFalse(parameters.randomize_search)
        self.assertEqual(parameters.random_branches_ratio, 0.0)
        self.assertEqual(parameters.random_polarity_ratio, 0.0)
        self.assertFalse(parameters.permute_variable_randomly)
        self.assertEqual(
            parameters.max_deterministic_time,
            1.0,
        )

    def test_canonical_schedule_uses_stable_tie_break(self):
        first = {
            0: [Task(1, 0, 0, 2, 0)],
        }
        second = {
            0: [Task(0, 0, 0, 3, 0)],
        }

        selected = canonical_schedule([first, second])

        self.assertEqual(
            schedule_signature(selected),
            schedule_signature(second),
        )

    def test_ga_stops_at_fixed_generation_count(self):
        ga = GA(self.instance(), seed=42, hybrid=True)
        args = {"max_generations": 200}

        self.assertFalse(
            ga.generation_terminator(
                population=[],
                num_generations=199,
                num_evaluations=0,
                args=args,
            )
        )
        self.assertTrue(
            ga.generation_terminator(
                population=[],
                num_generations=200,
                num_evaluations=0,
                args=args,
            )
        )

    def test_sixty_second_reference_uses_two_hundred_generations(self):
        self.assertEqual(
            DEFAULT_GA_ARGS["max_generations"],
            200,
        )
        self.assertEqual(
            DEFAULT_GA_GENERATIONS_PER_MINUTE,
            200,
        )


if __name__ == "__main__":
    unittest.main()
