from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from NSGA import (
    FastScheduleEvaluator,
    NSGAConfig,
    build_fifo_solution,
    load_instance,
    run_nsga2,
    run_nsga3,
)


NSGA_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = NSGA_ROOT.parent.parent
RAW_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "AMJS.T2.001.fjs"
)
ADD_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "add"
    / "AMJS.T2.001.fjs"
)


class NSGATest(unittest.TestCase):
    def test_default_config_matches_drl_lns(self):
        with (NSGA_ROOT / "config_nsga.json").open(encoding="utf-8") as handle:
            raw_config = json.load(handle)
        config = NSGAConfig.from_dict(raw_config)

        self.assertEqual(
            config,
            NSGAConfig(
                pop_size=48,
                max_iters=120,
                time_limit_sec=60.0,
                crossover_rate=0.90,
                mutation_rate=0.28,
                weights=(1.0, 1.0, 1.0),
                elite_size=16,
                ref_partitions=6,
                polish=True,
                seed=42,
            ),
        )

    def test_both_solvers_return_complete_schedules(self):
        instance = load_instance(str(RAW_PATH), str(ADD_PATH))
        evaluator = FastScheduleEvaluator(instance)
        initial = build_fifo_solution(instance)
        config = NSGAConfig(
            pop_size=8,
            max_iters=1,
            time_limit_sec=5.0,
            elite_size=4,
            polish=False,
            seed=42,
        )

        for method, solver in (("nsga2", run_nsga2), ("nsga3", run_nsga3)):
            with self.subTest(method=method):
                result = solver(
                    instance,
                    evaluator,
                    config=config,
                    init_sol=initial,
                )
                simulation = evaluator.simulate(result.best)

                self.assertEqual(len(result.best.machines), instance.num_opes)
                self.assertEqual(len(simulation.dispatch_order), instance.num_opes)
                self.assertTrue(
                    all(math.isfinite(value) for value in result.best_objectives)
                )


if __name__ == "__main__":
    unittest.main()
