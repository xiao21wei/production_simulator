"""Standalone inference API for the HCPGA single-objective FJSP solver."""

import json
import os
import sys
import tempfile
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
CODE_ROOT = PACKAGE_ROOT / "code"
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(CODE_ROOT))


DEFAULT_GA_ARGS = {
    "pop_size": 100,
    "max_generations": 200,
    "mutation_rate": 0.7,
    "crossover_rate": 0.6,
    "num_selected": 70,
    "num_elites": 10,
    "tournament_size": 5,
    "patience": 3,
}
DEFAULT_GA_GENERATIONS_PER_MINUTE = 200


def _as_float(value):
    return float(value)


class HCPGASolver:
    """Thin wrapper around code.hcpga.HCPGA for FJSP instances."""

    def __init__(self, time_budget=1800, split=0.3, num_copies=1, num_random=30):
        self.time_budget = time_budget
        self.split = split
        self.num_copies = num_copies
        self.num_random = num_random

    def _instance_from_text(self, instance_text):
        # code.utils.load_instance reads from a file and detects FJSP from the
        # filename/header.  Use a temporary FJSP-named file.
        with tempfile.NamedTemporaryFile(
            "w", suffix=".fjsp", delete=False, encoding="utf-8"
        ) as temp_file:
            temp_file.write(instance_text)
            temp_path = temp_file.name
        try:
            from code.utils import load_instance

            return load_instance(temp_path)
        finally:
            os.unlink(temp_path)

    def solve(
        self,
        instance_text,
        seed=42,
        time_budget=None,
        split=None,
        ga_args=None,
    ):
        """Solve one FJSP instance and return makespan, schedule and metadata."""
        from code.hcpga import HCPGA

        instance = self._instance_from_text(instance_text)
        effective_ga_args = dict(DEFAULT_GA_ARGS)
        if ga_args:
            effective_ga_args.update(ga_args)
        if not ga_args or "max_generations" not in ga_args:
            effective_ga_args["max_generations"] = max(
                1,
                round(
                    DEFAULT_GA_GENERATIONS_PER_MINUTE
                    * float(
                        self.time_budget
                        if time_budget is None
                        else time_budget
                    )
                    / 60.0
                ),
            )

        solver = HCPGA(
            instance=instance,
            seed=seed,
            time_budget=self.time_budget if time_budget is None else time_budget,
            split=self.split if split is None else split,
            num_copies=self.num_copies,
            num_random=self.num_random,
            ga_args=effective_ga_args,
        )

        schedule, makespan_ga, makespan_cp, total_time, memory_used = solver.solve()

        if schedule is None:
            return {
                "objective": "makespan",
                "solved": False,
                "makespan": None,
                "cp_sat_makespan": None,
                "total_time_seconds": total_time,
                "memory_bytes": memory_used,
                "schedule": [],
            }

        flattened_schedule = []
        for machine_id in range(instance.num_machines):
            tasks = sorted(schedule.get(machine_id, []), key=lambda task: task.start_time)
            for task in tasks:
                flattened_schedule.append(
                    {
                        "machine": machine_id,
                        "job": task.job_id,
                        "operation_in_job": task.task_id,
                        "start": _as_float(task.start_time),
                        "duration": _as_float(task.duration),
                        "end": _as_float(task.end_time),
                    }
                )

        return {
            "objective": "makespan",
            "solved": True,
            "makespan": _as_float(makespan_ga),
            "cp_sat_makespan": _as_float(makespan_cp),
            "total_time_seconds": _as_float(total_time),
            "memory_bytes": _as_float(memory_used),
            "num_jobs": instance.num_jobs,
            "num_machines": instance.num_machines,
            "schedule": flattened_schedule,
        }


def solve_file(
    instance_path,
    seed=42,
    time_budget=1800,
    split=0.3,
    ga_args=None,
):
    text = Path(instance_path).read_text(encoding="utf-8")
    solver = HCPGASolver(time_budget=time_budget, split=split)
    return solver.solve(text, seed=seed, ga_args=ga_args)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Solve single-objective FJSP with HCPGA"
    )
    parser.add_argument("instance", help="Path to an FJSP instance file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-budget", type=float, default=1800)
    parser.add_argument("--split", type=float, default=0.3)
    args = parser.parse_args()

    result = solve_file(
        args.instance,
        seed=args.seed,
        time_budget=args.time_budget,
        split=args.split,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
