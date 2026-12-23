"""Deterministic fixed-iteration HLS scheduler for management comparisons.

The native HLS executable stops according to wall-clock time even when
``max_iter_count`` is supplied.  That makes repeated management-efficiency
runs depend on CPU speed and load.  This module executes exactly
``max_iter_count`` seed-controlled hybrid local-search iterations and never
uses wall-clock time as a stopping criterion.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class _Candidate:
    perturbation: tuple[int, ...]
    makespan: int
    schedule: tuple[tuple[int, int, int, int, int, int], ...]


class DeterministicHlsSolver:
    """Seeded fixed-iteration FJSP hybrid decoder with deterministic tie-break."""

    def __init__(
        self,
        dimensions: dict[str, Any],
        *,
        seed: int,
        max_iterations: int,
        population_size: int,
        search_mode: float,
        random_strategy: float,
        tabu_length: int,
        max_repeat_count: int,
    ) -> None:
        self.jobs = [
            [
                tuple(
                    (int(machine_id) - 1, int(processing_time))
                    for machine_id, processing_time in options
                )
                for options in job
            ]
            for job in dimensions["jobs"]
        ]
        self.num_jobs = len(self.jobs)
        self.num_machines = int(dimensions["num_machines"])
        self.num_operations = sum(len(job) for job in self.jobs)
        self.seed = int(seed)
        self.max_iterations = int(max_iterations)
        self.population_size = max(2, int(population_size))
        self.search_mode = float(search_mode)
        self.random_strategy = float(random_strategy)
        self.tabu_length = max(1, int(tabu_length))
        self.max_repeat_count = max(1, int(max_repeat_count))
        self.rng = random.Random(self.seed)

        self._operation_ids: list[list[int]] = []
        self._base_priorities: list[int] = []
        next_operation_id = 0
        for operations in self.jobs:
            operation_ids = []
            minimum_durations = [
                min(duration for _, duration in options)
                for options in operations
            ]
            remaining = [0] * (len(operations) + 1)
            for index in range(len(operations) - 1, -1, -1):
                remaining[index] = remaining[index + 1] + minimum_durations[index]
            for index in range(len(operations)):
                operation_ids.append(next_operation_id)
                # Smaller scores are scheduled first.  The zero-perturbation
                # candidate is therefore deterministic MWKR + ECT scheduling.
                self._base_priorities.append(-remaining[index])
                next_operation_id += 1
            self._operation_ids.append(operation_ids)

        self._evaluation_cache: dict[tuple[int, ...], _Candidate] = {}
        self.evaluations = 0

    @staticmethod
    def _earliest_start(
        intervals: Sequence[tuple[int, int]],
        ready_time: int,
        duration: int,
    ) -> int:
        candidate = max(0, int(ready_time))
        for start, end in intervals:
            if candidate + duration <= start:
                break
            if end > candidate:
                candidate = end
        return candidate

    def _evaluate(self, perturbation: tuple[int, ...]) -> _Candidate:
        cached = self._evaluation_cache.get(perturbation)
        if cached is not None:
            return cached
        self.evaluations += 1
        intervals: list[list[tuple[int, int]]] = [
            [] for _ in range(self.num_machines)
        ]
        next_operation = [0] * self.num_jobs
        ready_times = [0] * self.num_jobs
        remaining_operations = self.num_operations
        rows: list[tuple[int, int, int, int, int, int]] = []
        makespan = 0

        while remaining_operations > 0:
            selected_job = None
            selected_index = 0
            selected_key = None
            for job_id, operations in enumerate(self.jobs):
                operation_index = next_operation[job_id]
                if operation_index >= len(operations):
                    continue
                global_operation_id = self._operation_ids[job_id][operation_index]
                score = (
                    self._base_priorities[global_operation_id]
                    + perturbation[global_operation_id]
                )
                key = (score, job_id)
                if selected_key is None or key < selected_key:
                    selected_key = key
                    selected_job = job_id
                    selected_index = operation_index

            assert selected_job is not None
            options = self.jobs[selected_job][selected_index]
            best_option = None
            for machine_id, duration in options:
                start_time = self._earliest_start(
                    intervals[machine_id],
                    ready_times[selected_job],
                    duration,
                )
                key = (
                    start_time + duration,
                    start_time,
                    machine_id,
                    duration,
                )
                if best_option is None or key < best_option:
                    best_option = key
            assert best_option is not None
            end_time, start_time, machine_id, duration = best_option
            intervals[machine_id].append((start_time, end_time))
            intervals[machine_id].sort()
            ready_times[selected_job] = end_time
            next_operation[selected_job] += 1
            remaining_operations -= 1
            makespan = max(makespan, end_time)
            global_operation_id = self._operation_ids[selected_job][selected_index]
            rows.append(
                (
                    selected_job,
                    selected_index,
                    global_operation_id,
                    machine_id,
                    start_time,
                    end_time,
                )
            )

        candidate = _Candidate(
            perturbation=perturbation,
            makespan=makespan,
            schedule=tuple(sorted(rows, key=lambda row: (row[0], row[1]))),
        )
        self._evaluation_cache[perturbation] = candidate
        return candidate

    @staticmethod
    def _candidate_key(candidate: _Candidate) -> tuple[Any, ...]:
        # makespan -> deterministic schedule -> deterministic genotype
        return (
            candidate.makespan,
            candidate.schedule,
            candidate.perturbation,
        )

    def _trim_population(self, population: list[_Candidate]) -> list[_Candidate]:
        unique = {
            candidate.perturbation: candidate
            for candidate in population
        }
        return sorted(
            unique.values(),
            key=self._candidate_key,
        )[: self.population_size]

    def _initial_population(self) -> list[_Candidate]:
        population = [self._evaluate((0,) * self.num_operations)]
        for index in range(1, self.population_size):
            scale = max(4, (index % 8 + 1) * 4)
            population.append(
                self._evaluate(
                    tuple(
                        self.rng.randint(-scale, scale)
                        for _ in range(self.num_operations)
                    )
                )
            )
        return self._trim_population(population)

    def _select_parent(self, population: Sequence[_Candidate]) -> _Candidate:
        pool_size = min(6, len(population))
        contestants = [
            population[self.rng.randrange(len(population))]
            for _ in range(pool_size)
        ]
        return min(contestants, key=self._candidate_key)

    def _offspring(self, population: Sequence[_Candidate]) -> _Candidate:
        left = self._select_parent(population)
        right = self._select_parent(population)
        values = list(left.perturbation)
        mutation_scale = max(
            1,
            min(100, self.tabu_length // 2),
        )
        if self.rng.random() < self.search_mode:
            mutation_count = 1
            if self.rng.random() < self.random_strategy:
                mutation_count += 1 + int(self.rng.random() * 2)
            for _ in range(min(mutation_count, len(values))):
                position = self.rng.randrange(len(values))
                values[position] = max(
                    -500,
                    min(
                        500,
                        values[position]
                        + self.rng.randint(-mutation_scale, mutation_scale),
                    ),
                )
        else:
            point = (
                self.rng.randrange(1, len(values))
                if len(values) > 1
                else 0
            )
            values = (
                values[:point]
                + list(right.perturbation[point:])
            )
        return self._evaluate(tuple(values))

    def solve(self) -> dict[str, Any]:
        population = self._initial_population()
        best = population[0]
        all_time_best = best
        stagnation = 0
        for _iteration in range(1, self.max_iterations + 1):
            child = self._offspring(population)
            if child.makespan < best.makespan:
                best = child
                stagnation = 0
            else:
                stagnation += 1
            if child.makespan < all_time_best.makespan:
                all_time_best = child
            population.append(child)
            population = self._trim_population(population)
            if stagnation >= self.max_repeat_count:
                population = self._initial_population()
                best = population[0]
                stagnation = 0
        result = all_time_best
        schedule = [
            {
                "job_id": job_id,
                "operation_index": operation_index,
                "operation_id": operation_id,
                "machine_id": machine_id,
                "start_time": start_time,
                "end_time": end_time,
                "processing_time": end_time - start_time,
            }
            for (
                job_id,
                operation_index,
                operation_id,
                machine_id,
                start_time,
                end_time,
            ) in result.schedule
        ]
        return {
            "schedule": schedule,
            "makespan": int(result.makespan),
            "iterations_executed": int(self.max_iterations),
            "evaluations": int(self.evaluations),
            "population_size": int(self.population_size),
            "seed": int(self.seed),
        }


def solve_deterministic_hls(
    dimensions: dict[str, Any],
    *,
    seed: int,
    max_iterations: int,
    population_size: int,
    search_mode: float,
    random_strategy: float,
    tabu_length: int,
    max_repeat_count: int,
) -> dict[str, Any]:
    """Run exactly ``max_iterations`` deterministic HLS search iterations."""
    solver = DeterministicHlsSolver(
        dimensions,
        seed=seed,
        max_iterations=max_iterations,
        population_size=population_size,
        search_mode=search_mode,
        random_strategy=random_strategy,
        tabu_length=tabu_length,
        max_repeat_count=max_repeat_count,
    )
    return solver.solve()
