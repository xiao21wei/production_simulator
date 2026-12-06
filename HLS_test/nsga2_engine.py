"""Operation-level NSGA-II for makespan-only FJSP.

This version uses dispatching-rule seeds and local search over individual
operation sequences, which is much stronger than the previous job-block
encoding.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Any


class NSGA2DeploymentEngine:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def predict(self, request: dict[str, Any] | None) -> dict[str, Any]:
        request = request or {}
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")
        raw_lines = self._required_text(request, "raw_lines")
        instance_name = self._safe_instance_name(request.get("instance_name"))
        jobs, dimensions = self._parse_raw(raw_lines)
        seed = self._integer(request, "seed", 0)
        population_size = self._integer(request, "population_size", 48)
        total_time_seconds = self._integer(
            request,
            "total_time_seconds",
            int(self.config.get("inference", {}).get("default_total_time_seconds", 20)),
        )
        if population_size < 2:
            raise ValueError("population_size must be at least 2")

        rng = random.Random(seed)
        op_job = self._build_op_job(jobs)
        op_in_job = self._build_op_in_job(jobs)
        started_at = time.monotonic()
        best = self._solve(
            jobs,
            op_job,
            op_in_job,
            population_size,
            total_time_seconds,
            rng,
        )
        elapsed = time.monotonic() - started_at
        schedule = self._schedule_rows(jobs, best["machines"], best["sequence"], op_job, op_in_job)
        return {
            "success": True,
            "instance_name": instance_name,
            "model": "NSGA2",
            "device": "cpu",
            "n_jobs": dimensions["num_jobs"],
            "n_machines": dimensions["num_machines"],
            "n_operations": dimensions["num_operations"],
            "objectives": {"makespan": int(best["makespan"])},
            "runtime_seconds": round(elapsed, 3),
            "seed": seed,
            "copt_enabled": False,
            "additional_data_used": False,
            "additional_data_valid": False,
            "feasible": True,
            "schedule": schedule,
        }

    # ---------------- input helpers ----------------
    @staticmethod
    def _required_text(request, field):
        value = request.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        return value

    @staticmethod
    def _safe_instance_name(value):
        import re
        candidate = Path(str(value or "instance")).name
        if candidate.lower().endswith(".fjs"):
            candidate = candidate[:-4]
        candidate = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate)
        return candidate[:80] if candidate not in {"", ".", ".."} else "instance"

    @staticmethod
    def _integer(request, field, default):
        value = request.get(field, default)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be an integer") from exc

    @staticmethod
    def _parse_raw(raw_lines):
        text = raw_lines.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("raw_lines is empty")
        header = lines[0].split()
        if len(header) < 2:
            raise ValueError("raw_lines header must contain num_jobs and num_machines")
        num_jobs = int(header[0])
        num_machines = int(header[1])
        if len(lines) != num_jobs + 1:
            raise ValueError("raw_lines job count does not match header")
        jobs = []
        machine_ids = []
        for line in lines[1:]:
            values = [int(value) for value in line.split()]
            if not values:
                raise ValueError("empty job row")
            op_count = values[0]
            cursor = 1
            operations = []
            for _ in range(op_count):
                option_count = values[cursor]
                cursor += 1
                options = []
                for _ in range(option_count):
                    machine_id, processing_time = values[cursor : cursor + 2]
                    cursor += 2
                    if processing_time <= 0:
                        raise ValueError("processing times must be positive")
                    machine_ids.append(machine_id)
                    options.append((machine_id, processing_time))
                operations.append(options)
            jobs.append(operations)

        zero_based = 0 in machine_ids
        normalized_jobs = []
        for operations in jobs:
            normalized_operations = []
            for options in operations:
                normalized_options = []
                for machine_id, processing_time in options:
                    machine = machine_id + 1 if zero_based else machine_id
                    if not 1 <= machine <= num_machines:
                        raise ValueError("machine id out of range")
                    normalized_options.append((machine, processing_time))
                normalized_operations.append(normalized_options)
            normalized_jobs.append(normalized_operations)
        return normalized_jobs, {
            "num_jobs": num_jobs,
            "num_machines": num_machines,
            "num_operations": sum(len(job) for job in normalized_jobs),
        }

    @staticmethod
    def _build_op_job(jobs):
        mapping = []
        for job_id, job_ops in enumerate(jobs):
            mapping.extend([job_id] * len(job_ops))
        return mapping

    @staticmethod
    def _build_op_in_job(jobs):
        mapping = []
        for job_ops in jobs:
            mapping.extend(range(len(job_ops)))
        return mapping

    # ---------------- core solver ----------------
    def _solve(self, jobs, op_job, op_in_job, pop_size, time_limit, rng):
        population = self._initial_population(jobs, op_job, pop_size, rng)
        best = min(population, key=lambda ind: self._evaluate(jobs, ind))
        best_obj = self._evaluate(jobs, best)
        start = time.monotonic()
        generation = 0

        while time.monotonic() - start < time_limit:
            offspring = []
            elite = self._elite(population, jobs, 8)
            offspring.extend(ind.copy() for ind in elite)
            while len(offspring) < pop_size:
                parent_a = self._tournament(population, jobs, rng)
                parent_b = self._tournament(population, jobs, rng)
                child = self._crossover(parent_a, parent_b, jobs, op_job, rng)
                child = self._mutate(child, jobs, op_job, rng)
                offspring.append(child)
            offspring = offspring[:pop_size]
            for ind in offspring[:8]:
                self._local_search(ind, jobs, op_job)
            population = offspring
            generation += 1

            candidate = min(population, key=lambda ind: self._evaluate(jobs, ind))
            candidate_obj = self._evaluate(jobs, candidate)
            if candidate_obj < best_obj:
                best = candidate.copy()
                best_obj = candidate_obj

        self._local_search(best, jobs, op_job)
        best_obj = self._evaluate(jobs, best)
        return {"machines": best["machines"], "sequence": best["sequence"], "makespan": best_obj}

    def _initial_population(self, jobs, op_job, pop_size, rng):
        population = []
        population.append(self._greedy_individual(jobs, op_job))
        while len(population) < pop_size:
            population.append(self._random_individual(jobs, op_job, rng))
        return population[:pop_size]

    def _greedy_individual(self, jobs, op_job):
        total_ops = len(op_job)
        machines = [0] * total_ops
        sequence = []
        next_op = [0] * len(jobs)
        job_ready = [0] * len(jobs)
        machine_ready = [0] * (max(m for ops in jobs for options in ops for m, _ in options) + 1)
        ready = [self._global_op_id(jobs, j, 0) for j in range(len(jobs))]
        while len(sequence) < total_ops:
            best_op = None
            best_machine = None
            best_end = float("inf")
            best_pt = float("inf")
            for op in ready:
                job = op_job[op]
                op_in_job = next_op[job]
                options = jobs[job][op_in_job]
                for machine, pt in options:
                    start = max(job_ready[job], machine_ready[machine])
                    end = start + pt
                    if end < best_end or (end == best_end and pt < best_pt):
                        best_end = end
                        best_pt = pt
                        best_op = op
                        best_machine = machine
            if best_op is None:
                break
            sequence.append(best_op)
            job = op_job[best_op]
            machines[best_op] = best_machine
            op_in_job = next_op[job]
            start = max(job_ready[job], machine_ready[best_machine])
            end = start + best_pt
            job_ready[job] = end
            machine_ready[best_machine] = end
            next_op[job] += 1
            ready = [
                self._global_op_id(jobs, j, next_op[j])
                for j in range(len(jobs))
                if next_op[j] < len(jobs[j])
            ]
        return {"machines": machines, "sequence": sequence}

    @staticmethod
    def _global_op_id(jobs, job, op):
        return sum(len(jobs[j]) for j in range(job)) + op

    def _random_individual(self, jobs, op_job, rng):
        total_ops = len(op_job)
        machines = []
        for job_ops in jobs:
            for options in job_ops:
                machines.append(rng.choice(options)[0])
        sequence = self._random_valid_sequence(jobs, op_job, rng)
        return {"machines": machines, "sequence": sequence}

    @staticmethod
    def _random_valid_sequence(jobs, op_job, rng):
        total_ops = len(op_job)
        next_op = [0] * len(jobs)
        ready = [NSGA2DeploymentEngine._global_op_id(jobs, j, 0) for j in range(len(jobs))]
        sequence = []
        remaining = list(ready)
        while remaining:
            op = rng.choice(remaining)
            sequence.append(op)
            job = op_job[op]
            next_op[job] += 1
            remaining = [
                NSGA2DeploymentEngine._global_op_id(jobs, j, next_op[j])
                for j in range(len(jobs))
                if next_op[j] < len(jobs[j])
            ]
        return sequence

    def _crossover(self, parent_a, parent_b, jobs, op_job, rng):
        machines = [
            rng.choice([a, b])
            for a, b in zip(parent_a["machines"], parent_b["machines"])
        ]
        return {"machines": machines, "sequence": self._random_valid_sequence(jobs, op_job, rng)}

    def _mutate(self, ind, jobs, op_job, rng):
        machines = list(ind["machines"])
        flat = 0
        for job_ops in jobs:
            for options in job_ops:
                if rng.random() < 0.18:
                    machines[flat] = rng.choice(options)[0]
                flat += 1
        sequence = list(ind["sequence"])
        if len(sequence) > 1 and rng.random() < 0.30:
            i = rng.randrange(len(sequence) - 1)
            if self._swap_preserves_precedence(sequence, i, jobs, op_job):
                sequence[i], sequence[i + 1] = sequence[i + 1], sequence[i]
        return {"machines": machines, "sequence": sequence}

    @staticmethod
    def _swap_preserves_precedence(sequence, i, jobs, op_job):
        a = sequence[i]
        b = sequence[i + 1]
        if op_job[a] == op_job[b]:
            return False
        # Swapping two adjacent operations from different jobs preserves each job order.
        return True

    def _tournament(self, population, jobs, rng):
        a = rng.choice(population)
        b = rng.choice(population)
        return a.copy() if self._evaluate(jobs, a) <= self._evaluate(jobs, b) else b.copy()

    def _elite(self, population, jobs, count):
        return [
            ind.copy()
            for ind in sorted(population, key=lambda x: self._evaluate(jobs, x))[:count]
        ]

    def _local_search(self, ind, jobs, op_job):
        best_obj = self._evaluate(jobs, ind)
        improved = True
        while improved:
            improved = False
            for job in range(len(jobs)):
                for op in range(len(jobs[job])):
                    flat = self._global_op_id(jobs, job, op)
                    cur = ind["machines"][flat]
                    for candidate_machine, _ in jobs[job][op]:
                        if candidate_machine == cur:
                            continue
                        ind["machines"][flat] = candidate_machine
                        obj = self._evaluate(jobs, ind)
                        if obj < best_obj:
                            best_obj = obj
                            improved = True
                            break
                        ind["machines"][flat] = cur

            sequence = list(ind["sequence"])
            for i in range(len(sequence) - 1):
                if op_job[sequence[i]] == op_job[sequence[i + 1]]:
                    continue
                trial = sequence.copy()
                trial[i], trial[i + 1] = trial[i + 1], trial[i]
                old = ind["sequence"]
                ind["sequence"] = trial
                obj = self._evaluate(jobs, ind)
                if obj < best_obj:
                    best_obj = obj
                    sequence = trial
                    improved = True
                    break
                ind["sequence"] = old
            ind["sequence"] = sequence

    def _evaluate(self, jobs, ind):
        machine_ready = [0] * (max(m for ops in jobs for options in ops for m, _ in options) + 1)
        job_ready = [0] * len(jobs)
        makespan = 0
        for op in ind["sequence"]:
            job = 0
            pos = op
            while pos >= len(jobs[job]):
                pos -= len(jobs[job])
                job += 1
            op_in_job = pos
            options = jobs[job][op_in_job]
            machine = ind["machines"][op]
            processing_time = next(pt for m, pt in options if m == machine)
            start = max(job_ready[job], machine_ready[machine])
            end = start + processing_time
            job_ready[job] = end
            machine_ready[machine] = end
            makespan = max(makespan, end)
        return makespan

    @staticmethod
    def _schedule_rows(jobs, machines, sequence, op_job, op_in_job):
        machine_ready = [0] * (max(m for ops in jobs for options in ops for m, _ in options) + 1)
        job_ready = [0] * len(jobs)
        rows = []
        for op in sequence:
            job = op_job[op]
            op_idx = op_in_job[op]
            options = jobs[job][op_idx]
            machine = machines[op]
            processing_time = next(pt for m, pt in options if m == machine)
            start = max(job_ready[job], machine_ready[machine])
            end = start + processing_time
            job_ready[job] = end
            machine_ready[machine] = end
            rows.append({
                "job_id": job,
                "operation_index": op_idx,
                "operation_id": op,
                "machine_id": machine - 1,
                "start_time": start,
                "end_time": end,
                "processing_time": processing_time,
            })
        rows.sort(key=lambda row: (row["start_time"], row["machine_id"], row["job_id"], row["operation_index"]))
        return rows
