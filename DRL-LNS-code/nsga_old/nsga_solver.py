"""NSGA-II / NSGA-III solvers for the same multi-objective FJSP problem.

The public API intentionally mirrors ``lns.lns_solver``:

    config = NSGAConfig.from_dict({...})
    result = run_nsga2(instance, evaluator, config=config, init_sol=init_sol)
    result = run_nsga3(instance, evaluator, config=config, init_sol=init_sol)
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from common.instance import FJSPInstance
from eval.fast_scheduler import FastScheduleEvaluator
from eval.moo_metrics import (
    ParetoArchive,
    best_normalized_scalarized,
    fast_non_dominated_sort,
)
from eval.schedule_solution import ScheduleSolution, build_fifo_solution
from lns.repair import polish_sequence_swaps, repair_ma_local_search


Obj3 = Tuple[float, float, float]


@dataclass
class NSGAConfig:
    pop_size: int = 48
    max_iters: int = 120
    time_limit_sec: float = 60.0
    crossover_rate: float = 0.90
    mutation_rate: float = 0.28
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    elite_size: int = 16
    ref_partitions: int = 6
    polish: bool = True
    seed: int = 42

    @classmethod
    def from_dict(cls, d: Dict) -> "NSGAConfig":
        w = d.get("weights", {})
        return cls(
            pop_size=int(d.get("pop_size", 48)),
            max_iters=int(d.get("max_iters", 120)),
            time_limit_sec=float(d.get("time_limit_sec", 60.0)),
            crossover_rate=float(d.get("crossover_rate", 0.90)),
            mutation_rate=float(d.get("mutation_rate", 0.28)),
            weights=(
                float(w.get("makespan", 1.0)),
                float(w.get("energy", 1.0)),
                float(w.get("penalty", 1.0)),
            ),
            elite_size=int(d.get("elite_size", 16)),
            ref_partitions=int(d.get("ref_partitions", 6)),
            polish=bool(d.get("polish", True)),
            seed=int(d.get("seed", 42)),
        )


@dataclass
class NSGAResult:
    best: ScheduleSolution
    init_objectives: Obj3
    best_objectives: Obj3
    elites: List[ScheduleSolution]
    elite_objectives: List[Obj3]
    population: List[ScheduleSolution]
    population_objectives: List[Obj3]
    iterations: int = 0
    elapsed_sec: float = 0.0
    history: List[Dict] = field(default_factory=list)


def _eval_solution(
    sol: ScheduleSolution,
    evaluator: FastScheduleEvaluator,
) -> Obj3:
    sim = evaluator.simulate(sol)
    sol.dispatch_order = sim.dispatch_order
    obj = (float(sim.makespan), float(sim.energy), float(sim.penalty))
    sol.objectives = obj
    return obj


def _job_order_from_sequence(sequence: Sequence[int], instance: FJSPInstance) -> List[int]:
    order: List[int] = []
    seen = set()
    for op in sequence:
        job = instance.job_id(op)
        if job not in seen:
            seen.add(job)
            order.append(job)
    order.extend(j for j in range(instance.num_jobs) if j not in seen)
    return order


def _sequence_from_job_order(job_order: Sequence[int], instance: FJSPInstance) -> List[int]:
    sequence: List[int] = []
    for job in job_order:
        first = int(instance.num_ope_biases[job])
        last = int(instance.end_ope_biases[job])
        sequence.extend(range(first, last + 1))
    return sequence


def _random_solution(
    instance: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    rng: random.Random,
) -> ScheduleSolution:
    machines: List[int] = []
    for op in range(instance.num_opes):
        feas = instance.feasible_machines[op]
        machines.append(int(rng.choice(feas)) if feas else 0)
    job_order = list(range(instance.num_jobs))
    rng.shuffle(job_order)
    sequence = _sequence_from_job_order(job_order, instance)
    sol = ScheduleSolution(machines=machines, sequence=sequence)
    _eval_solution(sol, evaluator)
    return sol


def _crossover(
    parent_a: ScheduleSolution,
    parent_b: ScheduleSolution,
    instance: FJSPInstance,
    rng: random.Random,
) -> ScheduleSolution:
    child = parent_a.copy()
    for op in range(instance.num_opes):
        if rng.random() < 0.5:
            child.machines[op] = parent_b.machines[op]
    job_order = _job_order_from_sequence(
        parent_a.sequence if rng.random() < 0.5 else parent_b.sequence,
        instance,
    )
    child.sequence = _sequence_from_job_order(job_order, instance)
    child.dispatch_order = None
    child.objectives = None
    return child


def _mutate(
    sol: ScheduleSolution,
    instance: FJSPInstance,
    rng: random.Random,
    mutation_rate: float,
) -> ScheduleSolution:
    mutant = sol.copy()
    for op in range(instance.num_opes):
        if rng.random() < mutation_rate:
            feas = instance.feasible_machines[op]
            if feas:
                mutant.machines[op] = int(rng.choice(feas))

    if instance.num_jobs > 1 and rng.random() < mutation_rate:
        job_order = _job_order_from_sequence(mutant.sequence, instance)
        job = rng.choice(job_order)
        job_order.remove(job)
        job_order.insert(rng.randrange(len(job_order) + 1), job)
        mutant.sequence = _sequence_from_job_order(job_order, instance)
    mutant.dispatch_order = None
    mutant.objectives = None
    return mutant


def _crowding_distance(objs: np.ndarray, front: Sequence[int]) -> np.ndarray:
    m = len(front)
    dist = np.zeros(m, dtype=np.float64)
    if m <= 2:
        dist[:] = np.inf
        return dist
    for k in range(objs.shape[1]):
        order = sorted(front, key=lambda idx: objs[idx, k])
        dist[0] = np.inf
        dist[-1] = np.inf
        lo = objs[order[0], k]
        hi = objs[order[-1], k]
        span = hi - lo
        if span < 1e-12:
            continue
        for pos in range(1, m - 1):
            dist[pos] += (
                objs[order[pos + 1], k] - objs[order[pos - 1], k]
            ) / span
    return dist


def _rank_and_crowding(objs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fronts = fast_non_dominated_sort(objs)
    rank = np.zeros(objs.shape[0], dtype=np.int32)
    crowd = np.zeros(objs.shape[0], dtype=np.float64)
    for front_idx, front in enumerate(fronts):
        for idx in front:
            rank[idx] = front_idx
        c = _crowding_distance(objs, front)
        for pos, idx in enumerate(front):
            crowd[idx] = c[pos]
    return rank, crowd


def _tournament(
    population_size: int,
    rank: np.ndarray,
    crowd: np.ndarray,
    rng: random.Random,
) -> int:
    a = rng.randrange(population_size)
    b = rng.randrange(population_size)
    if rank[a] < rank[b]:
        return a
    if rank[b] < rank[a]:
        return b
    return a if crowd[a] >= crowd[b] else b


def _das_dennis_reference_points(n_obj: int, partitions: int) -> np.ndarray:
    if n_obj == 1:
        return np.array([[1.0]], dtype=np.float64)
    points: List[List[float]] = []

    def rec(dim: int, remaining: int, cur: List[int]) -> None:
        if dim == 1:
            points.append(
                [v / partitions for v in cur]
                + [remaining / partitions]
            )
            return
        for value in range(remaining + 1):
            rec(dim - 1, remaining - value, cur + [value])

    rec(n_obj, partitions, [])
    return np.asarray(points, dtype=np.float64)


def _select_next_population(
    combined: List[ScheduleSolution],
    combined_objs: List[Obj3],
    pop_size: int,
    algorithm: str,
    config: NSGAConfig,
) -> List[int]:
    objs = np.asarray(combined_objs, dtype=np.float64)
    fronts = fast_non_dominated_sort(objs)
    selected: List[int] = []
    for front in fronts:
        if len(selected) + len(front) <= pop_size:
            selected.extend(front)
            continue
        need = pop_size - len(selected)
        if algorithm == "nsga3":
            chosen = _nsga3_fill_front(
                objs,
                front,
                need,
                config.ref_partitions,
            )
        else:
            c = _crowding_distance(objs, front)
            order = sorted(
                zip(front, c),
                key=lambda item: item[1],
                reverse=True,
            )
            chosen = [idx for idx, _ in order[:need]]
        selected.extend(chosen)
        break
    return selected


def _nsga3_fill_front(
    objs: np.ndarray,
    front: Sequence[int],
    need: int,
    partitions: int,
) -> List[int]:
    if need <= 0 or len(front) == 0:
        return []
    ref_points = _das_dennis_reference_points(objs.shape[1], partitions)
    ideal = np.min(objs, axis=0)
    nadir = np.max(objs, axis=0) + 1e-9
    scale = nadir - ideal
    scale[scale < 1e-9] = 1.0
    normalized = (objs[np.asarray(front)] - ideal) / scale

    assoc = []
    dists = []
    for idx in range(normalized.shape[0]):
        diff = ref_points - normalized[idx][None, :]
        distances = np.linalg.norm(diff, axis=1)
        nearest = int(np.argmin(distances))
        assoc.append(nearest)
        dists.append(float(distances[nearest]))

    niche_count = np.zeros(ref_points.shape[0], dtype=np.int32)
    remaining = set(range(len(front)))
    chosen: List[int] = []
    while remaining and len(chosen) < need:
        min_count = int(niche_count.min())
        candidates = [i for i in remaining if niche_count[assoc[i]] == min_count]
        if candidates:
            best_candidate = min(candidates, key=lambda i: dists[i])
        else:
            best_candidate = min(remaining, key=lambda i: dists[i])
        chosen.append(front[best_candidate])
        remaining.remove(best_candidate)
        niche_count[assoc[best_candidate]] += 1
    return chosen


def _run_nsga(
    instance: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    config: Optional[NSGAConfig],
    init_sol: Optional[ScheduleSolution],
    pareto: Optional[ParetoArchive],
    algorithm: str,
) -> NSGAResult:
    config = config or NSGAConfig()
    rng = random.Random(config.seed)
    pareto = pareto or ParetoArchive(max_size=config.elite_size)

    if init_sol is None:
        init_sol = build_fifo_solution(instance)
    else:
        init_sol = init_sol.copy()
    init_obj = _eval_solution(init_sol, evaluator)

    population = [init_sol.copy()]
    population_objs = [init_obj]
    pareto.add(init_sol.copy(), init_obj)
    while len(population) < config.pop_size:
        sol = _random_solution(instance, evaluator, rng)
        population.append(sol)
        population_objs.append(sol.objectives or _eval_solution(sol, evaluator))

    start = time.time()
    iteration = 0
    history: List[Dict] = []

    while iteration < config.max_iters and (time.time() - start) < config.time_limit_sec:
        rank, crowd = _rank_and_crowding(np.asarray(population_objs, dtype=np.float64))
        offspring: List[ScheduleSolution] = []
        while len(offspring) < config.pop_size:
            p1 = _tournament(len(population), rank, crowd, rng)
            p2 = _tournament(len(population), rank, crowd, rng)
            child = _crossover(
                population[p1],
                population[p2],
                instance,
                rng,
            ) if rng.random() < config.crossover_rate else population[p1].copy()
            child = _mutate(child, instance, rng, config.mutation_rate)
            offspring.append(child)

        offspring_objs = []
        for sol in offspring:
            obj = _eval_solution(sol, evaluator)
            offspring_objs.append(obj)

        combined = population + offspring
        combined_objs = population_objs + offspring_objs
        selected = _select_next_population(
            combined,
            combined_objs,
            config.pop_size,
            algorithm,
            config,
        )
        population = [combined[i].copy() for i in selected]
        population_objs = [combined_objs[i] for i in selected]

        for sol, obj in zip(population, population_objs):
            pareto.add(sol.copy(), obj)

        if pareto.objectives:
            idx, best_obj = best_normalized_scalarized(
                pareto.objectives,
                config.weights,
            )
            best_sol = pareto.solutions[idx].copy()
        else:
            idx, best_obj = best_normalized_scalarized(
                population_objs,
                config.weights,
            )
            best_sol = population[idx].copy()

        history.append(
            {
                "iter": iteration,
                "t_sec": round(time.time() - start, 3),
                "mk": float(best_obj[0]),
                "en": float(best_obj[1]),
                "pen": float(best_obj[2]),
                "pareto_size": len(pareto.objectives),
            }
        )
        iteration += 1

    if pareto.objectives:
        idx, best_obj = best_normalized_scalarized(
            pareto.objectives,
            config.weights,
        )
        best = pareto.solutions[idx].copy()
        best.objectives = best_obj
    else:
        idx, best_obj = best_normalized_scalarized(
            population_objs,
            config.weights,
        )
        best = population[idx].copy()
        best.objectives = best_obj

    if config.polish:
        best = repair_ma_local_search(
            best,
            instance,
            evaluator,
            set(range(best.num_opes)),
            config.weights,
            passes=1,
            max_targets=min(20, best.num_opes),
        )
        for _ in range(2):
            best = polish_sequence_swaps(
                best,
                evaluator,
                config.weights,
                max_swaps=5,
                rng=rng,
            )
        best_obj = _eval_solution(best, evaluator)

    pareto.add(best.copy(), best_obj)
    idx, best_obj = best_normalized_scalarized(
        pareto.objectives,
        config.weights,
    )
    best = pareto.solutions[idx].copy()
    best.objectives = best_obj
    elites = [s.copy() for s in pareto.solutions[: config.elite_size]]
    elite_objs = list(pareto.objectives[: config.elite_size])

    return NSGAResult(
        best=best,
        init_objectives=init_obj,
        best_objectives=best_obj,
        elites=elites,
        elite_objectives=elite_objs,
        population=population,
        population_objectives=population_objs,
        iterations=iteration,
        elapsed_sec=time.time() - start,
        history=history,
    )


def run_nsga2(
    instance: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    config: Optional[NSGAConfig] = None,
    init_sol: Optional[ScheduleSolution] = None,
    pareto: Optional[ParetoArchive] = None,
) -> NSGAResult:
    """Run NSGA-II for the three-objective FJSP problem."""
    return _run_nsga(
        instance,
        evaluator,
        config,
        init_sol,
        pareto,
        "nsga2",
    )


def run_nsga3(
    instance: FJSPInstance,
    evaluator: FastScheduleEvaluator,
    config: Optional[NSGAConfig] = None,
    init_sol: Optional[ScheduleSolution] = None,
    pareto: Optional[ParetoArchive] = None,
) -> NSGAResult:
    """Run NSGA-III for the three-objective FJSP problem."""
    return _run_nsga(
        instance,
        evaluator,
        config,
        init_sol,
        pareto,
        "nsga3",
    )
