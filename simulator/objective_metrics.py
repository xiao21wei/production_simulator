"""Objective-space utilities for LNS model-test comparisons."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Iterable, Sequence


OBJECTIVE_KEYS = ("makespan", "energy", "penalty")
_EPS = 1e-9
_DRL_SOLVER_ROOT = Path(__file__).resolve().parents[1] / "DRL-LNS-code"
_DRL_METRICS = None


def drl_hv_single_norm01(
    objectives,
    fifo_objectives,
    reference_ratio=2.0,
):
    """Call ``DRL-LNS-code/eval/moo_metrics.hv_single_norm01``."""
    global _DRL_METRICS
    if _DRL_METRICS is None:
        metrics_path = _DRL_SOLVER_ROOT / "eval" / "moo_metrics.py"
        specification = importlib.util.spec_from_file_location(
            "_drl_lns_moo_metrics",
            metrics_path,
        )
        if specification is None or specification.loader is None:
            raise ImportError(
                f"Could not load DRL-LNS metrics from {metrics_path}"
            )
        module = importlib.util.module_from_spec(specification)
        sys.modules[specification.name] = module
        specification.loader.exec_module(module)
        _DRL_METRICS = module
    point = objective_tuple(objectives)
    reference = objective_tuple(fifo_objectives)
    if point is None or reference is None:
        return None
    return float(
        _DRL_METRICS.hv_single_norm01(
            point,
            reference,
            ref_ratio=reference_ratio,
        )
    )


def objective_tuple(values):
    """Return a finite three-objective tuple in canonical order."""
    if isinstance(values, dict):
        try:
            point = tuple(float(values[key]) for key in OBJECTIVE_KEYS)
        except (KeyError, TypeError, ValueError):
            return None
    elif isinstance(values, (list, tuple)) and len(values) == 3:
        try:
            point = tuple(float(value) for value in values)
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not all(math.isfinite(value) for value in point):
        return None
    return point


def objective_mapping(point):
    return dict(zip(OBJECTIVE_KEYS, point))


def deduplicate_points(points: Iterable[Sequence[float]]):
    unique = []
    seen = set()
    for values in points:
        point = objective_tuple(values)
        if point is None or point in seen:
            continue
        seen.add(point)
        unique.append(point)
    return unique


def dominates(left, right, eps=1e-12):
    return (
        all(a <= b + eps for a, b in zip(left, right))
        and any(a < b - eps for a, b in zip(left, right))
    )


def non_dominated_points(points: Iterable[Sequence[float]]):
    """Deduplicate and retain the first Pareto front for minimization."""
    unique = deduplicate_points(points)
    front = []
    for index, point in enumerate(unique):
        if any(
            other_index != index and dominates(other, point)
            for other_index, other in enumerate(unique)
        ):
            continue
        front.append(point)
    return front


def normalization_bounds(common_front):
    if not common_front:
        return None, None
    ideal = tuple(min(point[i] for point in common_front) for i in range(3))
    nadir = tuple(max(point[i] for point in common_front) for i in range(3))
    return ideal, nadir


def normalize_point(point, ideal, nadir):
    normalized = []
    for value, low, high in zip(point, ideal, nadir):
        scale = high - low
        normalized.append(0.0 if scale <= _EPS else (value - low) / scale)
    return tuple(normalized)


def normalize_by_maximum(point, maxima):
    return tuple(
        0.0 if maximum <= _EPS else value / maximum
        for value, maximum in zip(point, maxima)
    )


def hypervolume_2d(points, reference):
    valid = [
        point for point in points
        if point[0] < reference[0] and point[1] < reference[1]
    ]
    if not valid:
        return 0.0
    valid.sort(key=lambda point: point[0])
    area = 0.0
    best_y = reference[1]
    for x_value, y_value in valid:
        if y_value < best_y:
            area += (
                max(reference[0] - x_value, 0.0)
                * max(best_y - y_value, 0.0)
            )
            best_y = y_value
    return area


def hypervolume_3d(points, reference):
    """Compute exact 3D minimization hypervolume for a point set."""
    valid = non_dominated_points(points)
    valid = [
        point for point in valid
        if all(point[i] < reference[i] for i in range(3))
    ]
    if not valid:
        return 0.0
    levels = sorted({point[2] for point in valid})
    volume = 0.0
    for index, z_low in enumerate(levels):
        z_high = (
            levels[index + 1]
            if index + 1 < len(levels)
            else reference[2]
        )
        if z_high <= z_low:
            continue
        active = [
            (point[0], point[1])
            for point in valid
            if point[2] <= z_low + _EPS
        ]
        volume += hypervolume_2d(active, reference[:2]) * (
            z_high - z_low
        )
    return float(volume)


def evaluate_common_hypervolumes(runs):
    """Evaluate five-run method fronts using one common normalized space.

    Each run is filtered independently. The resulting fronts are combined into
    a deduplicated common front ``U``. After ideal/nadir normalization, the
    common reference is the component-wise maximum of every feasible solution.
    """
    grouped = {}
    all_feasible_points = []
    for run in runs:
        method = str(run.get("method") or "")
        if not method:
            continue
        raw_points = deduplicate_points(run.get("points", ()))
        all_feasible_points.extend(raw_points)
        points = non_dominated_points(raw_points)
        grouped.setdefault(method, []).append(
            {
                "run_index": int(run.get("run_index", 0)),
                "seed": run.get("seed"),
                "raw_front": points,
            }
        )

    all_fronts = [
        point
        for method_runs in grouped.values()
        for run in method_runs
        for point in run["raw_front"]
    ]
    common_front = non_dominated_points(all_fronts)
    ideal, nadir = normalization_bounds(common_front)
    if ideal is None:
        return {
            "common_front": [],
            "common_front_normalized": [],
            "ideal_point": None,
            "nadir_point": None,
            "raw_reference_point": [],
            "reference_point": [],
            "methods": {},
        }
    raw_reference = tuple(
        max(point[i] for point in all_feasible_points)
        for i in range(3)
    )
    normalized_all_feasible = [
        normalize_by_maximum(point, raw_reference)
        for point in all_feasible_points
    ]
    normalized_reference = tuple(
        max(point[i] for point in normalized_all_feasible)
        for i in range(3)
    )
    common_front_normalized = [
        normalize_by_maximum(point, raw_reference)
        for point in common_front
    ]

    method_results = {}
    for method, method_runs in grouped.items():
        method_front_raw = non_dominated_points(
            point
            for run in method_runs
            for point in run["raw_front"]
        )
        evaluated_runs = []
        for run in method_runs:
            run_front_normalized = [
                normalize_by_maximum(point, raw_reference)
                for point in run["raw_front"]
            ]
            evaluated_runs.append(
                {
                    **run,
                    "normalized_front": run_front_normalized,
                    "hypervolume": round(
                        hypervolume_3d(
                            run_front_normalized,
                            normalized_reference,
                        ),
                        12,
                    ),
                }
            )
        method_front_normalized = [
            normalize_by_maximum(point, raw_reference)
            for point in method_front_raw
        ]
        representative = max(
            evaluated_runs,
            key=lambda run: (
                run["hypervolume"],
                -min(
                    (point[0] for point in run["raw_front"]),
                    default=math.inf,
                ),
            ),
        )
        method_results[method] = {
            "common_hypervolume": round(
                hypervolume_3d(
                    method_front_normalized,
                    normalized_reference,
                ),
                12,
            ),
            "raw_front": method_front_raw,
            "normalized_front": method_front_normalized,
            "runs": evaluated_runs,
            "representative_run_index": representative["run_index"],
        }

    return {
        "common_front": common_front,
        "common_front_normalized": common_front_normalized,
        "normalization_method": "objective_max",
        "ideal_point": ideal,
        "nadir_point": nadir,
        "raw_reference_point": raw_reference,
        "reference_point": list(normalized_reference),
        "methods": method_results,
    }
