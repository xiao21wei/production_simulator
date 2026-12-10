"""Multi-objective metrics for LNS."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from eval.schedule_solution import ScheduleSolution

Obj3 = Tuple[float, float, float]
_EPS = 1e-9


def fast_non_dominated_sort(objs: np.ndarray) -> List[List[int]]:
    n = objs.shape[0]
    dominates = [[] for _ in range(n)]
    dominated_count = np.zeros(n, dtype=np.int32)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q]):
                dominates[p].append(q)
            elif np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p]):
                dominated_count[p] += 1
        if dominated_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt: List[int] = []
        for p in fronts[i]:
            for q in dominates[p]:
                dominated_count[q] -= 1
                if dominated_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts


def hv_2d_min(points_2d: np.ndarray, ref_2d: np.ndarray) -> float:
    if points_2d.size == 0:
        return 0.0
    valid = points_2d[(points_2d[:, 0] < ref_2d[0]) & (points_2d[:, 1] < ref_2d[1])]
    if valid.shape[0] == 0:
        return 0.0
    valid = valid[np.argsort(valid[:, 0])]
    area = 0.0
    best_y = ref_2d[1]
    for x, y in valid:
        if y < best_y:
            area += max(ref_2d[0] - x, 0.0) * max(best_y - y, 0.0)
            best_y = y
    return float(area)


def hv_3d_min(points_3d: np.ndarray, ref_3d: np.ndarray) -> float:
    if points_3d.size == 0:
        return 0.0
    valid = points_3d[
        (points_3d[:, 0] < ref_3d[0])
        & (points_3d[:, 1] < ref_3d[1])
        & (points_3d[:, 2] < ref_3d[2])
    ]
    if valid.shape[0] == 0:
        return 0.0
    z_levels = sorted(set(valid[:, 2].tolist()))
    volume = 0.0
    for i_z, z_low in enumerate(z_levels):
        z_high = z_levels[i_z + 1] if i_z + 1 < len(z_levels) else ref_3d[2]
        if z_high <= z_low:
            continue
        active_xy = valid[valid[:, 2] <= z_low][:, :2]
        area_xy = hv_2d_min(active_xy, ref_3d[:2])
        volume += area_xy * (z_high - z_low)
    return float(volume)


def weighted_relative_reward(
    old: Tuple[float, float, float],
    new: Tuple[float, float, float],
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Pairwise relative improvement (current vs candidate). Positive means improvement."""
    w1, w2, w3 = weights
    om, oe, op = old
    nm, ne, np_ = new
    dm = (om - nm) / (om + 1e-9)
    de = (oe - ne) / (oe + 1e-9)
    dp = (op - np_) / (op + 1e-9)
    return (w1 * dm + w2 * de + w3 * dp) / max(w1 + w2 + w3, 1e-9)


def weighted_relative_total(
    obj: Tuple[float, float, float],
    baseline: Tuple[float, float, float],
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Full relative score vs fixed baseline (smaller is better for minimization)."""
    w1, w2, w3 = weights
    mk, ene, pen = obj
    mk0, ene0, pen0 = baseline
    return (
        w1 * (mk - mk0) / (mk0 + 1e-9)
        + w2 * (ene - ene0) / (ene0 + 1e-9)
        + w3 * (pen - pen0) / (pen0 + 1e-9)
    ) / max(w1 + w2 + w3, 1e-9)


def mo_total_improved(
    obj: Tuple[float, float, float],
    baseline: Tuple[float, float, float],
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bool:
    """True when obj is better than baseline under full relative total metric."""
    return weighted_relative_total(obj, baseline, weights) < -1e-9


def scalarized_score(
    objectives: Tuple[float, float, float],
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    return sum(w * v for w, v in zip(weights, objectives))


def dominates(a: Tuple[float, float, float], b: Tuple[float, float, float], eps: float = 1e-9) -> bool:
    return all(x <= y + eps for x, y in zip(a, b)) and any(x < y - eps for x, y in zip(a, b))


def fifo_ratio_distance(
    obj: Obj3,
    fifo_ref: Obj3,
) -> float:
    """Euclidean distance in FIFO-normalized ratio space (same as DRL construct pick)."""
    mk, en, pen = obj
    fm, fe, fp = fifo_ref
    rm = mk / (fm + _EPS)
    re = en / (fe + _EPS)
    rp = pen / (fp + _EPS)
    return float(np.sqrt(rm * rm + re * re + rp * rp))


def pick_by_fifo_ratio(
    candidates: Sequence[Obj3],
    fifo_ref: Obj3,
) -> int:
    """Return index of candidate with minimum fifo_ratio_distance."""
    if not candidates:
        raise ValueError("candidates is empty")
    dists = [fifo_ratio_distance(c, fifo_ref) for c in candidates]
    return int(np.argmin(dists))


def normalize_to_fifo_ratio(obj: Obj3, fifo_ref: Obj3) -> Tuple[float, float, float]:
    """Map objectives to FIFO ratio space (1.0 = same as FIFO on each axis)."""
    mk, en, pen = obj
    fm, fe, fp = fifo_ref
    return (
        mk / (fm + _EPS),
        en / (fe + _EPS),
        pen / (fp + _EPS),
    )


def hv_single(obj: Obj3, fifo_ref: Obj3, ref_ratio: float = 2.0) -> float:
    """Single-point 3D hypervolume in FIFO-normalized ratio space.

    Each objective is divided by the per-instance FIFO baseline; reference point
    is (ref_ratio, ref_ratio, ref_ratio). FIFO itself yields HV = 1.0 when
    ref_ratio = 2.0; better solutions have HV > 1.
    """
    ratio = normalize_to_fifo_ratio(obj, fifo_ref)
    pts = np.array([ratio], dtype=np.float64)
    ref_point = np.array([ref_ratio, ref_ratio, ref_ratio], dtype=np.float64)
    return hv_3d_min(pts, ref_point)


def hv_single_norm01(obj: Obj3, fifo_ref: Obj3, ref_ratio: float = 2.0) -> float:
    """HV normalized to [0, 1]: FIFO baseline -> 0, ideal (0,0,0) ratio -> 1."""
    hv_raw = hv_single(obj, fifo_ref, ref_ratio)
    denom = ref_ratio ** 3 - 1.0
    if denom <= 0:
        return 0.0
    return float(np.clip((hv_raw - 1.0) / denom, 0.0, 1.0))


def igd_single(obj: Obj3, ref_front: np.ndarray) -> float:
    """IGD of a single-point front against a reference front."""
    front = np.array([obj], dtype=np.float64)
    return compute_igd(front, ref_front)


def _baseline_col_index(header_row, col_name: str) -> int:
    for i, h in enumerate(header_row):
        if str(h).strip() == col_name:
            return i
    raise ValueError(f"Column {col_name} not found in baseline xlsx")


def load_per_instance_baseline(
    baseline_path: str,
    col_name: str,
) -> Dict[str, Obj3]:
    """Load per-instance (mk, en, pen) from results.xlsx column group."""
    import pandas as pd

    if not os.path.isfile(baseline_path):
        raise FileNotFoundError(baseline_path)
    base = pd.read_excel(baseline_path, header=None)
    header = base.iloc[0].astype(str).tolist()
    col_idx = _baseline_col_index(header, col_name)
    out: Dict[str, Obj3] = {}
    for row_idx in range(2, len(base)):
        fname = base.iloc[row_idx, 0]
        if pd.isna(fname):
            continue
        name = str(fname).strip()
        mk = float(pd.to_numeric(base.iloc[row_idx, col_idx], errors="coerce"))
        en = float(pd.to_numeric(base.iloc[row_idx, col_idx + 1], errors="coerce"))
        pen = float(pd.to_numeric(base.iloc[row_idx, col_idx + 2], errors="coerce"))
        if np.isnan(mk) or np.isnan(en) or np.isnan(pen):
            continue
        out[name] = (mk, en, pen)
    return out


def build_multi_ref_front(
    fifo_obj: Obj3,
    nsga2_obj: Optional[Obj3],
    baseline_1508_obj: Optional[Obj3],
) -> np.ndarray:
    """Reference front = {FIFO, NSGA2-1610, 1508} for per-instance IGD."""
    pts = [fifo_obj]
    if nsga2_obj is not None:
        pts.append(nsga2_obj)
    if baseline_1508_obj is not None:
        pts.append(baseline_1508_obj)
    return np.array(pts, dtype=np.float64)


def compute_igd(front: np.ndarray, reference: np.ndarray) -> float:
    if front.size == 0 or reference.size == 0:
        return float("inf")
    dists = []
    for r in reference:
        d = np.min(np.linalg.norm(front - r[None, :], axis=1))
        dists.append(d)
    return float(np.mean(dists))


def compute_sc(front: np.ndarray, reference: np.ndarray, eps: float = 1e-9) -> float:
    """Set coverage: fraction of reference points dominated by front."""
    if reference.size == 0:
        return 0.0
    covered = 0
    for r in reference:
        if np.any(np.all(front <= r[None, :] + eps, axis=1) & np.any(front < r[None, :] - eps, axis=1)):
            covered += 1
        elif np.any(np.all(front <= r[None, :] + eps, axis=1)):
            covered += 1
    return covered / reference.shape[0]


@dataclass
class ParetoArchive:
    max_size: int = 32
    solutions: List[ScheduleSolution] = field(default_factory=list)
    objectives: List[Tuple[float, float, float]] = field(default_factory=list)

    def add(self, sol: ScheduleSolution, obj: Tuple[float, float, float]) -> bool:
        """Add if non-dominated; return True if archive changed."""
        if any(dominates(o, obj) for o in self.objectives):
            return False
        keep_sol: List[ScheduleSolution] = []
        keep_obj: List[Tuple[float, float, float]] = []
        for s, o in zip(self.solutions, self.objectives):
            if not dominates(obj, o):
                keep_sol.append(s)
                keep_obj.append(o)
        keep_sol.append(sol.copy())
        keep_obj.append(obj)
        if len(keep_sol) > self.max_size:
            objs_np = np.array(keep_obj, dtype=np.float64)
            fronts = fast_non_dominated_sort(objs_np)
            selected = fronts[0][: self.max_size]
            keep_sol = [keep_sol[i] for i in selected]
            keep_obj = [keep_obj[i] for i in selected]
        changed = len(keep_sol) != len(self.solutions) or len(keep_obj) != len(self.objectives)
        self.solutions = keep_sol
        self.objectives = keep_obj
        return changed

    def best_scalarized(self, weights=(1.0, 1.0, 1.0)) -> Tuple[int, Tuple[float, float, float]]:
        scores = [scalarized_score(o, weights) for o in self.objectives]
        idx = int(np.argmin(scores))
        return idx, self.objectives[idx]
