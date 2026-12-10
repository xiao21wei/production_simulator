from __future__ import annotations

from typing import Literal, Tuple

import numpy as np
import pandas as pd

Obj3 = Tuple[float, float, float]
_EPS = 1e-9
REF_RATIO = 2.0


def hv_2d_min(points_2d: np.ndarray, ref_2d: np.ndarray) -> float:
    if points_2d.size == 0:
        return 0.0
    valid = points_2d[(points_2d[:, 0] < ref_2d[0]) & (points_2d[:, 1] < ref_2d[1])]
    if valid.shape[0] == 0:
        return 0.0
    valid = valid[np.argsort(valid[:, 0])]
    area, best_y = 0.0, ref_2d[1]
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
    volume = 0.0
    z_levels = sorted(set(valid[:, 2].tolist()))
    for i_z, z_low in enumerate(z_levels):
        z_high = z_levels[i_z + 1] if i_z + 1 < len(z_levels) else ref_3d[2]
        if z_high <= z_low:
            continue
        active_xy = valid[valid[:, 2] <= z_low][:, :2]
        volume += hv_2d_min(active_xy, ref_3d[:2]) * (z_high - z_low)
    return float(volume)


def hv_single_norm01(obj: Obj3, fifo: Obj3, ref_ratio: float = REF_RATIO) -> float:
    """单实例 HV，归一化到 [0,1]：FIFO=0，越优于 FIFO 越大。"""
    mk, en, pen = obj
    fm, fe, fp = fifo
    ratio = np.array([mk / (fm + _EPS), en / (fe + _EPS), pen / (fp + _EPS)])
    ref = np.array([ref_ratio, ref_ratio, ref_ratio])
    hv_raw = hv_3d_min(ratio.reshape(1, 3), ref)
    return float(np.clip((hv_raw - 1.0) / (ref_ratio**3 - 1.0), 0.0, 1.0))


def summarize_subset(
    df: pd.DataFrame,
    subset: str,
    col_prefix: Literal["init", "lns", "fifo"] = "lns",
) -> dict:
    """子集上 mk/en/pen/HV 的实例均值（主表一行）。"""
    prefix_path = subset if subset.endswith("/") else subset + "/"
    sub = df[df["file_name"].astype(str).str.startswith(prefix_path)]
    if sub.empty:
        raise ValueError(f"no rows for subset {subset!r}")

    mks, ens, pens, hvs = [], [], [], []
    for _, row in sub.iterrows():
        fifo = (float(row["fifo_mk"]), float(row["fifo_ene"]), float(row["fifo_pen"]))
        if col_prefix == "fifo":
            obj = fifo
        elif col_prefix == "init":
            obj = (float(row["init_mk"]), float(row["init_ene"]), float(row["init_pen"]))
        else:
            obj = (float(row["lns_mk"]), float(row["lns_ene"]), float(row["lns_pen"]))
        mks.append(obj[0])
        ens.append(obj[1])
        pens.append(obj[2])
        hvs.append(hv_single_norm01(obj, fifo))

    return {
        "mk": float(np.mean(mks)),
        "en": float(np.mean(ens)),
        "pen": float(np.mean(pens)),
        "hv": float(np.mean(hvs)),
        "n": len(mks),
    }
