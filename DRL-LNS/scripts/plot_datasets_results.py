#!/usr/bin/env python3
"""Generate figures for datasets benchmark (370 inst, 300s).

Reads latest ml_lns_*.xlsx under each method directory. Produces:
  - bar / box / violin / radar / scatter summary plots
  - aggregate objective-vs-time curves (interpolated from init→final)
  - optional real time curves from history/*.json or --resample-curves

Usage:
  python scripts/plot_datasets_results.py
  python scripts/plot_datasets_results.py --out save/plots_datasets
  python scripts/plot_datasets_results.py --resample-curves 3 --curve-time-limit 120
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _setup_cjk_font() -> None:
    """Enable Chinese titles when a CJK font file is available."""
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ):
        if os.path.isfile(path):
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["axes.unicode_minus"] = False


_setup_cjk_font()

from eval.moo_metrics import hv_single, normalize_to_fifo_ratio

# datasets 五组（不含 1508）
METHOD_SPECS = [
    ("DRL", "save/ml_lns_results_datasets_w111_t300_only", "init"),
    ("DRL-300s", "save/ml_lns_results_datasets_w111_t300_budget", "lns"),
    ("DRL+LNS", "save/ml_lns_results_datasets_w111_t300_safe", "lns"),
    ("DRL+LNS(DRL)", "save/ml_lns_results_datasets_w111_t300_parallel", "lns"),
    ("NSGA2", "save/ml_lns_results_datasets_nsga2", "lns"),
    ("NSGA3", "save/ml_lns_results_datasets_nsga3", "lns"),
    ("Random+LNS", "save/ml_lns_results_datasets_w111_t300_random_safe", "lns"),
]

COLORS = {
    "DRL": "#9e9e9e",
    "DRL-300s": "#ff9800",
    "DRL+LNS": "#2196f3",
    "DRL+LNS(DRL)": "#e91e63",
    "NSGA2": "#00897b",
    "NSGA3": "#7b1fa2",
    "Random+LNS": "#4caf50",
}

OBJ_LABELS = ("makespan", "energy", "penalty")
OBJ_COLS = {
    "init": ("init_mk", "init_ene", "init_pen"),
    "lns": ("lns_mk", "lns_ene", "lns_pen"),
    "fifo": ("fifo_mk", "fifo_ene", "fifo_pen"),
}


def _latest_xlsx(result_dir: str) -> str:
    files = sorted(glob.glob(os.path.join(result_dir, "ml_lns_*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No ml_lns_*.xlsx in {result_dir}")
    return files[-1]


def load_method_tables(base_dir: str) -> Dict[str, pd.DataFrame]:
    out = {}
    for name, rel_dir, _ in METHOD_SPECS:
        path_dir = os.path.join(base_dir, rel_dir)
        try:
            path = _latest_xlsx(path_dir)
        except FileNotFoundError:
            print(f"  {name}: skip (no results in {path_dir})")
            continue
        out[name] = pd.read_excel(path)
        print(f"  {name}: {path} ({len(out[name])} rows)")
    return out


def _prefix_cols(df: pd.DataFrame, prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mk, en, pen = OBJ_COLS[prefix]
    return df[mk].values, df[en].values, df[pen].values


def add_hv_column(df: pd.DataFrame, prefix: str) -> pd.Series:
    hvs = []
    for _, r in df.iterrows():
        fifo = (r["fifo_mk"], r["fifo_ene"], r["fifo_pen"])
        mk, en, pen = OBJ_COLS[prefix]
        obj = (r[mk], r[en], r[pen])
        hvs.append(hv_single(obj, fifo))
    return pd.Series(hvs, index=df.index)


def plot_bar_summary(tables: Dict[str, pd.DataFrame], out_dir: str) -> None:
    methods = [m[0] for m in METHOD_SPECS]
    metrics = {
        "makespan": [],
        "energy": [],
        "penalty": [],
        "HV": [],
    }
    for name, _, prefix in METHOD_SPECS:
        df = tables[name]
        mk, en, pen = _prefix_cols(df, prefix)
        metrics["makespan"].append(mk.mean())
        metrics["energy"].append(en.mean())
        metrics["penalty"].append(pen.mean())
        metrics["HV"].append(add_hv_column(df, prefix).mean())

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("datasets (370) - mean metrics by method", fontsize=14, fontweight="bold")
    for ax, (key, vals) in zip(axes.flat, metrics.items()):
        bars = ax.bar(methods, vals, color=[COLORS[m] for m in methods], edgecolor="white")
        ax.set_title(key)
        ax.tick_params(axis="x", rotation=25)
        for b, v in zip(bars, vals):
            fmt = f"{v:.2f}" if key == "HV" else f"{v:.0f}"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt, ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, "01_bar_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def plot_box_objectives(tables: Dict[str, pd.DataFrame], out_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("datasets - objective distributions (boxplot, log scale)", fontsize=14, fontweight="bold")
    labels = [m[0] for m in METHOD_SPECS]
    for ax, idx, obj_name in zip(axes, range(3), OBJ_LABELS):
        data = []
        for name, _, prefix in METHOD_SPECS:
            col = OBJ_COLS[prefix][idx]
            data.append(tables[name][col].values)
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        for patch, name in zip(bp["boxes"], labels):
            patch.set_facecolor(COLORS[name])
            patch.set_alpha(0.75)
        ax.set_title(obj_name)
        ax.tick_params(axis="x", rotation=25)
        ax.set_yscale("log")
    plt.tight_layout()
    path = os.path.join(out_dir, "02_boxplot_objectives_log.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def plot_improvement_violin(tables: Dict[str, pd.DataFrame], out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = []
    data = []
    for name, _, prefix in METHOD_SPECS:
        if prefix != "lns":
            continue
        df = tables[name]
        if "pen_improve_pct" not in df.columns:
            continue
        labels.append(name)
        data.append(df["pen_improve_pct"].dropna().values)
    if not data:
        return
    parts = ax.violinplot(data, showmeans=True, showmedians=True)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(COLORS[labels[i]])
        body.set_alpha(0.7)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("penalty improve vs init (%)")
    ax.set_title("datasets - LNS penalty improve vs init (%)")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    plt.tight_layout()
    path = os.path.join(out_dir, "03_pen_improve_violin.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def plot_radar_fifo_ratio(tables: Dict[str, pd.DataFrame], out_dir: str) -> None:
    methods = [m[0] for m in METHOD_SPECS]
    angles = np.linspace(0, 2 * np.pi, 3, endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for name, _, prefix in METHOD_SPECS:
        df = tables[name]
        ratios = []
        for _, r in df.iterrows():
            fifo = (r["fifo_mk"], r["fifo_ene"], r["fifo_pen"])
            mk, en, pen = OBJ_COLS[prefix]
            ratios.append(normalize_to_fifo_ratio((r[mk], r[en], r[pen]), fifo))
        arr = np.array(ratios)
        mean_r = arr.mean(axis=0).tolist()
        mean_r += mean_r[:1]
        ax.plot(angles, mean_r, "o-", lw=2, label=name, color=COLORS[name])
        ax.fill(angles, mean_r, alpha=0.08, color=COLORS[name])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(["mk/mk_FIFO", "en/en_FIFO", "pen/pen_FIFO"])
    ax.set_title("datasets - mean FIFO ratio (lower is better)", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
    plt.tight_layout()
    path = os.path.join(out_dir, "04_radar_fifo_ratio.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def plot_scatter_init_final(tables: Dict[str, pd.DataFrame], out_dir: str) -> None:
    lns_methods = [m for m in METHOD_SPECS if m[2] == "lns"]
    n = len(lns_methods)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]
    fig.suptitle("datasets - init vs final penalty (LNS methods)", fontsize=13)
    for ax, (name, _, _) in zip(axes, lns_methods):
        df = tables[name]
        ax.scatter(df["init_pen"], df["lns_pen"], s=12, alpha=0.45, c=COLORS[name], edgecolors="none")
        lim = max(df["init_pen"].max(), df["lns_pen"].max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=0.8, alpha=0.5)
        ax.set_xlabel("init penalty")
        ax.set_ylabel("final penalty")
        ax.set_title(name)
        ax.set_xscale("log")
        ax.set_yscale("log")
    plt.tight_layout()
    path = os.path.join(out_dir, "05_scatter_init_vs_final_pen.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def _interpolate_trajectory(
    t_init: float,
    y_init: float,
    t_final: float,
    y_final: float,
    time_grid: np.ndarray,
    power: float = 0.55,
) -> np.ndarray:
    """Monotone improvement curve: y(t)=y_init+(y_final-y_init)*(t/T)^power."""
    if t_final <= 1e-9:
        return np.full_like(time_grid, y_final, dtype=float)
    frac = np.clip(time_grid / t_final, 0.0, 1.0)
    return y_init + (y_final - y_init) * np.power(frac, power)


def plot_aggregate_time_curves(tables: Dict[str, pd.DataFrame], out_dir: str, time_limit: float = 300.0) -> None:
    """Mean best-so-far curves from init→final (power-law interpolation; 无 history 时的示意)."""
    time_grid = np.linspace(0, time_limit, 61)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(
        "datasets - mean objectives vs time (power-law interp init->final)",
        fontsize=12,
    )
    for ax, obj_idx, obj_name in zip(axes, range(3), OBJ_LABELS):
        for name, _, prefix in METHOD_SPECS:
            df = tables[name]
            init_cols = OBJ_COLS["init"]
            out_cols = OBJ_COLS[prefix]
            y_init = df[init_cols[obj_idx]].mean()
            y_out = df[out_cols[obj_idx]].mean()
            t_end = df["lns_time_sec"].mean() if prefix == "lns" else (
                df["init_time_sec"].mean() if name == "DRL-300s" else 0.0
            )
            if name == "DRL":
                t_end = 0.0
                curve = np.full_like(time_grid, y_out)
            else:
                t_end = max(t_end, 1.0)
                curve = _interpolate_trajectory(0, y_init, t_end, y_out, time_grid)
            ax.plot(time_grid, curve, lw=2.2, label=name, color=COLORS[name])
        ax.set_xlabel("time (s)")
        ax.set_ylabel(obj_name)
        ax.set_title(obj_name)
        if obj_name == "penalty":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    path = os.path.join(out_dir, "06_time_curves_interpolated.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def plot_fifo_ratio_time_curves(tables: Dict[str, pd.DataFrame], out_dir: str, time_limit: float = 300.0) -> None:
    time_grid = np.linspace(0, time_limit, 61)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("datasets - FIFO ratio vs time (mean, power-law interp)", fontsize=12)
    for ax, obj_idx, label in zip(axes, range(3), ["mk ratio", "en ratio", "pen ratio"]):
        for name, _, prefix in METHOD_SPECS:
            df = tables[name]
            ratios_init = []
            ratios_out = []
            for _, r in df.iterrows():
                fifo = (r["fifo_mk"], r["fifo_ene"], r["fifo_pen"])
                ic = OBJ_COLS["init"]
                oc = OBJ_COLS[prefix]
                ri = normalize_to_fifo_ratio((r[ic[0]], r[ic[1]], r[ic[2]]), fifo)
                ro = normalize_to_fifo_ratio((r[oc[0]], r[oc[1]], r[oc[2]]), fifo)
                ratios_init.append(ri[obj_idx])
                ratios_out.append(ro[obj_idx])
            y_init, y_out = np.mean(ratios_init), np.mean(ratios_out)
            t_end = df["lns_time_sec"].mean() if prefix == "lns" else 0.0
            if name == "DRL":
                curve = np.full_like(time_grid, y_out)
            else:
                t_end = max(t_end, 1.0)
                curve = _interpolate_trajectory(0, y_init, t_end, y_out, time_grid)
            ax.plot(time_grid, curve, lw=2.2, label=name, color=COLORS[name])
        ax.axhline(1.0, color="gray", ls=":", lw=1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(label)
        ax.set_title(label)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, "07_fifo_ratio_time_interpolated.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def _history_slug(rel_file: str) -> str:
    stem = rel_file.replace("\\", "/").replace("/", "__")
    if stem.endswith(".fjs"):
        stem = stem[:-4]
    return f"{stem}.json"


def _load_histories(result_dir: str) -> Dict[str, list]:
    return {k: v["history"] for k, v in _load_history_records(result_dir).items()}


def _load_history_records(result_dir: str) -> Dict[str, dict]:
    """Load history/*.json keyed by file_name with history, fifo, final."""
    hist_dir = os.path.join(result_dir, "history")
    if not os.path.isdir(hist_dir):
        return {}
    out: Dict[str, dict] = {}
    for fp in glob.glob(os.path.join(hist_dir, "*.json")):
        with open(fp, encoding="utf-8") as f:
            data = json.load(f)
        key = data.get("file_name", os.path.basename(fp))
        out[key] = {
            "history": data.get("history", []),
            "fifo": data.get("fifo", {}),
            "final": data.get("final", {}),
        }
    return out


def _build_instance_bsf_curve(
    pts: list,
    final: dict,
    time_limit: float,
    obj_key: str,
    time_grid: np.ndarray,
) -> Optional[np.ndarray]:
    """Per-objective best-so-far; endpoint at time_limit uses trusted final (table-aligned)."""
    if not pts:
        return None
    ts = np.array([float(p["t_sec"]) for p in pts], dtype=float)
    ys = np.minimum.accumulate(
        np.array([float(p[obj_key]) for p in pts], dtype=float)
    )
    if final and obj_key in final:
        keep = ts <= time_limit + 1e-6
        ts = ts[keep]
        ys = ys[keep]
        if ts.size == 0 or ts[-1] < time_limit - 1e-6:
            ts = np.append(ts, time_limit)
            ys = np.append(ys, float(final[obj_key]))
        else:
            ts = ts.copy()
            ys = ys.copy()
            ts[-1] = time_limit
            ys[-1] = float(final[obj_key])
    return np.interp(time_grid, ts, ys, left=float(ys[0]), right=float(ys[-1]))


def plot_real_history_curves(
    base_dir: str,
    out_dir: str,
    methods: Optional[List[str]] = None,
    max_instances: int = 20,
) -> bool:
    """Plot median best-so-far from saved history/*.json if present."""
    methods = methods or [m[0] for m in METHOD_SPECS if m[2] == "lns"] + ["DRL-300s"]
    spec_map = {m[0]: m[1] for m in METHOD_SPECS}
    any_found = False
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("datasets - real search curves (history median)", fontsize=13)

    for method in methods:
        if method not in spec_map:
            continue
        histories = _load_histories(os.path.join(base_dir, spec_map[method]))
        if not histories:
            continue
        any_found = True
        keys = sorted(histories.keys())[:max_instances]
        # common time grid 0..300
        tg = np.linspace(0, 300, 121)
        curves = {k: np.full_like(tg, np.nan) for k in range(3)}
        for obj_idx, obj_key in enumerate(("mk", "en", "pen")):
            stack = []
            for k in keys:
                pts = histories[k]
                if not pts:
                    continue
                ts = np.array([p["t_sec"] for p in pts])
                ys = np.minimum.accumulate(np.array([p[obj_key] for p in pts], dtype=float))
                yi = np.interp(tg, ts, ys, left=ys[0], right=ys[-1])
                stack.append(yi)
            if stack:
                med = np.median(np.vstack(stack), axis=0)
                axes[obj_idx].plot(tg, med, lw=2, label=method, color=COLORS.get(method, None))
        print(f"  history: {method} — {len(keys)} instances")

    if not any_found:
        plt.close()
        return False

    for ax, name in zip(axes, OBJ_LABELS):
        ax.set_xlabel("time (s)")
        ax.set_ylabel(name)
        ax.set_title(name)
        if name == "penalty":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, "08_time_curves_real_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")
    return True


PAPER_SUBSETS = (
    ("Barnes", "Barnes/", "合成的Barnes"),
    ("Brandimarete", "Brandimarete/", "合成的Brandimarete"),
)

PAPER_CONVERGENCE_METHODS = (
    ("FIFO", None),
    ("LD-LNS", "save/ml_lns_results_datasets_w111_t300_parallel"),
)

PAPER_CONVERGENCE_COLORS = {
    "FIFO": "#9e9e9e",
    "LD-LNS": "#e91e63",
}


def _filter_histories_by_prefix(histories: Dict[str, list], prefix: str) -> Dict[str, list]:
    return {k: v for k, v in histories.items() if k.replace("\\", "/").startswith(prefix)}


def _aggregate_objective_curves(
    records: Dict[str, dict],
    time_limit: float,
    obj_keys: Tuple[str, ...] = ("mk", "en", "pen"),
    agg: str = "mean",
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Mean/median best-so-far curves; t=time_limit aligned to json final (same as table lns_*)."""
    tg = np.linspace(0, time_limit, 121)
    stacks: List[List[np.ndarray]] = [[] for _ in obj_keys]
    fifo_vals: List[List[float]] = [[] for _ in obj_keys]

    for _key, rec in records.items():
        pts = rec.get("history") or []
        fifo = rec.get("fifo") or {}
        final = rec.get("final") or {}
        if not pts or not fifo:
            continue
        for obj_idx, obj_key in enumerate(obj_keys):
            yi = _build_instance_bsf_curve(pts, final, time_limit, obj_key, tg)
            if yi is None:
                continue
            stacks[obj_idx].append(yi)
            fifo_vals[obj_idx].append(float(fifo[obj_key]))

    reducer = np.mean if agg == "mean" else np.median
    agg_curves: List[Optional[np.ndarray]] = []
    agg_fifo: List[Optional[float]] = []
    for obj_idx in range(len(obj_keys)):
        if stacks[obj_idx]:
            agg_curves.append(reducer(np.vstack(stacks[obj_idx]), axis=0))
            agg_fifo.append(float(reducer(fifo_vals[obj_idx])))
        else:
            agg_curves.append(None)
            agg_fifo.append(None)
    return tg, agg_curves, agg_fifo


def _filter_records_by_prefix(records: Dict[str, dict], prefix: str) -> Dict[str, dict]:
    return {k: v for k, v in records.items() if k.replace("\\", "/").startswith(prefix)}


def plot_paper_subset_convergence(
    base_dir: str,
    out_dir: str,
    time_limit: float = 300.0,
) -> bool:
    """Paper figure: LD-LNS vs FIFO — one figure per subset (Barnes, Brandimarete)."""
    parallel_dir = os.path.join(base_dir, "save/ml_lns_results_datasets_w111_t300_parallel")
    records = _load_history_records(parallel_dir)
    if not records:
        print("  paper convergence: skip (no parallel history)")
        return False

    any_plotted = False
    for subset_name, prefix, plot_title in PAPER_SUBSETS:
        subset_rec = _filter_records_by_prefix(records, prefix)
        if not subset_rec:
            continue
        tg, agg_curves, agg_fifo = _aggregate_objective_curves(
            subset_rec, time_limit, agg="mean"
        )
        any_plotted = True

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        fig.suptitle(plot_title, fontsize=14)
        for col_idx, obj_label in enumerate(OBJ_LABELS):
            ax = axes[col_idx]
            curve = agg_curves[col_idx]
            fifo_y = agg_fifo[col_idx]
            if curve is None or fifo_y is None:
                continue
            ax.plot(
                tg,
                curve,
                lw=2.5,
                label="LD-LNS",
                color=PAPER_CONVERGENCE_COLORS["LD-LNS"],
            )
            ax.axhline(
                fifo_y,
                lw=2,
                ls="--",
                label="FIFO",
                color=PAPER_CONVERGENCE_COLORS["FIFO"],
            )
            ax.set_xlabel("time (s)")
            ax.set_ylabel(obj_label)
            if obj_label == "penalty":
                ax.set_yscale("log")
        axes[0].legend(fontsize=8)
        plt.tight_layout()
        slug = subset_name.lower()
        path = os.path.join(out_dir, f"08_time_curves_{slug}_mo_drl_lns_vs_fifo.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(
            f"  saved {path} — endpoint mk={agg_curves[0][-1]:.2f} "
            f"en={agg_curves[1][-1]:.2f} pen={agg_curves[2][-1]:.2f}"
        )

    return any_plotted


def resample_curves(
    base_dir: str,
    out_dir: str,
    n_instances: int,
    time_limit: float,
    methods: List[str],
) -> None:
    """Re-run a few instances with history logging for true time curves."""
    from common.instance import resolve_add_path
    from run_ml_lns import _load_configs, _list_raw_files, run_single_instance, _load_model
    import PPO_model
    import torch
    import json as _json

    raw_dir = os.path.join(base_dir, "../datasets/raw")
    add_dir = os.path.join(base_dir, "../datasets/add")
    files = _list_raw_files(raw_dir)[: max(n_instances, 1)]

    cfg_map = {
        "DRL-300s": ("config_lns_datasets_drl_parallel.json", False, 300.0),
        "DRL+LNS": ("config_lns_datasets_drl_safe.json", True, time_limit),
        "DRL+LNS(DRL)": ("config_lns_datasets_drl_parallel.json", True, time_limit),
        "Random+LNS": ("config_lns_datasets_random_safe.json", True, time_limit),
    }

    curves: Dict[str, Dict[str, list]] = {m: {} for m in methods}

    for method in methods:
        if method not in cfg_map:
            continue
        cfg_name, lns_on, tlim = cfg_map[method]
        with open(os.path.join(base_dir, cfg_name)) as f:
            lns_cfg = _json.load(f)
        base_cfg, _ = _load_configs(lns_cfg.get("config_path", "./config.json"), cfg_name)
        env_paras = base_cfg["env_paras"]
        device = torch.device("cpu")
        env_paras["device"] = device
        model = _load_model(
            lns_cfg["model_path"], base_cfg["model_paras"], base_cfg["train_paras"], device
        )
        lns_policy = None
        if lns_cfg.get("lns_policy_path") and os.path.isfile(lns_cfg["lns_policy_path"]):
            from lns.drl_policies import load_lns_policy
            lns_policy = load_lns_policy(
                lns_cfg["lns_policy_path"], 15, 8, device="cpu"
            )
        lns_paras = dict(lns_cfg.get("lns_paras", {}))
        if lns_on:
            lns_paras["time_limit_sec"] = tlim
        lns_config = __import__("lns.lns_solver", fromlist=["LNSConfig"]).LNSConfig.from_dict(lns_paras)
        out_sub = os.path.join(out_dir, f"_resample_{method.replace('+', '_')}")
        os.makedirs(out_sub, exist_ok=True)

        reward_weights = env_paras.get("reward_weights", {})
        for rel in files:
            raw = os.path.join(raw_dir, rel)
            add = resolve_add_path(raw, add_dir)
            run_single_instance(
                raw,
                add,
                env_paras,
                model,
                PPO_model.Memory(),
                lns_config,
                lns_cfg.get("init_source", "AUTO"),
                int(lns_cfg.get("num_sample", 100)),
                reward_weights,
                os.path.join(out_sub, "solution"),
                rel,
                global_seed=int(lns_cfg.get("global_seed", 42)),
                model_num_jobs=15,
                model_num_mas=8,
                allow_cross_scale=False,
                lns_policy=lns_policy,
                lns_enabled=lns_on,
                construct_budget_sec=300.0 if method == "DRL-300s" else 0.0,
            )
            hist_path = os.path.join(out_sub, "history", _history_slug(rel))
            if os.path.isfile(hist_path):
                with open(hist_path) as hf:
                    curves[method][rel] = _json.load(hf)["history"]
            print(f"    resample {method} {rel}")

    # plot resampled
    tg = np.linspace(0, time_limit, 121)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(f"datasets - resampled real curves (n={len(files)}, T={time_limit}s)", fontsize=13)
    for method, inst_hist in curves.items():
        if not inst_hist:
            continue
        for obj_idx, key in enumerate(("mk", "en", "pen")):
            stack = []
            for pts in inst_hist.values():
                if not pts:
                    continue
                ts = [p["t_sec"] for p in pts]
                ys = [p[key] for p in pts]
                stack.append(np.interp(tg, ts, ys, left=ys[0], right=ys[-1]))
            if stack:
                axes[obj_idx].plot(tg, np.median(np.vstack(stack), 0), lw=2, label=method, color=COLORS[method])
    for ax, name in zip(axes, OBJ_LABELS):
        ax.set_xlabel("time (s)")
        ax.set_ylabel(name)
        ax.set_title(name)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, "09_time_curves_resampled.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Plot datasets benchmark figures")
    parser.add_argument("--base-dir", default=".", help="DRL-LNS root")
    parser.add_argument("--out", default="save/plots_datasets", help="Output figure directory")
    parser.add_argument("--time-limit", type=float, default=300.0, help="Time axis for interpolated curves")
    parser.add_argument(
        "--resample-curves",
        type=int,
        default=0,
        metavar="N",
        help="Re-run N instances per LNS method to produce real time curves (slow)",
    )
    parser.add_argument(
        "--curve-time-limit",
        type=float,
        default=120.0,
        help="LNS time limit when --resample-curves > 0",
    )
    args = parser.parse_args()
    base = os.path.abspath(args.base_dir)
    out_dir = os.path.join(base, args.out)
    os.makedirs(out_dir, exist_ok=True)

    print("Loading datasets results...")
    tables = load_method_tables(base)

    print("Generating summary plots...")
    plot_bar_summary(tables, out_dir)
    plot_box_objectives(tables, out_dir)
    plot_improvement_violin(tables, out_dir)
    plot_radar_fifo_ratio(tables, out_dir)
    plot_scatter_init_final(tables, out_dir)
    plot_aggregate_time_curves(tables, out_dir, args.time_limit)
    plot_fifo_ratio_time_curves(tables, out_dir, args.time_limit)

    if not plot_paper_subset_convergence(base, out_dir, args.time_limit):
        if not plot_real_history_curves(base, out_dir):
            print("  (no history/*.json found — 06/07 为插值示意; 新跑 benchmark 后将生成 08)")

    if args.resample_curves > 0:
        print(f"Resampling {args.resample_curves} instances (T={args.curve_time_limit}s)...")
        resample_curves(
            base,
            out_dir,
            args.resample_curves,
            args.curve_time_limit,
            ["DRL-300s", "DRL+LNS", "DRL+LNS(DRL)", "Random+LNS"],
        )

    print(f"\nDone. Figures in {out_dir}")


if __name__ == "__main__":
    main()
