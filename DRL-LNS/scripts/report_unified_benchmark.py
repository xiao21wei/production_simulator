#!/usr/bin/env python3
"""Unified MOO benchmark report: mk/en/pen + HV (+ IGD for 1508 only)."""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.moo_metrics import (
    build_multi_ref_front,
    hv_single,
    hv_single_norm01,
    igd_single,
    load_per_instance_baseline,
)

METHOD_LABELS = {
    "drl_only": "DRL",
    "drl_budget": "DRL-300s",
    "heuristic_safe": "DRL+LNS",
    "drl_lns": "DRL+LNS(DRL)",
    "nsga2": "NSGA2",
    "nsga3": "NSGA3",
    "random_lns": "Random+LNS",
    "baseline_1508": "Baseline(1508)",
    "baseline_fifo": "Baseline(FIFO)",
}


def _resolve_xlsx(path_or_dir: str) -> str:
    if path_or_dir.endswith(".xlsx") and os.path.isfile(path_or_dir):
        return path_or_dir
    files = sorted(glob.glob(os.path.join(path_or_dir, "ml_lns_*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No ml_lns_*.xlsx under {path_or_dir}")
    return files[-1]


def _hv_mean_from_df(df: pd.DataFrame, prefix: str) -> float:
    """Recompute normalized HV mean in [0,1] (FIFO=0)."""
    hvs = []
    for _, row in df.iterrows():
        fifo_obj = (float(row["fifo_mk"]), float(row["fifo_ene"]), float(row["fifo_pen"]))
        if prefix == "init":
            obj = (float(row["init_mk"]), float(row["init_ene"]), float(row["init_pen"]))
        else:
            obj = (float(row["lns_mk"]), float(row["lns_ene"]), float(row["lns_pen"]))
        hvs.append(hv_single_norm01(obj, fifo_obj))
    return float(np.mean(hvs)) if hvs else float("nan")


def _mean_metrics(df: pd.DataFrame, prefix: str) -> Tuple[float, float, float]:
    return (
        float(df[f"{prefix}_mk"].mean()),
        float(df[f"{prefix}_ene"].mean()),
        float(df[f"{prefix}_pen"].mean()),
    )


def _safe_mean(series: pd.Series) -> float:
    if series is None or series.empty:
        return float("nan")
    vals = pd.to_numeric(series, errors="coerce").dropna()
    return float(vals.mean()) if len(vals) else float("nan")


def _fmt_num(v: float, width: int, decimals: int = 6) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A".rjust(width)
    return f"{v:{width}.{decimals}f}"


def _row_from_df(
    label: str,
    df: pd.DataFrame,
    prefix: str,
) -> Dict[str, float]:
    mk, en, pen = _mean_metrics(df, prefix)
    hv_mean = _hv_mean_from_df(df, prefix)
    igd_nsga2 = _safe_mean(df["igd_nsga2"]) if "igd_nsga2" in df.columns else float("nan")
    igd_multi = _safe_mean(df["igd_multi_ref"]) if "igd_multi_ref" in df.columns else float("nan")
    return {
        "method": label,
        "mk": mk,
        "en": en,
        "pen": pen,
        "hv_mean": hv_mean,
        "igd_nsga2_mean": igd_nsga2,
        "igd_multi_ref_mean": igd_multi,
        "n": len(df),
    }


def _init_source_summary(dfs: List[Tuple[str, pd.DataFrame]]) -> str:
    parts = []
    for label, df in dfs:
        if "init_source" not in df.columns:
            continue
        drl = int((df["init_source"] == "DRL").sum())
        fifo = int((df["init_source"] == "FIFO").sum())
        rnd = int((df["init_source"] == "RANDOM").sum())
        nsga2 = int((df["init_source"] == "NSGA2").sum())
        nsga3 = int((df["init_source"] == "NSGA3").sum())
        parts.append(
            f"{label}: DRL={drl} FIFO={fifo} RANDOM={rnd} NSGA2={nsga2} NSGA3={nsga3} (n={len(df)})"
        )
    return "init_source 分布: " + "; ".join(parts) if parts else ""


def _fifo_baseline_row(df: pd.DataFrame) -> Dict[str, float]:
    """Aggregate FIFO schedule as baseline row (per-instance fifo_* columns)."""
    hvs = []
    for _, row in df.iterrows():
        fifo_obj = (float(row["fifo_mk"]), float(row["fifo_ene"]), float(row["fifo_pen"]))
        hvs.append(hv_single_norm01(fifo_obj, fifo_obj))
    return {
        "method": METHOD_LABELS["baseline_fifo"],
        "mk": float(df["fifo_mk"].mean()),
        "en": float(df["fifo_ene"].mean()),
        "pen": float(df["fifo_pen"].mean()),
        "hv_mean": float(np.mean(hvs)) if hvs else float("nan"),
        "igd_nsga2_mean": float("nan"),
        "igd_multi_ref_mean": float("nan"),
        "n": len(df),
    }


def _baseline_row(
    baseline_path: str,
    file_names: List[str],
    nsga2_by_name: Dict,
    baseline1508_by_name: Dict,
    fifo_by_name: Optional[Dict[str, Tuple[float, float, float]]] = None,
) -> Dict[str, float]:
    objs = []
    hvs = []
    igd_nsga = []
    igd_multi = []
    for fname in file_names:
        if fname not in baseline1508_by_name:
            continue
        obj = baseline1508_by_name[fname]
        objs.append(obj)
        fifo_obj = (fifo_by_name or {}).get(fname, obj)
        hvs.append(hv_single_norm01(obj, fifo_obj))
        nsga = nsga2_by_name.get(fname)
        if nsga is not None:
            igd_nsga.append(igd_single(obj, np.array([nsga], dtype=float)))
        front = build_multi_ref_front(fifo_obj, nsga, obj)
        if front.size > 0:
            igd_multi.append(igd_single(obj, front))
    if not objs:
        return {
            "method": METHOD_LABELS["baseline_1508"],
            "mk": float("nan"),
            "en": float("nan"),
            "pen": float("nan"),
            "hv_mean": float("nan"),
            "igd_nsga2_mean": float("nan"),
            "igd_multi_ref_mean": float("nan"),
            "n": 0,
        }
    arr = np.array(objs, dtype=float)
    return {
        "method": METHOD_LABELS["baseline_1508"],
        "mk": float(arr[:, 0].mean()),
        "en": float(arr[:, 1].mean()),
        "pen": float(arr[:, 2].mean()),
        "hv_mean": float(np.mean(hvs)),
        "igd_nsga2_mean": float(np.mean(igd_nsga)) if igd_nsga else float("nan"),
        "igd_multi_ref_mean": float(np.mean(igd_multi)) if igd_multi else float("nan"),
        "n": len(objs),
    }


def _format_table(
    rows: List[Dict],
    include_multi: bool = False,
    datasets_mode: bool = False,
    obj_decimals: int = 2,
    hv_decimals: int = 6,
    igd_decimals: int = 2,
) -> str:
    if datasets_mode:
        header = f"{'方法':<18} {'mk':>14} {'en':>14} {'pen':>16} {'HV_norm':>18} {'n':>4}"
        lines = [header, "-" * len(header)]
        for r in rows:
            lines.append(
                f"{r['method']:<18} {_fmt_num(r['mk'], 14, obj_decimals)} "
                f"{_fmt_num(r['en'], 14, obj_decimals)} {_fmt_num(r['pen'], 16, obj_decimals)} "
                f"{_fmt_num(r['hv_mean'], 18, hv_decimals)} {r['n']:4d}"
            )
        return "\n".join(lines)

    if include_multi:
        header = f"{'方法':<18} {'mk':>14} {'en':>14} {'pen':>16} {'HV_norm':>18} {'IGD_NSGA2':>18} {'IGD_multi':>18} {'n':>4}"
    else:
        header = f"{'方法':<18} {'mk':>14} {'en':>14} {'pen':>16} {'HV_norm':>18} {'IGD_NSGA2':>18} {'n':>4}"
    lines = [header, "-" * len(header)]
    for r in rows:
        if include_multi:
            lines.append(
                f"{r['method']:<18} {_fmt_num(r['mk'], 14, obj_decimals)} "
                f"{_fmt_num(r['en'], 14, obj_decimals)} {_fmt_num(r['pen'], 16, obj_decimals)} "
                f"{_fmt_num(r['hv_mean'], 18, hv_decimals)} "
                f"{_fmt_num(r['igd_nsga2_mean'], 18, igd_decimals)} "
                f"{_fmt_num(r['igd_multi_ref_mean'], 18, igd_decimals)} {r['n']:4d}"
            )
        else:
            lines.append(
                f"{r['method']:<18} {_fmt_num(r['mk'], 14, obj_decimals)} "
                f"{_fmt_num(r['en'], 14, obj_decimals)} {_fmt_num(r['pen'], 16, obj_decimals)} "
                f"{_fmt_num(r['hv_mean'], 18, hv_decimals)} "
                f"{_fmt_num(r['igd_nsga2_mean'], 18, igd_decimals)} {r['n']:4d}"
            )
    return "\n".join(lines)


def build_report_rows(
    only_df: pd.DataFrame,
    budget_df: Optional[pd.DataFrame],
    safe_df: pd.DataFrame,
    parallel_df: pd.DataFrame,
    baseline_path: str,
    random_df: Optional[pd.DataFrame] = None,
    nsga2_df: Optional[pd.DataFrame] = None,
    nsga3_df: Optional[pd.DataFrame] = None,
    skip_baseline: bool = False,
    tag: str = "",
) -> Tuple[List[Dict], str, str]:
    datasets_mode = tag == "datasets"
    rows = [
        _row_from_df(METHOD_LABELS["drl_only"], only_df, "init"),
    ]
    if budget_df is not None:
        rows.append(_row_from_df(METHOD_LABELS["drl_budget"], budget_df, "lns"))
    rows.append(_row_from_df(METHOD_LABELS["heuristic_safe"], safe_df, "lns"))
    rows.append(_row_from_df(METHOD_LABELS["drl_lns"], parallel_df, "lns"))
    if nsga2_df is not None:
        rows.append(_row_from_df(METHOD_LABELS["nsga2"], nsga2_df, "lns"))
    if nsga3_df is not None:
        rows.append(_row_from_df(METHOD_LABELS["nsga3"], nsga3_df, "lns"))
    if random_df is not None:
        rows.append(_row_from_df(METHOD_LABELS["random_lns"], random_df, "lns"))

    if not skip_baseline:
        if datasets_mode:
            rows.append(_fifo_baseline_row(only_df))
        elif os.path.isfile(baseline_path):
            nsga2_by_name = load_per_instance_baseline(baseline_path, "NSGA2-1610")
            baseline1508_by_name = load_per_instance_baseline(baseline_path, "1508")
            fifo_by_name = {
                str(r["file_name"]): (float(r["fifo_mk"]), float(r["fifo_ene"]), float(r["fifo_pen"]))
                for _, r in only_df.iterrows()
            }
            file_names = only_df["file_name"].astype(str).tolist()
            rows.append(
                _baseline_row(baseline_path, file_names, nsga2_by_name, baseline1508_by_name, fifo_by_name)
            )

    if datasets_mode:
        note = (
            "指标说明: mk/en/pen=算术均值; HV_norm=FIFO比值空间单点超体积归一化至[0,1]"
            "(clip((HV_raw-1)/7,0,1), FIFO=0), 逐实例均值; "
            "选解规则=FIFO比值欧氏距离最小(与 DRL 构造一致)."
        )
    else:
        note = (
            "指标说明: mk/en/pen=算术均值; HV_norm=FIFO比值空间单点超体积归一化至[0,1]"
            "(clip((HV_raw-1)/7,0,1), FIFO=0), 逐实例均值; "
            "IGD_NSGA2=对 NSGA2-1610 逐实例 IGD 均值(越小越好, 无匹配参考则为 N/A); "
            "选解规则=FIFO比值欧氏距离最小(与 DRL 构造一致)."
        )

    init_parts: List[Tuple[str, pd.DataFrame]] = [("DRL_only", only_df)]
    if budget_df is not None:
        init_parts.append(("DRL-300s", budget_df))
    init_parts.extend([
        ("DRL+LNS", safe_df),
        ("DRL+LNS(DRL)", parallel_df),
    ])
    if random_df is not None:
        init_parts.append(("Random+LNS", random_df))
    if nsga2_df is not None:
        init_parts.append(("NSGA2", nsga2_df))
    if nsga3_df is not None:
        init_parts.append(("NSGA3", nsga3_df))
    init_summary = _init_source_summary(init_parts)

    return rows, note, init_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", required=True, help="DRL_only xlsx or directory")
    parser.add_argument("--safe", required=True, help="DRL+LNS xlsx or directory")
    parser.add_argument("--parallel", required=True, help="DRL+LNS(DRL) xlsx or directory")
    parser.add_argument("--budget", default=None, help="DRL-300s xlsx or directory")
    parser.add_argument("--random", default=None, help="Random+LNS xlsx or directory")
    parser.add_argument("--nsga2", default=None, help="NSGA2 xlsx or directory")
    parser.add_argument("--nsga3", default=None, help="NSGA3 xlsx or directory")
    parser.add_argument("--baseline", default="../results.xlsx")
    parser.add_argument("--skip-baseline", action="store_true", help="Omit baseline row")
    parser.add_argument("--tag", default="", help="Report tag e.g. datasets")
    parser.add_argument("--smoke", action="store_true", help="Tag report as smoke run")
    parser.add_argument("--out", default=None, help="Output txt path")
    parser.add_argument("--csv", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    only_df = pd.read_excel(_resolve_xlsx(args.only))
    safe_df = pd.read_excel(_resolve_xlsx(args.safe))
    parallel_df = pd.read_excel(_resolve_xlsx(args.parallel))
    budget_df = pd.read_excel(_resolve_xlsx(args.budget)) if args.budget else None
    random_df = pd.read_excel(_resolve_xlsx(args.random)) if args.random else None
    nsga2_df = pd.read_excel(_resolve_xlsx(args.nsga2)) if args.nsga2 else None
    nsga3_df = pd.read_excel(_resolve_xlsx(args.nsga3)) if args.nsga3 else None

    rows, note, init_summary = build_report_rows(
        only_df,
        budget_df,
        safe_df,
        parallel_df,
        args.baseline,
        random_df=random_df,
        nsga2_df=nsga2_df,
        nsga3_df=nsga3_df,
        skip_baseline=args.skip_baseline,
        tag=args.tag,
    )
    datasets_mode = args.tag == "datasets"
    mode = "smoke" if args.smoke else "full"
    tag = f"_{args.tag}" if args.tag else ""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "save",
        f"unified_benchmark_report{tag}_{mode}_{stamp}.txt",
    )

    main_table = _format_table(rows, include_multi=False, datasets_mode=datasets_mode)
    title_tag = f" [{args.tag}]" if args.tag else ""
    report_lines = [
        f"=== Unified MOO Benchmark Report{title_tag} ({mode}, n={rows[0]['n']}) ===",
        note,
    ]
    if init_summary:
        report_lines.append(init_summary)
    report_lines.extend([
        "",
        "--- 主表 ---" if datasets_mode else "--- 主表 (IGD vs NSGA2-1610) ---",
        main_table,
    ])
    if not datasets_mode:
        supp_table = _format_table(rows, include_multi=True, datasets_mode=False)
        report_lines.extend([
            "",
            "--- 附表 (含 IGD_multi_ref: FIFO+NSGA2+1508) ---",
            supp_table,
        ])
    report_lines.extend([
        "",
        f"only: {_resolve_xlsx(args.only)}",
        f"budget: {_resolve_xlsx(args.budget) if args.budget else 'N/A'}",
        f"safe: {_resolve_xlsx(args.safe)}",
        f"parallel: {_resolve_xlsx(args.parallel)}",
        f"random: {_resolve_xlsx(args.random) if args.random else 'N/A'}",
        f"nsga2: {_resolve_xlsx(args.nsga2) if args.nsga2 else 'N/A'}",
        f"nsga3: {_resolve_xlsx(args.nsga3) if args.nsga3 else 'N/A'}",
    ])
    report = "\n".join(report_lines)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)
    print(f"\nSaved: {out_path}")

    if args.csv:
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
