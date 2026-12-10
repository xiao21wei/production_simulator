#!/usr/bin/env python3
"""Per-subdataset breakdown for datasets benchmark (Barnes, Brandimarete, ...)."""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_script_dir))
sys.path.insert(0, _script_dir)

from report_unified_benchmark import (
    _format_table,
    _resolve_xlsx,
    build_report_rows,
)


def _subset_key(file_name: str) -> str:
    return str(file_name).replace("\\", "/").split("/")[0]


def _filter_subset(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    keys = df["file_name"].astype(str).map(_subset_key)
    return df[keys == subset].copy()


def _discover_subsets(dfs: List[pd.DataFrame]) -> List[str]:
    subsets = set()
    for df in dfs:
        subsets.update(df["file_name"].astype(str).map(_subset_key))
    return sorted(subsets)


def _load_tables(args) -> Dict[str, Optional[pd.DataFrame]]:
    return {
        "only": pd.read_excel(_resolve_xlsx(args.only)),
        "budget": pd.read_excel(_resolve_xlsx(args.budget)) if args.budget else None,
        "safe": pd.read_excel(_resolve_xlsx(args.safe)),
        "parallel": pd.read_excel(_resolve_xlsx(args.parallel)),
        "random": pd.read_excel(_resolve_xlsx(args.random)) if args.random else None,
        "nsga2": pd.read_excel(_resolve_xlsx(args.nsga2)) if args.nsga2 else None,
        "nsga3": pd.read_excel(_resolve_xlsx(args.nsga3)) if args.nsga3 else None,
    }


def _fmt_delivery_table(rows: List[Dict]) -> str:
    header = (
        f"{'方法':<18} {'早于交期':>10} {'准时':>8} {'晚于交期':>10} "
        f"{'有效实例':>10} {'子集实例':>8}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['method']:<18} {r['before_due']:>10} {r['on_due']:>8} "
            f"{r['after_due']:>10} {r['n_filled']:>10} {r['n_inst']:>8}"
        )
    return "\n".join(lines)


DELIVERY_METHODS = [
    ("DRL", "only"),
    ("DRL-300s", "budget"),
    ("DRL+LNS", "safe"),
    ("DRL+LNS(DRL)", "parallel"),
    ("NSGA2", "nsga2"),
    ("NSGA3", "nsga3"),
    ("Random+LNS", "random"),
]


def _delivery_rows_for_subset(
    tables: Dict[str, Optional[pd.DataFrame]],
    subset: str,
    fifo_stats: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    rows: List[Dict] = []
    for label, key in DELIVERY_METHODS:
        df = tables.get(key)
        if df is None or "jobs_before_due" not in df.columns:
            continue
        sub = _filter_subset(df, subset)
        valid = sub.dropna(subset=["jobs_before_due"])
        rows.append({
            "method": label,
            "before_due": int(valid["jobs_before_due"].sum()) if len(valid) else 0,
            "on_due": int(valid["jobs_on_due"].sum()) if len(valid) else 0,
            "after_due": int(valid["jobs_after_due"].sum()) if len(valid) else 0,
            "n_filled": len(valid),
            "n_inst": len(sub),
        })
    if fifo_stats:
        rows.append({
            "method": "Baseline(FIFO)",
            "before_due": fifo_stats["before_due"],
            "on_due": fifo_stats["on_due"],
            "after_due": fifo_stats["after_due"],
            "n_filled": fifo_stats["n_filled"],
            "n_inst": fifo_stats["n_inst"],
        })
    return rows


def _fifo_delivery_for_subset(
    only_df: pd.DataFrame,
    subset: str,
    raw_root: str,
    add_dir: str,
) -> Dict[str, int]:
    from common.instance import load_instance, resolve_add_path
    from eval.fast_scheduler import FastScheduleEvaluator, delivery_timing_counts
    from eval.schedule_solution import build_fifo_solution

    sub = _filter_subset(only_df, subset)
    before = on_due = after = 0
    filled = 0
    for _, row in sub.iterrows():
        rel = str(row["file_name"])
        raw_path = row.get("raw_path")
        if not raw_path or not os.path.isfile(str(raw_path)):
            raw_path = os.path.join(raw_root, rel)
        add_path = resolve_add_path(str(raw_path), add_dir, raw_root=raw_root)
        try:
            inst = load_instance(str(raw_path), add_path)
            sim = FastScheduleEvaluator(inst).simulate(build_fifo_solution(inst))
            b, o, a, _ = delivery_timing_counts(inst, sim.job_completion)
            before += b
            on_due += o
            after += a
            filled += 1
        except (OSError, ValueError):
            pass
    return {
        "before_due": before,
        "on_due": on_due,
        "after_due": after,
        "n_filled": filled,
        "n_inst": len(sub),
    }


def build_subset_report(
    tables: Dict[str, Optional[pd.DataFrame]],
    subset: str,
    baseline_path: str,
    tag: str = "datasets",
) -> Tuple[List[Dict], str, int]:
    only_df = _filter_subset(tables["only"], subset)
    if only_df.empty:
        return [], "", 0

    budget_df = (
        _filter_subset(tables["budget"], subset) if tables["budget"] is not None else None
    )
    safe_df = _filter_subset(tables["safe"], subset)
    parallel_df = _filter_subset(tables["parallel"], subset)
    random_df = (
        _filter_subset(tables["random"], subset) if tables["random"] is not None else None
    )
    nsga2_df = (
        _filter_subset(tables["nsga2"], subset) if tables["nsga2"] is not None else None
    )
    nsga3_df = (
        _filter_subset(tables["nsga3"], subset) if tables["nsga3"] is not None else None
    )

    rows, note, _ = build_report_rows(
        only_df,
        budget_df,
        safe_df,
        parallel_df,
        baseline_path,
        random_df=random_df,
        nsga2_df=nsga2_df,
        nsga3_df=nsga3_df,
        skip_baseline=False,
        tag=tag,
    )
    return rows, note, len(only_df)


def main():
    parser = argparse.ArgumentParser(
        description="Generate per-subdataset MOO tables for datasets benchmark"
    )
    parser.add_argument("--only", required=True)
    parser.add_argument("--safe", required=True)
    parser.add_argument("--parallel", required=True)
    parser.add_argument("--budget", default=None)
    parser.add_argument("--random", default=None)
    parser.add_argument("--nsga2", default=None)
    parser.add_argument("--nsga3", default=None)
    parser.add_argument("--baseline", default="../results.xlsx")
    parser.add_argument("--tag", default="datasets")
    parser.add_argument("--out", default=None)
    parser.add_argument("--csv", default=None, help="Long-form CSV: subset,method,mk,en,pen,hv_mean,n")
    parser.add_argument(
        "--subset",
        default=None,
        help="Comma-separated subset names; default = all discovered",
    )
    parser.add_argument("--raw-root", default="../datasets/raw")
    parser.add_argument("--add-dir", default="../datasets/add")
    args = parser.parse_args()

    tables = _load_tables(args)
    all_dfs = [df for df in tables.values() if df is not None]
    subsets = _discover_subsets(all_dfs)
    if args.subset:
        allow = {s.strip() for s in args.subset.split(",") if s.strip()}
        subsets = [s for s in subsets if s in allow]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "save",
        f"unified_benchmark_report_datasets_by_subset_{stamp}.txt",
    )

    lines = [
        f"=== Datasets Benchmark by Subset [{args.tag}] ===",
        f"Subsets: {len(subsets)} | total instances: {len(tables['only'])}",
    ]

    delivery_note = (
        "交付统计: 早于交期=完工时间<交期; 准时=相等; 晚于交期=完工时间>交期; "
        "按工件数汇总; 有效实例=该子集内有交付统计的实例数(部分实例因解文件冲突暂无数据)."
    )

    long_rows: List[Dict] = []
    delivery_long: List[Dict] = []
    note = ""

    for subset in subsets:
        rows, note, n_inst = build_subset_report(
            tables, subset, args.baseline, tag=args.tag
        )
        if not rows:
            continue
        fifo_stats = _fifo_delivery_for_subset(
            tables["only"], subset, args.raw_root, args.add_dir
        )
        deliv_rows = _delivery_rows_for_subset(tables, subset, fifo_stats)
        lines.extend([
            "",
            f"--- {subset} (n={n_inst}) ---",
            _format_table(rows, include_multi=False, datasets_mode=(args.tag == "datasets")),
        ])
        if deliv_rows:
            lines.extend([
                "",
                f"--- {subset} 交付统计 (工件数汇总) ---",
                _fmt_delivery_table(deliv_rows),
            ])
        for r in rows:
            long_rows.append({"subset": subset, **r})
        for r in deliv_rows:
            delivery_long.append({"subset": subset, **r})

    if note:
        lines.insert(1, note)
    lines.insert(2, delivery_note)

    lines.extend([
        "",
        "--- sources ---",
        f"only: {_resolve_xlsx(args.only)}",
        f"budget: {_resolve_xlsx(args.budget) if args.budget else 'N/A'}",
        f"safe: {_resolve_xlsx(args.safe)}",
        f"parallel: {_resolve_xlsx(args.parallel)}",
        f"random: {_resolve_xlsx(args.random) if args.random else 'N/A'}",
        f"nsga2: {_resolve_xlsx(args.nsga2) if args.nsga2 else 'N/A'}",
        f"nsga3: {_resolve_xlsx(args.nsga3) if args.nsga3 else 'N/A'}",
    ])

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)
    print(f"\nSaved: {out_path}")

    if args.csv:
        pd.DataFrame(long_rows).to_csv(args.csv, index=False)
        print(f"CSV: {args.csv}")
    deliv_csv = (args.csv.replace(".csv", "_delivery.csv") if args.csv else None)
    if deliv_csv and delivery_long:
        pd.DataFrame(delivery_long).to_csv(deliv_csv, index=False)
        print(f"Delivery CSV: {deliv_csv}")


if __name__ == "__main__":
    main()
