#!/usr/bin/env python3
"""Per-subdataset MOO + delivery report for due_factor benchmark (6 methods)."""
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

from report_datasets_by_subset import (
    DELIVERY_METHODS,
    _delivery_rows_for_subset,
    _discover_subsets,
    _fifo_delivery_for_subset,
    _filter_subset,
    _fmt_delivery_table,
    _load_tables,
    _subset_key,
    build_subset_report,
)
from report_unified_benchmark import _format_table


DUE_DELIVERY_METHODS = [
    ("DRL", "only"),
    ("NSGA2", "nsga2"),
    ("NSGA3", "nsga3"),
    ("DRL+LNS", "safe"),
    ("DRL+LNS(DRL)", "parallel"),
    ("Random+LNS(DRL)", "random"),
]


def _delivery_rows_for_subset_due(
    tables: Dict[str, Optional[pd.DataFrame]],
    subset: str,
    fifo_stats: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    rows: List[Dict] = []
    for label, key in DUE_DELIVERY_METHODS:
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


def main():
    parser = argparse.ArgumentParser(
        description="Per-subdataset report for due_factor benchmark (6 methods)"
    )
    parser.add_argument("--due-tag", required=True, help="e.g. 12, 15, 20")
    parser.add_argument("--due-factor", type=float, required=True)
    parser.add_argument("--only", required=True)
    parser.add_argument("--safe", required=True)
    parser.add_argument("--parallel", required=True)
    parser.add_argument("--random", required=True)
    parser.add_argument("--nsga2", required=True)
    parser.add_argument("--nsga3", required=True)
    parser.add_argument("--baseline", default="../results.xlsx")
    parser.add_argument("--out", default=None)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--raw-root", default="../datasets/raw")
    parser.add_argument("--add-dir", required=True)
    args = parser.parse_args()

    tables = _load_tables(argparse.Namespace(
        only=args.only,
        safe=args.safe,
        parallel=args.parallel,
        random=args.random,
        nsga2=args.nsga2,
        nsga3=args.nsga3,
        budget=None,
    ))
    all_dfs = [df for df in tables.values() if df is not None]
    subsets = _discover_subsets(all_dfs)
    if args.subset:
        allow = {s.strip() for s in args.subset.split(",") if s.strip()}
        subsets = [s for s in subsets if s in allow]

    save_dir = os.path.join(os.path.dirname(_script_dir), "save")
    tag = f"due{args.due_tag}_smoke"
    out_path = args.out or os.path.join(
        save_dir, f"unified_benchmark_report_due{args.due_tag}_by_subset_{tag}.txt"
    )
    csv_path = args.csv or os.path.join(
        save_dir, f"unified_benchmark_report_due{args.due_tag}_by_subset_{tag}.csv"
    )
    delivery_csv = os.path.join(
        save_dir, f"unified_benchmark_report_due{args.due_tag}_by_subset_delivery_{tag}.csv"
    )

    lines = [
        f"=== Due Factor Benchmark by Subset [due_factor={args.due_factor}] ===",
        f"Subsets: {len(subsets)} | instances in DRL run: {len(tables['only'])}",
        f"add_dir: {args.add_dir}",
    ]
    delivery_note = (
        "交付统计: 早于交期=完工时间<交期; 准时=相等; 晚于交期=完工时间>交期; "
        "按工件数汇总."
    )

    long_rows: List[Dict] = []
    delivery_long: List[Dict] = []
    note = ""

    for subset in subsets:
        rows, subset_note, n_inst = build_subset_report(
            tables, subset, args.baseline, tag=tag
        )
        if not rows:
            continue
        if subset_note and not note:
            note = subset_note
        lines.append("")
        lines.append(f"--- {subset} ({n_inst} instances) ---")
        lines.append(_format_table(rows))
        for r in rows:
            long_rows.append({
                "subset": subset,
                "due_factor": args.due_factor,
                "method": r["method"],
                "mk": r.get("mk"),
                "en": r.get("en"),
                "pen": r.get("pen"),
                "hv_mean": r.get("hv_mean"),
                "n": r.get("n"),
            })

        fifo_stats = _fifo_delivery_for_subset(
            tables["only"], subset, args.raw_root, args.add_dir
        )
        del_rows = _delivery_rows_for_subset_due(tables, subset, fifo_stats)
        lines.append("")
        lines.append("交付统计 (工件数汇总):")
        lines.append(_fmt_delivery_table(del_rows))
        for dr in del_rows:
            delivery_long.append({
                "subset": subset,
                "due_factor": args.due_factor,
                "method": dr["method"],
                "before_due": dr["before_due"],
                "on_due": dr["on_due"],
                "after_due": dr["after_due"],
                "n_filled": dr["n_filled"],
                "n_inst": dr["n_inst"],
            })

    if note:
        lines.append("")
        lines.append(note)
    lines.append("")
    lines.append(delivery_note)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame(long_rows).to_csv(csv_path, index=False)
    pd.DataFrame(delivery_long).to_csv(delivery_csv, index=False)
    print(f"Wrote {out_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {delivery_csv}")


if __name__ == "__main__":
    main()
