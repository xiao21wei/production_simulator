#!/usr/bin/env python3
"""Benchmark comparison with unified MOO metrics table."""
from __future__ import annotations

import argparse
import os
import sys

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _root)
sys.path.insert(0, _script_dir)

import pandas as pd

from report_unified_benchmark import build_report_rows, _format_table


def _load(path: str) -> pd.DataFrame:
    return pd.read_excel(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drl_only", required=True)
    parser.add_argument("--heuristic_safe", required=True)
    parser.add_argument("--drl_lns", required=True)
    parser.add_argument("--drl_budget_construct", default=None)
    parser.add_argument("--random_lns", default=None, help="Random+LNS xlsx path")
    parser.add_argument("--nsga2", default=None, help="NSGA2 xlsx path")
    parser.add_argument("--nsga3", default=None, help="NSGA3 xlsx path")
    parser.add_argument("--baseline", default="../results.xlsx")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--tag", default="", help="Report tag e.g. datasets")
    parser.add_argument("--weights", default="1.0,1.0,1.0", help="Legacy arg, unused in unified table")
    args = parser.parse_args()

    drl = _load(args.drl_only)
    safe = _load(args.heuristic_safe)
    lns = _load(args.drl_lns)
    budget = _load(args.drl_budget_construct) if args.drl_budget_construct else None
    random_df = _load(args.random_lns) if args.random_lns else None
    nsga2_df = _load(args.nsga2) if args.nsga2 else None
    nsga3_df = _load(args.nsga3) if args.nsga3 else None

    datasets_mode = args.tag == "datasets"
    rows, note, init_summary = build_report_rows(
        drl,
        budget,
        safe,
        lns,
        args.baseline,
        random_df=random_df,
        nsga2_df=nsga2_df,
        nsga3_df=nsga3_df,
        skip_baseline=args.skip_baseline,
        tag=args.tag,
    )

    tag = f" [{args.tag}]" if args.tag else ""
    print(f"=== Unified Benchmark summary{tag} ===")
    print(note)
    if init_summary:
        print(init_summary)
    print()
    print(_format_table(rows, include_multi=False, datasets_mode=datasets_mode))
    if not datasets_mode:
        print()
        print("--- IGD_multi_ref (FIFO+NSGA2+1508) ---")
        print(_format_table(rows, include_multi=True, datasets_mode=False))

    if budget is not None and "fifo_ratio_final" in lns.columns and "fifo_ratio_final" in budget.columns:
        m = lns.merge(budget, on="file_name", suffixes=("_lns", "_bud"))
        wins = int((m["fifo_ratio_final_lns"] < m["fifo_ratio_final_bud"] - 1e-9).sum())
        print(f"\nDRL+LNS(DRL) better fifo_ratio vs DRL-300s: {wins}/{len(m)} instances")
        safe_m = safe.merge(budget, on="file_name", suffixes=("_safe", "_bud"))
        sw = int((safe_m["fifo_ratio_final_safe"] < safe_m["fifo_ratio_final_bud"] - 1e-9).sum())
        print(f"DRL+LNS better fifo_ratio vs DRL-300s: {sw}/{len(safe_m)} instances")


if __name__ == "__main__":
    main()
