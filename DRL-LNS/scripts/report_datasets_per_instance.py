#!/usr/bin/env python3
"""Per-instance wide table for datasets benchmark (370 rows × all methods)."""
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

from common.instance import load_instance, resolve_add_path
from eval.fast_scheduler import FastScheduleEvaluator, delivery_timing_counts
from eval.moo_metrics import hv_single
from eval.schedule_solution import build_fifo_solution
from report_unified_benchmark import _resolve_xlsx


def _subset_key(file_name: str) -> str:
    return str(file_name).replace("\\", "/").split("/")[0]


METHOD_SPECS: List[Tuple[str, str, str]] = [
    ("DRL", "only", "init"),
    ("DRL-300s", "budget", "lns"),
    ("DRL+LNS", "safe", "lns"),
    ("DRL+LNS(DRL)", "parallel", "lns"),
    ("NSGA2", "nsga2", "lns"),
    ("NSGA3", "nsga3", "lns"),
    ("Random+LNS", "random", "lns"),
]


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


def _delivery_cols(df: pd.DataFrame, method: str) -> pd.DataFrame:
    out = df[["file_name"]].copy()
    for col, short in (
        ("jobs_before_due", "jobs_before_due"),
        ("jobs_on_due", "jobs_on_due"),
        ("jobs_after_due", "jobs_after_due"),
        ("num_jobs", "num_jobs"),
    ):
        src = col
        dst = f"{method}_{short}" if short != "num_jobs" else f"{method}_num_jobs"
        if src in df.columns:
            out[dst] = df[src]
    return out


def _fifo_delivery_for_base(base: pd.DataFrame, raw_root: str, add_dir: str) -> pd.DataFrame:
    before, on_due, after, n_jobs = [], [], [], []
    for _, row in base.iterrows():
        rel = str(row["file_name"])
        raw_path = row.get("raw_path")
        if not raw_path or not os.path.isfile(str(raw_path)):
            raw_path = os.path.join(raw_root, rel)
        add_path = resolve_add_path(str(raw_path), add_dir, raw_root=raw_root)
        try:
            inst = load_instance(str(raw_path), add_path)
            sim = FastScheduleEvaluator(inst).simulate(build_fifo_solution(inst))
            b, o, a, n = delivery_timing_counts(inst, sim.job_completion)
            before.append(b)
            on_due.append(o)
            after.append(a)
            n_jobs.append(n)
        except (OSError, ValueError):
            before.append(pd.NA)
            on_due.append(pd.NA)
            after.append(pd.NA)
            n_jobs.append(pd.NA)
    return pd.DataFrame({
        "file_name": base["file_name"],
        "FIFO_jobs_before_due": before,
        "FIFO_jobs_on_due": on_due,
        "FIFO_jobs_after_due": after,
        "FIFO_num_jobs": n_jobs,
    })


def _method_cols(df: pd.DataFrame, method: str, prefix: str) -> pd.DataFrame:
    """Extract per-instance metrics for one method."""
    out = df[["file_name"]].copy()
    for obj, short in (("mk", "mk"), ("ene", "en"), ("pen", "pen")):
        out[f"{method}_{short}"] = df[f"{prefix}_{obj}"]
    if "hv_final" in df.columns:
        out[f"{method}_hv"] = df["hv_final"]
    else:
        fifo = df[["fifo_mk", "fifo_ene", "fifo_pen"]].values
        obj = df[[f"{prefix}_mk", f"{prefix}_ene", f"{prefix}_pen"]].values
        out[f"{method}_hv"] = [
            hv_single(tuple(o), tuple(f))
            for o, f in zip(obj, fifo)
        ]
    if "init_source" in df.columns:
        out[f"{method}_init_source"] = df["init_source"]
    if f"{prefix}_time_sec" in df.columns:
        out[f"{method}_time_sec"] = df[f"{prefix}_time_sec"]
    deliv = _delivery_cols(df, method)
    extra = [c for c in deliv.columns if c != "file_name"]
    if extra:
        out = out.merge(deliv, on="file_name", how="left")
    return out


def build_per_instance_table(
    tables: Dict[str, Optional[pd.DataFrame]],
    raw_root: str = "../datasets/raw",
    add_dir: str = "../datasets/add",
) -> pd.DataFrame:
    base = tables["only"].copy()
    base["subset"] = base["file_name"].astype(str).map(_subset_key)
    base = base.rename(columns={
        "fifo_ene": "fifo_en",
    })
    keep = [
        "file_name", "subset", "num_jobs", "num_mas",
        "fifo_mk", "fifo_en", "fifo_pen",
    ]
    out = base[keep].copy()
    out["FIFO_hv"] = 1.0
    fifo_deliv = _fifo_delivery_for_base(base, raw_root, add_dir)
    out = out.merge(fifo_deliv, on="file_name", how="left")

    for method, key, prefix in METHOD_SPECS:
        df = tables.get(key)
        if df is None:
            continue
        part = _method_cols(df, method, prefix)
        out = out.merge(part, on="file_name", how="left")

    out = out.sort_values(["subset", "file_name"]).reset_index(drop=True)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Export per-instance datasets benchmark table (wide format)"
    )
    parser.add_argument("--only", required=True)
    parser.add_argument("--safe", required=True)
    parser.add_argument("--parallel", required=True)
    parser.add_argument("--budget", default=None)
    parser.add_argument("--random", default=None)
    parser.add_argument("--nsga2", default=None)
    parser.add_argument("--nsga3", default=None)
    parser.add_argument("--out", default=None, help="Output xlsx path")
    parser.add_argument("--csv", default=None, help="Optional CSV path")
    parser.add_argument("--raw-root", default="../datasets/raw")
    parser.add_argument("--add-dir", default="../datasets/add")
    args = parser.parse_args()

    tables = _load_tables(args)
    df = build_per_instance_table(tables, raw_root=args.raw_root, add_dir=args.add_dir)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_xlsx = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "save",
        f"datasets_benchmark_per_instance_{stamp}.xlsx",
    )
    out_csv = args.csv or out_xlsx.replace(".xlsx", ".csv")

    os.makedirs(os.path.dirname(out_xlsx) or ".", exist_ok=True)
    df.to_excel(out_xlsx, index=False)
    df.to_csv(out_csv, index=False)

    print(f"Per-instance table: {len(df)} rows, {len(df.columns)} columns")
    print(f"Subsets: {df['subset'].nunique()} ({', '.join(sorted(df['subset'].unique()))})")
    print(f"XLSX: {out_xlsx}")
    print(f"CSV:  {out_csv}")


if __name__ == "__main__":
    main()
