#!/usr/bin/env python3
"""Backfill jobs_before_due / jobs_after_due from saved solutions or re-run missing."""
from __future__ import annotations

import argparse
import copy
import glob
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _root)

from common.instance import load_instance, resolve_add_path
from eval.fast_scheduler import FastScheduleEvaluator, delivery_timing_counts
from eval.schedule_solution import load_solution_for_instance
from run_ml_lns import _solution_slug


def _solution_paths(sol_dir: str, rel_file: str) -> List[str]:
    base = os.path.splitext(os.path.basename(rel_file))[0]
    slug = _solution_slug(rel_file, "lns")
    return [
        os.path.join(sol_dir, slug),
        os.path.join(sol_dir, f"{base}_lns.txt"),
    ]


def _mk_from_row(row: pd.Series, prefix: str) -> float:
    return float(row[f"{prefix}_mk"])


def compute_delivery_for_row(
    row: pd.Series,
    sol_dir: str,
    prefix: str,
    raw_root: str,
    add_dir: str,
    mk_tol: float = 0.5,
) -> Optional[Dict[str, int]]:
    rel = str(row["file_name"])
    raw_path = row.get("raw_path")
    if not raw_path or not os.path.isfile(str(raw_path)):
        raw_path = os.path.join(raw_root, rel)
    add_path = resolve_add_path(str(raw_path), add_dir, raw_root=raw_root)
    if not os.path.isfile(raw_path):
        return None

    inst = load_instance(str(raw_path), add_path)
    target_mk = _mk_from_row(row, prefix)
    evaluator = FastScheduleEvaluator(inst)

    for sol_path in _solution_paths(sol_dir, rel):
        if not os.path.isfile(sol_path):
            continue
        try:
            sol = load_solution_for_instance(inst, sol_path)
            sim = evaluator.simulate(sol)
            if abs(sim.makespan - target_mk) > mk_tol:
                continue
            before, on_due, after, n_jobs = delivery_timing_counts(inst, sim.job_completion)
            return {
                "jobs_before_due": before,
                "jobs_on_due": on_due,
                "jobs_after_due": after,
                "num_jobs": n_jobs,
            }
        except (OSError, ValueError, IndexError):
            continue
    return None


def augment_xlsx(
    xlsx_path: str,
    sol_dir: str,
    prefix: str,
    raw_root: str,
    add_dir: str,
    out_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.read_excel(xlsx_path)
    before, on_due, after, n_jobs = [], [], [], []
    missing: List[str] = []

    for _, row in df.iterrows():
        stats = compute_delivery_for_row(row, sol_dir, prefix, raw_root, add_dir)
        if stats is None:
            missing.append(str(row["file_name"]))
            before.append(pd.NA)
            on_due.append(pd.NA)
            after.append(pd.NA)
            n_jobs.append(pd.NA)
        else:
            before.append(stats["jobs_before_due"])
            on_due.append(stats["jobs_on_due"])
            after.append(stats["jobs_after_due"])
            n_jobs.append(stats["num_jobs"])

    df = df.copy()
    df["jobs_before_due"] = before
    df["jobs_on_due"] = on_due
    df["jobs_after_due"] = after
    df["num_jobs"] = n_jobs

    out = out_path or xlsx_path
    df.to_excel(out, index=False)
    df.to_csv(out.replace(".xlsx", ".csv"), index=False)
    return df, missing


METHOD_SPECS = [
    ("DRL", "save/ml_lns_results_datasets_w111_t300_only", "init"),
    ("DRL-300s", "save/ml_lns_results_datasets_w111_t300_budget", "lns"),
    ("DRL+LNS", "save/ml_lns_results_datasets_w111_t300_safe", "lns"),
    ("DRL+LNS(DRL)", "save/ml_lns_results_datasets_w111_t300_parallel", "lns"),
    ("NSGA2", "save/ml_lns_results_datasets_nsga2", "lns"),
    ("NSGA3", "save/ml_lns_results_datasets_nsga3", "lns"),
    ("Random+LNS", "save/ml_lns_results_datasets_w111_t300_random_safe", "lns"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default="../datasets/raw")
    parser.add_argument("--add-dir", default="../datasets/add")
    parser.add_argument("--method", default=None, help="Single method label or all")
    args = parser.parse_args()

    specs = METHOD_SPECS
    if args.method:
        specs = [s for s in METHOD_SPECS if s[0] == args.method]
        if not specs:
            raise SystemExit(f"Unknown method: {args.method}")

    all_missing: Dict[str, List[str]] = {}
    for label, rel_dir, prefix in specs:
        xlsx_files = sorted(glob.glob(os.path.join(_root, rel_dir, "ml_lns_*.xlsx")))
        prefer = [f for f in xlsx_files if "full370" in f]
        if prefer:
            xlsx = prefer[-1]
        else:
            xlsx_files = [f for f in xlsx_files if "full370" not in f]
            if not xlsx_files:
                print(f"[{label}] skip: no xlsx under {rel_dir}")
                continue
            xlsx = xlsx_files[-1]
        sol_dir = os.path.join(_root, rel_dir, "solution")
        print(f"[{label}] {xlsx}")
        df, missing = augment_xlsx(
            xlsx, sol_dir, prefix, args.raw_root, args.add_dir, out_path=xlsx
        )
        all_missing[label] = missing
        ok = len(df) - len(missing)
        print(f"  filled {ok}/{len(df)}, missing {len(missing)}")

    if any(all_missing.values()):
        print("\nMissing instances (need slug solution re-run):")
        for label, miss in all_missing.items():
            if miss:
                print(f"  {label}: {len(miss)}")


if __name__ == "__main__":
    main()
