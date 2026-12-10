#!/usr/bin/env python3
"""Analyze benchmark xlsx results and estimate construct-budget competitiveness."""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.moo_metrics import scalarized_score


def _latest_xlsx(directory: str) -> str:
    files = sorted(glob.glob(os.path.join(directory, "ml_lns_*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No xlsx in {directory}")
    return files[-1]


def _load(path: str) -> pd.DataFrame:
    return pd.read_excel(path)


def _mean_row(df: pd.DataFrame, prefix: str) -> dict:
    w = (1.0, 1.0, 1.0)
    mk = df[f"{prefix}_mk"].mean()
    en = df[f"{prefix}_ene"].mean()
    pe = df[f"{prefix}_pen"].mean()
    ws = scalarized_score((mk, en, pe), w)
    out = {"mk": mk, "en": en, "pen": pe, "weighted_sum": ws}
    if "mo_total_vs_init" in df.columns and prefix == "lns":
        out["mo_total"] = df["mo_total_vs_init"].mean()
    return out


def _head_to_head(a: pd.DataFrame, b: pd.DataFrame, key: str = "file_name") -> dict:
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    return {
        "a_better_mo": int((m["mo_total_vs_init_a"] < m["mo_total_vs_init_b"] - 1e-9).sum()),
        "b_better_mo": int((m["mo_total_vs_init_b"] < m["mo_total_vs_init_a"] - 1e-9).sum()),
        "a_better_pen": int((m["lns_pen_a"] < m["lns_pen_b"]).sum()),
        "b_better_pen": int((m["lns_pen_b"] < m["lns_pen_a"]).sum()),
        "n": len(m),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drl-only", default="./save/ml_lns_results_1508_w111_only")
    parser.add_argument("--safe", default="./save/ml_lns_results_1508_w111_safe")
    parser.add_argument("--parallel", default="./save/ml_lns_results_1508_w111_parallel")
    parser.add_argument("--budget", default=None, help="Optional DRL_budget_construct dir")
    parser.add_argument("--out", default="./save/w111_analysis_report.txt")
    args = parser.parse_args()

    paths = {
        "DRL_only": _latest_xlsx(args.drl_only),
        "Heuristic_safe": _latest_xlsx(args.safe),
        "DRL_parallel": _latest_xlsx(args.parallel),
    }
    if args.budget:
        paths["DRL_budget"] = _latest_xlsx(args.budget)

    dfs = {k: _load(p) for k, p in paths.items()}
    lines = ["=== Benchmark Analysis Report ===", ""]

    for name, p in paths.items():
        lines.append(f"[{name}] {p}")

    lines.append("")
    lines.append("=== Mean metrics ===")
    for name, df in dfs.items():
        prefix = "init" if name == "DRL_only" else "lns"
        m = _mean_row(df, prefix)
        line = f"{name}: mk={m['mk']:.1f} en={m['en']:.1f} pen={m['pen']:.1f} ws={m['weighted_sum']:.1f}"
        if "mo_total" in m:
            line += f" mo_total={m['mo_total']:.4f}"
        lines.append(line)

    only = dfs["DRL_only"]
    safe = dfs["Heuristic_safe"]
    par = dfs["DRL_parallel"]

    lines.append("")
    lines.append("=== LNS vs single DRL init (DRL_only) ===")
    ws_only = only["weighted_sum_init"].mean()
    for name, df in [("safe", safe), ("parallel", par)]:
        ws = df["weighted_sum_lns"].mean()
        imp = 100.0 * (ws_only - ws) / (ws_only + 1e-9)
        lines.append(f"{name}: weighted_sum improvement vs DRL_only = {imp:.2f}%")

    lines.append("")
    lines.append("=== safe vs parallel (per instance) ===")
    h2h = _head_to_head(safe, par)
    lines.append(f"safe better mo: {h2h['a_better_mo']}/{h2h['n']}")
    lines.append(f"parallel better mo: {h2h['b_better_mo']}/{h2h['n']}")
    lines.append(f"safe better pen: {h2h['a_better_pen']}/{h2h['n']}")

    lines.append("")
    lines.append("=== Zero-improvement instances ===")
    for name, df in [("safe", safe), ("parallel", par)]:
        z_imp = int((df["lns_improvements"] == 0).sum())
        z_pick = int((df["lns_pick"] == "init").sum()) if "lns_pick" in df.columns else -1
        lines.append(f"{name}: lns_improvements=0 -> {z_imp}, lns_pick=init -> {z_pick}")

    lines.append("")
    lines.append("=== Time wall ===")
    for name, df in [("safe", safe), ("parallel", par)]:
        lines.append(
            f"{name}: lns_time mean={df['lns_time_sec'].mean():.1f}s "
            f"iters mean={df['lns_iters'].mean():.1f}"
        )
    mean_init_t = only["init_time_sec"].mean()
    lines.append(f"DRL_only init_time mean={mean_init_t:.2f}s")
    if mean_init_t > 0:
        est_300 = int(300 / mean_init_t)
        lines.append(f"Estimated construct rounds in 300s budget: ~{est_300}")

    if "DRL_budget" in dfs:
        bud = dfs["DRL_budget"]
        lines.append("")
        lines.append("=== LNS vs DRL_budget_construct ===")
        m = par.merge(bud, on="file_name", suffixes=("_lns", "_bud"))
        lns_wins = int((m["mo_total_vs_init_lns"] < m["mo_total_vs_init_bud"] - 1e-9).sum())
        lines.append(f"parallel better mo than budget: {lns_wins}/{len(m)}")
        lines.append(
            f"mean mo parallel={m['mo_total_vs_init_lns'].mean():.4f} "
            f"budget={m['mo_total_vs_init_bud'].mean():.4f}"
        )

    lines.append("")
    lines.append("=== Actionable conclusions (LNS-only fixes) ===")
    lines.append("1. Training: long heuristic LNS traces + penalty-weighted destroy.")
    lines.append("2. Solver: elite restart, adaptive destroy_fraction, intensification.")
    lines.append("3. DRL accept only on heuristic-repair steps; tighten fast-path.")
    lines.append("4. Success bar: mo_total < -0.03, beat budget_construct on >60% instances.")

    report = "\n".join(lines)
    print(report)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
