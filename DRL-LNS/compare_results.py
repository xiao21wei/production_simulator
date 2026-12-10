#!/usr/bin/env python3
"""Compare ML+LNS results against results.xlsx baselines and prior runs."""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from eval.moo_metrics import compute_igd, compute_sc, hv_3d_min, scalarized_score, weighted_relative_total


def _mean_metrics(df: pd.DataFrame, prefix: str) -> tuple[float, float, float]:
    mk = df[f"{prefix}_mk"].mean()
    en = df[f"{prefix}_ene"].mean()
    pe = df[f"{prefix}_pen"].mean()
    return mk, en, pe


def _print_metrics(label: str, mk: float, en: float, pe: float, weights=(1.0, 1.0, 1.0)) -> None:
    wsum = scalarized_score((mk, en, pe), weights)
    print(f"{label}: mk={mk:.1f} en={en:.1f} pen={pe:.1f} weighted_sum={wsum:.1f}")


def _baseline_column_means(baseline_path: str, col_name: str) -> tuple[float, float, float]:
    """Parse results.xlsx 6-column groups (mk, en, pen, time, cv, ed)."""
    base = pd.read_excel(baseline_path, header=None)
    header = base.iloc[0].astype(str).tolist()
    col_idx = None
    for i, h in enumerate(header):
        if str(h).strip() == col_name:
            col_idx = i
            break
    if col_idx is None:
        raise ValueError(f"Column {col_name} not found in {baseline_path}")
    mk = pd.to_numeric(base.iloc[2:, col_idx], errors="coerce").mean()
    en = pd.to_numeric(base.iloc[2:, col_idx + 1], errors="coerce").mean()
    pe = pd.to_numeric(base.iloc[2:, col_idx + 2], errors="coerce").mean()
    return float(mk), float(en), float(pe)


def _hv_summary(df: pd.DataFrame, ref_point: tuple[float, float, float]) -> dict:
    init_pts = df[["init_mk", "init_ene", "init_pen"]].values
    lns_pts = df[["lns_mk", "lns_ene", "lns_pen"]].values
    return {
        "hv_init_mean": hv_3d_min(init_pts, ref_point),
        "hv_lns_mean": hv_3d_min(lns_pts, ref_point),
        "hv_delta_mean": float(df["hv_delta"].mean()) if "hv_delta" in df else 0.0,
    }


def _compare_prev(lns: pd.DataFrame, prev: pd.DataFrame) -> None:
    merged = lns.merge(prev, on="file_name", suffixes=("_new", "_prev"))
    if merged.empty:
        print("No overlapping instances between new and previous results.")
        return

    print(f"\n=== vs previous run ({len(merged)} instances) ===")
    for col in ("mk", "ene", "pen"):
        new_col = f"lns_{col}_new"
        prev_col = f"lns_{col}_prev"
        diff = (merged[new_col] - merged[prev_col]).abs()
        print(
            f"lns_{col}: mean_delta={merged[new_col].mean() - merged[prev_col].mean():.4f} "
            f"max_abs_delta={diff.max():.4f}"
        )

    mo_new = merged["mo_reward_vs_init_new"].mean()
    mo_prev = merged["mo_reward_vs_init_prev"].mean()
    print(f"mo_reward_vs_init: new={mo_new:.4f} prev={mo_prev:.4f} delta={mo_new - mo_prev:.4f}")


def _win_rate(ours: pd.Series, baseline: pd.Series, lower_better: bool = True) -> float:
    if lower_better:
        wins = (ours < baseline).sum()
    else:
        wins = (ours > baseline).sum()
    return 100.0 * wins / max(len(ours), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lns_xlsx", default=None, help="Path to ml_lns_*.xlsx")
    parser.add_argument("--prev_xlsx", default=None, help="Path to prior ml_lns_*.xlsx")
    parser.add_argument("--baseline", default="../results.xlsx")
    parser.add_argument(
        "--compare_cols",
        default="1508,1508-ed,NSGA2-1610,NSGA3-1610,FIFO",
        help="Comma-separated baseline column names in results.xlsx",
    )
    parser.add_argument(
        "--report_metrics",
        default="hv,igd,sc,weighted_sum,mo_total_vs_init",
        help="Comma-separated metrics to report",
    )
    parser.add_argument("--weights", default="1.0,1.0,1.0")
    args = parser.parse_args()

    weights = tuple(float(x) for x in args.weights.split(","))
    metrics = {m.strip() for m in args.report_metrics.split(",")}

    if args.lns_xlsx is None:
        candidates = sorted(glob.glob("./save/ml_lns_results_*/ml_lns_*.xlsx"))
        if not candidates:
            print("No ml_lns xlsx found.")
            return
        lns_path = candidates[-1]
    else:
        lns_path = args.lns_xlsx

    lns = pd.read_excel(lns_path)
    print(f"LNS results: {lns_path} ({len(lns)} instances)")

    print("\n=== Internal comparison (same pipeline) ===")
    drl_only_mk, drl_only_en, drl_only_pe = _mean_metrics(lns, "init")
    _print_metrics("DRL_only (init_*)", drl_only_mk, drl_only_en, drl_only_pe, weights)

    drl_lns_mk, drl_lns_en, drl_lns_pe = _mean_metrics(lns, "lns")
    _print_metrics("DRL_LNS_new (lns_*)", drl_lns_mk, drl_lns_en, drl_lns_pe, weights)

    if "weighted_sum" in metrics:
        w_init = lns["weighted_sum_init"].mean() if "weighted_sum_init" in lns else scalarized_score((drl_only_mk, drl_only_en, drl_only_pe), weights)
        w_lns = lns["weighted_sum_lns"].mean() if "weighted_sum_lns" in lns else scalarized_score((drl_lns_mk, drl_lns_en, drl_lns_pe), weights)
        print(f"weighted_sum: DRL_only={w_init:.2f} DRL_LNS_new={w_lns:.2f} delta={w_init - w_lns:.2f}")

    if "mo_total_vs_init" in metrics and "mo_total_vs_init" in lns.columns:
        print(f"mo_total_vs_init mean: {lns['mo_total_vs_init'].mean():.4f} (lower is better vs init)")

    ref_point = (
        float(lns["fifo_mk"].mean() + 1),
        float(lns["fifo_ene"].mean() + 1),
        float(lns["fifo_pen"].mean() + 1),
    )
    if "hv" in metrics:
        hv = _hv_summary(lns, ref_point)
        print(f"\n=== HV (ref={ref_point}) ===")
        print(f"HV DRL_only mean: {hv['hv_init_mean']:.4f}")
        print(f"HV DRL_LNS_new mean: {hv['hv_lns_mean']:.4f}")
        print(f"HV delta mean: {hv['hv_delta_mean']:.4f}")

    if os.path.isfile(args.baseline):
        compare_cols = [c.strip() for c in args.compare_cols.split(",") if c.strip()]
        print(f"\n=== vs results.xlsx ({compare_cols}) ===")
        for col_name in compare_cols:
            try:
                mk_b, en_b, pe_b = _baseline_column_means(args.baseline, col_name)
            except ValueError as e:
                print(f"Skip {col_name}: {e}")
                continue
            _print_metrics(f"Baseline {col_name}", mk_b, en_b, pe_b, weights)
            print(
                f"  vs DRL_LNS_new: d_mk={mk_b - drl_lns_mk:.1f} d_en={en_b - drl_lns_en:.1f} d_pen={pe_b - drl_lns_pe:.1f}"
            )
            print(
                f"  vs DRL_only:    d_mk={mk_b - drl_only_mk:.1f} d_en={en_b - drl_only_en:.1f} d_pen={pe_b - drl_only_pe:.1f}"
            )
            if col_name == "1508":
                w_b = scalarized_score((mk_b, en_b, pe_b), weights)
                w_lns = scalarized_score((drl_lns_mk, drl_lns_en, drl_lns_pe), weights)
                print(f"  weighted_sum vs 1508: baseline={w_b:.1f} LNS_new={w_lns:.1f} improved={w_b > w_lns}")

        if "igd" in metrics or "sc" in metrics:
            try:
                nsga_mk, nsga_en, nsga_pe = _baseline_column_means(args.baseline, "NSGA2-1610")
                ref_front = np.array([[nsga_mk, nsga_en, nsga_pe]])
                our_front = lns[["lns_mk", "lns_ene", "lns_pen"]].values
                init_front = lns[["init_mk", "init_ene", "init_pen"]].values
                if "igd" in metrics:
                    print(f"\nIGD vs NSGA2 single-point ref: LNS={compute_igd(our_front, ref_front):.4f} init={compute_igd(init_front, ref_front):.4f}")
                if "sc" in metrics:
                    print(f"SC vs NSGA2: LNS={compute_sc(our_front, ref_front):.4f} init={compute_sc(init_front, ref_front):.4f}")
            except ValueError:
                pass

    if args.prev_xlsx and os.path.isfile(args.prev_xlsx):
        prev = pd.read_excel(args.prev_xlsx)
        print(f"\nPrevious results: {args.prev_xlsx} ({len(prev)} instances)")
        _compare_prev(lns, prev)


if __name__ == "__main__":
    main()
