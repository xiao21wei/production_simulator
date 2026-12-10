#!/usr/bin/env python3
"""Check whether 300s benchmark meets success gates."""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _latest(d: str) -> str:
    files = sorted(glob.glob(os.path.join(d, "ml_lns_*.xlsx")))
    if not files:
        raise FileNotFoundError(f"No xlsx in {d}")
    return files[-1]


def _eval_group(
    mo: float,
    ws_drop_pct: float,
    zero_init_ratio: float,
    budget_wins: int | None,
    budget_n: int | None,
    smoke: bool,
) -> dict:
    if smoke:
        gates = {
            "mo_lt_threshold": mo < -0.02,
            "ws_drop_pct": ws_drop_pct >= 2.0,
            "zero_init_lt_25pct": zero_init_ratio < 0.25,
        }
        if budget_wins is not None and budget_n is not None:
            need = max(5, int(budget_n * 0.625 + 0.999))
            gates["beats_budget"] = budget_wins >= need
    else:
        gates = {
            "mo_lt_threshold": mo < -0.03,
            "ws_drop_pct": ws_drop_pct >= 3.0,
            "zero_init_lt_15pct": zero_init_ratio < 0.15,
        }
        if budget_wins is not None and budget_n is not None:
            gates["beats_budget_60pct"] = budget_wins > budget_n * 0.60

    all_ok = all(gates.values())
    return gates, all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Relaxed gates for 8-instance smoke test")
    parser.add_argument("--safe-dir", default=None)
    parser.add_argument("--parallel-dir", default=None)
    parser.add_argument("--only-dir", default=None)
    parser.add_argument("--budget-dir", default=None)
    args = parser.parse_args()

    if args.smoke:
        safe_dir = args.safe_dir or "./save/ml_lns_results_1508_w111_t300_smoke_safe"
        par_dir = args.parallel_dir or "./save/ml_lns_results_1508_w111_t300_smoke_parallel"
        only_dir = args.only_dir or "./save/ml_lns_results_1508_w111_t300_smoke_only"
        budget_dir = args.budget_dir or "./save/ml_lns_results_1508_w111_t300_smoke_budget"
    else:
        safe_dir = args.safe_dir or "./save/ml_lns_results_1508_w111_t300_safe"
        par_dir = args.parallel_dir or "./save/ml_lns_results_1508_w111_t300_parallel"
        only_dir = args.only_dir or "./save/ml_lns_results_1508_w111_t300_only"
        budget_dir = args.budget_dir or "./save/ml_lns_results_1508_w111_t300_budget"

    safe = pd.read_excel(_latest(safe_dir))
    par = pd.read_excel(_latest(par_dir))
    only = pd.read_excel(_latest(only_dir))
    bud = pd.read_excel(_latest(budget_dir))

    mo_safe = safe["mo_total_vs_init"].mean()
    mo_par = par["mo_total_vs_init"].mean()
    ws_only = only["weighted_sum_init"].mean()
    ws_safe = safe["weighted_sum_lns"].mean()
    ws_par = par["weighted_sum_lns"].mean()
    z_safe = (safe["lns_pick"] == "init").mean()
    z_par = (par["lns_pick"] == "init").mean()

    m = par.merge(bud, on="file_name", suffixes=("_lns", "_bud"))
    wins = int((m["mo_total_vs_init_lns"] < m["mo_total_vs_init_bud"] - 1e-9).sum())
    win_ratio = wins / len(m)
    mo_delta = m["mo_total_vs_init_bud"].mean() - m["mo_total_vs_init_lns"].mean()

    safe_gates, safe_ok = _eval_group(
        mo_safe,
        100 * (ws_only - ws_safe) / ws_only,
        z_safe,
        None,
        None,
        args.smoke,
    )
    par_gates, par_ok = _eval_group(
        mo_par,
        100 * (ws_only - ws_par) / ws_only,
        z_par,
        wins,
        len(m),
        args.smoke,
    )

    mode = "SMOKE" if args.smoke else "FULL"
    print(f"=== T300 Success Gates ({mode}, n={len(safe)}) ===")
    print(f"mo_safe={mo_safe:.4f} mo_par={mo_par:.4f}")
    print(f"ws improvement safe={100*(ws_only-ws_safe)/ws_only:.2f}% par={100*(ws_only-ws_par)/ws_only:.2f}%")
    print(f"par vs budget wins={wins}/{len(m)} ({100*win_ratio:.1f}%) mo_delta={mo_delta:.4f}")
    print(f"zero init safe={100*z_safe:.1f}% par={100*z_par:.1f}%")

    print("--- Heuristic_safe ---")
    for k, v in safe_gates.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"  GROUP_PASS: {safe_ok}")

    print("--- DRL_LNS_parallel ---")
    for k, v in par_gates.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"  GROUP_PASS: {par_ok}")

    if args.smoke:
        all_ok = safe_ok or par_ok
        print(f"SMOKE_PASS (safe OR parallel): {all_ok}")
    else:
        all_ok = safe_ok and par_ok
        print(f"ALL_GATES_PASS: {all_ok}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
