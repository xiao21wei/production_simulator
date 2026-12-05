"""CLI for paired manual vs closed-loop control screening, sensitivity, and ablation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.scenario_replay import (  # noqa: E402
    VALID_SCENARIO_TYPES,
    build_four_process_simulator,
    build_scenario,
    compute_hierarchical_summary,
    load_scenario_suite,
    run_paired_scenario,
    run_undisturbed_reference,
    save_scenario_suite,
)


def _strip_heavy_fields(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "scenario_id": rec["scenario_id"],
        "dataset_id": rec["dataset_id"],
        "scenario_type": rec["scenario_type"],
        "seed": rec["seed"],
        "replicate_id": rec["replicate_id"],
        "T_ref": rec["T_ref"],
        "time_scale": rec["time_scale"],
        "deterministic": rec["deterministic"],
        "manual_use_same_optimizer": rec["manual_use_same_optimizer"],
        "auto_use_local_only": rec["auto_use_local_only"],
        "T_H": rec["T_H"],
        "T_A": rec["T_A"],
        "delta_makespan": rec["delta_makespan"],
        "eta_pct": rec["eta_pct"],
        "energy_H": rec["energy_H"],
        "energy_A": rec["energy_A"],
        "penalty_H": rec["penalty_H"],
        "penalty_A": rec["penalty_A"],
        "manual_episodes": rec["manual_episodes"],
        "auto_episodes": rec["auto_episodes"],
        "audit_passed": rec["audit_passed"],
        "manual_violations": ";".join(rec["manual_audit"]["violations"]),
        "auto_violations": ";".join(rec["auto_audit"]["violations"]),
        "manual_wall_sec": rec["manual_result"]["wall_sec"],
        "auto_wall_sec": rec["auto_result"]["wall_sec"],
    }


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_markdown_report(
    records: List[Dict[str, Any]],
    hier: Dict[str, Any],
    sens_rows: List[Dict[str, Any]],
    abl_rows: List[Dict[str, Any]],
) -> str:
    lines: List[str] = [
        "# 配对管控效率测试筛选报告 (SPT / Greedy 基准)",
        "",
        f"- **总评测记录数**: `{len(records)}`",
        f"- **全部审计通过**: `{all(r['audit_passed'] for r in records)}`",
        f"- **层级等权平均管控效率提升 η (S1–S4)**: **`{hier['mean_eta_pct']:.2f}%`**",
        "",
        "## 一、按数据集平均管控效率提升 η",
        "",
        "| 数据集 | 平均 η (%) |",
        "| :--- | :---: |",
    ]
    for ds, val in hier["dataset_means"].items():
        lines.append(f"| `{ds}` | {val:.2f}% |")

    lines.extend(
        [
            "",
            "## 二、按场景类别平均管控效率提升 η",
            "",
            "| 场景类别 | 平均 η (%) |",
            "| :--- | :---: |",
        ]
    )
    for st, val in hier["scenario_means"].items():
        lines.append(f"| `{st}` | {val:.2f}% |")

    lines.extend(
        [
            "",
            "## 三、数据集 × 场景均值明细",
            "",
            "| 数据集 | 场景 | T_ref | T_H 均值 | T_A 均值 | ΔCmax | η 均值 (%) | 通过率 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    grouped: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["dataset_id"], r["scenario_type"]), []).append(r)
    for (ds, st), grp in sorted(grouped.items()):
        t_ref = grp[0]["T_ref"]
        th = sum(x["T_H"] for x in grp) / len(grp)
        ta = sum(x["T_A"] for x in grp) / len(grp)
        eta = sum(x["eta_pct"] for x in grp) / len(grp)
        passed = sum(1 for x in grp if x["audit_passed"])
        lines.append(
            f"| `{ds}` | `{st}` | {t_ref:.1f} | {th:.2f} | {ta:.2f} | {th - ta:.2f} | {eta:.2f}% | {passed}/{len(grp)} |"
        )

    if sens_rows:
        lines.extend(
            [
                "",
                "## 四、人工节奏敏感性分析 (`time_scale`)",
                "",
                "| `time_scale` | 平均 T_H | 平均 T_A | 平均 η (%) | 审计通过 |",
                "| :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        by_ts: Dict[float, List[Dict[str, Any]]] = {}
        for row in sens_rows:
            by_ts.setdefault(float(row["time_scale"]), []).append(row)
        for ts, grp in sorted(by_ts.items()):
            th = sum(x["T_H"] for x in grp) / len(grp)
            ta = sum(x["T_A"] for x in grp) / len(grp)
            eta = sum(x["eta_pct"] for x in grp) / len(grp)
            ok = all(x["audit_passed"] for x in grp)
            lines.append(f"| `{ts:.2f}` | {th:.2f} | {ta:.2f} | {eta:.2f}% | {ok} |")

    if abl_rows:
        lines.extend(
            [
                "",
                "## 五、2×2 消融实验 (`M1 / M2 / A1 / A2`)",
                "",
                "| 数据集 | 场景 | T_M1 (人工标准) | T_M2 (人工+同算法) | T_A1 (自动+局部规则) | T_A2 (全流程闭环) | η(M1→A2) | 审计 |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in abl_rows:
            lines.append(
                f"| `{row['dataset_id']}` | `{row['scenario_type']}` | "
                f"{row['T_M1']:.2f} | {row['T_M2']:.2f} | {row['T_A1']:.2f} | "
                f"{row['T_A2']:.2f} | {row['eta_M1_A2_pct']:.2f}% | {row['audit_passed']} |"
            )

    return "\n".join(lines) + "\n"


def run_ablation_group(
    scenarios: List[Any],
    base_cache: Dict[str, Any],
    replicate_id: int = 0,
    config_path: Path | None = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sc in scenarios:
        base_snap = base_cache[sc.dataset_id]
        # M1 (Standard Manual) vs A2 (Full ClosedLoop)
        pair_m1_a2 = run_paired_scenario(
            sc,
            replicate_id=replicate_id,
            time_scale=1.0,
            deterministic=True,
            manual_use_same_optimizer=False,
            auto_use_local_only=False,
            config_path=config_path,
            base_snapshot=base_snap,
        )
        # M2 (Manual latency + Same optimizer) vs A1 (Zero latency + Local rule)
        pair_m2_a1 = run_paired_scenario(
            sc,
            replicate_id=replicate_id,
            time_scale=1.0,
            deterministic=True,
            manual_use_same_optimizer=True,
            auto_use_local_only=True,
            config_path=config_path,
            base_snapshot=base_snap,
        )
        t_m1 = pair_m1_a2["T_H"]
        t_a2 = pair_m1_a2["T_A"]
        t_m2 = pair_m2_a1["T_H"]
        t_a1 = pair_m2_a1["T_A"]
        rows.append(
            {
                "scenario_id": sc.scenario_id,
                "dataset_id": sc.dataset_id,
                "scenario_type": sc.scenario_type,
                "T_ref": sc.T_ref,
                "T_M1": t_m1,
                "T_M2": t_m2,
                "T_A1": t_a1,
                "T_A2": t_a2,
                "eta_M1_A2_pct": ((t_m1 - t_a2) / t_m1 * 100.0) if t_m1 > 0 else 0.0,
                "eta_M1_M2_pct": ((t_m1 - t_m2) / t_m1 * 100.0) if t_m1 > 0 else 0.0,
                "eta_M2_A2_pct": ((t_m2 - t_a2) / t_m2 * 100.0) if t_m2 > 0 else 0.0,
                "eta_M1_A1_pct": ((t_m1 - t_a1) / t_m1 * 100.0) if t_m1 > 0 else 0.0,
                "audit_passed": bool(
                    pair_m1_a2["audit_passed"] and pair_m2_a1["audit_passed"]
                ),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired Manual vs Closed-Loop Efficiency Test")
    parser.add_argument("--screen", action="store_true", help="Build scenarios and run full screening")
    parser.add_argument(
        "--datasets",
        default="Mk01,Mk02,Mk03,Mk04,Mk05,Mk06,Mk07,Mk08,Mk09,Mk10",
        help="Comma-separated dataset IDs",
    )
    parser.add_argument(
        "--scenarios",
        default=",".join(VALID_SCENARIO_TYPES),
        help="Comma-separated scenario types",
    )
    parser.add_argument("--replicates", type=int, default=3, help="Replicates per scenario (S1-S4)")
    parser.add_argument("--seed", type=int, default=42, help="Master seed")
    parser.add_argument("--time-scale", type=float, default=1.0, help="Manual phase time_scale")
    parser.add_argument("--deterministic", action="store_true", help="Use triangular modes for human phases")
    parser.add_argument(
        "--sensitivity",
        default="",
        help="Comma-separated time_scale values (e.g. 0.5,1.0,1.5,2.0)",
    )
    parser.add_argument(
        "--sensitivity-datasets",
        default="Mk01,Mk02,Mk04",
        help="Datasets used in sensitivity analysis",
    )
    parser.add_argument("--ablation", action="store_true", help="Run M1/M2/A1/A2 2x2 ablation")
    parser.add_argument(
        "--ablation-datasets",
        default="Mk01,Mk02,Mk04",
        help="Datasets used in ablation analysis",
    )
    parser.add_argument("--suite", default="", help="Path to frozen scenario suite JSON")
    parser.add_argument("--save-suite", default="", help="Optional path to save generated scenarios")
    parser.add_argument("--save-logs", action="store_true", help="Write per-arm summary & episode JSONL")
    parser.add_argument("--config", default="", help="Optional path to simulator_config.json")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "log" / "paired_screening"),
        help="Directory for reports",
    )

    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(args.config) if args.config else None

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    scenario_types = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    ref_cache: Dict[str, Dict[str, Any]] = {}
    base_cache: Dict[str, Any] = {}
    scenarios: List[Any] = []

    with tempfile.TemporaryDirectory(prefix="paired_cli_") as tmp_dir:
        tmp_root = Path(tmp_dir)

        if args.suite:
            scenarios = load_scenario_suite(args.suite)
        else:
            for ds in datasets:
                ref = run_undisturbed_reference(
                    ds,
                    config_path=cfg_path,
                    work_dir=tmp_root / f"ref_{ds}",
                )
                canonical_id = ref["dataset_id"]
                ref_cache[canonical_id] = ref
                snap, _, _ = build_four_process_simulator(
                    canonical_id,
                    config_path=cfg_path,
                    work_dir=tmp_root / f"base_{ds}",
                )
                base_cache[canonical_id] = snap
                for stype in scenario_types:
                    sc = build_scenario(
                        canonical_id,
                        stype,
                        seed=args.seed,
                        reference=ref,
                        config_path=cfg_path,
                        work_dir=tmp_root / f"build_{ds}_{stype}",
                    )
                    scenarios.append(sc)

        for sc in scenarios:
            if sc.dataset_id not in base_cache:
                snap, _, _ = build_four_process_simulator(
                    sc.dataset_id,
                    config_path=cfg_path,
                    work_dir=tmp_root / f"base_{sc.dataset_id}",
                )
                base_cache[sc.dataset_id] = snap

        if args.save_suite:
            save_scenario_suite(scenarios, args.save_suite)

        records: List[Dict[str, Any]] = []
        if args.screen or args.suite or (not args.sensitivity and not args.ablation):
            for sc in scenarios:
                n_rep = 1 if sc.scenario_type == "S0_baseline" else max(1, int(args.replicates))
                for rep in range(n_rep):
                    run_out = (
                        out_dir / "runs" / sc.scenario_id / f"rep_{rep}"
                        if args.save_logs
                        else tmp_root / "runs" / sc.scenario_id / f"rep_{rep}"
                    )
                    rec = run_paired_scenario(
                        sc,
                        replicate_id=rep,
                        time_scale=args.time_scale,
                        deterministic=args.deterministic,
                        config_path=cfg_path,
                        output_dir=run_out,
                        save_logs=args.save_logs,
                        base_snapshot=base_cache[sc.dataset_id],
                    )
                    records.append(_strip_heavy_fields(rec))
                    print(
                        f"[{sc.dataset_id} | {sc.scenario_type} | rep={rep}] "
                        f"T_H={rec['T_H']:.2f}, T_A={rec['T_A']:.2f}, "
                        f"eta={rec['eta_pct']:.2f}%, audit={rec['audit_passed']}",
                        flush=True,
                    )

        sens_rows: List[Dict[str, Any]] = []
        if args.sensitivity:
            scales = [float(x.strip()) for x in args.sensitivity.split(",") if x.strip()]
            sens_tokens = [
                s.strip().lower()
                for s in args.sensitivity_datasets.split(",")
                if s.strip()
            ]
            sens_scenarios = [
                sc
                for sc in scenarios
                if sc.scenario_type != "S0_baseline"
                and any(
                    tok == sc.dataset_id.lower()
                    or f".{tok}." in f".{sc.dataset_id.lower()}."
                    for tok in sens_tokens
                )
            ]
            for ts in scales:
                for sc in sens_scenarios:
                    rec = run_paired_scenario(
                        sc,
                        replicate_id=0,
                        time_scale=ts,
                        deterministic=True,
                        config_path=cfg_path,
                        output_dir=tmp_root / "sens" / f"ts_{ts}" / sc.scenario_id,
                        base_snapshot=base_cache[sc.dataset_id],
                    )
                    sens_rows.append(_strip_heavy_fields(rec))
                    print(
                        f"[SENS ts={ts:.2f} | {sc.dataset_id} | {sc.scenario_type}] "
                        f"T_H={rec['T_H']:.2f}, T_A={rec['T_A']:.2f}, eta={rec['eta_pct']:.2f}%",
                        flush=True,
                    )

        abl_rows: List[Dict[str, Any]] = []
        if args.ablation:
            abl_tokens = [
                s.strip().lower()
                for s in args.ablation_datasets.split(",")
                if s.strip()
            ]
            abl_scenarios = [
                sc
                for sc in scenarios
                if sc.scenario_type != "S0_baseline"
                and any(
                    tok == sc.dataset_id.lower()
                    or f".{tok}." in f".{sc.dataset_id.lower()}."
                    for tok in abl_tokens
                )
            ]
            abl_rows = run_ablation_group(
                abl_scenarios,
                base_cache=base_cache,
                replicate_id=0,
                config_path=cfg_path,
            )
            for row in abl_rows:
                print(
                    f"[ABL | {row['dataset_id']} | {row['scenario_type']}] "
                    f"M1={row['T_M1']:.2f}, M2={row['T_M2']:.2f}, "
                    f"A1={row['T_A1']:.2f}, A2={row['T_A2']:.2f}, "
                    f"eta(M1->A2)={row['eta_M1_A2_pct']:.2f}%",
                    flush=True,
                )

    hier = compute_hierarchical_summary(records)
    if records:
        _write_csv(records, out_dir / "screening_records.csv")
        (out_dir / "screening_report.json").write_text(
            json.dumps(
                {"hierarchical_summary": hier, "records": records},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if sens_rows:
        _write_csv(sens_rows, out_dir / "sensitivity_records.csv")
        (out_dir / "sensitivity_report.json").write_text(
            json.dumps({"records": sens_rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if abl_rows:
        _write_csv(abl_rows, out_dir / "ablation_records.csv")
        (out_dir / "ablation_report.json").write_text(
            json.dumps({"records": abl_rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    md_text = _format_markdown_report(records, hier, sens_rows, abl_rows)
    (out_dir / "screening_summary.md").write_text(md_text, encoding="utf-8")
    print(f"\n=== Hierarchical Mean eta: {hier['mean_eta_pct']:.2f}% ===")
    print(f"Saved summary report to: {out_dir / 'screening_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
