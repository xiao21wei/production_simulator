"""Background paired comparison service for Web dashboard & report export."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from simulator.config import load_simulator_config
from simulator.dataset import list_dataset_sources
from simulator.scenario_replay import (
    VALID_SCENARIO_TYPES,
    ScenarioSpec,
    build_four_process_simulator,
    build_scenario,
    compute_hierarchical_summary,
    load_scenario_suite,
    run_paired_scenario,
    run_undisturbed_reference,
)


def summarize_control_episodes(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute latency, queue wait, and 5-stage duration breakdown from episodes."""
    stage_sums: Dict[str, float] = {
        "verify": 0.0,
        "assess": 0.0,
        "coordinate": 0.0,
        "decide_release": 0.0,
        "feedback": 0.0,
        "wait": 0.0,
    }
    stage_counts: Dict[str, int] = {k: 0 for k in stage_sums}
    response_lags: List[float] = []
    escalated_count = 0
    obsolete_count = 0
    applied_count = 0
    active_count = 0

    for ep in episodes:
        if ep.get("escalated"):
            escalated_count += 1
        if ep.get("obsolete_reason"):
            obsolete_count += 1
        if ep.get("t_apply") is not None and not ep.get("obsolete_reason"):
            applied_count += 1
        if ep.get("t_closed") is None:
            active_count += 1
        if ep.get("t_apply") is not None and ep.get("t_occ") is not None:
            response_lags.append(
                max(0.0, float(ep["t_apply"]) - float(ep["t_occ"]))
            )
        phases = ep.get("phases") or {}
        ep_wait = 0.0
        has_phase = False
        for pname in ("verify", "assess", "coordinate", "decide_release", "feedback"):
            pdata = phases.get(pname)
            if not pdata:
                continue
            has_phase = True
            stage_sums[pname] += float(pdata.get("duration", 0.0))
            stage_counts[pname] += 1
            ep_wait += float(pdata.get("wait", 0.0))
        if has_phase:
            stage_sums["wait"] += ep_wait
            stage_counts["wait"] += 1

    phase_means = {
        k: (stage_sums[k] / stage_counts[k] if stage_counts[k] > 0 else 0.0)
        for k in stage_sums
    }
    n_eps = len(episodes)
    return {
        "episode_count": n_eps,
        "active_count": active_count,
        "applied_count": applied_count,
        "escalated_count": escalated_count,
        "obsolete_count": obsolete_count,
        "mean_response_lag": (
            sum(response_lags) / len(response_lags) if response_lags else 0.0
        ),
        "total_wait_time": stage_sums["wait"],
        "phase_mean_durations": phase_means,
        "phase_total_durations": stage_sums,
    }


def _compact_episodes(episodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    compacted: List[Dict[str, Any]] = []
    for ep in episodes:
        item = dict(ep)
        affected = list(item.get("affected_operations") or [])
        if len(affected) > 25:
            item["affected_operations"] = affected[:25]
            item["affected_operations_truncated"] = len(affected)
        compacted.append(item)
    return compacted


def _compact_paired_record(
    rec: Dict[str, Any],
    record_index: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    m_res = rec["manual_result"]
    a_res = rec["auto_result"]
    m_eps = _compact_episodes(m_res.get("episodes") or [])
    a_eps = _compact_episodes(a_res.get("episodes") or [])
    m_summary = summarize_control_episodes(m_eps)
    a_summary = summarize_control_episodes(a_eps)

    row = {
        "record_index": record_index,
        "record_key": f"{rec['scenario_id']}__rep{rec['replicate_id']}",
        "scenario_id": rec["scenario_id"],
        "dataset_id": rec["dataset_id"],
        "scenario_type": rec["scenario_type"],
        "seed": int(rec["seed"]),
        "replicate_id": int(rec["replicate_id"]),
        "T_ref": float(rec["T_ref"]),
        "time_scale": float(rec["time_scale"]),
        "deterministic": bool(rec["deterministic"]),
        "T_H": float(rec["T_H"]),
        "T_A": float(rec["T_A"]),
        "delta_makespan": float(rec["delta_makespan"]),
        "eta_pct": float(rec["eta_pct"]),
        "energy_H": float(rec["energy_H"]),
        "energy_A": float(rec["energy_A"]),
        "penalty_H": float(rec["penalty_H"]),
        "penalty_A": float(rec["penalty_A"]),
        "manual_episodes": int(rec["manual_episodes"]),
        "auto_episodes": int(rec["auto_episodes"]),
        "audit_passed": bool(rec["audit_passed"]),
        "manual_violations": ";".join(rec["manual_audit"]["violations"]),
        "auto_violations": ";".join(rec["auto_audit"]["violations"]),
        "manual_wall_sec": float(m_res.get("wall_sec", 0.0)),
        "auto_wall_sec": float(a_res.get("wall_sec", 0.0)),
        "manual_summary": m_summary,
        "auto_summary": a_summary,
    }
    detail = {
        "record_key": row["record_key"],
        "manual_episodes": m_eps,
        "auto_episodes": a_eps,
        "manual_summary": m_summary,
        "auto_summary": a_summary,
    }
    return row, detail


class PairedComparisonService:
    """Manages benchmark suite inspection, background paired runs, and exports."""

    def __init__(
        self,
        config_path: str | Path,
        suite_path: Optional[str | Path] = None,
        screening_dir: Optional[str | Path] = None,
    ) -> None:
        self.config_path = Path(config_path).resolve()
        self.project_root = self.config_path.parent
        self.suite_path = (
            Path(suite_path).resolve()
            if suite_path is not None
            else (self.project_root / "scenarios" / "benchmark_suite_v1.json")
        )
        self.screening_dir = (
            Path(screening_dir).resolve()
            if screening_dir is not None
            else (self.project_root / "log" / "paired_screening")
        )
        self.lock = threading.RLock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.job_order: List[str] = []
        self._seq = 0

    def _read_config_snapshot(self) -> Dict[str, Any]:
        cfg = load_simulator_config(self.config_path)
        control_cfg = dict(cfg.get("control") or {})
        human_cfg = dict(cfg.get("human_control") or {})
        anomaly_cfg = dict(cfg.get("anomaly_handling") or {})
        paths_cfg = dict(cfg.get("paths") or {})
        raw_ds = paths_cfg.get("dataset_root", "datasets")
        ds_root = Path(raw_ds)
        if not ds_root.is_absolute():
            ds_root = (self.project_root / ds_root).resolve()
        return {
            "raw_config": cfg,
            "control": control_cfg,
            "human_control": human_cfg,
            "reoptimization_method": str(
                anomaly_cfg.get("long_failure_reoptimization_method", "Greedy")
            ),
            "dataset_root": ds_root,
        }

    def get_suite_info(self) -> Dict[str, Any]:
        snap = self._read_config_snapshot()
        ds_root: Path = snap["dataset_root"]
        datasets: List[Dict[str, Any]] = []
        if ds_root.is_dir():
            try:
                for src in list_dataset_sources(ds_root):
                    datasets.append(
                        {
                            "id": src["id"],
                            "name": src["name"],
                            "label": src["label"],
                            "num_jobs": src["num_jobs"],
                            "num_machines": src["num_machines"],
                        }
                    )
            except Exception:
                datasets = []

        scenarios: List[Dict[str, Any]] = []
        if self.suite_path.is_file():
            for sc in load_scenario_suite(self.suite_path):
                scenarios.append(
                    {
                        "scenario_id": sc.scenario_id,
                        "dataset_id": sc.dataset_id,
                        "scenario_type": sc.scenario_type,
                        "seed": sc.seed,
                        "T_ref": sc.T_ref,
                        "anomaly_count": len(sc.anomalies),
                        "stock_override_count": len(sc.initial_stock_overrides),
                        "order_event_count": len(sc.order_events),
                    }
                )

        has_saved = (self.screening_dir / "screening_report.json").is_file()
        return {
            "suite_path": str(self.suite_path),
            "suite_exists": self.suite_path.is_file(),
            "scenarios": scenarios,
            "datasets": datasets,
            "scenario_types": list(VALID_SCENARIO_TYPES),
            "has_saved_screening": has_saved,
            "config": {
                "reoptimization_method": snap["reoptimization_method"],
                "control": snap["control"],
                "human_control": snap["human_control"],
            },
        }

    def load_saved_screening(self) -> Dict[str, Any]:
        screen_path = self.screening_dir / "screening_report.json"
        if not screen_path.is_file():
            raise FileNotFoundError(
                f"Saved screening report was not found: {screen_path}"
            )
        screen_data = json.loads(screen_path.read_text(encoding="utf-8"))
        sens_path = self.screening_dir / "sensitivity_report.json"
        sens_records = (
            json.loads(sens_path.read_text(encoding="utf-8")).get("records", [])
            if sens_path.is_file()
            else []
        )
        abl_path = self.screening_dir / "ablation_report.json"
        abl_records = (
            json.loads(abl_path.read_text(encoding="utf-8")).get("records", [])
            if abl_path.is_file()
            else []
        )
        raw_records = list(screen_data.get("records") or [])
        normalized_records: List[Dict[str, Any]] = []
        for idx, rec in enumerate(raw_records):
            row = dict(rec)
            row["record_index"] = idx
            row["record_key"] = f"{row['scenario_id']}__rep{row['replicate_id']}"
            normalized_records.append(row)

        snap = self._read_config_snapshot()
        job_id = "SAVED-SCREENING"
        job = {
            "job_id": job_id,
            "mode": "saved_screening",
            "status": "completed",
            "started_at": datetime.now().astimezone().isoformat(),
            "finished_at": datetime.now().astimezone().isoformat(),
            "completed_steps": len(normalized_records),
            "total_steps": len(normalized_records),
            "current_label": "历史全量筛查结果已加载",
            "config_snapshot": {
                "reoptimization_method": snap["reoptimization_method"],
                "time_scale": float(snap["human_control"].get("time_scale", 1.0)),
                "deterministic": bool(
                    snap["human_control"].get("deterministic", False)
                ),
                "parameter_source": snap["human_control"].get(
                    "parameter_source",
                    "",
                ),
            },
            "records": normalized_records,
            "episodes_by_record": {},
            "hierarchical_summary": (
                screen_data.get("hierarchical_summary")
                or compute_hierarchical_summary(normalized_records)
            ),
            "sensitivity": sens_records,
            "ablation": abl_records,
            "error": None,
        }
        with self.lock:
            self.jobs[job_id] = job
            if job_id not in self.job_order:
                self.job_order.append(job_id)
            else:
                self.job_order.remove(job_id)
                self.job_order.append(job_id)
            return json.loads(json.dumps(job, ensure_ascii=False))

    def start_job(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = dict(payload or {})
        snap = self._read_config_snapshot()
        mode = str(req.get("mode", "suite")).strip().lower()
        if mode not in {"suite", "single"}:
            raise ValueError("mode must be 'suite' or 'single'.")

        try:
            time_scale = float(
                req.get("time_scale", snap["human_control"].get("time_scale", 1.0))
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("time_scale must be numeric.") from exc
        if time_scale < 0.0:
            raise ValueError("time_scale must be non-negative.")

        deterministic = bool(
            req.get(
                "deterministic",
                snap["human_control"].get("deterministic", False),
            )
        )
        try:
            replicates = int(req.get("replicates", 1))
        except (TypeError, ValueError) as exc:
            raise ValueError("replicates must be an integer.") from exc
        if not 1 <= replicates <= 10:
            raise ValueError("replicates must be between 1 and 10.")

        include_sensitivity = bool(req.get("include_sensitivity", False))
        include_ablation = bool(req.get("include_ablation", False))

        preloaded_suite: List[ScenarioSpec] = []
        if mode == "suite":
            if not self.suite_path.is_file():
                raise ValueError(
                    f"Suite file does not exist: {self.suite_path}"
                )
            all_sc = load_scenario_suite(self.suite_path)
            wanted_ids = req.get("scenario_ids")
            if wanted_ids:
                wanted_set = set(str(x) for x in wanted_ids)
                preloaded_suite = [
                    sc for sc in all_sc if sc.scenario_id in wanted_set
                ]
            else:
                preloaded_suite = all_sc
            if not preloaded_suite:
                raise ValueError("No matching scenarios selected from suite.")
            total_steps = sum(
                1 if sc.scenario_type == "S0_baseline" else replicates
                for sc in preloaded_suite
            )
            non_s0 = [sc for sc in preloaded_suite if sc.scenario_type != "S0_baseline"]
        else:
            dataset_id = str(req.get("dataset_id", "")).strip()
            scenario_type = str(
                req.get("scenario_type", "S1_machine_multi")
            ).strip()
            seed = int(req.get("seed", 42))
            if not dataset_id:
                raise ValueError("dataset_id is required when mode='single'.")
            if scenario_type not in VALID_SCENARIO_TYPES:
                raise ValueError(f"Unknown scenario_type: {scenario_type}")
            total_steps = 1 if scenario_type == "S0_baseline" else replicates
            non_s0 = [] if scenario_type == "S0_baseline" else [object()]

        sens_scales = [0.5, 1.0, 1.5, 2.0]
        sens_count = (
            min(3, len(non_s0)) * len(sens_scales)
            if include_sensitivity and non_s0
            else 0
        )
        abl_count = min(3, len(non_s0)) if include_ablation and non_s0 else 0
        total_steps += sens_count + abl_count

        with self.lock:
            for existing in self.jobs.values():
                if existing["status"] == "running":
                    raise RuntimeError(
                        "A paired comparison run is already in progress."
                    )
            self._seq += 1
            job_id = f"CMP-{self._seq:04d}"
            job = {
                "job_id": job_id,
                "mode": mode,
                "status": "running",
                "started_at": datetime.now().astimezone().isoformat(),
                "finished_at": None,
                "completed_steps": 0,
                "total_steps": max(1, total_steps),
                "current_label": "准备初始仿真快照...",
                "config_snapshot": {
                    "reoptimization_method": snap["reoptimization_method"],
                    "time_scale": time_scale,
                    "deterministic": deterministic,
                    "replicates": replicates,
                    "include_sensitivity": include_sensitivity,
                    "include_ablation": include_ablation,
                    "parameter_source": snap["human_control"].get(
                        "parameter_source",
                        "",
                    ),
                },
                "records": [],
                "episodes_by_record": {},
                "hierarchical_summary": compute_hierarchical_summary([]),
                "sensitivity": [],
                "ablation": [],
                "error": None,
            }
            self.jobs[job_id] = job
            self.job_order.append(job_id)

        thread = threading.Thread(
            target=self._run_job,
            kwargs={
                "job_id": job_id,
                "mode": mode,
                "preloaded_suite": preloaded_suite,
                "req": req,
                "time_scale": time_scale,
                "deterministic": deterministic,
                "replicates": replicates,
                "include_sensitivity": include_sensitivity,
                "include_ablation": include_ablation,
            },
            name=f"comparison-{job_id}",
            daemon=True,
        )
        thread.start()
        return self.get_job(job_id)

    def _run_job(
        self,
        job_id: str,
        mode: str,
        preloaded_suite: List[ScenarioSpec],
        req: Dict[str, Any],
        time_scale: float,
        deterministic: bool,
        replicates: int,
        include_sensitivity: bool,
        include_ablation: bool,
    ) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix=f"web_cmp_{job_id}_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                if mode == "suite":
                    scenarios = list(preloaded_suite)
                else:
                    ds = str(req["dataset_id"]).strip()
                    st = str(req.get("scenario_type", "S1_machine_multi")).strip()
                    seed = int(req.get("seed", 42))
                    ref = run_undisturbed_reference(
                        ds,
                        config_path=self.config_path,
                        work_dir=tmp_root / f"ref_{ds}",
                    )
                    scenarios = [
                        build_scenario(
                            ref["dataset_id"],
                            st,
                            seed=seed,
                            reference=ref,
                            config_path=self.config_path,
                            work_dir=tmp_root / f"bld_{ds}_{st}",
                        )
                    ]

                base_cache: Dict[str, Any] = {}
                for sc in scenarios:
                    if sc.dataset_id not in base_cache:
                        snap, _, _ = build_four_process_simulator(
                            sc.dataset_id,
                            config_path=self.config_path,
                            work_dir=tmp_root / f"base_{sc.dataset_id}",
                        )
                        base_cache[sc.dataset_id] = snap

                idx_counter = 0
                for sc in scenarios:
                    n_rep = (
                        1 if sc.scenario_type == "S0_baseline" else replicates
                    )
                    for rep in range(n_rep):
                        with self.lock:
                            self.jobs[job_id]["current_label"] = (
                                f"配对仿真: {sc.dataset_id} / {sc.scenario_type} (rep={rep})"
                            )
                        rec = run_paired_scenario(
                            sc,
                            replicate_id=rep,
                            time_scale=time_scale,
                            deterministic=deterministic,
                            config_path=self.config_path,
                            output_dir=tmp_root / "runs" / sc.scenario_id / f"rep_{rep}",
                            base_snapshot=base_cache[sc.dataset_id],
                        )
                        row, detail = _compact_paired_record(rec, idx_counter)
                        idx_counter += 1
                        with self.lock:
                            j = self.jobs[job_id]
                            j["records"].append(row)
                            j["episodes_by_record"][row["record_key"]] = detail
                            j["completed_steps"] += 1
                            j["hierarchical_summary"] = compute_hierarchical_summary(
                                j["records"]
                            )

                non_s0 = [
                    sc for sc in scenarios if sc.scenario_type != "S0_baseline"
                ][:3]
                if include_sensitivity and non_s0:
                    for ts in (0.5, 1.0, 1.5, 2.0):
                        for sc in non_s0:
                            with self.lock:
                                self.jobs[job_id]["current_label"] = (
                                    f"敏感性分析 time_scale={ts:.1f}: {sc.dataset_id}/{sc.scenario_type}"
                                )
                            rec = run_paired_scenario(
                                sc,
                                replicate_id=0,
                                time_scale=ts,
                                deterministic=True,
                                config_path=self.config_path,
                                output_dir=tmp_root / "sens" / f"ts_{ts}" / sc.scenario_id,
                                base_snapshot=base_cache[sc.dataset_id],
                            )
                            row, _ = _compact_paired_record(rec, -1)
                            with self.lock:
                                j = self.jobs[job_id]
                                j["sensitivity"].append(row)
                                j["completed_steps"] += 1

                if include_ablation and non_s0:
                    for sc in non_s0:
                        with self.lock:
                            self.jobs[job_id]["current_label"] = (
                                f"2x2 消融对比: {sc.dataset_id}/{sc.scenario_type}"
                            )
                        pair_m1_a2 = run_paired_scenario(
                            sc,
                            replicate_id=0,
                            time_scale=time_scale,
                            deterministic=True,
                            manual_use_same_optimizer=False,
                            auto_use_local_only=False,
                            config_path=self.config_path,
                            output_dir=tmp_root / "abl_m1_a2" / sc.scenario_id,
                            base_snapshot=base_cache[sc.dataset_id],
                        )
                        pair_m2_a1 = run_paired_scenario(
                            sc,
                            replicate_id=0,
                            time_scale=time_scale,
                            deterministic=True,
                            manual_use_same_optimizer=True,
                            auto_use_local_only=True,
                            config_path=self.config_path,
                            output_dir=tmp_root / "abl_m2_a1" / sc.scenario_id,
                            base_snapshot=base_cache[sc.dataset_id],
                        )
                        t_m1 = float(pair_m1_a2["T_H"])
                        t_a2 = float(pair_m1_a2["T_A"])
                        t_m2 = float(pair_m2_a1["T_H"])
                        t_a1 = float(pair_m2_a1["T_A"])
                        abl_row = {
                            "scenario_id": sc.scenario_id,
                            "dataset_id": sc.dataset_id,
                            "scenario_type": sc.scenario_type,
                            "T_ref": float(sc.T_ref),
                            "T_M1": t_m1,
                            "T_M2": t_m2,
                            "T_A1": t_a1,
                            "T_A2": t_a2,
                            "eta_M1_A2_pct": (
                                (t_m1 - t_a2) / t_m1 * 100.0 if t_m1 > 0 else 0.0
                            ),
                            "eta_M1_M2_pct": (
                                (t_m1 - t_m2) / t_m1 * 100.0 if t_m1 > 0 else 0.0
                            ),
                            "eta_M2_A2_pct": (
                                (t_m2 - t_a2) / t_m2 * 100.0 if t_m2 > 0 else 0.0
                            ),
                            "eta_M1_A1_pct": (
                                (t_m1 - t_a1) / t_m1 * 100.0 if t_m1 > 0 else 0.0
                            ),
                            "audit_passed": bool(
                                pair_m1_a2["audit_passed"]
                                and pair_m2_a1["audit_passed"]
                            ),
                        }
                        with self.lock:
                            j = self.jobs[job_id]
                            j["ablation"].append(abl_row)
                            j["completed_steps"] += 1

            with self.lock:
                j = self.jobs[job_id]
                j["status"] = "completed"
                j["finished_at"] = datetime.now().astimezone().isoformat()
                j["current_label"] = "全部配对评估完成"
        except Exception as exc:
            with self.lock:
                j = self.jobs[job_id]
                j["status"] = "failed"
                j["finished_at"] = datetime.now().astimezone().isoformat()
                j["current_label"] = "评估失败"
                j["error"] = f"{type(exc).__name__}: {exc}"

    def get_job(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            target_id = job_id
            if not target_id:
                if not self.job_order:
                    return {
                        "job_id": None,
                        "status": "idle",
                        "completed_steps": 0,
                        "total_steps": 0,
                        "current_label": "尚未运行对比评估",
                        "config_snapshot": {},
                        "records": [],
                        "episodes_by_record": {},
                        "hierarchical_summary": compute_hierarchical_summary([]),
                        "sensitivity": [],
                        "ablation": [],
                        "error": None,
                    }
                target_id = self.job_order[-1]
            job = self.jobs.get(target_id)
            if job is None:
                raise KeyError(f"Unknown comparison job_id: {target_id}")
            return json.loads(json.dumps(job, ensure_ascii=False))

    def export_job(
        self,
        job_id: Optional[str] = None,
        fmt: str = "json",
    ) -> Tuple[bytes, str, str]:
        job = self.get_job(job_id)
        if not job.get("job_id"):
            raise ValueError("No comparison results are available for export.")
        norm_fmt = str(fmt or "json").strip().lower()
        if norm_fmt in {"markdown", "md"}:
            norm_fmt = "md"
        if norm_fmt not in {"json", "csv", "md"}:
            raise ValueError("Export format must be json, csv, or md.")

        resolved_id = job["job_id"]
        if norm_fmt == "json":
            raw = (json.dumps(job, ensure_ascii=False, indent=2) + "\n").encode(
                "utf-8"
            )
            return raw, "application/json; charset=utf-8", f"{resolved_id}_report.json"

        records = list(job.get("records") or [])
        if norm_fmt == "csv":
            buf = io.StringIO()
            fieldnames = [
                "scenario_id",
                "dataset_id",
                "scenario_type",
                "seed",
                "replicate_id",
                "T_ref",
                "time_scale",
                "deterministic",
                "T_H",
                "T_A",
                "delta_makespan",
                "eta_pct",
                "energy_H",
                "energy_A",
                "penalty_H",
                "penalty_A",
                "manual_episodes",
                "auto_episodes",
                "audit_passed",
                "manual_violations",
                "auto_violations",
            ]
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow({k: r.get(k, "") for k in fieldnames})
            return (
                buf.getvalue().encode("utf-8-sig"),
                "text/csv; charset=utf-8",
                f"{resolved_id}_records.csv",
            )

        hier = job.get("hierarchical_summary") or {}
        cfg = job.get("config_snapshot") or {}
        audit_ok = all(r.get("audit_passed", False) for r in records) if records else False
        lines = [
            f"# 闭环管控 vs 传统人工管控效率评估报告 ({resolved_id})",
            "",
            f"- **配置重调度策略**: `{cfg.get('reoptimization_method', 'Greedy')}`",
            f"- **人工倍率 / 采样**: `time_scale={cfg.get('time_scale', 1.0)}`, `deterministic={cfg.get('deterministic', False)}`",
            f"- **参数依据**: {cfg.get('parameter_source', 'de Snoo et al. (2011) IJPR Table 4 & Andon')}",
            f"- **总评测组数**: `{len(records)}`",
            f"- **全部因果审计通过**: `{audit_ok}`",
            f"- **层级等权平均管控效率提升 η (S1–S4)**: **`{float(hier.get('mean_eta_pct', 0.0)):.2f}%`**",
            "",
            "## 1. 按数据集汇总",
            "",
            "| 数据集 | 平均 η (%) |",
            "| :--- | :---: |",
        ]
        for ds, val in (hier.get("dataset_means") or {}).items():
            lines.append(f"| `{ds}` | {float(val):.2f}% |")

        lines.extend(
            [
                "",
                "## 2. 按场景类别汇总",
                "",
                "| 场景类别 | 平均 η (%) |",
                "| :--- | :---: |",
            ]
        )
        for st, val in (hier.get("scenario_means") or {}).items():
            lines.append(f"| `{st}` | {float(val):.2f}% |")

        lines.extend(
            [
                "",
                "## 3. 配对明细表",
                "",
                "| 算例 | 场景 | rep | T_ref | T_H (人工) | T_A (闭环) | ΔCmax | η (%) | 审计 |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in records:
            lines.append(
                f"| `{r['dataset_id']}` | `{r['scenario_type']}` | {r['replicate_id']} | "
                f"{float(r['T_ref']):.1f} | {float(r['T_H']):.2f} | {float(r['T_A']):.2f} | "
                f"{float(r['delta_makespan']):.2f} | {float(r['eta_pct']):.2f}% | {r['audit_passed']} |"
            )

        abl = list(job.get("ablation") or [])
        if abl:
            lines.extend(
                [
                    "",
                    "## 4. 2×2 消融实验",
                    "",
                    "| 数据集 | 场景 | T_M1 | T_M2 | T_A1 | T_A2 | η(M1→A2) | 审计 |",
                    "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for row in abl:
                lines.append(
                    f"| `{row['dataset_id']}` | `{row['scenario_type']}` | "
                    f"{float(row['T_M1']):.2f} | {float(row['T_M2']):.2f} | "
                    f"{float(row['T_A1']):.2f} | {float(row['T_A2']):.2f} | "
                    f"{float(row['eta_M1_A2_pct']):.2f}% | {row['audit_passed']} |"
                )

        md_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        return md_bytes, "text/markdown; charset=utf-8", f"{resolved_id}_report.md"
