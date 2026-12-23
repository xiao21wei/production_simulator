import argparse
import copy
import csv
import json
import mimetypes
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


warnings.filterwarnings(
    "ignore",
    message=r"The pynvml package is deprecated.*",
    category=FutureWarning,
)

from simulator.config import (
    DEFAULT_CONFIG_PATH,
    RESCHEDULING_METHOD_FIELDS,
    load_simulator_config,
)
from simulator.anomaly import (
    DEFAULT_DISPOSAL_BY_ANOMALY,
    MACHINE_ANOMALY_DEFAULT_DURATIONS,
    MACHINE_ANOMALY_DURATION_RANGES,
    MachineAnomalyType,
    normalize_machine_anomaly_disposal,
    validate_machine_anomaly_duration,
)
from simulator.construction import (
    CONSTRUCTION_METHODS,
    ConstructionError,
    construct_schedule as run_construction,
)
from simulator.detection_data import MachineDetectionDataProvider
from simulator.drl_lns import DRL_LNS_CONFIG_FIELDS
from simulator.nsga_solver import NSGA_CONFIG_FIELDS
from simulator.kg_client import (
    DEFAULT_KG_API_URL,
    KnowledgeGraphClient,
    normalize_kg_fault_context,
)
from simulator.management_efficiency_feat_1c66547 import (
    DEFAULT_BRANDIMARTE_INSTANCES,
    MANAGEMENT_HLS_FIXED_ITERATIONS,
    ManagementEfficiencyRunner,
    _is_valid_completed_comparison,
    aggregate_comparison_results,
    default_comparison_config,
    validate_comparison_config,
)
from simulator.anomaly_tracking import (
    DEFAULT_KPI_DEBOUNCE_STEPS,
    DEFAULT_MISS_DETECTION_DELAY,
    assert_finite_values,
    sanitize_non_finite_values,
    serialize_records_csv,
)
from simulator.model_test_controller import ModelTestParallelController
from simulator.process_model_client import (
    PROCESS_MODEL_SPECS,
    run_process_model_case,
    run_process_model_suite,
)
from simulator.dataset import (
    list_dataset_sources,
    load_model_additional_text,
)
from simulator.event import (
    MachineAnomalyEvent,
    OrderCancelEvent,
    OrderInsertEvent,
)
from simulator.reoptimization import (
    HLS_OPTION_FIELDS,
    MODEL_TEST_LNS_DELIVERY_COST_DIR,
    REOPTIMIZATION_API_ENDPOINTS,
    _expand_lns_model_test_tasks,
    _finalize_lns_batch_results,
    build_transport_aware_gantt,
    drl_reoptimize as run_drl_reoptimization,
    greedy_reoptimize as run_greedy_reoptimization,
    hls_reoptimize as run_hls_reoptimization,
    iac_reoptimize as run_iac_reoptimization,
    lns_reoptimize as run_lns_reoptimization,
    test_lns_model as run_test_lns_model,
    test_nsga_model as run_test_nsga_model,
    test_baseline_model as run_test_baseline_model,
    test_nco_model as run_test_nco_model,
)
from simulator.run_log import SimulationRunLogger
from simulator.simulator import Simulator
from knowledge_graph.visualization import build_process_graph


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_ROOT = PROJECT_ROOT / "web"
KNOWLEDGE_GRAPH_ROOT = PROJECT_ROOT / "knowledge_graph"
HLS_TEST_ROOT = PROJECT_ROOT / "HLS_test"
HLS_MODEL_TEST_FIXED_SEED = 42
HLS_MODEL_TEST_FIXED_ITERS = 200
LNS_MODEL_TEST_FIXED_SEED = 42
LNS_MODEL_TEST_FIXED_ITERS = 4
NSGA_MODEL_TEST_FIXED_ITERS = 4
NCO_MODEL_TEST_NUM_CANDIDATES = 50


MODEL_TEST_LNS_METHOD_SOURCES = {
    "lns": {
        "solver_root": str(PROJECT_ROOT / "DRL-LNS-code"),
        "config_path": str(
            PROJECT_ROOT / "DRL-LNS-code" / "config_lns_benchmark.json"
        ),
    },
    "nco": {
        "solver_root": str(PROJECT_ROOT / "DRL-LNS-code"),
        "model_path": str(
            PROJECT_ROOT
            / "DRL-LNS-code"
            / "NCO"
            / "models"
            / "10x5_mo_daniel_conditional_op_and_mch_mak_ear_tar_cos_ene_con_MO.pth"
        ),
    },
    "nsga2": {
        "solver_root": str(PROJECT_ROOT / "DRL-LNS"),
        "config_path": str(
            PROJECT_ROOT
            / "DRL-LNS"
            / "config_lns_datasets_nsga2.json"
        ),
    },
    "nsga3": {
        "solver_root": str(PROJECT_ROOT / "DRL-LNS"),
        "config_path": str(
            PROJECT_ROOT
            / "DRL-LNS"
            / "config_lns_datasets_nsga3.json"
        ),
    },
}
PYTHON_MODEL_TEST_METHODS = {
    "drl",
    "hcpga",
    "FIFO_EET",
    "FIFO_SPT",
    "MOPNR_EET",
    "MOPNR_SPT",
    "MWKR_EET",
    "MWKR_SPT",
}
LOCAL_INFERENCE_SPECS = {
    "motor": {
        "root": PROJECT_ROOT / "电机_本地推理",
        "label": "电机异常诊断",
        "max_case_id": 768,
        "default_case_id": 1,
        "predict_script": "app/run_predict.py",
        "suite_script": "app/run_test.py",
        "supports_mode": True,
        "supports_impact": True,
    },
    "screw": {
        "root": PROJECT_ROOT / "拧螺丝_本地推理",
        "label": "拧螺丝异常诊断",
        "max_case_id": 1000,
        "default_case_id": 97,
        "predict_script": "app/run_predict.py",
        "suite_script": "app/run_test.py",
        "supports_mode": True,
        "supports_impact": True,
    },
    **PROCESS_MODEL_SPECS,
}
LOCAL_MODEL_METHOD_YEARS = {
    "ConvTimeNet": 2025,
    "HDTCNet": 2025,
    "ConvTran": 2023,
    "TabM": 2025,
    "Trompt": 2023,
    "FreConvNet": 2025,
    "PRISM": 2026,
}


def local_model_method_display_name(name):
    """Append the comparison-method publication year for display only."""
    normalized = str(name or "").strip()
    if not normalized:
        return normalized
    bare_name = re.sub(
        r"\s*[（(]\s*(?:19|20)\d{2}\s*[）)]\s*$",
        "",
        normalized,
    )
    year = LOCAL_MODEL_METHOD_YEARS.get(bare_name)
    return f"{bare_name}（{year}）" if year else bare_name


def annotate_local_model_method_years(result):
    """Add display labels without changing model identifiers used by lookup."""
    for prediction in result.get("predictions", []):
        if not isinstance(prediction, dict):
            continue
        name = prediction.get("model_name")
        if name:
            prediction["model_display_name"] = (
                local_model_method_display_name(name)
            )
    for method in result.get("methods", []):
        if not isinstance(method, dict):
            continue
        name = method.get("name") or method.get("method")
        if name:
            display_name = local_model_method_display_name(name)
            method["display_name"] = display_name
            year = LOCAL_MODEL_METHOD_YEARS.get(
                re.sub(
                    r"\s*[（(]\s*(?:19|20)\d{2}\s*[）)]\s*$",
                    "",
                    str(name).strip(),
                )
            )
            if year is not None:
                method["year"] = year
    return result
LOCAL_INFERENCE_MODES = {"control", "model", "assisted"}
LOCAL_INFERENCE_IMPACTS = {
    "preproduction_deviation",
    "local_hold",
    "quality_scope",
    "safety_function",
}
HLS_RULE_METHODS = {
    "FIFO_EET",
    "FIFO_SPT",
    "MOPNR_EET",
    "MOPNR_SPT",
    "MWKR_EET",
    "MWKR_SPT",
}
AUTO_MACHINE_ANOMALY_INTERVAL = 50
MACHINE_ANOMALY_DRL_NUM_SAMPLES = 1
REOPTIMIZATION_ANIMATION_TIMEOUT = 15.0
DISPOSAL_METHOD_LABELS_ZH = {
    "no_action": "不处置/观察",
    "wait": "工序等待原机恢复",
    "migrate": "工序迁移到替代机器",
    "reoptimize": "触发重调度",
    "degraded_continue": "设备降额继续加工",
}
REOPTIMIZATION_COMMAND_ALIASES = {
    "greedy": "greedy",
    "fastest": "greedy",
    "builtin": "greedy",
    "drl": "drl",
    "mofjsp": "drl",
    "drl_lns": "drl_lns",
    "drl-lns": "drl_lns",
    "drllns": "drl_lns",
    "lns": "drl_lns",
    "hls": "hls",
    "influence_aware": "construction",
    "influenceaware": "construction",
    "influenceawareconstruct": "construction",
    "construction": "construction",
}
REOPTIMIZATION_COMMAND_CONFIG_FIELDS = {
    "greedy": set(),
    "drl": {"num_samples", "seed"},
    "drl_lns": DRL_LNS_CONFIG_FIELDS,
    "hls": {"seed", *HLS_OPTION_FIELDS},
    "construction": {"method"},
}
RESCHEDULING_METHOD_LABELS = {
    "GREEDY": "Greedy",
    "DRL": "DRL",
    "LNS": "LNS",
    "HLS": "HLS",
    "IAC": "IAC",
}
EVENT_FIELDS = (
    "job_id",
    "job_ids",
    "order_id",
    "order_ids",
    "order_source",
    "job_count",
    "operation_id",
    "from_stage",
    "to_stage",
    "stage_id",
    "batch_window",
    "job_ready_times",
    "historical",
    "transport_start",
    "transport_end",
    "machine_id",
    "anomaly_type",
    "disposal_method",
    "insert_source",
    "knowledge_decision",
    "anomaly_started_at",
    "anomaly_duration",
    "duration",
    "machine_status",
    "required_materials",
    "replenishment_materials",
    "added_materials",
    "shortage_materials",
    "available_materials",
    "replenishment_event_id",
    "consumed_materials",
    "lead_time",
    "materials_before_recovery",
    "target_materials",
    "kg_summary",
)


def run_local_inference_case(kind, case_id, mode="control", impact=None):
    """Invoke one packaged local-inference model in the current Python env."""
    spec = LOCAL_INFERENCE_SPECS.get(str(kind))
    if spec is None:
        raise ValueError("Unknown local inference model.")
    if isinstance(case_id, bool):
        raise ValueError("case_id must be an integer.")
    try:
        normalized_case_id = int(case_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("case_id must be an integer.") from exc
    if not 1 <= normalized_case_id <= spec["max_case_id"]:
        raise ValueError(
            f"case_id must be between 1 and {spec['max_case_id']}."
        )
    if spec.get("interface") == "process_package":
        return run_process_model_case(
            kind,
            normalized_case_id,
        )
    supports_mode = bool(spec.get("supports_mode", True))
    normalized_mode = None
    if supports_mode:
        normalized_mode = str(mode or "control").strip().lower()
        if normalized_mode not in LOCAL_INFERENCE_MODES:
            raise ValueError(
                "mode must be one of: "
                + ", ".join(sorted(LOCAL_INFERENCE_MODES))
            )
    normalized_impact = (
        str(impact).strip()
        if impact is not None and str(impact).strip()
        else None
    )
    if (
        normalized_impact is not None
        and not bool(spec.get("supports_impact", True))
    ):
        raise ValueError(f"{spec['label']} does not support impact.")
    if (
        normalized_impact is not None
        and normalized_impact not in LOCAL_INFERENCE_IMPACTS
    ):
        raise ValueError(
            "impact must be one of: "
            + ", ".join(sorted(LOCAL_INFERENCE_IMPACTS))
        )

    root = spec["root"]
    script = root / spec.get("predict_script", "app/run_predict.py")
    if not script.is_file():
        raise FileNotFoundError(f"Local inference script not found: {script}")
    command = [
        sys.executable,
        str(script),
        "--id",
        str(normalized_case_id),
    ]
    if normalized_mode is not None:
        command.extend(["--mode", normalized_mode])
    if normalized_impact is not None:
        command.extend(["--impact", normalized_impact])
    if spec.get("case_method"):
        command.extend(["--method", str(spec["case_method"])])
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{spec['label']} exceeded the 120s inference budget."
        ) from exc
    if completed.returncode != 0:
        detail = (
            completed.stderr.strip()
            or completed.stdout.strip()
            or "unknown inference error"
        )
        raise RuntimeError(detail[-4000:])
    stdout = completed.stdout.strip()
    start = stdout.find("{")
    if start < 0:
        raise RuntimeError("Local inference returned no JSON payload.")
    try:
        result = json.loads(stdout[start:])
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Local inference returned invalid JSON."
        ) from exc
    if str(kind) == "stamping":
        true_fault_types = result.get("true_fault_types") or []
        if not result.get("true_label") and true_fault_types:
            result["true_label"] = (
                true_fault_types[0].get("code")
                or true_fault_types[0].get("name")
            )
        if not result.get("true_diagnosis"):
            result["true_diagnosis"] = "；".join(
                item.get("name", item.get("code", ""))
                for item in true_fault_types
                if item.get("name") or item.get("code")
            ) or None
        for prediction in result.get("predictions", []):
            if prediction.get("diagnosis"):
                continue
            top_item = (prediction.get("top_k") or [{}])[0]
            prediction["label"] = (
                prediction.get("fault_type_top1")
                or top_item.get("code")
                or "--"
            )
            prediction["diagnosis"] = top_item.get("name") or "--"
            prediction["score"] = top_item.get("score")
    annotate_local_model_method_years(result)
    return {
        "success": True,
        "test_type": str(kind),
        "model_name": spec["label"],
        "case_id": normalized_case_id,
        "mode": normalized_mode,
        "impact": normalized_impact,
        "result": result,
    }


def run_local_inference_suite(kind):
    """Run the packaged full test set and return structured accuracy metrics."""
    spec = LOCAL_INFERENCE_SPECS.get(str(kind))
    if spec is None:
        raise ValueError("Unknown local inference model.")
    if spec.get("interface") == "process_package":
        return run_process_model_suite(kind)
    root = spec["root"]
    script = root / spec.get("suite_script", "app/run_test.py")
    if not script.is_file():
        raise FileNotFoundError(f"Local test script not found: {script}")
    suite_timeout = float(spec.get("suite_timeout", 300))
    suite_parser = spec.get("suite_parser", "metric_lines")
    with tempfile.TemporaryDirectory(
        prefix=f"local_model_suite_{kind}_"
    ) as temp_dir:
        command = [
            sys.executable,
            str(script),
            "--device",
            "cpu",
        ]
        output_path = None
        if suite_parser == "hydraulic_json":
            output_path = Path(temp_dir) / "retest_results.json"
            command.extend(
                [
                    "--method",
                    "all",
                    "--condition",
                    "10db",
                    "--noise-seed",
                    "31001",
                    "--output",
                    str(output_path),
                ]
            )
        try:
            completed = subprocess.run(
                command,
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
                timeout=suite_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"{spec['label']} full test exceeded "
                f"{suite_timeout:g}s budget."
            ) from exc
        suite_document = None
        if suite_parser == "hydraulic_json":
            if not output_path.is_file():
                detail = (
                    completed.stderr.strip()
                    or completed.stdout.strip()
                    or "full test produced no result file"
                )
                raise RuntimeError(detail[-4000:])
            suite_document = json.loads(
                output_path.read_text(encoding="utf-8")
            )

    metric_pattern = re.compile(
        r"^(?P<name>.+?): "
        r"Top-1 (?P<top1>\d+)/(?P<total>\d+) "
        r"\((?P<top1_accuracy>[\d.]+)%\) \| "
        r"Top-5 (?P<top5>\d+)/(?P=total) "
        r"\((?P<top5_accuracy>[\d.]+)%\) \| "
        r"(?P<status>两项达标|未同时达标)$"
    )
    methods = []
    sample_count = None
    if suite_document is not None:
        metrics = (
            suite_document.get("conditions", {}).get("10db", {})
        )
        for method_key, values in metrics.items():
            total = int(values.get("original_test_cycles") or 0)
            abnormal = int(values.get("abnormal_cycles") or total)
            diagnosis_accuracy = float(
                values.get(
                    "diagnosis_accuracy",
                    values.get("top1_accuracy", 0),
                )
            )
            top5_full_coverage = float(
                values.get(
                    "top5_full_coverage",
                    values.get("top5_accuracy", 0),
                )
            )
            diagnosis_hits = int(
                values.get(
                    "diagnosis_hits",
                    round(diagnosis_accuracy * abnormal),
                )
            )
            top5_hits = int(
                values.get(
                    "top5_full_coverage_hits",
                    values.get(
                        "top5_hits",
                        round(top5_full_coverage * abnormal),
                    ),
                )
            )
            sample_count = max(sample_count or 0, total)
            methods.append(
                {
                    "name": values.get("name") or method_key,
                    "method": method_key,
                    "diagnosis_count": diagnosis_hits,
                    "diagnosis_accuracy": diagnosis_accuracy * 100,
                    "top5_full_coverage_count": top5_hits,
                    "top5_full_coverage": top5_full_coverage * 100,
                    "top1_count": diagnosis_hits,
                    "top5_count": top5_hits,
                    "sample_count": total,
                    "abnormal_count": abnormal,
                    "top1_accuracy": diagnosis_accuracy * 100,
                    "top5_accuracy": top5_full_coverage * 100,
                    "passed": bool(values.get("meets_thresholds")),
                }
            )
    else:
        for line in completed.stdout.splitlines():
            match = metric_pattern.match(line.strip())
            if match is None:
                continue
            values = match.groupdict()
            sample_count = int(values["total"])
            methods.append(
                {
                    "name": values["name"],
                    "top1_count": int(values["top1"]),
                    "top5_count": int(values["top5"]),
                    "sample_count": sample_count,
                    "top1_accuracy": float(values["top1_accuracy"]),
                    "top5_accuracy": float(values["top5_accuracy"]),
                    "passed": values["status"] == "两项达标",
                }
            )
    if not methods:
        detail = (
            completed.stderr.strip()
            or completed.stdout.strip()
            or "unknown test error"
        )
        raise RuntimeError(detail[-4000:])
    if completed.returncode not in {0, 1, 2}:
        raise RuntimeError(
            f"{spec['label']} full test exited with "
            f"status {completed.returncode}."
        )
    result_payload = {
        "seed": 31001 if suite_parser == "hydraulic_json" else 42,
        "seed_label": (
            "噪声种子"
            if suite_parser == "hydraulic_json"
            else "训练种子"
        ),
        "sample_count": sample_count or methods[0]["sample_count"],
        "condition": (
            "10db" if suite_parser == "hydraulic_json" else None
        ),
        "targets": {
            "diagnosis_percent": 75.0,
            "top5_full_coverage_percent": 95.0,
            "top1_percent": 75.0,
            "top5_percent": 95.0,
        },
        "metric_mode": (
            "complete_diagnosis_top5_full_coverage"
            if suite_parser == "hydraulic_json"
            else "top1_top5"
        ),
        "methods": methods,
        "raw_output": completed.stdout.strip(),
    }
    if suite_document is not None:
        result_payload.update(
            {
                "metric_version": suite_document.get(
                    "metric_version"
                ),
                "metric_definitions": suite_document.get(
                    "metric_definitions",
                    {},
                ),
                "thresholds": suite_document.get(
                    "thresholds",
                    {},
                ),
            }
        )
    annotate_local_model_method_years(result_payload)
    return {
        "success": True,
        "test_type": f"{kind}_suite",
        "model_name": spec["label"],
        "result": result_payload,
    }


def serialize_event(event, simulator):
    event_data = {
        "id": event.id,
        "timestamp": event.timestamp,
        "type": type(event).__name__,
    }
    for field in EVENT_FIELDS:
        if hasattr(event, field):
            event_data[field] = getattr(event, field)

    result = getattr(event, "result", None)
    if isinstance(result, dict):
        for key in (
            "affected_operations",
            "requires_reoptimization",
            "reschedule_method",
            "optimizer",
            "reoptimization",
            "recovery_time",
            "processing_time_factor",
            "recovered_at",
            "disposal_method",
            "insert_source",
            "knowledge_decision",
        ):
            if key in result:
                event_data[key] = result[key]

    if (
        hasattr(event, "machine_id")
        and event.machine_id is not None
    ):
        try:
            event_data["stage_id"] = simulator.machines[
                int(event.machine_id)
            ].stage_id
        except (AttributeError, IndexError, TypeError):
            pass
    if (
        type(event).__name__ == "MachineRecoveryEvent"
        and getattr(event, "anomaly_started_at", None) is not None
    ):
        event_data["anomaly_duration"] = max(
            0.0,
            float(event.timestamp)
            - float(event.anomaly_started_at),
        )

    if type(event).__name__ == "OperationStartEvent":
        event_data["processing_time"] = simulator.jobs[
            event.job_id
        ].operation_times[event.operation_id][event.machine_id]
    if hasattr(event, "operation_id"):
        try:
            task = simulator.jobs[event.job_id].tasks[
                event.operation_id
            ]
            event_data["stage_id"] = task.stage_id
            event_data["stage_operation_id"] = (
                task.stage_operation_id
            )
        except (AttributeError, IndexError, TypeError):
            pass

    return event_data


def serialize_plan(planned_operations):
    return [asdict(operation) for operation in planned_operations]


def load_material_catalog(dataset_root):
    path = Path(dataset_root) / "material_master.csv"
    if not path.is_file():
        return {}
    catalog = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            material_id = row.get("material_id")
            if material_id:
                catalog[material_id] = {
                    "material_name": row.get("material_name", ""),
                    "unit": row.get("unit", ""),
                    "category": row.get("category", ""),
                }
    return catalog


def serialize_job_states(simulator):
    job_states = []
    for job in simulator.jobs:
        all_completed = all(
            task.status == "completed" for task in job.tasks
        )
        if job.is_canceled:
            status = "canceled"
        elif all_completed:
            status = "completed"
        else:
            status = "processing"

        processing_tasks = [
            task
            for task in job.tasks
            if simulator.get_scheduler_visible_task_view(task)["status"] == "processing" and task.actual_end is None
        ]
        completed_count = sum(
            task.status == "completed" for task in job.tasks
        )
        stage_ids = []
        for task in job.tasks:
            stage_id = getattr(task, "stage_id", 1)
            if stage_id not in stage_ids:
                stage_ids.append(stage_id)
        current_stage = stage_ids[-1] if stage_ids else 1
        if not all_completed and not job.is_canceled:
            unfinished_task = next(
                (
                    task
                    for task in job.tasks
                    if task.status != "completed"
                ),
                None,
            )
            if unfinished_task is not None:
                current_stage = getattr(
                    unfinished_task,
                    "stage_id",
                    1,
                )
        current_stage_tasks = [
            task
            for task in job.tasks
            if getattr(task, "stage_id", 1) == current_stage
        ]
        job_states.append(
            {
                "job_id": job.job_id,
                "status": status,
                "operation_count": job.operation_count,
                "completed_operations": completed_count,
                "current_operations": [
                    {
                        "operation_id": task.operation_id,
                        "stage_id": getattr(task, "stage_id", 1),
                        "stage_operation_id": getattr(
                            task,
                            "stage_operation_id",
                            task.operation_id,
                        ),
                        "machine_id": task.assigned_machine,
                    }
                    for task in processing_tasks
                ],
                "canceled_at": job.canceled_at,
                "completion_time": job.completion_time,
                "priority": job.priority,
                "current_stage": current_stage,
                "stage_count": len(stage_ids),
                "stage_operation_count": len(current_stage_tasks),
                "stage_completed_operations": sum(
                    task.status == "completed"
                    for task in current_stage_tasks
                ),
            }
        )
    return sorted(job_states, key=lambda item: item["job_id"])


def serialize_order_batches(simulator, job_states):
    """Serialize submitted Job batches as timestamp-named orders."""
    states_by_job_id = {
        state["job_id"]: state for state in job_states
    }
    order_batches = []
    for order_batch in getattr(simulator, "order_batches", []):
        batch_job_states = [
            states_by_job_id[job_id]
            for job_id in order_batch.job_ids
            if job_id in states_by_job_id
        ]
        status_counts = {
            status: sum(
                state["status"] == status
                for state in batch_job_states
            )
            for status in ("processing", "completed", "canceled")
        }
        if (
            batch_job_states
            and status_counts["canceled"] == len(batch_job_states)
        ):
            status = "canceled"
        elif (
            batch_job_states
            and status_counts["completed"] == len(batch_job_states)
        ):
            status = "completed"
        elif status_counts["processing"] > 0:
            status = "processing"
        else:
            status = "mixed"
        canceled_times = [
            state["canceled_at"]
            for state in batch_job_states
            if state["canceled_at"] is not None
        ]
        canceled_at = order_batch.canceled_at
        if canceled_at is None and status == "canceled" and canceled_times:
            canceled_at = max(canceled_times)
        order_batches.append(
            {
                "order_id": order_batch.order_id,
                "submitted_at": order_batch.submitted_at,
                "source": order_batch.source,
                "job_ids": list(order_batch.job_ids),
                "job_count": len(order_batch.job_ids),
                "status": status,
                "status_counts": status_counts,
                "canceled_at": canceled_at,
            }
        )
    return order_batches


def serialize_job_detail(simulator, job_id, events=None, current_time=None):
    """Return the live detail payload for one Job."""
    if isinstance(job_id, bool):
        raise ValueError("job_id must be an integer.")
    try:
        normalized_job_id = int(job_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("job_id must be an integer.") from exc
    if not 0 <= normalized_job_id < len(simulator.jobs):
        raise KeyError(f"Unknown job_id: {normalized_job_id}")

    job = next(
        (
            candidate
            for candidate in simulator.jobs
            if candidate.job_id == normalized_job_id
        ),
        None,
    )
    if job is None:
        raise KeyError(f"Unknown job_id: {normalized_job_id}")

    job_states = serialize_job_states(simulator)
    job_state = next(
        state
        for state in job_states
        if state["job_id"] == normalized_job_id
    )
    planned_by_operation = {
        operation.operation_id: operation
        for operation in simulator.planned_operations
        if operation.job_id == normalized_job_id
    }
    process_names = {
        int(process["id"]): process.get("name", "")
        for process in getattr(simulator, "process_definitions", [])
    }
    machines_by_id = {
        int(machine.machine_id): machine
        for machine in getattr(simulator, "machines", [])
    }

    operations = []
    related_machine_ids = set()
    for task in sorted(job.tasks, key=lambda item: item.operation_id):
        planned = planned_by_operation.get(task.operation_id)
        machine_id = task.assigned_machine
        if machine_id is None and planned is not None:
            machine_id = planned.machine_id
        if machine_id is not None:
            related_machine_ids.add(int(machine_id))
        for candidate_machine_id in task.eligible_machines:
            related_machine_ids.add(int(candidate_machine_id))

        machine = (
            machines_by_id.get(int(machine_id))
            if machine_id is not None
            else None
        )
        visible_task = simulator.get_scheduler_visible_task_view(task)
        visible_machine = (
            simulator.get_scheduler_visible_machine_view(machine.machine_id) if machine is not None else {}
        )
        operations.append(
            {
                "operation_id": task.operation_id,
                "stage_operation_id": getattr(
                    task,
                    "stage_operation_id",
                    task.operation_id,
                ),
                "stage_id": getattr(task, "stage_id", 1),
                "stage_name": process_names.get(
                    int(getattr(task, "stage_id", 1)),
                    "",
                ),
                "status": visible_task["status"],
                "machine_id": machine_id,
                "machine_status": (
                    visible_machine["machine_status"]
                    if machine is not None
                    else None
                ),
                "eligible_machines": list(task.eligible_machines),
                "processing_time": (
                    task.processing_time
                    if task.processing_time is not None
                    else (
                        planned.end_time - planned.start_time
                        if planned is not None
                        else None
                    )
                ),
                "processing_energy": (
                    task.processing_energy
                    if task.processing_energy is not None
                    else None
                ),
                "planned_start": (
                    task.planned_start
                    if task.planned_start is not None
                    else (
                        planned.start_time
                        if planned is not None
                        else None
                    )
                ),
                "planned_end": (
                    visible_task["planned_end"]
                    if visible_task["planned_end"] is not None
                    else (
                        planned.end_time
                        if planned is not None
                        else None
                    )
                ),
                "actual_start": task.actual_start,
                "actual_end": task.actual_end,
                "waiting_time": task.waiting_time,
                "transport_start": task.transport_start,
                "transport_end": task.transport_end,
                "transport_time": task.transport_time,
                "transport_energy": task.total_transport_energy,
                "material_consumption": dict(
                    task.material_consumption or {}
                ),
            }
        )

    current_operation = next(
        (
            operation
            for operation in operations
            if (
                operation["status"] == "processing"
                and operation["actual_end"] is None
            )
        ),
        next(
            (
                operation
                for operation in operations
                if operation["status"] not in {
                    "completed",
                    "canceled",
                }
            ),
            None,
        ),
    )
    actual_starts = [
        operation["actual_start"]
        for operation in operations
        if operation["actual_start"] is not None
    ]
    planned_ends = [
        operation["planned_end"]
        for operation in operations
        if operation["planned_end"] is not None
    ]
    now = (
        float(current_time)
        if current_time is not None
        else float(getattr(simulator, "curr_time", 0))
    )
    completed_operations = job_state["completed_operations"]
    progress_percent = (
        round(completed_operations / job.operation_count * 100, 1)
        if job.operation_count
        else 0.0
    )

    related_machines = []
    for related_machine_id in sorted(related_machine_ids):
        machine = machines_by_id.get(related_machine_id)
        if machine is None:
            continue
        visible_machine = simulator.get_scheduler_visible_machine_view(machine.machine_id)
        related_machines.append(
            {
                "machine_id": machine.machine_id,
                "stage_id": getattr(machine, "stage_id", 1),
                "status": visible_machine["machine_status"],
                "anomaly_type": visible_machine["anomaly_type"],
                "anomaly_started_at": visible_machine["anomaly_started_at"],
                "recovery_time": visible_machine["recovery_time"],
                "performance_factor": visible_machine["performance_factor"],
            }
        )

    current_order = None
    for order_batch in getattr(simulator, "order_batches", []):
        if normalized_job_id in order_batch.job_ids:
            current_order = {
                "order_id": order_batch.order_id,
                "submitted_at": order_batch.submitted_at,
                "source": order_batch.source,
                "canceled_at": order_batch.canceled_at,
                "job_ids": list(order_batch.job_ids),
            }
            break

    related_events = [
        event
        for event in (events or [])
        if event.get("job_id") == normalized_job_id
    ]
    related_events.sort(
        key=lambda event: (
            float(event.get("timestamp", 0)),
            int(event.get("id", 0)),
        ),
        reverse=True,
    )
    current_stage = job_state["current_stage"]
    current_stage_name = process_names.get(int(current_stage), "")

    return {
        "success": True,
        "current_time": now,
        "job": {
            **job_state,
            "current_stage_name": current_stage_name,
            "priority": job.priority,
            "ready_time": job.ready_time,
            "due_time": job.due_time,
            "weight": job.weight,
            "completion_time": job.completion_time,
            "canceled_at": job.canceled_at,
            "progress_percent": progress_percent,
            "remaining_operations": max(
                0,
                job.operation_count - completed_operations,
            ),
            "actual_start": min(actual_starts) if actual_starts else None,
            "scheduled_end": (
                max(planned_ends) if planned_ends else None
            ),
            "processing_energy": job.processing_energy,
            "transport_energy": job.transport_energy,
            "total_energy": job.total_energy,
            "delivery_penalty": job.delivery_penalty,
            "material_consumption": dict(
                job.material_consumption or {}
            ),
        },
        "order": current_order,
        "current_operation": current_operation,
        "operations": operations,
        "related_machines": related_machines,
        "events": related_events[:30],
        "event_count": len(related_events),
    }


class DashboardState:
    def __init__(
        self,
        display_percent=100,
        speed=5.0,
        anomaly_handling_enabled=False,
    ):
        self.lock = threading.RLock()
        self.status = "idle"
        self.generation = 0
        self.events = []
        self.plan = []
        self.current_time = 0
        self.makespan = 0
        self.speed = float(speed)
        self.horizon = 100
        self.finished_jobs = 0
        self.total_jobs = 0
        self.canceled_jobs = 0
        self.canceled_orders = []
        self.order_batches = []
        self.job_states = []
        self.machine_states = []
        self.processes = []
        self.process_plans = {}
        self.process_machine_states = {}
        self.detection_process_ids = set()
        self.material_catalog = {}
        self.objectives = {}
        self.selected_dataset = None
        self.error = None
        self.plan_revision = 0
        self.plan_structure_signature = None
        self.display_percent = float(display_percent)
        self.auto_job_submission_enabled = False
        self.auto_job_submission_triggered = False
        self.auto_job_submission_count = 0
        self.auto_job_submission_threshold = None
        self.auto_machine_anomaly_enabled = False
        self.anomaly_handling_enabled = bool(
            anomaly_handling_enabled
        )
        self.auto_machine_anomaly_count = 0
        self.next_auto_machine_anomaly_time = None
        self.last_auto_machine_anomaly = None

    def prepare(self, speed):
        with self.lock:
            self.generation += 1
            self.status = "preparing"
            self.events = []
            self.plan = []
            self.current_time = 0
            self.makespan = 0
            self.speed = speed
            self.horizon = 100
            self.finished_jobs = 0
            self.total_jobs = 0
            self.canceled_jobs = 0
            self.canceled_orders = []
            self.order_batches = []
            self.job_states = []
            self.machine_states = []
            self.processes = []
            self.process_plans = {}
            self.process_machine_states = {}
            self.objectives = {}
            self.selected_dataset = None
            self.error = None
            self.plan_revision = 0
            self.plan_structure_signature = None
            self.auto_job_submission_triggered = False
            self.auto_job_submission_count = 0
            self.auto_job_submission_threshold = None
            self.auto_machine_anomaly_count = 0
            self.next_auto_machine_anomaly_time = None
            self.last_auto_machine_anomaly = None

    def set_running(self, simulator):
        with self.lock:
            self.status = "running"
            self.speed = simulator.speed
            self.total_jobs = len(simulator.jobs)
            self.plan = serialize_plan(simulator.planned_operations)
            self.plan_revision += 1
            self._update_simulator(simulator)

    def record_event(self, event, simulator):
        event_data = serialize_event(event, simulator)
        with self.lock:
            self.events.append(event_data)
            self._update_simulator(simulator)

    def finish(self, simulator):
        with self.lock:
            self.status = "finished"
            self._update_simulator(simulator)

    def stop(self, simulator):
        with self.lock:
            self.status = "stopped"
            self._update_simulator(simulator)

    def fail(self, error):
        with self.lock:
            self.status = "failed"
            self.error = str(error)

    def set_display_percent(self, display_percent):
        display_percent = float(display_percent)
        if not 25 <= display_percent <= 300:
            raise ValueError(
                "Display percent must be between 25 and 300."
            )
        with self.lock:
            self.display_percent = display_percent

    def snapshot(self, after=0):
        with self.lock:
            if after < 0 or after > len(self.events):
                after = 0
            events = self.events[after:]
            return {
                "status": self.status,
                "generation": self.generation,
                "events": events,
                "next_event_index": after + len(events),
                "plan": self.plan,
                "plan_revision": self.plan_revision,
                "current_time": self.current_time,
                "makespan": self.makespan,
                "speed": self.speed,
                "display_percent": self.display_percent,
                "horizon": self.horizon,
                "finished_jobs": self.finished_jobs,
                "total_jobs": self.total_jobs,
                "canceled_jobs": self.canceled_jobs,
                "canceled_orders": list(self.canceled_orders),
                "order_batches": list(self.order_batches),
                "job_states": list(self.job_states),
                "machine_states": self.machine_states,
                "processes": list(self.processes),
                "process_plans": self.process_plans,
                "process_machine_states": self.process_machine_states,
                "material_catalog": self.material_catalog,
                "objectives": self.objectives,
                "selected_dataset": self.selected_dataset,
                "error": self.error,
                "auto_job_submission": {
                    "enabled": self.auto_job_submission_enabled,
                    "triggered": self.auto_job_submission_triggered,
                    "count": self.auto_job_submission_count,
                    "threshold": self.auto_job_submission_threshold,
                },
                "auto_machine_anomaly": {
                    "enabled": self.auto_machine_anomaly_enabled,
                    "interval": AUTO_MACHINE_ANOMALY_INTERVAL,
                    "count": self.auto_machine_anomaly_count,
                    "next_time": self.next_auto_machine_anomaly_time,
                    "last": self.last_auto_machine_anomaly,
                },
                "anomaly_handling": {
                    "enabled": self.anomaly_handling_enabled,
                },
            }

    def _update_simulator(self, simulator):
        self.current_time = simulator.curr_time
        self.makespan = simulator.makespan
        serialized_plan = serialize_plan(
            simulator.planned_operations
        )
        for operation in serialized_plan:
            task = simulator.jobs[operation["job_id"]].tasks[operation["operation_id"]]
            view = simulator.get_scheduler_visible_task_view(task)
            if view["planned_end"] is not None:
                operation["end_time"] = view["planned_end"]
            if view["planned_start"] is not None:
                operation["start_time"] = view["planned_start"]
        visible_machines = {
            machine.machine_id: simulator.get_scheduler_visible_machine_view(machine.machine_id)
            for machine in simulator.machines
        }
        if simulator.has_unnoticed_anomalies():
            self.makespan = max((operation["end_time"] for operation in serialized_plan), default=0)
        self.plan = serialized_plan
        structure_signature = tuple(
            (
                operation.get("job_id"),
                operation.get("operation_id"),
                operation.get("machine_id"),
                operation.get("stage_id"),
            )
            for operation in serialized_plan
        )
        if structure_signature != self.plan_structure_signature:
            self.plan_structure_signature = structure_signature
            self.plan_revision += 1
        self.finished_jobs = len(simulator.finished_queue)
        self.total_jobs = len(simulator.jobs)
        self.job_states = serialize_job_states(simulator)
        self.order_batches = serialize_order_batches(
            simulator,
            self.job_states,
        )
        self.canceled_jobs = sum(
            state["status"] == "canceled"
            for state in self.job_states
        )
        self.canceled_orders = [
            {
                "job_id": order.job_id,
                "priority": order.priority,
                "submit_time": order.submit_time,
                "canceled_at": order.canceled_at,
            }
            for order in simulator.canceled_orders
        ]
        self.horizon = max(
            100,
            int(self.current_time) + 20,
            max(
                (operation["end_time"] for operation in serialized_plan),
                default=0,
            ),
        )
        self.machine_states = [
            {
                "id": machine.machine_id,
                "status": visible_machines[machine.machine_id]["machine_status"],
                "pending": len(machine.pending_operations),
                "anomaly_type": visible_machines[machine.machine_id]["anomaly_type"],
                "anomaly_started_at": visible_machines[machine.machine_id]["anomaly_started_at"],
                "recovery_time": visible_machines[machine.machine_id]["recovery_time"],
                "performance_factor": visible_machines[machine.machine_id]["performance_factor"],
                "materials": dict(
                    getattr(machine, "materials", {}) or {}
                ),
                "stage_id": getattr(machine, "stage_id", 1),
                "local_id": getattr(
                    machine,
                    "local_machine_id",
                    machine.machine_id + 1,
                ),
            }
            for machine in simulator.machines
        ]
        process_definitions = getattr(
            simulator,
            "process_definitions",
            [],
        )
        if process_definitions:
            self.processes = []
            self.process_plans = {}
            self.process_machine_states = {}
            for process in process_definitions:
                stage_id = int(process["id"])
                machine_ids = set(
                    range(
                        int(process["machine_offset"]),
                        int(process["machine_offset"])
                        + int(process["machine_count"]),
                    )
                )
                process_job_count = sum(
                    state["current_stage"] == stage_id
                    for state in self.job_states
                    if state["status"] == "processing"
                )
                self.processes.append(
                    {
                        **process,
                        "detection_available": (
                            int(process["id"])
                            in getattr(
                                self,
                                "detection_process_ids",
                                set(),
                            )
                        ),
                        "active_job_count": process_job_count,
                    }
                )
                self.process_plans[str(stage_id)] = [
                    operation
                    for operation in self.plan
                    if int(operation.get("stage_id") or 0) == stage_id
                ]
                self.process_machine_states[str(stage_id)] = [
                    machine
                    for machine in self.machine_states
                    if machine["id"] in machine_ids
                ]
        else:
            self.processes = []
            self.process_plans = {}
            self.process_machine_states = {}
        self.objectives = dict(getattr(simulator, "objectives", {}))


class SimulationManager:
    def __init__(
        self,
        config_path,
        speed,
        display_percent=100,
        real_time_step=None,
        realtime=None,
        scheduler_factory=None,
        hls_scheduler_factory=None,
        drl_lns_solver_factory=None,
        drl_lns_config=None,
        influence_aware_executable=None,
        anomaly_handling_enabled=None,
        anomaly_disposal_mode=None,
        log_dir=None,
        kg_client=None,
        model_test_controller=None,
        management_efficiency_controller=None,
        rescheduling_methods=None,
        long_failure_reoptimization_method=None,
    ):
        self.config_path = Path(config_path).resolve()
        config = load_simulator_config(self.config_path)
        self.speed = float(speed)
        self.real_time_step = real_time_step
        self.realtime = realtime
        configured_anomaly_handling = config.get(
            "anomaly_handling",
            {},
        ).get("enabled", False)
        self.anomaly_handling_enabled = (
            configured_anomaly_handling
            if anomaly_handling_enabled is None
            else bool(anomaly_handling_enabled)
        )
        configured_anomaly_disposal_mode = str(
            config.get("anomaly_handling", {}).get(
                "disposal_mode",
                "knowledge_graph",
            )
        ).strip().lower()
        self.anomaly_disposal_mode = (
            configured_anomaly_disposal_mode
            if anomaly_disposal_mode is None
            else str(anomaly_disposal_mode).strip().lower()
        )
        self._pending_anomaly_insert_source = None
        if self.anomaly_disposal_mode not in {
            "knowledge_graph",
            "type_mapping",
        }:
            raise ValueError(
                "anomaly_disposal_mode must be one of: "
                "knowledge_graph, type_mapping."
            )
        self.long_failure_reoptimization_method = str(
            (
                config.get("anomaly_handling", {}).get(
                    "long_failure_reoptimization_method",
                    "DRL",
                )
                if long_failure_reoptimization_method is None
                else long_failure_reoptimization_method
            )
        ).strip().upper()
        rescheduling_config = config.get("rescheduling", {})
        self.rescheduling_methods = {
            field: self._configured_reoptimization_method(
                (
                    rescheduling_config.get(field, "Greedy")
                    if rescheduling_methods is None
                    else rescheduling_methods.get(
                        field,
                        rescheduling_config.get(field, "Greedy"),
                    )
                )
            )
            for field in RESCHEDULING_METHOD_FIELDS
        }
        self.management_efficiency_profile = str(
            config.get("management_efficiency", {}).get(
                "compatibility_profile",
                "feat_1c66547",
            )
        ).strip()
        if self.management_efficiency_profile != "feat_1c66547":
            raise ValueError(
                "management_efficiency.compatibility_profile must be "
                "'feat_1c66547'."
            )
        management_parallel_workers = int(
            config.get("management_efficiency", {}).get(
                "parallel_workers",
                5,
            )
        )
        if management_parallel_workers < 1:
            raise ValueError(
                "management_efficiency.parallel_workers must be "
                "a positive integer."
            )
        self.management_efficiency_runner = (
            ManagementEfficiencyRunner(self.config_path)
        )
        self._last_management_efficiency_result = None
        mgmt_cfg = config.get("management_efficiency", {})
        raw_hls_iterations = mgmt_cfg.get(
            "hls_max_iterations",
            MANAGEMENT_HLS_FIXED_ITERATIONS,
        )
        if isinstance(raw_hls_iterations, bool):
            raise ValueError(
                "management_efficiency.hls_max_iterations must be "
                "a positive integer."
            )
        try:
            self.management_hls_iterations = int(raw_hls_iterations)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "management_efficiency.hls_max_iterations must be "
                "a positive integer."
            ) from exc
        if self.management_hls_iterations < 1:
            raise ValueError(
                "management_efficiency.hls_max_iterations must be "
                "a positive integer."
            )
        self.management_miss_detection_delay = float(
            mgmt_cfg.get("miss_detection_delay", DEFAULT_MISS_DETECTION_DELAY)
        )
        raw_kpi_debounce = mgmt_cfg.get(
            "kpi_debounce_steps", DEFAULT_KPI_DEBOUNCE_STEPS
        )
        self.management_kpi_debounce_steps = {
            str(proc_id): int(
                raw_kpi_debounce.get(
                    proc_id, raw_kpi_debounce.get(str(proc_id), default_val)
                )
            )
            for proc_id, default_val in DEFAULT_KPI_DEBOUNCE_STEPS.items()
        }
        self.state = DashboardState(
            display_percent,
            speed=self.speed,
            anomaly_handling_enabled=self.anomaly_handling_enabled,
        )
        self.simulator = None
        self.selected_source = None
        self.thread = None
        self.start_lock = threading.Lock()
        self.mutation_lock = threading.RLock()
        self.scheduler_lock = threading.Lock()
        self._model_execution_locks_guard = threading.Lock()
        self._model_execution_locks = {}
        self.management_efficiency_progress_lock = threading.RLock()
        self.management_efficiency_progress = {
            "active": False,
            "started_at": None,
            "updated_at": None,
            "requested": 0,
            "completed": 0,
            "failed": 0,
            "datasets": [],
        }
        self.model_test_controller = (
            model_test_controller or ModelTestParallelController()
        )
        self.management_efficiency_controller = (
            management_efficiency_controller
            or ModelTestParallelController(
                max_workers=management_parallel_workers,
                max_parallel_limit=management_parallel_workers,
            )
        )
        self.scheduler_factory = scheduler_factory
        self.hls_scheduler_factory = hls_scheduler_factory
        self.drl_lns_solver_factory = drl_lns_solver_factory
        self.drl_lns_config = dict(config.get("drl_lns", {}))
        if drl_lns_config is not None:
            self.drl_lns_config.update(drl_lns_config)
        self.influence_aware_executable = influence_aware_executable
        self._scheduler = None
        self._hls_scheduler = None
        self._nsga2_scheduler = None
        self._drl_scheduler = None
        self._rule_schedulers = {}
        self._hcpga_scheduler = None
        self.pending_reoptimization_animation = None
        self.reoptimization_animation_timer = None
        self.reoptimization_animation_sequence = 0
        self.auto_job_submission_enabled = False
        self.auto_job_submission_triggered = False
        self.auto_job_submission_count = 0
        self.auto_machine_anomaly_enabled = False
        self.auto_machine_anomaly_count = 0
        self.next_auto_machine_anomaly_time = None
        self.last_auto_machine_anomaly = None
        self._prediction_alarm_generation = None
        self._prediction_alarm_timestamps = set()
        self._handled_fault_event_ids = set()
        self._kg_events_by_event_id = {}
        self._kg_event_records = []
        kg_config = config.get("knowledge_graph", {})
        self.kg_client = kg_client or KnowledgeGraphClient(
            base_url=kg_config.get("base_url", DEFAULT_KG_API_URL),
            enabled=kg_config.get("enabled", True),
            timeout=kg_config.get("timeout", 2.5),
        )
        detection_config = config.get("detection_data", {})
        self.use_detection_results_for_equipment_anomaly = bool(
            detection_config.get(
                "use_model_results_for_equipment_anomaly",
                True,
            )
        )
        detection_provider_options = {
            "timeout": detection_config.get("timeout", 10),
            "history_points": detection_config.get(
                "history_points",
                60,
            ),
            "poll_interval_ms": detection_config.get(
                "poll_interval_ms",
                1000,
            ),
            "prediction_interval": detection_config.get(
                "prediction_interval",
                5,
            ),
        }
        process_base_urls = detection_config.get(
            "process_base_urls",
        ) or {
            1: detection_config.get(
                "base_url",
                "http://127.0.0.1:8068",
            )
        }
        process_protocols = detection_config.get(
            "process_protocols",
            {},
        )
        self.detection_data_by_process = {
            int(process_id): MachineDetectionDataProvider(
                base_url=base_url,
                protocol=process_protocols.get(
                    str(process_id),
                    "legacy",
                ),
                **detection_provider_options,
            )
            for process_id, base_url in process_base_urls.items()
        }
        self.detection_process_ids = set(
            self.detection_data_by_process
        )
        self.detection_data = self.detection_data_by_process.get(1)
        self.state.detection_process_ids = set(
            self.detection_process_ids
        )
        self.run_logger = None
        self.dataset_root = (
            self.config_path.parent / config["paths"]["dataset_root"]
        ).resolve()
        self.state.material_catalog = load_material_catalog(
            self.dataset_root
        )
        self.log_dir = (
            Path(log_dir).resolve()
            if log_dir is not None
            else (self.config_path.parent / config["paths"]["log_dir"]).resolve()
        )
        self.management_efficiency_history_root = (
            self.log_dir / "management_efficiency"
        )
        self.model_test_history_root = self.log_dir / "model_test"
        self.model_test_reuse_latest_results = bool(
            config.get("model_test", {}).get(
                "reuse_latest_results",
                False,
            )
        )
        self.model_test_artifact_lock = threading.RLock()
        self.management_efficiency_run_record = None
        self.management_efficiency_artifact_lock = threading.RLock()
        self._management_efficiency_progress_last_write = 0.0
        default_raw_path = (
            self.config_path.parent / config["paths"]["input_file"]
        ).resolve()
        self.datasets = list_dataset_sources(
            self.dataset_root,
            default_raw_path,
        )
        if not self.datasets:
            raise RuntimeError(
                f"No raw/add dataset pairs found under {self.dataset_root}"
            )
        self.datasets_by_id = {
            dataset["id"]: dataset for dataset in self.datasets
        }
        default_source = next(
            (source for source in self.datasets if source["is_default"]),
            self.datasets[0],
        )
        self.default_dataset_id = default_source["id"]
        self.output_dir = Path(
            tempfile.mkdtemp(prefix="production_simulator_web_")
        )

    def start(self, dataset_id=None):
        with self.start_lock:
            if self.thread is not None and self.thread.is_alive():
                return False
            if self.reoptimization_animation_timer is not None:
                self.reoptimization_animation_timer.cancel()
            self.reoptimization_animation_timer = None
            self.pending_reoptimization_animation = None
            dataset_id = dataset_id or self.default_dataset_id
            source = self.datasets_by_id.get(dataset_id)
            if source is None:
                raise ValueError(f"Unknown dataset ID: {dataset_id}")
            self.selected_source = source
            self.state.prepare(self.speed)
            self._handled_fault_event_ids.clear()
            self._kg_events_by_event_id.clear()
            self._kg_event_records.clear()
            self.state.selected_dataset = {
                "id": source["id"],
                "name": source["name"],
                "label": source["label"],
            }
            self.thread = threading.Thread(
                target=self._run,
                name="simulation-runner",
                daemon=True,
            )
            self.thread.start()
            return True

    def set_speed(self, speed):
        speed = float(speed)
        if speed <= 0:
            raise ValueError("Speed must be greater than zero.")
        self.speed = speed
        if self.simulator is not None:
            self.simulator.set_speed(speed)
        with self.state.lock:
            self.state.speed = speed

    def set_display_percent(self, display_percent):
        self.state.set_display_percent(display_percent)

    def get_job_detail(self, job_id):
        """Return a consistent live snapshot for the selected Job."""
        with self.mutation_lock:
            if self.simulator is None:
                raise ValueError("Simulation has not been started.")
            snapshot = self.state.snapshot()
            return serialize_job_detail(
                self.simulator,
                job_id,
                events=snapshot["events"],
                current_time=snapshot["current_time"],
            )

    def _current_event_timestamp(self):
        return max(
            self.simulator.curr_time,
            self.simulator.clock.current_simulation_time,
            self.simulator.pending_event_timestamp
            or self.simulator.curr_time,
        )

    def detection_data_for_process(self, process_id=1):
        try:
            process_id = int(process_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("process_id must be an integer.") from exc
        if process_id == 1 and self.detection_data is not None:
            return self.detection_data
        provider = self.detection_data_by_process.get(process_id)
        if provider is None:
            raise ValueError(
                "Detection data source is not configured for "
                f"process_id={process_id}."
            )
        return provider

    def _dispatch_current_event(self, event):
        handled = self.simulator.dispatchEventImmediately(event)
        if handled is False:
            raise RuntimeError(
                f"Event {type(event).__name__} was rejected."
            )
        return event

    def _defer_resume_for_reoptimization_animation(
        self,
        reoptimization,
        wait_for_animation,
    ):
        """Keep the simulator paused until the queue movement finishes."""
        moved_operations = list(
            reoptimization.get("moved_operations", [])
        )
        if not wait_for_animation or not moved_operations:
            with self.state.lock:
                self.state.status = "running"
                self.state._update_simulator(self.simulator)
            self.simulator.resume()
            return {
                "animation_required": False,
                "animation_id": None,
                "animation_moves": [],
            }

        self.reoptimization_animation_sequence += 1
        animation_id = self.reoptimization_animation_sequence
        animation_moves = [
            {
                "task_id": operation.get("task_id"),
                "job_id": operation.get("job_id"),
                "operation_id": operation.get("operation_id"),
                "from_machine_id": operation.get("old_machine_id"),
                "from_queue_machine_id": operation.get(
                    "from_queue_machine_id",
                    operation.get("old_machine_id"),
                ),
                "from_queue_index": operation.get(
                    "from_queue_index",
                    0,
                ),
                "current_position_machine_id": operation.get(
                    "current_position_machine_id"
                ),
                "to_machine_id": operation.get("new_machine_id"),
                "to_queue_machine_id": operation.get(
                    "to_queue_machine_id",
                    operation.get("new_machine_id"),
                ),
                "to_queue_index": operation.get(
                    "to_queue_index",
                    0,
                ),
                "start_time": operation.get("start_time"),
                "transport_time": operation.get(
                    "transport_time",
                    0,
                ),
                "waiting_time": operation.get("waiting_time", 0),
            }
            for operation in moved_operations
        ]
        self.pending_reoptimization_animation = {
            "animation_id": animation_id,
            "moves": animation_moves,
        }
        with self.state.lock:
            self.state.status = "animating"
            self.state._update_simulator(self.simulator)

        timer = threading.Timer(
            REOPTIMIZATION_ANIMATION_TIMEOUT,
            self.complete_reoptimization_animation,
            args=(animation_id,),
        )
        timer.daemon = True
        self.reoptimization_animation_timer = timer
        timer.start()
        return {
            "animation_required": True,
            "animation_id": animation_id,
            "animation_moves": animation_moves,
            "animation_timeout_seconds": (
                REOPTIMIZATION_ANIMATION_TIMEOUT
            ),
        }

    def complete_reoptimization_animation(self, animation_id=None):
        """Resume simulation after the frontend finishes queue animation."""
        with self.mutation_lock:
            pending = self.pending_reoptimization_animation
            if pending is None:
                return {
                    "success": False,
                    "error": "No reoptimization animation is pending.",
                }
            if (
                animation_id is not None
                and int(animation_id) != int(pending["animation_id"])
            ):
                return {
                    "success": False,
                    "error": "Unknown reoptimization animation ID.",
                }

            if self.reoptimization_animation_timer is not None:
                self.reoptimization_animation_timer.cancel()
            self.reoptimization_animation_timer = None
            self.pending_reoptimization_animation = None
            with self.state.lock:
                if (
                    self.state.status != "animating"
                    or self.simulator.stop_event.is_set()
                ):
                    return {
                        "success": False,
                        "error": (
                            "Simulation is no longer waiting for the "
                            "reoptimization animation."
                        ),
                    }
                self.simulator.resume()
                self.state.status = "running"
                self.state._update_simulator(self.simulator)
            return {
                "success": True,
                "animation_id": pending["animation_id"],
                "resumed": True,
                "status": "running",
            }

    def set_paused(self, paused):
        if not isinstance(paused, bool):
            raise ValueError("paused must be a boolean.")
        with self.mutation_lock:
            with self.state.lock:
                if self.simulator is None:
                    raise ValueError("Simulation has not been started.")
                if paused:
                    if self.state.status == "paused":
                        return {
                            "success": True,
                            "paused": True,
                            "status": self.state.status,
                        }
                    if self.state.status != "running":
                        raise ValueError(
                            "Simulation must be running to pause."
                        )
                    self.simulator.pause()
                    self.state.status = "paused"
                else:
                    if self.state.status == "running":
                        return {
                            "success": True,
                            "paused": False,
                            "status": self.state.status,
                        }
                    if self.state.status != "paused":
                        raise ValueError(
                            "Simulation must be paused to resume."
                        )
                    self.simulator.resume()
                    self.state.status = "running"
                return {
                    "success": True,
                    "paused": self.state.status == "paused",
                    "status": self.state.status,
                }

    def stop(self):
        """Stop the active simulation and preserve its partial state."""
        with self.state.lock:
            if self.simulator is None:
                raise ValueError("Simulation has not been started.")
            if self.state.status in {"idle", "finished", "stopped"}:
                return {
                    "success": True,
                    "status": self.state.status,
                    "stopped": self.state.status == "stopped",
                }
            if self.state.status not in {
                "running",
                "paused",
                "reoptimizing",
                "animating",
            }:
                raise ValueError(
                    "Simulation must be active to stop."
                )
            if self.reoptimization_animation_timer is not None:
                self.reoptimization_animation_timer.cancel()
            self.reoptimization_animation_timer = None
            self.pending_reoptimization_animation = None
            self.state.status = "stopping"
            self.simulator.stop()

        thread = self.thread
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=5)
        with self.state.lock:
            if self.simulator is not None:
                self.state.stop(self.simulator)
            return {
                "success": True,
                "status": self.state.status,
                "stopped": True,
            }

    def _run(self):
        try:
            self.run_logger = SimulationRunLogger(self.log_dir)
            self.run_logger.start(
                {
                    "dataset": self.state.selected_dataset,
                    "dataset_raw_file": self.selected_source["raw_file"],
                    "dataset_additional_file": self.selected_source[
                        "additional_file"
                    ],
                    "dataset_delivery_cost_file": (
                        self.selected_source.get(
                            "delivery_cost_file"
                        )
                    ),
                    "config_path": str(self.config_path),
                    "speed": self.speed,
                    "real_time_step": self.real_time_step,
                    "realtime": self.realtime,
                }
            )
            self.simulator = Simulator(
                config_path=self.config_path,
                speed=self.speed,
                real_time_step=self.real_time_step,
                realtime=self.realtime,
            )
            self.simulator.log_tag = False
            self.simulator.schedule_file = str(
                self.output_dir / "web_result_schedule.csv"
            )
            self.simulator.gantt_file = str(
                self.output_dir / "web_gantt_chart.txt"
            )
            self.simulator.init(
                file_path=self.selected_source["raw_file"],
                additional_file_path=self.selected_source["additional_file"],
                process_sources=self.selected_source.get("processes"),
                process_chain=True,
            )
            self.simulator.event_lock = self.mutation_lock
            self.simulator.machine_recovery_reoptimizer = (
                self._reoptimize_after_machine_recovery
            )
            self.auto_job_submission_triggered = False
            self.auto_job_submission_count = 0
            self.state.auto_job_submission_enabled = (
                self.auto_job_submission_enabled
            )
            self.state.auto_job_submission_triggered = False
            self.state.auto_job_submission_count = 0
            self.state.auto_job_submission_threshold = (
                self._auto_job_submission_threshold()
            )
            self.auto_machine_anomaly_count = 0
            self.last_auto_machine_anomaly = None
            self.next_auto_machine_anomaly_time = (
                AUTO_MACHINE_ANOMALY_INTERVAL
                if self.auto_machine_anomaly_enabled
                else None
            )
            self.state.auto_machine_anomaly_enabled = (
                self.auto_machine_anomaly_enabled
            )
            self.state.auto_machine_anomaly_count = 0
            self.state.next_auto_machine_anomaly_time = (
                self.next_auto_machine_anomaly_time
            )
            self.state.last_auto_machine_anomaly = None

            self.state.set_running(self.simulator)
            original_handle_event = self.simulator.handleEvent

            def handle_and_publish(event):
                with self.mutation_lock:
                    handled = original_handle_event(event)
                    if handled is False:
                        return
                    for materialized_event in getattr(
                        event,
                        "materialized_events",
                        (),
                    ):
                        self.state.record_event(
                            materialized_event,
                            self.simulator,
                        )
                        self.run_logger.record_event(
                            materialized_event,
                            self.simulator,
                        )
                    self.state.record_event(event, self.simulator)
                    self.run_logger.record_event(event, self.simulator)
                    self._maybe_auto_submit_jobs()
                    self._maybe_auto_insert_machine_anomaly()

            self.simulator.handleEvent = handle_and_publish
            completed = self.simulator.run()
            self.run_logger.finish(self.simulator)
            if completed:
                self.state.finish(self.simulator)
            else:
                self.state.stop(self.simulator)
        except Exception as exc:
            traceback.print_exc()
            self.state.fail(exc)
            if self.run_logger is not None:
                self.run_logger.fail(exc)

    def _request_drl_assignments(
        self,
        num_samples=1,
        seed=0,
        excluded_machines=None,
        process_id=1,
    ):
        """Return DRL-scheduled machine assignments for unfinished work."""
        if self.selected_source is None:
            raise ValueError("No dataset has been selected.")
        process_id = int(process_id)
        process_source = next(
            (
                source
                for source in self.selected_source.get(
                    "processes",
                    [],
                )
                if int(source["id"]) == process_id
            ),
            None,
        )
        source = process_source or self.selected_source
        scheduler = self._get_scheduler()
        raw_text = Path(source["raw_file"]).read_text(encoding="utf-8")
        additional_text = load_model_additional_text(
            source["raw_file"],
            source["additional_file"],
            source.get("delivery_cost_file"),
        )
        model_result = scheduler.predict(
            {
                "raw_lines": raw_text,
                "additional_lines": additional_text,
                "instance_name": source["id"],
                "num_samples": int(num_samples),
                "seed": int(seed),
                "scheduler_visible_machines": [
                    self.simulator.get_scheduler_visible_machine_view(machine.machine_id)
                    for machine in self.simulator.machines
                ],
            }
        )
        assignments = {
            (
                row["job_id"],
                next(
                    task.operation_id
                    for task in self.simulator.jobs[
                        row["job_id"]
                    ].tasks
                    if (
                        task.stage_id == process_id
                        and task.stage_operation_id
                        == row["operation_index"]
                    )
                ),
            ): int(row["machine_id"])
            + int(source.get("machine_offset", 0))
            for row in model_result["schedule"]
        }
        assignments = self._completeUnfinishedAssignments(
            assignments,
            excluded_machines=excluded_machines,
            stage_ids={process_id},
        )
        return model_result, assignments

    def construct_schedule(
        self,
        dataset_id=None,
        method="InfluenceAwareConstruct",
        process_id=1,
    ):
        """Run one initial construction method without changing simulation."""
        source = (
            self.datasets_by_id.get(dataset_id)
            if dataset_id
            else self.selected_source
        )
        if dataset_id and source is None:
            raise ValueError(f"Unknown dataset ID: {dataset_id}")
        if source is None:
            source = self.datasets_by_id[self.default_dataset_id]

        try:
            process_id = int(process_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("process_id must be an integer.") from exc
        process = next(
            (
                item
                for item in source.get("processes", [])
                if int(item["id"]) == process_id
            ),
            None,
        )
        if process is None:
            if process_id != 1:
                raise ValueError(f"Unknown process_id: {process_id}")
            process = source

        result = run_construction(
            raw_file=process["raw_file"],
            additional_file=process["additional_file"],
            delivery_cost_file=process.get(
                "delivery_cost_file"
            ),
            dataset_root=self.dataset_root,
            process_id=process_id,
            method=method,
            executable=self.influence_aware_executable,
        )
        return {
            **result,
            "dataset_id": source["id"],
            "process_id": process_id,
            "api": {
                "method": result.get("method"),
                "dataset_id": source["id"],
                "process_id": process_id,
            },
        }

    def construction_methods(self):
        """Return the construction methods exposed by the simulator API."""
        return {
            "default_method": "InfluenceAwareConstruct",
            "methods": list(CONSTRUCTION_METHODS),
        }

    def test_construction_model(
        self,
        dataset_id=None,
        method="InfluenceAwareConstruct",
        process_id=1,
    ):
        """Run one construction method without changing the active schedule."""
        result = self.construct_schedule(
            dataset_id=dataset_id,
            method=method,
            process_id=process_id,
        )
        request = result.get("request", {})
        schedule = result.get("schedule", {})
        operations = schedule.get("operations", [])
        if operations and request.get("raw_file"):
            operations, gantt_objectives = build_transport_aware_gantt(
                operations,
                request["raw_file"],
                request["additional_file"],
                request.get("delivery_cost_file"),
            )
            schedule["operations"] = operations
            result["gantt_objectives"] = gantt_objectives
        return {
            "success": True,
            "test_type": "construction",
            "dataset_id": result["dataset_id"],
            "process_id": result["process_id"],
            "method": result["method"],
            "result": result,
        }

    def reoptimize(
        self,
        num_samples=1,
        seed=0,
        process_id=1,
        wait_for_animation=False,
    ):
        """Backward-compatible entry for MOFJSP DRL reoptimization."""
        return run_drl_reoptimization(
            self,
            num_samples=num_samples,
            seed=seed,
            process_id=process_id,
            wait_for_animation=wait_for_animation,
        )

    def hls_reoptimize(
        self,
        seed=0,
        process_id=1,
        wait_for_animation=False,
        **hls_options,
    ):
        """Backward-compatible entry for HLS reoptimization."""
        return run_hls_reoptimization(
            self,
            seed=seed,
            process_id=process_id,
            wait_for_animation=wait_for_animation,
            **hls_options,
        )

    def lns_reoptimize(
        self,
        process_id=1,
        wait_for_animation=False,
        **options,
    ):
        """Use DRL construction plus large-neighborhood search."""
        return run_lns_reoptimization(
            self,
            process_id=process_id,
            wait_for_animation=wait_for_animation,
            **options,
        )

    def drl_lns_reoptimize(self, *args, **kwargs):
        """Backward-compatible alias for :meth:`lns_reoptimize`."""
        return self.lns_reoptimize(*args, **kwargs)

    def test_lns_model(
        self,
        dataset_id=None,
        process_id=1,
        **options,
    ):
        """Run LNS inference without changing the active schedule."""
        return run_test_lns_model(
            self,
            dataset_id=dataset_id,
            process_id=process_id,
            **options,
        )

    def test_nsga_model(
        self,
        dataset_id=None,
        process_id=1,
        method="nsga2",
        **options,
    ):
        """Run NSGA-II or NSGA-III without changing the active schedule."""
        return run_test_nsga_model(
            self,
            dataset_id=dataset_id,
            process_id=process_id,
            method=method,
            **options,
        )

    def test_baseline_model(
        self,
        dataset_id=None,
        process_id=1,
        method="fifo_spt",
        **options,
    ):
        """Run FIFO+SPT or DRL baseline without changing state."""
        return run_test_baseline_model(
            self,
            dataset_id=dataset_id,
            process_id=process_id,
            method=method,
            **options,
        )

    def test_nco_model(
        self,
        dataset_id=None,
        process_id=1,
        **options,
    ):
        """Run NCO inference without changing simulation state."""
        return run_test_nco_model(
            self,
            dataset_id=dataset_id,
            process_id=process_id,
            **options,
        )

    def test_lns_suite_model(
        self,
        dataset_id=None,
        process_id=1,
        method="lns",
        **options,
    ):
        """Dispatch one LNS-family baseline by method name."""
        method = str(method or "lns").strip().lower()
        options = {
            **MODEL_TEST_LNS_METHOD_SOURCES.get(method, {}),
            **dict(options),
        }
        options.setdefault("allow_first_feasible_overrun", True)
        if method in {"nsga2", "nsga3"}:
            nsga_options = {
                key: options[key]
                for key in NSGA_CONFIG_FIELDS
                if key in options
            }
            nsga_options.update(
                {
                    "time_limit_sec": 0,
                    "max_iters": NSGA_MODEL_TEST_FIXED_ITERS,
                }
            )
            common_options = {
                key: options[key]
                for key in (
                    "solver_root",
                    "config_path",
                    "python_executable",
                    "allow_first_feasible_overrun",
                )
                if key in options
            }
            common_options["delivery_cost_dir"] = (
                MODEL_TEST_LNS_DELIVERY_COST_DIR
            )
            return self.test_nsga_model(
                dataset_id=dataset_id,
                process_id=process_id,
                method=method,
                **common_options,
                **nsga_options,
            )
        if method == "nco":
            nco_options = {
                key: options[key]
                for key in (
                    "solver_root",
                    "model_path",
                    "device",
                    "num_candidates",
                    "seed",
                    "python_executable",
                    "timeout",
                    "allow_first_feasible_overrun",
                )
                if key in options
            }
            nco_options["delivery_cost_dir"] = (
                MODEL_TEST_LNS_DELIVERY_COST_DIR
            )
            nco_options["num_candidates"] = (
                NCO_MODEL_TEST_NUM_CANDIDATES
            )
            return self.test_nco_model(
                dataset_id=dataset_id,
                process_id=process_id,
                **nco_options,
            )
        if method == "lns":
            lns_options = {
                key: options[key]
                for key in DRL_LNS_CONFIG_FIELDS
                if key in options
            }
            lns_options["max_iters"] = LNS_MODEL_TEST_FIXED_ITERS
            return self.test_lns_model(
                dataset_id=dataset_id,
                process_id=process_id,
                **lns_options,
            )
        raise ValueError(
            "method must be one of: lns, nco, "
            "nsga2, nsga3."
        )

    def construction_reoptimize(
        self,
        method="InfluenceAwareConstruct",
        process_id=1,
        wait_for_animation=False,
    ):
        """Backward-compatible entry for IAC reoptimization."""
        return run_iac_reoptimization(
            self,
            method=method,
            process_id=process_id,
            wait_for_animation=wait_for_animation,
        )

    def greedy_reoptimize(
        self,
        process_id=1,
        wait_for_animation=False,
    ):
        """Backward-compatible entry for greedy reoptimization."""
        return run_greedy_reoptimization(
            self,
            process_id=process_id,
            wait_for_animation=wait_for_animation,
        )

    def test_hls_model(
        self,
        dataset_id=None,
        seed=0,
        method="hls",
        **hls_options,
    ):
        """Run HLS model inference without changing the active schedule."""
        source = (
            self.datasets_by_id.get(dataset_id)
            if dataset_id
            else self.selected_source
        )
        if source is None:
            source = self.datasets_by_id[self.default_dataset_id]
        request = {
            "raw_lines": Path(source["raw_file"]).read_text(
                encoding="utf-8"
            ),
            "additional_lines": load_model_additional_text(
                source["raw_file"],
                source["additional_file"],
                source.get("delivery_cost_file"),
            ),
            "instance_name": source["id"],
            "seed": int(seed),
        }
        request.update(
            {
                key: hls_options[key]
                for key in HLS_OPTION_FIELDS
                if key in hls_options
            }
        )
        if method in PYTHON_MODEL_TEST_METHODS:
            model_result = self._run_python_model_test_isolated(
                method,
                request,
            )
        elif method == "hls":
            request["seed"] = HLS_MODEL_TEST_FIXED_SEED
            request["max_iter_count"] = HLS_MODEL_TEST_FIXED_ITERS
            request["deterministic_mode"] = True
            scheduler = self._get_hls_scheduler()
        elif method == "nsga2":
            scheduler = self._get_nsga2_scheduler()
        elif method in HLS_RULE_METHODS:
            scheduler = self._get_rule_scheduler(method)
        else:
            raise ValueError(
                "method must be one of: hls, nsga2, drl, "
                + ", ".join(sorted(HLS_RULE_METHODS))
            )
        if method in PYTHON_MODEL_TEST_METHODS:
            pass
        elif method == "hls":
            predictor = getattr(
                scheduler,
                "predict_deterministic",
                None,
            )
            model_result = (
                predictor(request)
                if callable(predictor)
                else scheduler.predict(request)
            )
        elif method == "nsga2":
            model_result = scheduler.predict(request)
        else:
            with self._get_model_execution_lock("hls-python-engine"):
                model_result = scheduler.predict(request)
        return {
            "success": True,
            "test_type": method,
            "dataset_id": source["id"],
            "method": method,
            "parameters": {
                "seed": int(request.get("seed", seed)),
                **{
                    key: request[key]
                    for key in HLS_OPTION_FIELDS
                    if key in request
                },
                **(
                    {"deterministic_mode": True}
                    if method == "hls"
                    else {}
                ),
            },
            "result": model_result,
        }

    @staticmethod
    def _run_python_model_test_isolated(method, request):
        timeout_seconds = max(
            900.0,
            float(request.get("total_time_seconds", 60)) * 5.0 + 300.0,
        )
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = str(
            int(request.get("seed", 0))
        )
        completed = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "model_test_worker.py"),
            ],
            input=json.dumps(
                {
                    "method": method,
                    "request": request,
                },
                ensure_ascii=False,
            ),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=str(PROJECT_ROOT),
            env=environment,
        )
        try:
            payload = json.loads(completed.stdout)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"{method} isolated worker returned invalid output: "
                f"{completed.stderr[-2000:]}"
            ) from exc
        if completed.returncode != 0 or not payload.get("success", False):
            raise RuntimeError(
                payload.get("error")
                or f"{method} isolated worker failed."
            )
        return payload

    def _run_model_test_batch_task(self, suite, task):
        method = str(task.get("method") or "").strip()
        dataset_id = task.get("dataset_id")
        options = dict(task.get("options") or {})
        if suite == "hls":
            seed = int(options.pop("seed", 0))
            return self.test_hls_model(
                dataset_id=dataset_id,
                seed=seed,
                method=method,
                **options,
            )
        if suite == "lns":
            return self.test_lns_suite_model(
                dataset_id=dataset_id,
                process_id=task.get("process_id", 1),
                method=method,
                **options,
            )
        if suite == "construction":
            return self.test_construction_model(
                dataset_id=dataset_id,
                process_id=task.get("process_id", 1),
                method=method or "InfluenceAwareConstruct",
            )
        raise ValueError("suite must be one of: hls, lns, construction.")

    @staticmethod
    def _model_test_task_key(task):
        options = task.get("options")
        seed = options.get("seed") if isinstance(options, dict) else None
        return (
            str(task.get("dataset_id")),
            str(task.get("method") or "").strip().lower(),
            int(task.get("process_id", 1)),
            str(seed if seed is not None else ""),
        )

    def _load_manifest_model_test_results(self, suite, tasks):
        """Load matching chart results from manifest-described history."""
        requested = {
            self._model_test_task_key(task)
            for task in tasks
        }
        if not requested:
            return {}
        cached = {}
        for history in self.list_model_test_histories(suite):
            try:
                payload = self.load_model_test_history(
                    history["history_id"]
                )
            except (OSError, ValueError):
                continue
            for item in payload.get("results", []):
                if not isinstance(item, dict) or not item.get("success"):
                    continue
                result = item.get("result")
                seed = (
                    result.get("seed")
                    if isinstance(result, dict)
                    else None
                )
                base_task = {
                    "dataset_id": item.get("dataset_id"),
                    "method": item.get("method"),
                    "process_id": item.get("process_id", 1),
                }
                if seed is None:
                    matching_keys = [
                        key
                        for key in requested
                        if key[:3]
                        == self._model_test_task_key(
                            {
                                **base_task,
                                "options": {},
                            }
                        )[:3]
                    ]
                else:
                    matching_keys = [
                        self._model_test_task_key(
                            {
                                **base_task,
                                "options": {"seed": seed},
                            }
                        )
                    ]
                for key in matching_keys:
                    if key not in requested:
                        continue
                    cached.setdefault(
                        key,
                        copy.deepcopy(item),
                    )
            if requested.issubset(cached):
                break
        return cached

    def _load_latest_model_test_results(self, suite, tasks):
        """Return successful results indexed by the suite's latest CSV."""
        if (
            not getattr(self, "model_test_reuse_latest_results", False)
            or not tasks
        ):
            return {}
        root = getattr(self, "model_test_history_root", None)
        if root is None:
            return {}
        latest_dir = Path(root) / "latest"
        csv_path = latest_dir / f"{suite}_latest.csv"
        requested = {
            self._model_test_task_key(task)
            for task in tasks
        }
        cached = {}
        rows = []
        if csv_path.is_file():
            with csv_path.open(
                encoding="utf-8-sig",
                newline="",
            ) as stream:
                rows = list(csv.DictReader(stream))
        for row in rows:
            success = str(row.get("success", "")).strip().lower() in {
                "1",
                "true",
                "yes",
            }
            dataset_id = str(row.get("dataset_id") or "")
            method_key = self._model_test_file_key(row.get("method"))
            try:
                task_process_id = int(row.get("process_id") or 1)
            except (TypeError, ValueError):
                task_process_id = 1
            key = (
                dataset_id,
                method_key,
                task_process_id,
                str(row.get("seed") or ""),
            )
            if not success or key not in requested:
                continue

            model_path = (
                latest_dir
                / "models"
                / f"{suite}__{method_key}__p{task_process_id}.json"
            )
            full_result = None
            if model_path.is_file():
                try:
                    document = json.loads(
                        model_path.read_text(encoding="utf-8")
                    )
                    for task_result in document.get(
                        "latest_run",
                        {},
                    ).get("results", []):
                        if task_result.get("dataset_id") == dataset_id:
                            full_result = copy.deepcopy(task_result)
                            break
                except (OSError, ValueError, AttributeError):
                    pass
            if full_result is None:
                full_result = {
                    "success": True,
                    "dataset_id": dataset_id,
                    "method": row.get("method"),
                    "process_id": task_process_id,
                    "result": {
                        "objectives": {
                            "makespan": row.get("makespan"),
                            "energy": row.get("energy"),
                            "penalty": row.get("penalty"),
                        },
                        "fifo_objectives": {
                            "makespan": row.get("fifo_makespan"),
                            "energy": row.get("fifo_energy"),
                            "penalty": row.get("fifo_penalty"),
                        },
                        "hypervolume": row.get("hypervolume"),
                        "runtime_seconds": row.get("runtime_seconds"),
                    },
                    "runs_requested": row.get("runs_requested"),
                    "runs_completed": row.get("runs_completed"),
                }
            cached[key] = full_result
        for key, result in self._load_manifest_model_test_results(
            suite,
            tasks,
        ).items():
            cached[key] = result
        return cached

    def run_model_test_batch(self, suite, tasks, process_id=1):
        suite = str(suite or "").strip().lower()
        if suite not in {"hls", "lns", "construction"}:
            raise ValueError("suite must be one of: hls, lns, construction.")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("tasks must be a non-empty list.")

        normalized_tasks = []
        for index, task in enumerate(tasks):
            if not isinstance(task, dict):
                raise ValueError(f"tasks[{index}] must be an object.")
            dataset_id = task.get("dataset_id")
            method = task.get("method")
            if not dataset_id:
                raise ValueError(
                    f"tasks[{index}].dataset_id is required."
                )
            if not method:
                raise ValueError(f"tasks[{index}].method is required.")
            options = task.get("options") or {}
            if not isinstance(options, dict):
                raise ValueError(
                    f"tasks[{index}].options must be an object."
                )
            options = dict(options)
            if suite == "hls":
                options["seed"] = HLS_MODEL_TEST_FIXED_SEED
                if self._model_test_file_key(method) == "hls":
                    options["max_iter_count"] = (
                        HLS_MODEL_TEST_FIXED_ITERS
                    )
                    options["deterministic_mode"] = True
            elif suite == "lns":
                options["seed"] = LNS_MODEL_TEST_FIXED_SEED
            normalized_tasks.append(
                {
                    "dataset_id": str(dataset_id),
                    "method": str(method),
                    "process_id": int(task.get("process_id", process_id)),
                    "options": options,
                }
            )

        cached_results = self._load_latest_model_test_results(
            suite,
            normalized_tasks,
        )
        run_tasks = [
            task for task in normalized_tasks
            if self._model_test_task_key(task) not in cached_results
        ]
        execution_tasks = run_tasks
        if suite == "lns":
            execution_tasks = _expand_lns_model_test_tasks(
                run_tasks
            )

        results, execution = self.model_test_controller.run(
            execution_tasks,
            lambda task: self._run_model_test_batch_task(
                suite,
                task,
            ),
        )
        if suite == "lns":
            results, lns_execution = _finalize_lns_batch_results(
                run_tasks,
                execution_tasks,
                results,
            )
            execution = {
                **execution,
                **lns_execution,
            }
        executed_by_key = {
            self._model_test_task_key(task): result
            for task, result in zip(run_tasks, results)
        }
        results = [
            cached_results.get(self._model_test_task_key(task))
            or executed_by_key[self._model_test_task_key(task)]
            for task in normalized_tasks
        ]
        reused_jobs = len(cached_results)
        execution["requested_jobs"] = len(normalized_tasks)
        execution["completed_jobs"] = (
            reused_jobs + int(execution.get("completed_jobs", 0))
        )
        execution["failed_jobs"] = int(execution.get("failed_jobs", 0))
        execution["reused_jobs"] = reused_jobs
        failed_jobs = int(execution.get("failed_jobs", 0))
        completed_jobs = int(execution.get("completed_jobs", 0))
        incomplete_groups = int(
            execution.get("incomplete_groups", 0)
        )
        response = {
            "success": completed_jobs > 0,
            "partial_failure": (
                completed_jobs > 0
                and (failed_jobs > 0 or incomplete_groups > 0)
            ),
            "suite": suite,
            "process_id": int(process_id),
            "requested_jobs": int(execution.get("requested_jobs", 0)),
            "completed_jobs": completed_jobs,
            "failed_jobs": failed_jobs,
            "reused_jobs": execution.get("reused_jobs", 0),
            "executed_jobs": len(run_tasks),
            "run_attempts": execution.get("run_attempts"),
            "completed_runs": execution.get("completed_runs"),
            "failed_runs": execution.get("failed_runs"),
            "incomplete_groups": incomplete_groups,
            "elapsed_seconds": execution.get("elapsed_seconds", 0.0),
            "parallel_workers": execution.get("parallel_workers"),
            "environment": {
                "cpu_count": execution.get("cpu_count"),
                "available_memory_gb": execution.get(
                    "available_memory_gb"
                ),
                "gpu_count": execution.get("gpu_count"),
                "cpu_per_run": execution.get("cpu_per_run"),
                "memory_per_run_gb": execution.get(
                    "memory_per_run_gb"
                ),
                "parallelism_source": execution.get(
                    "parallelism_source"
                ),
            },
            "results": results,
        }
        response["persistence"] = self._persist_model_test_batch(
            suite,
            normalized_tasks,
            results,
            execution,
        )
        return response

    @staticmethod
    def _model_test_file_key(value):
        normalized = re.sub(
            r"[^0-9A-Za-z._-]+",
            "_",
            str(value or "").strip(),
        ).strip("._")
        return normalized.lower() or "unknown"

    @classmethod
    def _write_model_test_suite_csv(
        cls,
        latest_dir,
        suite,
        run_id=None,
        exclude_methods=None,
    ):
        target_run_id = run_id
        excluded_method_keys = {
            cls._model_test_file_key(method)
            for method in (exclude_methods or ())
        }
        latest_dir = Path(latest_dir)
        models_dir = latest_dir / "models"
        suite_prefix = f"{cls._model_test_file_key(suite)}__"
        columns = [
            "run_id",
            "updated_at",
            "dataset_id",
            "method",
            "process_id",
            "seed",
            "success",
            "error",
            "makespan",
            "energy",
            "penalty",
            "fifo_makespan",
            "fifo_energy",
            "fifo_penalty",
            "hypervolume",
            "runtime_seconds",
            "runs_requested",
            "runs_completed",
        ]
        rows = []
        for model_path in sorted(models_dir.glob("*.json")):
            if not model_path.stem.startswith(suite_prefix):
                continue
            try:
                document = json.loads(
                    model_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            if (
                not isinstance(document, dict)
                or document.get("suite") not in {None, suite}
                or (
                    target_run_id is not None
                    and document.get("latest_run_id") != target_run_id
                )
            ):
                continue
            method = document.get("method", model_path.stem)
            if cls._model_test_file_key(method) in excluded_method_keys:
                continue
            latest_run = document.get("latest_run", {})
            tasks = latest_run.get("tasks", [])
            results = latest_run.get("results", [])
            if not isinstance(tasks, list) or not isinstance(results, list):
                continue
            current_run_id = latest_run.get("run_id")
            updated_at = (
                latest_run.get("updated_at")
                or document.get("updated_at")
            )
            for task, task_result in zip(tasks, results):
                if not isinstance(task, dict) or not isinstance(
                    task_result,
                    dict,
                ):
                    continue
                result = task_result.get("result")
                if not isinstance(result, dict):
                    result = {}
                objectives = result.get("objectives")
                if not isinstance(objectives, dict):
                    objectives = {}
                fifo = result.get("fifo_objectives")
                if not isinstance(fifo, dict):
                    fifo = {}
                rows.append(
                    {
                        "run_id": current_run_id,
                        "updated_at": updated_at,
                        "dataset_id": (
                            task_result.get("dataset_id")
                            or task.get("dataset_id")
                        ),
                        "method": method,
                        "process_id": int(
                            task_result.get("process_id")
                            or task.get("process_id", 1)
                        ),
                        "seed": (
                            (task.get("options") or {}).get("seed")
                        ),
                        "success": bool(task_result.get("success")),
                        "error": task_result.get("error"),
                        "makespan": objectives.get("makespan"),
                        "energy": objectives.get("energy"),
                        "penalty": objectives.get("penalty"),
                        "fifo_makespan": fifo.get("makespan"),
                        "fifo_energy": fifo.get("energy"),
                        "fifo_penalty": fifo.get("penalty"),
                        "hypervolume": result.get("hypervolume"),
                        "runtime_seconds": result.get("runtime_seconds"),
                        "runs_requested": task_result.get(
                            "runs_requested"
                        ),
                        "runs_completed": task_result.get(
                            "runs_completed"
                        ),
                    }
                )

        path = latest_dir / f"{suite}_latest.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _persist_model_test_batch(
        self,
        suite,
        tasks,
        results,
        execution,
    ):
        root = getattr(self, "model_test_history_root", None)
        if root is None:
            return None
        root = Path(root)
        latest_dir = root / "latest"
        models_dir = latest_dir / "models"
        index_path = latest_dir / "index.json"
        now = datetime.now(timezone.utc)
        updated_at = now.isoformat()
        run_id = now.strftime("%Y%m%dT%H%M%S_%fZ")
        execution_summary = {
            key: value
            for key, value in execution.items()
            if key != "results"
        }
        grouped = {}
        for task, task_result in zip(tasks, results):
            method = str(
                task_result.get("method")
                or task.get("method")
                or "unknown"
            ).strip()
            task_process_id = int(
                task_result.get("process_id")
                or task.get("process_id", 1)
            )
            group_key = (method, task_process_id)
            grouped.setdefault(group_key, []).append(
                {
                    "task": dict(task),
                    "result": task_result,
                }
            )

        with getattr(
            self,
            "model_test_artifact_lock",
            threading.RLock(),
        ):
            index = {"models": {}}
            if index_path.is_file():
                try:
                    loaded_index = json.loads(
                        index_path.read_text(encoding="utf-8")
                    )
                    if isinstance(loaded_index, dict):
                        index.update(loaded_index)
                        if not isinstance(index.get("models"), dict):
                            index["models"] = {}
                except (OSError, ValueError):
                    pass

            persisted_models = []
            for (method, task_process_id), entries in grouped.items():
                file_key = "__".join(
                    (
                        self._model_test_file_key(suite),
                        self._model_test_file_key(method),
                        f"p{task_process_id}",
                    )
                )
                model_path = models_dir / f"{file_key}.json"
                datasets = {}
                if model_path.is_file():
                    try:
                        previous = json.loads(
                            model_path.read_text(encoding="utf-8")
                        )
                        if isinstance(
                            previous.get("datasets"),
                            dict,
                        ):
                            datasets.update(previous["datasets"])
                    except (OSError, ValueError, AttributeError):
                        pass

                for entry in entries:
                    task_result = entry["result"]
                    dataset_id = (
                        task_result.get("dataset_id")
                        or entry["task"].get("dataset_id")
                    )
                    if not dataset_id:
                        continue
                    datasets[str(dataset_id)] = {
                        "dataset_id": str(dataset_id),
                        "method": method,
                        "suite": suite,
                        "process_id": task_process_id,
                        "updated_at": updated_at,
                        "run_id": run_id,
                        "success": bool(task_result.get("success")),
                        "error": task_result.get("error"),
                        "task": entry["task"],
                        "result": task_result,
                    }

                persisted = {
                    "suite": suite,
                    "method": method,
                    "process_id": task_process_id,
                    "updated_at": updated_at,
                    "latest_run_id": run_id,
                    "execution": execution_summary,
                    "latest_run": {
                        "run_id": run_id,
                        "updated_at": updated_at,
                        "tasks": [
                            entry["task"]
                            for entry in entries
                        ],
                        "results": [
                            entry["result"]
                            for entry in entries
                        ],
                    },
                    "datasets": datasets,
                }
                self._write_management_efficiency_json(
                    model_path,
                    persisted,
                )
                index["models"][file_key] = {
                    "suite": suite,
                    "method": method,
                    "process_id": task_process_id,
                    "updated_at": updated_at,
                    "latest_run_id": run_id,
                    "path": str(model_path),
                    "dataset_count": len(datasets),
                }
                persisted_models.append(
                    {
                        "key": file_key,
                        "path": str(model_path),
                    }
                )

            latest_csv = self._write_model_test_suite_csv(
                latest_dir,
                suite,
                run_id,
            )
            index.update(
                {
                    "updated_at": updated_at,
                    "latest_run_id": run_id,
                    "root": str(latest_dir),
                    "latest_csv": str(latest_csv),
                }
            )
            self._write_management_efficiency_json(index_path, index)
        return {
            "root": str(latest_dir),
            "index_path": str(index_path),
            "latest_csv": str(latest_csv),
            "models": persisted_models,
        }

    def _persist_model_test_single(
        self,
        suite,
        dataset_id,
        method,
        process_id,
        result,
    ):
        task = {
            "dataset_id": dataset_id,
            "method": method,
            "process_id": int(process_id),
            "options": {},
        }
        return self._persist_model_test_batch(
            suite,
            [task],
            [
                {
                    **dict(result),
                    "dataset_id": dataset_id,
                    "method": method,
                }
            ],
            {
                "requested_jobs": 1,
                "completed_jobs": 1 if result.get("success") else 0,
                "failed_jobs": 0 if result.get("success") else 1,
                "elapsed_seconds": result.get("result", {}).get(
                    "runtime_seconds",
                    0.0,
                ),
            },
        )

    def list_model_test_histories(self, suite=None):
        """List manifest-described model-test history batches."""
        root = getattr(self, "model_test_history_root", None)
        if root is None:
            return []
        root = Path(root).resolve()
        if not root.is_dir():
            return []
        requested_suite = (
            str(suite).strip().lower()
            if suite not in {None, ""}
            else None
        )
        histories = []
        for manifest_path in sorted(root.rglob("manifest.json")):
            try:
                manifest_path.resolve().relative_to(root)
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict):
                continue
            history_suite = str(
                manifest.get("suite") or ""
            ).strip().lower()
            if requested_suite and history_suite != requested_suite:
                continue
            rounds = manifest.get("rounds")
            if not isinstance(rounds, list):
                rounds = []
            histories.append(
                {
                    "history_id": str(
                        manifest.get("history_id")
                        or manifest_path.parent.name
                    ),
                    "suite": history_suite,
                    "label": str(
                        manifest.get("label")
                        or manifest_path.parent.name
                    ),
                    "created_at": manifest.get("created_at"),
                    "seed": manifest.get("seed"),
                    "budget_seconds": manifest.get(
                        "budget_seconds"
                    ),
                    "rounds": rounds,
                    "instance_count": len(
                        manifest.get("instances") or []
                    ),
                    "method_count": len(
                        manifest.get("methods") or []
                    ),
                }
            )
        histories.sort(
            key=lambda item: str(item.get("created_at") or ""),
            reverse=True,
        )
        return histories

    def load_model_test_history(self, history_id, round_number=None):
        """Load one manifest-described CSV history for dashboard charts."""
        root = getattr(self, "model_test_history_root", None)
        if root is None:
            raise FileNotFoundError("Model-test history root is not configured.")
        root = Path(root).resolve()
        selected = next(
            (
                history
                for history in self.list_model_test_histories()
                if history["history_id"] == str(history_id)
            ),
            None,
        )
        if selected is None:
            raise FileNotFoundError(
                f"Unknown model-test history: {history_id}"
            )
        manifest_path = None
        for path in sorted(root.rglob("manifest.json")):
            try:
                candidate = json.loads(
                    path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            if not isinstance(candidate, dict):
                continue
            if (
                str(
                    candidate.get(
                        "history_id",
                        path.parent.name,
                    )
                )
                == selected["history_id"]
            ):
                manifest_path = path
                manifest = candidate
                break
        if manifest_path is None:
            raise FileNotFoundError(
                f"History manifest not found: {history_id}"
            )
        results_path = (
            manifest_path.parent
            / str(manifest.get("results_csv") or "results.csv")
        ).resolve()
        try:
            results_path.relative_to(root)
        except ValueError as exc:
            raise ValueError("Invalid model-test history path.") from exc
        if not results_path.is_file():
            raise FileNotFoundError(
                f"History results CSV not found: {results_path}"
            )

        available_rounds = selected.get("rounds") or []
        selected_round = None
        if round_number not in {None, ""}:
            try:
                selected_round = int(round_number)
            except (TypeError, ValueError) as exc:
                raise ValueError("round must be an integer.") from exc
            if selected_round not in available_rounds:
                raise ValueError(
                    f"Unknown history round: {selected_round}"
                )

        with results_path.open(
            encoding="utf-8-sig",
            newline="",
        ) as stream:
            source_rows = list(csv.DictReader(stream))
        if selected_round is not None:
            source_rows = [
                row for row in source_rows
                if str(row.get("round") or "") == str(selected_round)
            ]

        grouped = {}
        for row in source_rows:
            instance_id = (
                row.get("instance")
                or row.get("dataset_id")
                or ""
            )
            method = row.get("method") or ""
            if not instance_id or not method:
                continue
            grouped.setdefault(
                (str(instance_id), str(method)),
                [],
            ).append(row)

        results = []
        for (instance_id, method), rows in sorted(grouped.items()):
            row = rows[0]
            makespan = None
            energy = None
            penalty = None
            hypervolume = None
            runtime_seconds = None
            seed = None
            for key, target in (
                ("makespan", "makespan"),
                ("energy", "energy"),
                ("penalty", "penalty"),
                ("hypervolume", "hypervolume"),
            ):
                try:
                    value = float(row.get(key))
                except (TypeError, ValueError):
                    value = None
                if target == "makespan":
                    makespan = value
                elif target == "energy":
                    energy = value
                elif target == "penalty":
                    penalty = value
                else:
                    hypervolume = value
            try:
                runtime_seconds = float(row.get("runtime_seconds"))
            except (TypeError, ValueError):
                pass
            try:
                seed = int(row.get("seed"))
            except (TypeError, ValueError):
                pass
            success = str(row.get("success", "")).strip().lower() in {
                "1",
                "true",
                "yes",
            }
            makespan_values = {
                value
                for value in (item.get("makespan") for item in rows)
                if value not in {None, ""}
            }
            schedule_hashes = {
                value
                for value in (item.get("schedule_hash") for item in rows)
                if value not in {None, ""}
            }
            result = {
                "method": method,
                "instance_name": instance_id,
                "seed": seed,
                "objectives": {
                    key: value
                    for key, value in (
                        ("makespan", makespan),
                        ("energy", energy),
                        ("penalty", penalty),
                    )
                    if value is not None
                },
                "hypervolume": hypervolume,
                "runtime_seconds": runtime_seconds,
                "schedule": [],
                "history_schedule_hash": row.get("schedule_hash"),
                "history_runs": len(rows),
                "history_makespan_consistent": (
                    len(makespan_values) <= 1
                ),
                "history_schedule_consistent": (
                    len(schedule_hashes) <= 1
                ),
            }
            results.append(
                {
                    "success": success,
                    "dataset_id": instance_id,
                    "method": method,
                    "history_round": selected_round,
                    "result": result,
                    "error": row.get("error") or None,
                }
            )

        completed_jobs = sum(item["success"] for item in results)
        label = selected["label"]
        if selected_round is not None:
            label += f" · 第 {selected_round} 轮"
        elif available_rounds:
            label += " · 多轮代表结果"
        return {
            "success": bool(results),
            "suite": selected["suite"],
            "history": selected,
            "label": label,
            "round": selected_round,
            "results": results,
            "execution": {
                "requested_jobs": len(results),
                "completed_jobs": completed_jobs,
                "failed_jobs": len(results) - completed_jobs,
                "elapsed_seconds": round(
                    sum(
                        item["result"].get("runtime_seconds") or 0
                        for item in results
                    ),
                    3,
                ),
            },
        }

    @staticmethod
    def _write_management_efficiency_json(path, payload):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(
            f".{path.name}.{threading.get_ident()}.tmp"
        )
        temporary.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def _start_management_efficiency_run(self, request, dataset_ids):
        root = getattr(
            self,
            "management_efficiency_history_root",
            None,
        )
        if root is None:
            return None
        run_id = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )
        run_dir = Path(root) / "runs" / run_id
        latest_dir = Path(root) / "latest"
        metadata = {
            "run_id": run_id,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "dataset_ids": list(dataset_ids),
            "requested_datasets": len(dataset_ids),
            "archive_dir": str(run_dir),
            "latest_dir": str(latest_dir),
        }
        record = {
            **metadata,
            "run_dir": run_dir,
            "latest_dir": latest_dir,
            "request": dict(request),
        }
        self.management_efficiency_run_record = record
        self._management_efficiency_progress_last_write = 0.0
        self._write_management_efficiency_json(
            run_dir / "request.json",
            request,
        )
        self._write_management_efficiency_json(
            run_dir / "run.json",
            metadata,
        )
        self._write_management_efficiency_json(
            latest_dir / "request.json",
            request,
        )
        self._write_management_efficiency_json(
            latest_dir / "run.json",
            metadata,
        )
        return record

    def _persist_management_efficiency_progress(self, force=False):
        record = getattr(
            self,
            "management_efficiency_run_record",
            None,
        )
        if record is None:
            return
        now = time.monotonic()
        if (
            not force
            and now - self._management_efficiency_progress_last_write < 1.0
        ):
            return
        progress = self.management_efficiency_progress_snapshot()
        self._management_efficiency_progress_last_write = now
        with getattr(
            self,
            "management_efficiency_artifact_lock",
            threading.RLock(),
        ):
            self._write_management_efficiency_json(
                record["run_dir"] / "progress.json",
                progress,
            )
            self._write_management_efficiency_json(
                record["latest_dir"] / "progress.json",
                progress,
            )

    def _finish_management_efficiency_run(
        self,
        result=None,
        error=None,
    ):
        record = getattr(
            self,
            "management_efficiency_run_record",
            None,
        )
        if record is None:
            return None
        progress = self.management_efficiency_progress_snapshot()
        finished_at = datetime.now(timezone.utc).isoformat()
        succeeded = error is None
        metadata = {
            "run_id": record["run_id"],
            "status": "completed" if succeeded else "failed",
            "started_at": record["started_at"],
            "finished_at": finished_at,
            "dataset_ids": list(record["dataset_ids"]),
            "requested_datasets": record["requested_datasets"],
            "completed_datasets": progress.get("completed", 0),
            "failed_datasets": progress.get("failed", 0),
            "archive_dir": str(record["run_dir"]),
            "latest_dir": str(record["latest_dir"]),
            "error": error,
        }
        status = {
            **metadata,
            "progress": progress,
        }
        artifact = {
            "archive_dir": str(record["run_dir"]),
            "latest_dir": str(record["latest_dir"]),
            "run_id": record["run_id"],
        }
        with getattr(
            self,
            "management_efficiency_artifact_lock",
            threading.RLock(),
        ):
            self._write_management_efficiency_json(
                record["run_dir"] / "progress.json",
                progress,
            )
            self._write_management_efficiency_json(
                record["run_dir"] / "run.json",
                metadata,
            )
            self._write_management_efficiency_json(
                record["latest_dir"] / "progress.json",
                progress,
            )
            self._write_management_efficiency_json(
                record["latest_dir"] / "run.json",
                metadata,
            )
            self._write_management_efficiency_json(
                record["latest_dir"] / "status.json",
                status,
            )
            if result is not None:
                persisted_result = {
                    **result,
                    "artifact": artifact,
                }
                self._write_management_efficiency_json(
                    record["run_dir"] / "result.json",
                    persisted_result,
                )
                self._write_management_efficiency_json(
                    record["latest_dir"] / "result.json",
                    persisted_result,
                )
                summary = self._management_efficiency_run_summary(
                    persisted_result,
                    progress,
                    metadata,
                )
                self._write_management_efficiency_json(
                    record["run_dir"] / "summary.json",
                    summary,
                )
                self._write_management_efficiency_json(
                    record["latest_dir"] / "summary.json",
                    summary,
                )
        self.management_efficiency_run_record = None
        return artifact

    @staticmethod
    def _management_efficiency_run_summary(
        result,
        progress,
        metadata,
    ):
        dataset_summaries = []
        for item in result.get("results", []):
            manual = item.get("manual") or {}
            closed = item.get("closed_loop") or {}
            dataset_summaries.append(
                {
                    "dataset_id": item.get("dataset_id"),
                    "success": item.get("success"),
                    "error": item.get("error"),
                    "anomaly_horizon": item.get("anomaly_horizon"),
                    "baseline": item.get("baseline"),
                    "manual_objectives": {
                        key: manual.get(key)
                        for key in (
                            "makespan",
                            "energy",
                            "penalty",
                        )
                    },
                    "closed_loop_objectives": {
                        key: closed.get(key)
                        for key in (
                            "makespan",
                            "energy",
                            "penalty",
                        )
                    },
                    "comparison": item.get("comparison"),
                    "manual_reoptimization_count": manual.get(
                        "reoptimization_count"
                    ),
                    "closed_loop_reoptimization_count": closed.get(
                        "reoptimization_count"
                    ),
                    "manual_runtime_seconds": manual.get(
                        "runtime_seconds"
                    ),
                    "closed_loop_runtime_seconds": closed.get(
                        "runtime_seconds"
                    ),
                    "anomaly_cache_summary": item.get(
                        "anomaly_cache_summary"
                    ),
                }
            )
        return {
            **metadata,
            "test_mode": result.get("test_mode"),
            "comparison": result.get("comparison"),
            "manual": result.get("manual"),
            "closed_loop": result.get("closed_loop"),
            "baseline": result.get("baseline"),
            "dataset_count": result.get("dataset_count"),
            "parallel_workers": result.get("parallel_workers"),
            "elapsed_seconds": result.get("elapsed_seconds"),
            "progress": progress,
            "datasets": dataset_summaries,
        }

    def _initialize_management_efficiency_progress(self, dataset_ids):
        now = time.time()
        with self.management_efficiency_progress_lock:
            if self.management_efficiency_progress.get("active"):
                raise ValueError(
                    "A management efficiency comparison is already running."
                )
            self.management_efficiency_progress = {
                "active": True,
                "started_at": now,
                "updated_at": now,
                "requested": len(dataset_ids),
                "completed": 0,
                "failed": 0,
                "datasets": [
                    {
                        "dataset_id": dataset_id,
                        "status": "queued",
                        "stage": "等待运行",
                        "progress": 0.0,
                        "current_time": None,
                        "horizon": None,
                        "current_mode": None,
                        "mode_progress": {},
                        "error": None,
                    }
                    for dataset_id in dataset_ids
                ],
            }

    def _update_management_efficiency_progress(
        self,
        dataset_id,
        **updates,
    ):
        now = time.time()
        status = updates.get("status")
        with self.management_efficiency_progress_lock:
            progress = self.management_efficiency_progress
            item = next(
                (
                    entry
                    for entry in progress.get("datasets", [])
                    if entry["dataset_id"] == dataset_id
                ),
                None,
            )
            if item is None:
                return
            mode = updates.pop("mode", None)
            job_state_counts = updates.pop("job_state_counts", None)
            item.update(updates)
            if "progress" in updates:
                item["progress"] = round(
                    max(0.0, min(100.0, float(updates["progress"]))),
                    1,
                )
            if mode:
                item["current_mode"] = mode
                mode_state = item["mode_progress"].setdefault(
                    mode,
                    {},
                )
                mode_state.update(
                    {
                        "stage": updates.get("stage"),
                        "progress": item.get("progress", 0.0),
                        "current_time": item.get("current_time"),
                        "horizon": item.get("horizon"),
                    }
                )
                if job_state_counts is not None:
                    mode_state["job_state_counts"] = {
                        **job_state_counts,
                        "process_jobs": [
                            dict(process)
                            for process in job_state_counts.get(
                                "process_jobs",
                                [],
                            )
                        ],
                    }
            progress["completed"] = sum(
                entry["status"] == "completed"
                for entry in progress["datasets"]
            )
            progress["failed"] = sum(
                entry["status"] == "failed"
                for entry in progress["datasets"]
            )
            progress["updated_at"] = now
        self._persist_management_efficiency_progress(
            force=status in {"completed", "failed"},
        )

    def management_efficiency_progress_snapshot(self):
        with self.management_efficiency_progress_lock:
            snapshot = {
                **self.management_efficiency_progress,
                "datasets": [
                    dict(item)
                    for item in self.management_efficiency_progress.get(
                        "datasets",
                        [],
                    )
                ],
            }
        requested = int(snapshot.get("requested", 0))
        completed = int(snapshot.get("completed", 0))
        failed = int(snapshot.get("failed", 0))
        snapshot["finished"] = completed + failed
        snapshot["overall_progress"] = round(
            (
                sum(
                    float(item.get("progress", 0.0))
                    for item in snapshot["datasets"]
                )
                / requested
            )
            if requested
            else 0.0,
            1,
        )
        return snapshot

    def management_efficiency_config(self):
        """Return the comparison scenario schema for the dashboard."""
        available_ids = [
            dataset["id"]
            for dataset in self.datasets
            if dataset["id"] in DEFAULT_BRANDIMARTE_INSTANCES
        ]
        config = default_comparison_config()
        if hasattr(self, "management_hls_iterations"):
            config["method_options"]["HLS"]["max_iter_count"] = int(
                self.management_hls_iterations
            )
        if hasattr(self, "management_miss_detection_delay"):
            config["miss_detection_delay"] = float(
                self.management_miss_detection_delay
            )
            config["scenario"]["equipment_anomaly"]["miss_detection_delay"] = float(
                self.management_miss_detection_delay
            )
        if hasattr(self, "management_kpi_debounce_steps"):
            config["kpi_debounce_steps"] = dict(self.management_kpi_debounce_steps)
            config["scenario"]["equipment_anomaly"]["kpi_debounce_steps"] = dict(
                self.management_kpi_debounce_steps
            )
        if available_ids:
            config["dataset_id"] = available_ids[0]
            config["dataset_ids"] = available_ids
        return config

    def export_management_efficiency_ledger(self, export_format="json"):
        """Export frozen KPI evidence as JSON, or the flat internal ledger as CSV."""
        fmt = str(export_format or "json").strip().lower()
        if fmt not in {"json", "csv"}:
            raise ValueError("format must be 'json' or 'csv'.")
        result = getattr(self, "_last_management_efficiency_result", None) or {}
        records = list(result.get("anomaly_ledger") or [])
        if fmt == "csv":
            return (
                "text/csv; charset=utf-8",
                "anomaly_ledger.csv",
                serialize_records_csv(records),
            )
        config_snapshot = copy.deepcopy(result.get("config_snapshot") or {})
        raw_results = copy.deepcopy(result.get("results") or [])
        for item in raw_results:
            for key in ("response_time_reduction_target", "efficiency_improvement_target"):
                if key in config_snapshot:
                    item[key] = config_snapshot[key]
            if result.get("invalid_numeric_fields"):
                item["invalid_numeric_fields"] = list(result["invalid_numeric_fields"])
        expected_ids = config_snapshot.get("dataset_ids") or result.get("dataset_ids") or None
        expected_count = result.get("requested_datasets", result.get("expected_dataset_count"))
        evaluated = aggregate_comparison_results(
            raw_results,
            expected_dataset_count=expected_count,
            expected_dataset_ids=expected_ids,
            comparison_config=config_snapshot,
        )
        dual_metrics = evaluated["dual_metrics"]
        pairs = [
            {
                "dataset_id": item.get("dataset_id"),
                "execution_success": _is_valid_completed_comparison(item),
                "manual": copy.deepcopy(item.get("manual") or {}),
                "closed_loop": copy.deepcopy(item.get("closed_loop") or {}),
                "eval_track_summary": copy.deepcopy(item.get("eval_track_summary") or {}),
            }
            for item in raw_results
        ]
        evidence = {
            "schema_version": "dual_metric_evidence_v1",
            "config_snapshot": config_snapshot,
            "kpi_thresholds": {
                "targets": copy.deepcopy(dual_metrics["targets"]),
                "per_dataset": copy.deepcopy(result.get("kpi_thresholds") or {}),
            },
            "version_information": {
                "evaluator_version": "dual_metric_macro_v1",
                "compatibility_profile": config_snapshot.get("compatibility_profile"),
                "per_dataset": [
                    {
                        "dataset_id": item.get("dataset_id"),
                        "eval_track_summary": copy.deepcopy(item.get("eval_track_summary") or {}),
                        "kpi_thresholds": copy.deepcopy(item.get("kpi_thresholds") or {}),
                    }
                    for item in raw_results
                ],
            },
            "raw_pairs": pairs,
            "dual_metrics": dual_metrics,
            "anomaly_ledger": records,
        }
        return (
            "application/json; charset=utf-8",
            "management_efficiency_evidence.json",
            json.dumps(
                assert_finite_values(evidence, "management_efficiency_evidence"),
                ensure_ascii=False, indent=2, allow_nan=False,
            ),
        )

    def run_management_efficiency_comparison(self, request):
        """Run manual and closed-loop management scenarios in isolation."""
        if not isinstance(request, dict):
            raise ValueError("comparison request must be an object.")
        request = {
            **dict(request),
            "test_mode": "event_driven",
            "closed_loop": {
                "initial_scheduling_method": "HLS",
                "order_anomaly_method": "HLS",
                "equipment_anomaly_method": "HLS",
            },
        }
        dataset_ids = request.get("dataset_ids")
        if dataset_ids is None:
            default_dataset_ids = [
                dataset_id
                for dataset_id in DEFAULT_BRANDIMARTE_INSTANCES
                if dataset_id in self.datasets_by_id
            ]
            dataset_ids = default_dataset_ids or [
                request.get("dataset_id") or self.default_dataset_id
            ]
        if not isinstance(dataset_ids, list) or not dataset_ids:
            raise ValueError("dataset_ids must be a non-empty list.")
        normalized_dataset_ids = []
        for dataset_id in dataset_ids:
            normalized_id = str(dataset_id)
            if normalized_id not in self.datasets_by_id:
                raise ValueError(f"Unknown dataset_id: {normalized_id}")
            if normalized_id not in normalized_dataset_ids:
                normalized_dataset_ids.append(normalized_id)

        self._initialize_management_efficiency_progress(
            normalized_dataset_ids
        )
        persisted_request = {
            **dict(request),
            "dataset_ids": list(normalized_dataset_ids),
        }
        config_snapshot = copy.deepcopy(
            validate_comparison_config(
                persisted_request,
                hls_iterations=getattr(
                    self,
                    "management_hls_iterations",
                    MANAGEMENT_HLS_FIXED_ITERATIONS,
                ),
            )
        )
        self._start_management_efficiency_run(
            persisted_request,
            normalized_dataset_ids,
        )
        tasks = [
            {
                **dict(request),
                "dataset_id": dataset_id,
                "dataset_ids": [dataset_id],
            }
            for dataset_id in normalized_dataset_ids
        ]
        def run_instance(task):
            dataset_id = task["dataset_id"]
            self._update_management_efficiency_progress(
                dataset_id,
                status="running",
                stage="准备运行",
                progress=0.0,
                error=None,
            )

            def report_progress(update):
                self._update_management_efficiency_progress(
                    dataset_id,
                    **update,
                )

            try:
                result = self.management_efficiency_runner.run(
                    task,
                    progress_callback=report_progress,
                )
                if not isinstance(result, dict):
                    raise TypeError("comparison runner returned a non-object result")
            except Exception as exc:
                self._update_management_efficiency_progress(
                    dataset_id,
                    status="failed",
                    stage="运行失败",
                    progress=100.0,
                    error=str(exc),
                )
                raise
            if _is_valid_completed_comparison(result):
                self._update_management_efficiency_progress(
                    dataset_id,
                    status="completed",
                    stage="已完成",
                    progress=100.0,
                    error=None,
                )
            else:
                result["success"] = False
                diagnostics = []
                for mode in ("manual", "closed_loop"):
                    mode_result = result.get(mode)
                    if not isinstance(mode_result, dict) or not mode_result:
                        diagnostics.append(f"{mode}: missing or invalid mode result")
                        continue
                    diagnostics.append(
                        f"{mode}: completed={mode_result.get('completed')}, "
                        f"termination_reason={mode_result.get('termination_reason')}, "
                        f"incomplete_count={mode_result.get('incomplete_count')}"
                    )
                result["error"] = result.get("error") or (
                    "Incomplete comparison: " + "; ".join(diagnostics)
                )
                self._update_management_efficiency_progress(
                    dataset_id,
                    status="failed",
                    stage="运行失败",
                    progress=100.0,
                    error=result["error"],
                )
            return result

        try:
            management_controller = getattr(
                self,
                "management_efficiency_controller",
                self.model_test_controller,
            )
            results, execution = management_controller.run(
                tasks,
                run_instance,
            )
        except Exception as exc:
            with self.management_efficiency_progress_lock:
                self.management_efficiency_progress["active"] = False
                self.management_efficiency_progress["updated_at"] = (
                    time.time()
                )
            self._finish_management_efficiency_run(
                error=str(exc),
            )
            raise
        with self.management_efficiency_progress_lock:
            self.management_efficiency_progress["active"] = False
            self.management_efficiency_progress["updated_at"] = time.time()
        aggregate = aggregate_comparison_results(
            results,
            expected_dataset_count=len(normalized_dataset_ids),
            expected_dataset_ids=normalized_dataset_ids,
            comparison_config=config_snapshot,
        )
        completed = sum(
            _is_valid_completed_comparison(result)
            for result in results
        )
        failed = len(normalized_dataset_ids) - completed
        response = {
            **aggregate,
            "success": completed > 0 and bool(aggregate.get("success")),
            "partial_failure": completed > 0 and failed > 0,
            "dataset_ids": normalized_dataset_ids,
            "requested_datasets": len(normalized_dataset_ids),
            "completed_datasets": completed,
            "failed_datasets": failed,
            "config_snapshot": config_snapshot,
            "kpi_thresholds": {
                result.get("dataset_id"): copy.deepcopy(result.get("kpi_thresholds") or {})
                for result in results
            },
            "elapsed_seconds": execution.get("elapsed_seconds", 0.0),
            "parallel_workers": execution.get("parallel_workers"),
            "progress": self.management_efficiency_progress_snapshot(),
            "environment": {
                "cpu_count": execution.get("cpu_count"),
                "available_memory_gb": execution.get(
                    "available_memory_gb"
                ),
                "gpu_count": execution.get("gpu_count"),
                "cpu_per_run": execution.get("cpu_per_run"),
                "memory_per_run_gb": execution.get(
                    "memory_per_run_gb"
                ),
                "parallelism_source": execution.get(
                    "parallelism_source"
                ),
            },
            "results": results,
        }
        invalid_fields = []
        response = sanitize_non_finite_values(response, invalid_fields)
        if invalid_fields:
            response["invalid_numeric_fields"] = invalid_fields
            response["status"] = response["dual_metrics"]["status"] = "pending_review"
            response["target_met"] = response["overall_target_met"] = False
            for key in ("target_met", "overall_target_met", "efficiency_target_met",
                        "response_metric_1_target_met"):
                response["dual_metrics"][key] = False
            if response.get("comparison"):
                response["comparison"]["makespan_target_met"] = False
        assert_finite_values(response, "management_efficiency_response")
        artifact = self._finish_management_efficiency_run(
            result=response,
            error=(
                None
                if completed > 0
                else "No management efficiency dataset completed."
            ),
        )
        self._last_management_efficiency_result = response
        response["artifact"] = artifact
        return response

    def test_local_inference_model(
        self,
        kind,
        case_id,
        mode="control",
        impact=None,
    ):
        """Run a packaged motor or screw local-inference model."""
        return run_local_inference_case(
            kind,
            case_id,
            mode=mode,
            impact=impact,
        )

    def test_motor_model(self, case_id, mode="control", impact=None):
        return self.test_local_inference_model(
            "motor",
            case_id,
            mode=mode,
            impact=impact,
        )

    def test_screw_model(self, case_id, mode="control", impact=None):
        return self.test_local_inference_model(
            "screw",
            case_id,
            mode=mode,
            impact=impact,
        )

    def test_local_inference_suite(self, kind):
        """Run the packaged full test set for one local model."""
        return run_local_inference_suite(kind)

    def test_anomaly_model(
        self,
        process_id=1,
        t=85,
        machine_count=None,
        machine_id=None,
    ):
        """Run anomaly prediction without injecting an anomaly event."""
        source = self.selected_source or self.datasets_by_id[
            self.default_dataset_id
        ]
        process_id = int(process_id)
        process_definition = next(
            (
                process
                for process in source.get("processes", [])
                if int(process["id"]) == process_id
            ),
            None,
        )
        if process_definition is None:
            if process_id != 1:
                raise ValueError(f"Unknown process_id: {process_id}")
            process_machine_count = int(
                source.get("processes", [{}])[0].get(
                    "machine_count",
                    source.get("processes", [{}])[0].get(
                        "num_machines",
                        source.get("num_machines", 1),
                    ),
                )
            )
        else:
            process_machine_count = int(
                process_definition.get(
                    "machine_count",
                    process_definition.get("num_machines", 1),
                )
            )
        count = (
            process_machine_count
            if machine_count is None
            else int(machine_count)
        )
        if count < 1:
            raise ValueError("machine_count must be positive.")
        provider = self.detection_data_for_process(process_id)
        if machine_id is not None:
            machine_id = int(machine_id)
            if not 0 <= machine_id < count:
                raise ValueError(
                    f"machine_id must be between 0 and {count - 1}."
                )
            if provider.protocol != "legacy":
                raise ValueError(
                    "Detailed model input visualisation is only available "
                    "for the stamping MetroPT detection model."
                )
            return self._test_legacy_anomaly_model(
                source,
                provider,
                process_id,
                count,
                machine_id,
                int(t),
            )
        prediction = provider.predict(
            int(t),
            machine_count=count,
        )
        return {
            "success": True,
            "test_type": "anomaly",
            "dataset_id": source["id"],
            "process_id": process_id,
            "machine_count": count,
            "result": prediction,
        }

    def _test_legacy_anomaly_model(
        self,
        source,
        provider,
        process_id,
        machine_count,
        machine_id,
        t,
    ):
        """Collect one complete model-test bundle for the MetroPT model."""
        metadata = provider.meta()
        prediction = provider.predict_one(machine_id, t)
        horizon = int(prediction.get("prediction_horizon", 20))
        evidence_errors = {}

        def capture(name, loader):
            try:
                return loader()
            except Exception as exc:
                evidence_errors[name] = str(exc)
                return None

        window = capture(
            "window",
            lambda: provider.window(machine_id, t),
        )
        truth = capture(
            "truth",
            lambda: provider.truth(machine_id, t),
        )
        future = capture(
            "future",
            lambda: provider.stream(
                machine_id,
                from_t=t,
                count=horizon,
            ),
        )
        event_payload = capture(
            "events",
            lambda: provider.events(machine_id),
        )

        frames = (future or {}).get("frames", [])
        future_frames = frames[1:] if len(frames) > 1 else frames
        future_fault_count = sum(
            1
            for frame in future_frames
            if int(frame.get("label", 0)) == 1
        )
        future_fault_ratio = (
            future_fault_count / len(future_frames)
            if future_frames
            else 0.0
        )
        events = (event_payload or {}).get("events", [])
        effective_t = int(
            prediction.get("t_effective", t)
        )
        current_event = next(
            (
                event
                for event in events
                if int(event.get("start", 0)) <= effective_t
                <= int(event.get("end", -1))
            ),
            None,
        )
        next_event = next(
            (
                event
                for event in events
                if int(event.get("start", 0)) > effective_t
            ),
            None,
        )
        threshold = float(
            prediction.get(
                "threshold",
                metadata.get("ml", {}).get("threshold", 0),
            )
        )
        probability = float(prediction.get("probability", 0))
        contract = metadata.get("contract", {})
        model_payload = prediction.get("model") or {}
        result = {
            **prediction,
            "machine_count": machine_count,
            "predictions": [prediction],
            "input_parameters": {
                "machine_id": machine_id,
                "t": t,
                "t_effective": effective_t,
                "T": int(
                    (window or {}).get("T", 0)
                    or next(
                        (
                            item.get("T", 0)
                            for item in provider.machines().get(
                                "machines",
                                [],
                            )
                            if int(item.get("machine_id", -1))
                            == machine_id
                        ),
                        0,
                    )
                ),
                "machine_count": machine_count,
                "window_size": int(
                    contract.get("window_size", 0) or 0
                ),
                "prediction_horizon": horizon,
                "decision_threshold": threshold,
            },
            "model": {
                "name": (
                    metadata.get("ml", {}).get("model_name")
                    or "MetroPT CNN-LSTM"
                ),
                "artifact": "metropt_model.pth",
                "protocol": provider.protocol,
                "loaded": bool(model_payload.get("loaded", False)),
                "device": model_payload.get("device"),
                "error": model_payload.get("error"),
                "contract": contract,
                "threshold": threshold,
            },
            "window": window,
            "truth": truth,
            "future": future,
            "events": event_payload,
            "summary": {
                "probability": probability,
                "threshold": threshold,
                "threshold_margin": probability - threshold,
                "is_alarm": bool(prediction.get("is_alarm", False)),
                "truth_label": (
                    int(truth.get("label", 0)) if truth else None
                ),
                "warn": (
                    int(truth.get("warn", 0)) if truth else None
                ),
                "next_fault_t": (
                    truth.get("next_anomaly_t") if truth else None
                ),
                "current_event": current_event,
                "next_event": next_event,
                "next_event_delta": (
                    int(next_event["start"]) - effective_t
                    if next_event
                    else None
                ),
                "event_count": len(events),
                "future_fault_count": future_fault_count,
                "future_point_count": len(future_frames),
                "future_fault_ratio": future_fault_ratio,
            },
            "evidence_errors": evidence_errors,
        }
        return {
            "success": True,
            "test_type": "anomaly",
            "dataset_id": source["id"],
            "process_id": process_id,
            "machine_count": machine_count,
            "machine_id": machine_id,
            "result": result,
        }

    def reoptimize_command(
        self,
        method,
        config=None,
        process_id=1,
        wait_for_animation=False,
    ):
        """Dispatch a Greedy, DRL, or HLS reoptimization command."""
        normalized_method = self._normalize_reoptimization_method(method)
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError("config must be a JSON object.")

        allowed_fields = REOPTIMIZATION_COMMAND_CONFIG_FIELDS[
            normalized_method
        ]
        unknown_fields = sorted(set(config) - allowed_fields)
        if unknown_fields:
            raise ValueError(
                f"Unsupported {normalized_method.upper()} config fields: "
                + ", ".join(unknown_fields)
            )

        normalized_config = dict(config)
        if normalized_method == "hls":
            result = run_hls_reoptimization(
                self,
                process_id=process_id,
                wait_for_animation=wait_for_animation,
                **normalized_config,
            )
        elif normalized_method == "drl_lns":
            result = run_lns_reoptimization(
                self,
                process_id=process_id,
                wait_for_animation=wait_for_animation,
                **normalized_config,
            )
        elif normalized_method == "drl":
            result = run_drl_reoptimization(
                self,
                process_id=process_id,
                wait_for_animation=wait_for_animation,
                **normalized_config,
            )
        elif normalized_method == "construction":
            result = run_iac_reoptimization(
                self,
                process_id=process_id,
                method=normalized_config.get(
                    "method",
                    "InfluenceAwareConstruct",
                ),
                wait_for_animation=wait_for_animation,
            )
        else:
            result = run_greedy_reoptimization(
                self,
                process_id=process_id,
                wait_for_animation=wait_for_animation,
            )
        return {
            **result,
            "optimizer": normalized_method,
            "command_config": normalized_config,
            "process_ids": [int(process_id)],
        }

    def submit_random_jobs(
        self,
        seed=0,
        order_source="manual",
        process_id=1,
        job_count=None,
    ):
        """Submit a generated Job batch and reschedule unfinished work."""
        with self.mutation_lock:
            with self.state.lock:
                if self.simulator is None:
                    raise ValueError("Simulation has not been started.")
                if self.state.status != "running":
                    raise ValueError("Simulation must be running to submit a job.")
                self.state.status = "reoptimizing"

            self.simulator.pause()
            try:
                event = OrderInsertEvent(
                    self.simulator.newEventId(),
                    self._current_event_timestamp(),
                    seed=int(seed),
                    source=order_source,
                    reschedule=False,
                    job_count=job_count,
                )
                self._dispatch_current_event(event)
                result = event.result
                with self.state.lock:
                    self.state.plan = serialize_plan(
                        self.simulator.planned_operations
                    )
                    self.state.plan_revision += 1
                    self.state.status = "running"
                    self.state._update_simulator(self.simulator)
                config_key = (
                    "auto_job_insertion_method"
                    if str(order_source).lower() == "auto"
                    else "manual_job_insertion_method"
                )
                reoptimization = self._run_configured_rescheduling(
                    config_key,
                    process_id=process_id,
                    seed=int(seed),
                )
            except Exception as exc:
                with self.state.lock:
                    self.state.status = "running"
                if self.run_logger is not None:
                    self.run_logger.record_reoptimization(
                        {
                            "optimizer": "dynamic_job_submit",
                            "seed": int(seed),
                            "simulation_time": self.simulator.curr_time,
                        },
                        {
                            "success": False,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        self.simulator,
                    )
                raise
            finally:
                self.simulator.resume()

            response = {
                **reoptimization,
                "success": True,
                "optimizer": "dynamic_job_submit",
                "reschedule_method": reoptimization[
                    "reschedule_method"
                ],
                "reoptimization": reoptimization,
                "event_id": event.id,
                "event_type": type(event).__name__,
                "event_timestamp": event.timestamp,
                **result,
                "rescheduling_scope": "configured_event_reoptimization",
            }
            if self.run_logger is not None:
                self.run_logger.record_reoptimization(
                    {
                        "optimizer": "dynamic_job_submit",
                        "seed": int(seed),
                        "simulation_time": self.simulator.curr_time,
                    },
                    response,
                    self.simulator,
                )
            return response

    def submit_random_job(
        self,
        seed=0,
        process_id=1,
        job_count=None,
    ):
        """Backward-compatible alias for batch Job submission."""
        return self.submit_random_jobs(
            seed=seed,
            process_id=process_id,
            job_count=job_count,
        )

    def cancel_job(
        self,
        job_id,
        process_id=1,
        config_key="job_cancellation_method",
    ):
        """Cancel a Job and publish the updated Job list immediately."""
        with self.mutation_lock:
            with self.state.lock:
                if self.simulator is None:
                    raise ValueError("Simulation has not been started.")
                if self.state.status != "running":
                    raise ValueError(
                        "Simulation must be running to cancel a job."
                    )
                self.state.status = "reoptimizing"

            self.simulator.pause()
            try:
                event = OrderCancelEvent(
                    self.simulator.newEventId(),
                    self._current_event_timestamp(),
                    [job_id],
                    batch=False,
                    reschedule=False,
                )
                self._dispatch_current_event(event)
                result = event.result
                with self.state.lock:
                    self.state.plan = serialize_plan(
                        self.simulator.planned_operations
                    )
                    self.state.plan_revision += 1
                    self.state.status = "running"
                    self.state._update_simulator(self.simulator)
                reoptimization = self._run_configured_rescheduling(
                    config_key,
                    process_id=process_id,
                )
                response = {
                    **reoptimization,
                    **result,
                    "optimizer": "job_cancellation",
                    "reschedule_method": reoptimization[
                        "reschedule_method"
                    ],
                    "reoptimization": reoptimization,
                    "event_id": event.id,
                    "event_type": type(event).__name__,
                    "event_timestamp": event.timestamp,
                    "rescheduling_scope": (
                        "configured_event_reoptimization"
                    ),
                }
                response.pop("greedy_reschedule", None)
                return response
            except Exception:
                with self.state.lock:
                    self.state.status = "running"
                raise
            finally:
                self.simulator.resume()

    def cancel_jobs(
        self,
        job_ids,
        order_ids=None,
        process_id=1,
    ):
        """Cancel several Jobs and publish one consolidated state update."""
        return self._cancel_jobs(
            job_ids,
            order_ids=order_ids,
            process_id=process_id,
            config_key="job_cancellation_method",
        )

    def _cancel_jobs(
        self,
        job_ids,
        order_ids=None,
        process_id=1,
        config_key="job_cancellation_method",
    ):
        with self.mutation_lock:
            with self.state.lock:
                if self.simulator is None:
                    raise ValueError("Simulation has not been started.")
                if self.state.status != "running":
                    raise ValueError(
                        "Simulation must be running to cancel jobs."
                    )
                self.state.status = "reoptimizing"

            self.simulator.pause()
            try:
                event = OrderCancelEvent(
                    self.simulator.newEventId(),
                    self._current_event_timestamp(),
                    job_ids,
                    batch=True,
                    order_ids=order_ids,
                    reschedule=False,
                )
                self._dispatch_current_event(event)
                result = event.result
                with self.state.lock:
                    self.state.plan = serialize_plan(
                        self.simulator.planned_operations
                    )
                    self.state.plan_revision += 1
                    self.state.status = "running"
                    self.state._update_simulator(self.simulator)
                reoptimization = self._run_configured_rescheduling(
                    config_key,
                    process_id=process_id,
                )
                response = {
                    **reoptimization,
                    **result,
                    "optimizer": (
                        "order_cancellation"
                        if config_key == "order_cancellation_method"
                        else "job_cancellation"
                    ),
                    "reschedule_method": reoptimization[
                        "reschedule_method"
                    ],
                    "reoptimization": reoptimization,
                    "event_id": event.id,
                    "event_type": type(event).__name__,
                    "event_timestamp": event.timestamp,
                    "rescheduling_scope": (
                        "configured_event_reoptimization"
                    ),
                }
                response.pop("greedy_reschedule", None)
                return response
            except Exception:
                with self.state.lock:
                    self.state.status = "running"
                raise
            finally:
                self.simulator.resume()

    def cancel_orders(self, order_ids, job_ids=None, process_id=1):
        """Cancel complete order batches and any additionally selected Jobs."""
        if not isinstance(order_ids, list) or not order_ids:
            raise ValueError("order_ids must be a non-empty list.")
        with self.mutation_lock:
            if self.simulator is None:
                raise ValueError("Simulation has not been started.")
            normalized_order_ids, batch_job_ids = (
                self.simulator.orderBatchJobIds(order_ids)
            )
            selected_job_ids = list(batch_job_ids)
            for job_id in job_ids or []:
                normalized_job_id = int(job_id)
                if normalized_job_id not in selected_job_ids:
                    selected_job_ids.append(normalized_job_id)
        return self._cancel_jobs(
            selected_job_ids,
            order_ids=normalized_order_ids,
            process_id=process_id,
            config_key="order_cancellation_method",
        )

    def cancel_order(self, job_id, process_id=1):
        """Alias using the order terminology exposed in the API."""
        return self.cancel_job(
            job_id,
            process_id=process_id,
            config_key="order_cancellation_method",
        )

    @staticmethod
    def _configured_reoptimization_method(method):
        normalized = str(method).strip().upper()
        canonical = RESCHEDULING_METHOD_LABELS.get(normalized)
        if canonical is None:
            raise ValueError(
                "Reoptimization method must be one of: "
                "Greedy, DRL, LNS, HLS, IAC."
            )
        return canonical

    def _reoptimization_request_for_method(self, method, seed=None):
        canonical = self._configured_reoptimization_method(method)
        request_seed = (
            int(self.simulator.seed)
            if seed is None
            else int(seed)
        )
        if canonical == "DRL":
            return canonical, {
                "num_samples": MACHINE_ANOMALY_DRL_NUM_SAMPLES,
                "seed": request_seed,
            }
        if canonical == "LNS":
            return canonical, {"timeout": 30}
        if canonical == "HLS":
            return canonical, {"total_time_seconds": 20}
        if canonical == "IAC":
            return canonical, {"method": "InfluenceAwareConstruct"}
        return canonical, {}

    def _long_failure_reoptimization_request(self):
        return self._reoptimization_request_for_method(
            self.long_failure_reoptimization_method
        )

    def _run_configured_rescheduling(
        self,
        config_key,
        process_id=1,
        seed=None,
    ):
        method = self.rescheduling_methods[config_key]
        method_name, method_config = (
            self._reoptimization_request_for_method(method, seed=seed)
        )
        with self.state.lock:
            self.state.status = "running"
        self.simulator.resume()
        result = self.reoptimize_command(
            method_name,
            method_config,
            process_id=process_id,
            wait_for_animation=False,
        )
        result["reschedule_method"] = method
        return result

    def handle_machine_anomaly(
        self,
        machine_id,
        anomaly_type,
        duration,
        insert_source=None,
        kg_summary=None,
        disposal_method=None,
    ):
        """Apply an anomaly using the knowledge-graph assisted disposal method."""
        if insert_source is None:
            insert_source = self._pending_anomaly_insert_source or "manual"
        self._pending_anomaly_insert_source = None
        if not self.anomaly_handling_enabled:
            raise ValueError(
                "Machine anomaly handling is disabled by "
                "anomaly_handling.enabled=false."
            )

        anomaly = MachineAnomalyType.normalize(anomaly_type)
        with self.mutation_lock:
            with self.state.lock:
                if self.simulator is None:
                    raise ValueError("Simulation has not been started.")
                if self.state.status != "running":
                    raise ValueError(
                        "Simulation must be running to handle an anomaly."
                    )
            if self.simulator.machine_recovery_reoptimizer is None:
                self.simulator.machine_recovery_reoptimizer = (
                    self._reoptimize_after_machine_recovery
                )

            machine = self.simulator.machines[int(machine_id)]
            process_id = machine.stage_id
            disposal_method = normalize_machine_anomaly_disposal(
                disposal_method,
                anomaly,
            ).value
            if kg_summary is not None:
                decision_reasons = list(
                    dict.fromkeys(
                        str(reason)
                        for reason in (
                            kg_summary.get("severity_basis"),
                            kg_summary.get("adjustment_reason"),
                            kg_summary.get("disposal_summary"),
                        )
                        if reason
                    )
                )
                knowledge_summary = {
                    "source": "remote_knowledge_graph",
                    "recommended_method": disposal_method,
                    "recommended_label_zh": DISPOSAL_METHOD_LABELS_ZH.get(
                        disposal_method,
                        disposal_method,
                    ),
                    "severity_grade": kg_summary.get("severity_level"),
                    "matched_case_count": (
                        1 if kg_summary.get("case_id") else 0
                    ),
                    "matched_cases": (
                        [
                            {
                                "case_id": kg_summary.get("case_id"),
                                "name": kg_summary.get("case_name"),
                                "severity_grade": kg_summary.get(
                                    "severity_level"
                                ),
                            }
                        ]
                        if kg_summary.get("case_id")
                        else []
                    ),
                    "decision_reasons": decision_reasons,
                }
            else:
                knowledge_summary = {
                    "source": "type_mapping",
                    "recommended_method": disposal_method,
                    "recommended_label_zh": DISPOSAL_METHOD_LABELS_ZH.get(
                        disposal_method,
                        disposal_method,
                    ),
                    "decision_reasons": [
                        "未获取远程知识图谱结果，按设备异常类型匹配处置方式。"
                    ],
                }

            if disposal_method == "reoptimize":
                with self.state.lock:
                    self.state.status = "reoptimizing"
                self.simulator.pause()
                try:
                    now = max(
                        self.simulator.curr_time,
                        self.simulator.clock.current_simulation_time,
                        self.simulator.pending_event_timestamp
                        or self.simulator.curr_time,
                    )
                    anomaly_event = MachineAnomalyEvent(
                        self.simulator.newEventId(),
                        now,
                        machine_id,
                        anomaly,
                        duration,
                        disposal_method=disposal_method,
                        insert_source=insert_source,
                        knowledge_decision=knowledge_summary,
                    )
                    if kg_summary is not None:
                        anomaly_event.kg_summary = kg_summary
                    self._dispatch_current_event(anomaly_event)
                    anomaly_result = anomaly_event.result
                    method_name, method_config = (
                        self._long_failure_reoptimization_request()
                    )
                    with self.state.lock:
                        self.state.status = "running"
                    self.simulator.resume()
                    reoptimize_result = self.reoptimize_command(
                        method_name,
                        method_config,
                        process_id=process_id,
                    )
                    reoptimize_result["reschedule_method"] = (
                        self.long_failure_reoptimization_method
                    )
                    result = {
                        **anomaly_result,
                        "reschedule_method": (
                            self.long_failure_reoptimization_method
                        ),
                        "event_id": anomaly_event.id,
                        "event_type": type(anomaly_event).__name__,
                        "event_timestamp": anomaly_event.timestamp,
                        "reoptimization": reoptimize_result,
                        "disposal_method": disposal_method,
                        "knowledge_decision": knowledge_summary,
                        **reoptimize_result,
                    }
                    anomaly_event.result = result
                    if self.run_logger is not None:
                        self.run_logger.record_reoptimization(
                            {
                                "optimizer": (
                                    "machine_anomaly_"
                                    + self.long_failure_reoptimization_method.lower()
                                ),
                                "machine_id": int(machine_id),
                                "process_id": int(process_id),
                                "anomaly_type": anomaly.value,
                                "simulation_time": now,
                            },
                            result,
                            self.simulator,
                        )
                    return result
                except Exception:
                    with self.state.lock:
                        self.state.status = "running"
                    raise
                finally:
                    self.simulator.resume()

            anomaly_event = MachineAnomalyEvent(
                self.simulator.newEventId(),
                self._current_event_timestamp(),
                machine_id,
                anomaly,
                duration,
                disposal_method=disposal_method,
                insert_source=insert_source,
                knowledge_decision=knowledge_summary,
            )
            if kg_summary is not None:
                anomaly_event.kg_summary = kg_summary
            self._dispatch_current_event(anomaly_event)
            result = anomaly_event.result
            with self.state.lock:
                self.state.plan = serialize_plan(
                    self.simulator.planned_operations
                )
                self.state.plan_revision += 1
                self.state.status = "running"
                self.state._update_simulator(self.simulator)
            result = {
                **result,
                "reschedule_method": None,
                "disposal_method": disposal_method,
                "knowledge_decision": knowledge_summary,
                "event_id": anomaly_event.id,
                "event_type": type(anomaly_event).__name__,
                "event_timestamp": anomaly_event.timestamp,
            }
            anomaly_event.result = result
            return result

    def insert_machine_anomaly_from_kg(
        self,
        machine_id,
        process_id=None,
        insert_source="manual",
    ):
        """Select a KG case for a machine and execute the KG decision."""
        if self.simulator is None:
            raise ValueError("Simulation has not been started.")
        if self.kg_client is None or not getattr(
            self.kg_client,
            "enabled",
            False,
        ):
            raise ValueError("Knowledge graph service is unavailable.")
        machine = self.simulator.machines[int(machine_id)]
        normalized_process_id = int(process_id or machine.stage_id)
        if int(machine.stage_id) != normalized_process_id:
            raise ValueError("machine_id does not belong to process_id.")
        if (
            machine.anomaly_type is not None
            or machine.machine_status
            in {
                "failed",
                "repairing",
                "degraded",
                "unnoticed_stopped",
                "unnoticed_degraded",
            }
        ):
            raise ValueError("Selected machine already has an active anomaly.")

        catalog = self.kg_client.catalog(normalized_process_id)
        items = (
            catalog.get("processes", {}).get(str(normalized_process_id), [])
            if isinstance(catalog, dict)
            else []
        )
        if not items:
            raise ValueError(
                "Knowledge graph has no fault cases for this process."
            )
        try:
            now = int(self._current_event_timestamp())
        except (AttributeError, TypeError, ValueError):
            now = 0
        item = items[
            (int(machine_id) + now + self.auto_machine_anomaly_count)
            % len(items)
        ]
        machine_nodes = [
            node
            for node in self.simulator.machines
            if getattr(node, "stage_id", 1) == normalized_process_id
        ]
        active_count = sum(
            node.anomaly_type is not None
            or node.machine_status
            in {"failed", "repairing", "degraded"}
            for node in machine_nodes
        )
        payload = {
            "process_id": normalized_process_id,
            "machine_id": int(machine_id),
            "local_machine_id": int(machine_id),
            "sim_time": float(now),
            "raw_fault_class": item.get("fault_class"),
            "active_fault_labels": [item.get("fault_class")],
            "confidence": 1.0,
            "fault_event_id": (
                f"manual-{insert_source}-{machine_id}-{now}"
            ),
            "sensor_summary": item.get("sample_sensor_summary") or {},
            "context": {
                "machine_status": str(machine.machine_status),
                "pending_count": len(
                    getattr(machine, "pending_operations", [])
                ),
                "stage_machine_count": len(machine_nodes),
                "active_anomalies_in_stage": active_count,
                "completed_jobs_in_stage": 0,
                "has_transferred_workpieces": False,
            },
        }
        reasoning = self.kg_client.infer(payload)
        decision = (
            reasoning.get("decision", {})
            if isinstance(reasoning, dict)
            else {}
        )
        if decision.get("anomaly_type") in {None, "normal"}:
            raise ValueError("Knowledge graph did not identify an anomaly.")
        anomaly = MachineAnomalyType.normalize(decision["anomaly_type"])
        duration = validate_machine_anomaly_duration(
            anomaly,
            decision.get(
                "recommended_duration",
                MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly],
            ),
        )
        disposal_method = normalize_machine_anomaly_disposal(
            decision.get("disposal_method")
            or decision.get("recommended_method"),
            anomaly,
        ).value
        matched_case = reasoning.get("matched_case") or {}
        evidence_summary = reasoning.get("evidence_summary") or {}
        kg_summary = {
            "event_id": None,
            "record_id": reasoning.get("record_id"),
            "process_id": normalized_process_id,
            "process_name": reasoning.get("process_name"),
            "machine_id": int(machine_id),
            "local_machine_id": int(machine_id),
            "case_id": matched_case.get("case_id"),
            "case_name": matched_case.get("case_name"),
            "fault_class": matched_case.get("fault_class"),
            "severity_level": decision.get("severity_level"),
            "severity_name": decision.get("severity_name"),
            "severity_basis": matched_case.get("severity_basis"),
            "adjustment_reason": matched_case.get("adjustment_reason"),
            "disposal_summary": decision.get("disposal_summary"),
            "disposal_method": disposal_method,
            "anomaly_type": anomaly.value,
            "recommended_duration": duration,
            "matched_evidence_count": evidence_summary.get(
                "matched_count",
                0,
            ),
            "checked_evidence_count": evidence_summary.get(
                "checked_count",
                0,
            ),
            "feedback_status": "in_progress",
        }
        result = self.handle_machine_anomaly(
            int(machine_id),
            anomaly.value,
            duration,
            insert_source=insert_source,
            kg_summary=kg_summary,
            disposal_method=disposal_method,
        )
        event_id = result.get("event_id")
        kg_summary["event_id"] = event_id
        kg_summary["recovery_time"] = result.get("recovery_time")
        if event_id is not None:
            entry = {**kg_summary, "kg_reasoning": reasoning}
            self._kg_events_by_event_id[int(event_id)] = entry
            self._kg_event_records.insert(0, entry)
            del self._kg_event_records[200:]
        return {
            **result,
            "anomaly_type": anomaly.value,
            "anomaly_duration": duration,
            "kg_summary": kg_summary,
            "kg_reasoning": reasoning,
        }

    def _choose_prediction_anomaly(self, machine_id, prediction_t):
        """Choose a reproducible random anomaly and its default duration."""
        rng = random.Random(
            int(self.simulator.seed)
            + int(prediction_t) * 104729
            + int(machine_id) * 1000003
        )
        anomaly = rng.choice(list(MachineAnomalyType))
        return anomaly, MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly]

    def handle_prediction_alarms(
        self,
        t,
        predictions,
        process_id=1,
        normalize_fault_classes=False,
    ):
        """Inject predicted anomalies once for one aligned detection time."""
        if not self.anomaly_handling_enabled:
            return {
                "success": True,
                "t": int(t),
                "process_id": int(process_id),
                "injected_machine_ids": [],
                "injected_events": [],
                "skipped_machines": [],
                "reason": "anomaly_handling_disabled",
            }
        if not self.use_detection_results_for_equipment_anomaly:
            return {
                "success": True,
                "t": int(t),
                "process_id": int(process_id),
                "injected_machine_ids": [],
                "injected_events": [],
                "skipped_machines": [],
                "reason": (
                    "detection_model_equipment_anomaly_handling_disabled"
                ),
            }
        if isinstance(t, bool):
            raise ValueError("t must be an integer.")
        try:
            prediction_t = int(t)
        except (TypeError, ValueError) as exc:
            raise ValueError("t must be an integer.") from exc
        if prediction_t < 0:
            raise ValueError("t must be non-negative.")
        if not isinstance(predictions, list):
            raise ValueError("predictions must be a list.")
        if len(predictions) > 500:
            raise ValueError(
                "predictions must contain at most 500 machines."
            )
        try:
            normalized_process_id = int(process_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("process_id must be an integer.") from exc

        with self.mutation_lock:
            with self.state.lock:
                generation = self.state.generation
                if (
                    self.simulator is None
                    or self.state.status != "running"
                ):
                    return {
                        "success": True,
                        "t": prediction_t,
                        "injected_machine_ids": [],
                        "skipped_machines": [],
                        "reason": "simulation_not_running",
                    }
                if self._prediction_alarm_generation != generation:
                    self._prediction_alarm_generation = generation
                    self._prediction_alarm_timestamps.clear()
                    self._handled_fault_event_ids.clear()
                    self._kg_events_by_event_id.clear()
                    self._kg_event_records.clear()
                prediction_key = (
                    normalized_process_id,
                    prediction_t,
                )
                if prediction_key in self._prediction_alarm_timestamps:
                    return {
                        "success": True,
                        "t": prediction_t,
                        "injected_machine_ids": [],
                        "skipped_machines": [],
                        "duplicate": True,
                    }
                self._prediction_alarm_timestamps.add(prediction_key)

            process_definitions = getattr(
                self.simulator,
                "process_definitions",
                [],
            )
            process_definition = next(
                (
                    process
                    for process in process_definitions
                    if int(process["id"]) == normalized_process_id
                ),
                None,
            )
            if process_definition is None:
                if normalized_process_id != 1:
                    raise ValueError(
                        f"Unknown process_id: {normalized_process_id}"
                    )
                machine_offset = 0
                process_machine_count = len(self.simulator.machines)
            else:
                machine_offset = int(
                    process_definition["machine_offset"]
                )
                process_machine_count = int(
                    process_definition["machine_count"]
                )

            injected_machine_ids = []
            injected_events = []
            skipped_machines = []
            handled_machine_ids = set()
            for prediction in predictions:
                if (
                    not isinstance(prediction, dict)
                    or not prediction.get("is_alarm", False)
                ):
                    continue
                raw_machine_id = prediction.get("machine_id")
                if isinstance(raw_machine_id, bool):
                    skipped_machines.append(
                        {
                            "machine_id": raw_machine_id,
                            "reason": "invalid_machine_id",
                        }
                    )
                    continue
                try:
                    local_machine_id = int(raw_machine_id)
                except (TypeError, ValueError):
                    skipped_machines.append(
                        {
                            "machine_id": raw_machine_id,
                            "reason": "invalid_machine_id",
                        }
                    )
                    continue
                if not 0 <= local_machine_id < process_machine_count:
                    skipped_machines.append(
                        {
                            "machine_id": local_machine_id,
                            "process_id": normalized_process_id,
                            "reason": "unknown_machine",
                        }
                    )
                    continue
                machine_id = machine_offset + local_machine_id
                if not 0 <= machine_id < len(self.simulator.machines):
                    skipped_machines.append(
                        {
                            "machine_id": machine_id,
                            "process_id": normalized_process_id,
                            "reason": "unknown_machine",
                        }
                    )
                    continue
                if machine_id in handled_machine_ids:
                    continue
                machine = self.simulator.machines[machine_id]
                is_unnoticed_takeover = machine.machine_status in {
                    "unnoticed_stopped",
                    "unnoticed_degraded",
                }
                if not is_unnoticed_takeover and (
                    machine.anomaly_type is not None
                    or machine.machine_status
                    in {"failed", "repairing", "degraded"}
                ):
                    skipped_machines.append(
                        {
                            "machine_id": machine_id,
                            "process_id": normalized_process_id,
                            "reason": "active_anomaly",
                        }
                    )
                    continue
                handled_machine_ids.add(machine_id)
                fault_event_id = prediction.get("fault_event_id")
                fault_key = (
                    (normalized_process_id, machine_id, str(fault_event_id))
                    if fault_event_id
                    else None
                )
                if fault_key is not None and fault_key in self._handled_fault_event_ids:
                    skipped_machines.append(
                        {
                            "machine_id": machine_id,
                            "process_id": normalized_process_id,
                            "reason": "duplicate_fault_event",
                            "fault_event_id": fault_event_id,
                        }
                    )
                    continue

                anomaly = None
                duration = None
                kg_reasoning = None
                selected_disposal_method = None
                raw_fault_class = prediction.get("raw_fault_class")
                prediction_type = prediction.get("anomaly_type")
                active_fault_labels = prediction.get("active_fault_labels")
                if not isinstance(active_fault_labels, list):
                    active_fault_labels = (
                        [raw_fault_class]
                        if isinstance(raw_fault_class, str)
                        and raw_fault_class
                        and raw_fault_class != "normal"
                        else []
                    )
                if normalize_fault_classes:
                    (
                        raw_fault_class,
                        active_fault_labels,
                    ) = normalize_kg_fault_context(
                        raw_fault_class,
                        active_fault_labels,
                    )

                if (
                    self.kg_client is not None
                    and getattr(self.kg_client, "enabled", False)
                ):
                    kg_fault_class = raw_fault_class or (
                        "+".join(active_fault_labels)
                        if active_fault_labels
                        else None
                    )
                    if normalize_fault_classes and kg_fault_class is None:
                        kg_fault_class = None
                    elif not normalize_fault_classes:
                        kg_fault_class = (
                            kg_fault_class
                            or prediction_type
                            or "unknown"
                        )
                    if kg_fault_class is None:
                        kg_payload = None
                    else:
                        stage_end = min(
                            len(self.simulator.machines),
                            machine_offset + process_machine_count,
                        )
                        active_in_stage = sum(
                            1
                            for idx in range(machine_offset, stage_end)
                            if (
                                self.simulator.machines[idx].anomaly_type
                                is not None
                                or self.simulator.machines[idx].machine_status
                                in {"failed", "repairing", "degraded"}
                            )
                        )
                        completed_jobs_in_stage = sum(
                            1
                            for job in getattr(self.simulator, "jobs", [])
                            if any(
                                getattr(task, "stage_id", 1)
                                == normalized_process_id
                                and task.status == "completed"
                                for task in job.tasks
                            )
                        )
                        try:
                            kg_sim_time = float(
                                self._current_event_timestamp()
                            )
                        except (AttributeError, TypeError, ValueError):
                            kg_sim_time = float(prediction_t)
                        kg_payload = {
                            "process_id": normalized_process_id,
                            "machine_id": machine_id,
                            "local_machine_id": local_machine_id,
                            "sim_time": kg_sim_time,
                            "raw_fault_class": str(kg_fault_class),
                            "active_fault_labels": (
                                active_fault_labels
                                or [str(kg_fault_class)]
                            ),
                            "confidence": float(
                                prediction.get(
                                    "probability",
                                    prediction.get("anomaly_score", 0.9),
                                )
                            ),
                            "fault_event_id": fault_event_id,
                            "sensor_summary": (
                                prediction.get("sensor_summary")
                                if isinstance(
                                    prediction.get("sensor_summary"),
                                    dict,
                                )
                                else {}
                            ),
                            "context": {
                                "machine_status": str(
                                    self.simulator.get_scheduler_visible_machine_view(machine_id)["machine_status"]
                                ),
                                "pending_count": len(
                                    getattr(
                                        machine,
                                        "pending_operations",
                                        [],
                                    )
                                ),
                                "stage_machine_count": (
                                    process_machine_count
                                ),
                                "active_anomalies_in_stage": (
                                    active_in_stage
                                ),
                                "completed_jobs_in_stage": (
                                    completed_jobs_in_stage
                                ),
                                "has_transferred_workpieces": (
                                    completed_jobs_in_stage > 0
                                ),
                            },
                        }
                    if kg_payload is not None:
                        kg_candidate = self.kg_client.infer(kg_payload)
                    else:
                        kg_candidate = None
                    if (
                        isinstance(kg_candidate, dict)
                        and isinstance(kg_candidate.get("decision"), dict)
                        and kg_candidate["decision"].get("anomaly_type") != "normal"
                    ):
                        kg_reasoning = kg_candidate
                        decision = kg_candidate["decision"]
                        try:
                            anomaly = MachineAnomalyType.normalize(
                                decision.get("anomaly_type")
                            )
                            duration = validate_machine_anomaly_duration(
                                anomaly,
                                decision.get(
                                    "recommended_duration",
                                    MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly],
                                ),
                            )
                            explicit_method = (
                                decision.get("disposal_method")
                                or decision.get("recommended_method")
                            )
                            if explicit_method:
                                selected_disposal_method = (
                                    normalize_machine_anomaly_disposal(
                                        explicit_method,
                                        anomaly,
                                    ).value
                                )
                        except (TypeError, ValueError):
                            duration = (
                                MACHINE_ANOMALY_DEFAULT_DURATIONS[anomaly]
                                if anomaly is not None
                                else None
                            )

                if (
                    anomaly is None
                    and isinstance(prediction_type, str)
                    and prediction_type != "normal"
                ):
                    try:
                        anomaly = MachineAnomalyType.normalize(
                            prediction_type
                        )
                        duration = validate_machine_anomaly_duration(
                            anomaly,
                            prediction.get(
                                "recommended_duration",
                                MACHINE_ANOMALY_DEFAULT_DURATIONS[
                                    anomaly
                                ],
                            ),
                        )
                    except (TypeError, ValueError):
                        duration = MACHINE_ANOMALY_DEFAULT_DURATIONS[
                            anomaly
                        ] if anomaly is not None else None
                if anomaly is None:
                    anomaly, duration = self._choose_prediction_anomaly(
                        machine_id,
                        prediction_t,
                    )
                if selected_disposal_method is None:
                    selected_disposal_method = DEFAULT_DISPOSAL_BY_ANOMALY[
                        anomaly
                    ].value
                kg_summary = None
                if kg_reasoning is not None:
                    matched_case = kg_reasoning.get("matched_case") or {}
                    ev_summary = kg_reasoning.get("evidence_summary") or {}
                    kg_summary = {
                        "event_id": None,
                        "record_id": kg_reasoning.get("record_id"),
                        "process_id": normalized_process_id,
                        "process_name": kg_reasoning.get("process_name"),
                        "machine_id": machine_id,
                        "local_machine_id": local_machine_id,
                        "case_id": matched_case.get("case_id"),
                        "case_name": matched_case.get("case_name"),
                        "fault_class": matched_case.get("fault_class"),
                        "severity_level": kg_reasoning["decision"].get("severity_level"),
                        "severity_name": kg_reasoning["decision"].get("severity_name"),
                        "severity_basis": matched_case.get("severity_basis"),
                        "adjustment_reason": matched_case.get("adjustment_reason"),
                        "disposal_summary": kg_reasoning["decision"].get(
                            "disposal_summary"
                        ),
                        "disposal_method": selected_disposal_method,
                        "anomaly_type": anomaly.value,
                        "recommended_duration": duration,
                        "matched_evidence_count": ev_summary.get("matched_count", 0),
                        "checked_evidence_count": ev_summary.get("checked_count", 0),
                        "recovery_time": None,
                        "feedback_status": "in_progress",
                    }
                try:
                    self._pending_anomaly_insert_source = "detection"
                    if is_unnoticed_takeover:
                        try:
                            det_now = float(self._current_event_timestamp())
                        except (AttributeError, TypeError, ValueError):
                            det_now = float(self.simulator.curr_time)
                        result = self.simulator.acknowledgeUnnoticedAnomaly(
                            machine_id,
                            source_anomaly_id=(machine.unnoticed_anomaly_context or {}).get("source_anomaly_id"),
                            detected_at=det_now,
                            anomaly_type=anomaly.value,
                            duration=duration,
                            disposal_method=selected_disposal_method,
                            insert_source="detection",
                        )
                        from simulator.management_efficiency_feat_1c66547 import ManagementEfficiencyRunner
                        ManagementEfficiencyRunner._recalculate_unfinished_times(
                            self, current_time=det_now, injected_events=[result],
                            ordered_released_keys=result.get("ordered_released_keys"),
                        )
                    elif kg_summary is None:
                        result = self.handle_machine_anomaly(
                            machine_id,
                            anomaly.value,
                            duration,
                        )
                    else:
                        result = self.handle_machine_anomaly(
                            machine_id,
                            anomaly.value,
                            duration,
                            kg_summary=kg_summary,
                            disposal_method=selected_disposal_method,
                        )
                except Exception as exc:
                    skipped_machines.append(
                        {
                            "machine_id": machine_id,
                            "reason": str(exc),
                        }
                    )
                    continue
                if fault_key is not None:
                    self._handled_fault_event_ids.add(fault_key)

                event_id = result.get("event_id")
                if kg_summary is not None:
                    kg_summary["event_id"] = event_id
                    kg_summary["recovery_time"] = result.get("recovery_time")
                    if event_id is not None:
                        record_entry = {
                            **kg_summary,
                            "kg_reasoning": kg_reasoning,
                        }
                        self._kg_events_by_event_id[int(event_id)] = record_entry
                        self._kg_event_records.insert(0, record_entry)
                        if len(self._kg_event_records) > 200:
                            del self._kg_event_records[200:]

                injected_machine_ids.append(machine_id)
                injected_events.append(
                    {
                        "machine_id": machine_id,
                        "local_machine_id": local_machine_id,
                        "process_id": normalized_process_id,
                        "anomaly_type": anomaly.value,
                        "anomaly_duration": duration,
                        "event_id": event_id,
                        "event_type": result.get("event_type"),
                        "event_timestamp": result.get(
                            "event_timestamp"
                        ),
                        "machine_status": result.get("machine_status"),
                        "recovery_time": result.get("recovery_time"),
                        "ordered_released_keys": list(result.get("ordered_released_keys") or []),
                        "disposal_method": result.get("disposal_method"),
                        "insert_source": result.get("insert_source"),
                        "knowledge_decision": result.get(
                            "knowledge_decision"
                        ),
                        "kg_summary": kg_summary,
                        "kg_reasoning": kg_reasoning,
                    }
                )

            return {
                "success": True,
                "t": prediction_t,
                "process_id": normalized_process_id,
                "injected_machine_ids": injected_machine_ids,
                "injected_events": injected_events,
                "skipped_machines": skipped_machines,
            }

    def _compute_kg_feedback_status(self, entry):
        """Compute whether the simulator machine for a KG event has recovered."""
        if not isinstance(entry, dict):
            return "in_progress"
        sim = self.simulator
        machine_id = entry.get("machine_id")
        recovery_time = entry.get("recovery_time")
        if sim is None or machine_id is None:
            return entry.get("feedback_status", "in_progress")
        try:
            machine = sim.machines[int(machine_id)]
        except (IndexError, TypeError, ValueError):
            return entry.get("feedback_status", "in_progress")
        if (
            machine.anomaly_type is None
            and recovery_time is not None
            and float(sim.curr_time) >= float(recovery_time) - 1e-6
        ):
            return "recovered"
        return "in_progress"

    def get_kg_event(self, event_id):
        if event_id is None:
            return None
        try:
            key = int(event_id)
        except (TypeError, ValueError):
            return None
        entry = self._kg_events_by_event_id.get(key)
        if entry is None:
            return None
        return {
            **entry,
            "feedback_status": self._compute_kg_feedback_status(entry),
        }

    def list_kg_events(self, process_id=None, limit=30):
        items = list(self._kg_event_records)
        if process_id is not None:
            pid = int(process_id)
            items = [
                item for item in items if int(item.get("process_id", 0)) == pid
            ]
        out = []
        for entry in items[: max(1, min(200, int(limit)))]:
            out.append(
                {
                    **entry,
                    "feedback_status": self._compute_kg_feedback_status(entry),
                }
            )
        return out

    def _reoptimize_after_machine_recovery(
        self,
        machine_id,
        recovery_time,
    ):
        """Run the configured method after a long-failure machine recovers."""
        with self.state.lock:
            self.state.status = "reoptimizing"
        self.simulator.pause()
        try:
            self.simulator.deferUnavailableTasks(
                current_time=recovery_time
            )
            process_id = self.simulator.machines[
                int(machine_id)
            ].stage_id
            method_name, method_config = (
                self._long_failure_reoptimization_request()
            )
            with self.state.lock:
                self.state.status = "running"
            self.simulator.resume()
            reoptimize_result = self.reoptimize_command(
                method_name,
                method_config,
                process_id=process_id,
            )
            reoptimize_result["reschedule_method"] = (
                self.long_failure_reoptimization_method
            )
            response = {
                "success": True,
                "reschedule_method": (
                    self.long_failure_reoptimization_method
                ),
                "reoptimization": reoptimize_result,
                **reoptimize_result,
            }
            if self.run_logger is not None:
                self.run_logger.record_reoptimization(
                    {
                        "optimizer": (
                            "machine_recovery_"
                            + self.long_failure_reoptimization_method.lower()
                        ),
                        "machine_id": int(machine_id),
                        "process_id": int(process_id),
                        "simulation_time": float(recovery_time),
                    },
                    response,
                    self.simulator,
                )
            return response
        except Exception:
            with self.state.lock:
                self.state.status = "running"
            raise
        finally:
            self.simulator.resume()

    def set_auto_job_submission(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean.")
        with self.mutation_lock:
            self.auto_job_submission_enabled = enabled
            with self.state.lock:
                self.state.auto_job_submission_enabled = enabled
            if (
                enabled
                and self.simulator is not None
                and self.state.status == "running"
            ):
                self._maybe_auto_submit_jobs()

    def _auto_job_submission_threshold(self):
        if self.simulator is None:
            return None
        return max(1, self.simulator.initial_job_count // 3)

    def _stamping_unfinished_job_count(self):
        """Count non-canceled Jobs that still have unfinished stamping work."""
        if self.simulator is None:
            return 0
        count = 0
        for job in self.simulator.jobs:
            if job.is_canceled:
                continue
            stamping_tasks = [
                task
                for task in job.tasks
                if getattr(task, "stage_id", 1) == 1
            ]
            if any(
                task.status not in {"completed", "canceled"}
                for task in stamping_tasks
            ):
                count += 1
        return count

    def _maybe_auto_submit_jobs(self):
        if (
            not self.auto_job_submission_enabled
            or self.simulator is None
        ):
            return
        threshold = self._auto_job_submission_threshold()
        stamping_job_count = self._stamping_unfinished_job_count()
        if stamping_job_count > threshold:
            return

        self.auto_job_submission_triggered = True
        self.auto_job_submission_count += 1
        with self.state.lock:
            self.state.auto_job_submission_triggered = True
            self.state.auto_job_submission_count = (
                self.auto_job_submission_count
            )
            self.state.auto_job_submission_threshold = threshold
        self.submit_random_jobs(
            seed=self.simulator.seed + self.auto_job_submission_count * 1000,
            order_source="auto",
            process_id=1,
        )

    def set_auto_machine_anomaly(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean.")
        if enabled and not self.anomaly_handling_enabled:
            raise ValueError(
                "Machine anomaly handling is disabled by "
                "anomaly_handling.enabled=false."
            )
        with self.mutation_lock:
            self.auto_machine_anomaly_enabled = enabled
            next_time = None
            if (
                enabled
                and self.simulator is not None
                and self.state.status == "running"
            ):
                next_time = (
                    self._current_event_timestamp()
                    + AUTO_MACHINE_ANOMALY_INTERVAL
                )
            self.next_auto_machine_anomaly_time = next_time
            with self.state.lock:
                self.state.auto_machine_anomaly_enabled = enabled
                self.state.next_auto_machine_anomaly_time = next_time
            return {
                "ok": True,
                "auto_machine_anomaly": (
                    self.state.snapshot()["auto_machine_anomaly"]
                ),
            }

    def _maybe_auto_insert_machine_anomaly(self):
        if (
            not self.auto_machine_anomaly_enabled
            or self.simulator is None
            or self.state.status != "running"
        ):
            return

        now = self._current_event_timestamp()
        if self.next_auto_machine_anomaly_time is None:
            self.next_auto_machine_anomaly_time = (
                now + AUTO_MACHINE_ANOMALY_INTERVAL
            )
            with self.state.lock:
                self.state.next_auto_machine_anomaly_time = (
                    self.next_auto_machine_anomaly_time
                )
            return
        if now + 1e-9 < self.next_auto_machine_anomaly_time:
            return

        trigger_time = self.next_auto_machine_anomaly_time
        next_time = trigger_time + AUTO_MACHINE_ANOMALY_INTERVAL
        if next_time <= now + 1e-9:
            next_time = now + AUTO_MACHINE_ANOMALY_INTERVAL
        self.next_auto_machine_anomaly_time = next_time
        candidates = [
            machine
            for machine in self.simulator.machines
            if (
                machine.anomaly_type is None
                and machine.machine_status
                not in {
                    "failed",
                    "repairing",
                    "degraded",
                    "unnoticed_stopped",
                    "unnoticed_degraded",
                }
            )
        ]
        if not candidates:
            with self.state.lock:
                self.state.next_auto_machine_anomaly_time = (
                    self.next_auto_machine_anomaly_time
                )
            return
        rng = random.Random(
            int(self.simulator.seed)
            + self.auto_machine_anomaly_count * 104729
            + int(trigger_time * 1000)
        )
        machine = rng.choice(candidates)
        process_id = int(machine.stage_id)

        self.auto_machine_anomaly_count += 1
        last_anomaly = None
        try:
            result = self.insert_machine_anomaly_from_kg(
                int(machine.machine_id),
                process_id=int(process_id),
                insert_source="auto",
            )
            last_anomaly = {
                "triggered_at": now,
                "scheduled_for": trigger_time,
                "process_id": int(process_id),
                "machine_id": machine.machine_id,
                "anomaly_type": result.get("anomaly_type"),
                "duration": (
                    result.get("kg_summary") or {}
                ).get("recommended_duration"),
                "disposal_method": result.get("disposal_method"),
                "kg_summary": result.get("kg_summary"),
            }
        except Exception as exc:
            last_anomaly = {
                "triggered_at": now,
                "scheduled_for": trigger_time,
                "process_id": int(process_id),
                "machine_id": machine.machine_id,
                "error": str(exc),
            }
        self.last_auto_machine_anomaly = last_anomaly
        with self.state.lock:
            self.state.auto_machine_anomaly_count = (
                self.auto_machine_anomaly_count
            )
            self.state.next_auto_machine_anomaly_time = (
                self.next_auto_machine_anomaly_time
            )
            self.state.last_auto_machine_anomaly = dict(last_anomaly)

    @staticmethod
    def _normalize_reoptimization_method(method):
        if not isinstance(method, str) or not method.strip():
            raise ValueError(
                "method must be one of: Greedy, DRL, DRL-LNS, HLS, "
                "InfluenceAwareConstruct."
            )
        normalized_method = REOPTIMIZATION_COMMAND_ALIASES.get(
            method.strip().lower()
        )
        if normalized_method is None:
            raise ValueError(
                "method must be one of: Greedy, DRL, DRL-LNS, HLS, "
                "InfluenceAwareConstruct."
            )
        return normalized_method

    def _get_scheduler(self):
        with self.scheduler_lock:
            if self._scheduler is not None:
                return self._scheduler
            if self.scheduler_factory is not None:
                self._scheduler = self.scheduler_factory()
                return self._scheduler

            from mofjsp.drl_fjsp.inference import FJSPScheduler

            self._scheduler = FJSPScheduler(PROJECT_ROOT / "mofjsp")
            return self._scheduler

    def preload_scheduler(self):
        """Load the DRL scheduler before the first reoptimization request."""
        return self._get_scheduler()

    def _completeUnfinishedAssignments(
        self,
        assignments,
        excluded_machines=None,
        stage_ids=None,
    ):
        """Keep model-compatible assignments and cover dynamically added Jobs."""
        completed = dict(assignments)
        excluded_machines = set(excluded_machines or [])
        scoped_stage_ids = (
            None
            if stage_ids is None
            else {int(stage_id) for stage_id in stage_ids}
        )
        for job in self.simulator.jobs:
            for task in job.tasks:
                if task.status not in {"pending", "scheduled"}:
                    continue
                if (
                    scoped_stage_ids is not None
                    and task.stage_id not in scoped_stage_ids
                ):
                    continue
                key = (job.job_id, task.operation_id)
                if key not in completed:
                    continue
                try:
                    machine_id = int(completed[key])
                except (TypeError, ValueError):
                    machine_id = None
                if (
                    machine_id in task.eligible_machines
                    and machine_id not in excluded_machines
                ):
                    completed[key] = machine_id
                    continue
                candidates = [
                    candidate
                    for candidate in task.eligible_machines
                    if candidate not in excluded_machines
                ]
                if not candidates:
                    raise ValueError(
                        f"No available machine for task {task.task_id}."
                    )
                completed[key] = min(
                    candidates,
                    key=lambda candidate: (
                        task.processing_times[candidate],
                        candidate,
                    ),
                )
        for job in self.simulator.jobs:
            for task in job.tasks:
                if task.status not in {"pending", "scheduled"}:
                    continue
                if (
                    scoped_stage_ids is not None
                    and task.stage_id not in scoped_stage_ids
                ):
                    continue
                key = (job.job_id, task.operation_id)
                if key in self.simulator.deferred_anomaly_tasks:
                    continue
                if key in completed:
                    continue
                if (
                    task.assigned_machine in task.eligible_machines
                    and task.assigned_machine not in excluded_machines
                ):
                    completed[key] = task.assigned_machine
                else:
                    candidates = [
                        machine_id
                        for machine_id in task.eligible_machines
                        if machine_id not in excluded_machines
                    ]
                    if not candidates:
                        raise ValueError(
                            f"No available machine for task {task.task_id}."
                        )
                    completed[key] = min(
                        candidates,
                        key=lambda machine_id: (
                            task.processing_times[machine_id],
                            machine_id,
                        ),
                    )
        return completed

    def _get_model_execution_lock(self, key):
        with self._model_execution_locks_guard:
            return self._model_execution_locks.setdefault(
                str(key),
                threading.Lock(),
            )

    def _get_hls_scheduler(self):
        with self.scheduler_lock:
            if self._hls_scheduler is not None:
                return self._hls_scheduler
            if self.hls_scheduler_factory is not None:
                self._hls_scheduler = self.hls_scheduler_factory()
                return self._hls_scheduler

            from HLS_test.hls_engine import HLSDeploymentEngine

            config_path = HLS_TEST_ROOT / "config.json"
            with config_path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            executable = HLS_TEST_ROOT / config["runtime"]["binary"]
            self._hls_scheduler = HLSDeploymentEngine(config, executable)
            return self._hls_scheduler

    def _get_nsga2_scheduler(self):
        with self.scheduler_lock:
            if self._nsga2_scheduler is not None:
                return self._nsga2_scheduler
            from HLS_test.nsga2_engine import NSGA2DeploymentEngine

            config_path = HLS_TEST_ROOT / "config.json"
            with config_path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            self._nsga2_scheduler = NSGA2DeploymentEngine(config)
            return self._nsga2_scheduler

    def _get_drl_scheduler(self):
        with self.scheduler_lock:
            if self._drl_scheduler is not None:
                return self._drl_scheduler
            from HLS_test.drl_engine import DRLDeploymentEngine

            config_path = HLS_TEST_ROOT / "config.json"
            with config_path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            self._drl_scheduler = DRLDeploymentEngine(config)
            return self._drl_scheduler

    def _get_rule_scheduler(self, rule):
        with self.scheduler_lock:
            if rule in self._rule_schedulers:
                return self._rule_schedulers[rule]
            from HLS_test.rule_engine import RuleDeploymentEngine

            config_path = HLS_TEST_ROOT / "config.json"
            with config_path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            self._rule_schedulers[rule] = RuleDeploymentEngine(config, rule)
            return self._rule_schedulers[rule]

    def _get_hcpga_scheduler(self):
        with self.scheduler_lock:
            if self._hcpga_scheduler is not None:
                return self._hcpga_scheduler
            from HLS_test.hcpga_engine import HCPGADeploymentEngine

            config_path = HLS_TEST_ROOT / "config.json"
            with config_path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            self._hcpga_scheduler = HCPGADeploymentEngine(config)
            return self._hcpga_scheduler

class EmbeddedSimulationManager:
    """Expose an existing simulator to the dashboard HTTP API."""

    def __init__(self, state, speed):
        self.state = state
        self.speed = float(speed)
        self.simulator = None

    def attach(self, simulator):
        self.simulator = simulator
        self.speed = simulator.speed
        self.state.set_running(simulator)

    def start(self):
        return False

    def set_speed(self, speed):
        speed = float(speed)
        if speed <= 0:
            raise ValueError("Speed must be greater than zero.")
        self.speed = speed
        self.simulator.set_speed(speed)
        with self.state.lock:
            self.state.speed = speed

    def set_display_percent(self, display_percent):
        self.state.set_display_percent(display_percent)

    def _current_event_timestamp(self):
        return max(
            self.simulator.curr_time,
            self.simulator.clock.current_simulation_time,
            self.simulator.pending_event_timestamp
            or self.simulator.curr_time,
        )

    def _dispatch_current_event(self, event):
        handled = self.simulator.dispatchEventImmediately(event)
        if handled is False:
            raise RuntimeError(
                f"Event {type(event).__name__} was rejected."
            )
        return event

    def set_paused(self, paused):
        if not isinstance(paused, bool):
            raise ValueError("paused must be a boolean.")
        if self.simulator is None:
            raise ValueError("Simulation has not been started.")
        with self.state.lock:
            if paused:
                self.simulator.pause()
                self.state.status = "paused"
            else:
                self.simulator.resume()
                self.state.status = "running"
        return {
            "success": True,
            "paused": paused,
            "status": self.state.status,
        }

    def stop(self):
        if self.simulator is None:
            raise ValueError("Simulation has not been started.")
        self.simulator.stop()
        with self.state.lock:
            self.state.stop(self.simulator)
        return {
            "success": True,
            "status": self.state.status,
            "stopped": True,
        }

    def cancel_job(self, job_id):
        if self.simulator is None:
            raise ValueError("Simulation has not been started.")
        event = OrderCancelEvent(
            self.simulator.newEventId(),
            self._current_event_timestamp(),
            [job_id],
            batch=False,
        )
        self._dispatch_current_event(event)
        result = {
            **event.result,
            "event_id": event.id,
            "event_type": type(event).__name__,
            "event_timestamp": event.timestamp,
        }
        with self.state.lock:
            self.state.plan = serialize_plan(
                self.simulator.planned_operations
            )
            self.state.plan_revision += 1
            self.state._update_simulator(self.simulator)
        return result

    def cancel_jobs(self, job_ids):
        if self.simulator is None:
            raise ValueError("Simulation has not been started.")
        event = OrderCancelEvent(
            self.simulator.newEventId(),
            self._current_event_timestamp(),
            job_ids,
            batch=True,
        )
        self._dispatch_current_event(event)
        result = {
            **event.result,
            "event_id": event.id,
            "event_type": type(event).__name__,
            "event_timestamp": event.timestamp,
        }
        with self.state.lock:
            self.state.plan = serialize_plan(
                self.simulator.planned_operations
            )
            self.state.plan_revision += 1
            self.state._update_simulator(self.simulator)
        return result


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server_version = "ProductionSimulatorWeb/1.0"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/model-test/history":
            query = parse_qs(parsed.query)
            suite = query.get("suite", [None])[0]
            self._send_json(
                {
                    "success": True,
                    "histories": (
                        self.server.manager.list_model_test_histories(
                            suite=suite
                        )
                    ),
                }
            )
            return
        if parsed.path.startswith("/api/model-test/history/"):
            history_id = parsed.path.removeprefix(
                "/api/model-test/history/"
            ).strip("/")
            query = parse_qs(parsed.query)
            round_number = query.get("round", [None])[0]
            try:
                self._send_json(
                    self.server.manager.load_model_test_history(
                        history_id,
                        round_number=round_number,
                    )
                )
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except FileNotFoundError as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=404,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/state":
            after = int(parse_qs(parsed.query).get("after", ["0"])[0])
            self._send_json(self.server.manager.state.snapshot(after))
            return
        if (
            parsed.path == "/api/job-detail"
            or parsed.path == "/api/jobs/detail"
        ):
            job_id = parse_qs(parsed.query).get("job_id", [None])[0]
            self._send_job_detail(job_id)
            return
        if parsed.path.startswith("/api/jobs/"):
            job_id = parsed.path.removeprefix("/api/jobs/").strip("/")
            self._send_job_detail(job_id)
            return
        if parsed.path == "/api/datasets":
            datasets = [
                {
                    "id": source["id"],
                    "name": source["name"],
                    "label": source["label"],
                    "family": source.get("family"),
                    "family_code": source.get("family_code"),
                    "sequence": source.get("sequence"),
                    "num_jobs": source["num_jobs"],
                    "num_machines": source["num_machines"],
                    "is_default": source["is_default"],
                    "processes": [
                        {
                            **process,
                            "detection_available": (
                                int(process["id"])
                                in self.server.manager.detection_process_ids
                            ),
                        }
                        for process in source.get("processes", [])
                    ],
                }
                for source in self.server.manager.datasets
            ]
            self._send_json(
                {
                    "default_dataset": (
                        self.server.manager.default_dataset_id
                    ),
                    "datasets": datasets,
                }
            )
            return
        if parsed.path == "/api/construction/methods":
            try:
                self._send_json(
                    self.server.manager.construction_methods()
                )
            except AttributeError:
                self._send_json(
                    {
                        "default_method": "InfluenceAwareConstruct",
                        "methods": list(CONSTRUCTION_METHODS),
                    }
                )
            return
        if parsed.path == "/api/health":
            self._send_json({"ok": True})
            return
        if parsed.path == "/api/management-efficiency/progress":
            self._send_json(
                self.server.manager.management_efficiency_progress_snapshot()
            )
            return
        if parsed.path == "/api/management-efficiency/config":
            self._send_json(
                self.server.manager.management_efficiency_config()
            )
            return
        if parsed.path == "/api/management-efficiency/export":
            try:
                query = parse_qs(parsed.query)
                fmt = query.get("format", ["json"])[0]
                content_type, filename, body_text = (
                    self.server.manager.export_management_efficiency_ledger(fmt)
                )
                content = body_text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{filename}"',
                )
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            return
        if parsed.path == "/api/detection/meta":
            try:
                query = parse_qs(parsed.query)
                process_id = int(
                    query.get("process_id", ["1"])[0]
                )
                self._send_json(
                    self.server.manager.detection_data_for_process(
                        process_id
                    ).meta()
                )
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=502,
                )
            return
        if parsed.path == "/api/detection/machines":
            try:
                query = parse_qs(parsed.query)
                process_id = int(
                    query.get("process_id", ["1"])[0]
                )
                self._send_json(
                    self.server.manager.detection_data_for_process(
                        process_id
                    ).machines()
                )
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=502,
                )
            return
        if parsed.path == "/api/detection/overview":
            try:
                query = parse_qs(parsed.query)
                t = int(query.get("t", ["0"])[0])
                machine_count_value = query.get(
                    "machine_count",
                    [None],
                )[0]
                machine_count = (
                    None
                    if machine_count_value in {None, ""}
                    else int(machine_count_value)
                )
                process_id = int(
                    query.get("process_id", ["1"])[0]
                )
                self._send_json(
                    self.server.manager.detection_data_for_process(
                        process_id
                    ).overview(
                        t,
                        machine_count=machine_count,
                    )
                )
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                self._send_json(
                    {"error": str(exc)},
                    status=502,
                )
            return
        if parsed.path == "/api/detection/predict":
            try:
                query = parse_qs(parsed.query)
                t = int(query.get("t", ["0"])[0])
                machine_count = int(
                    query.get("machine_count", ["1"])[0]
                )
                process_id = int(
                    query.get("process_id", ["1"])[0]
                )
                prediction = (
                    self.server.manager.detection_data_for_process(
                        process_id
                    ).predict(
                        t,
                        machine_count=machine_count,
                    )
                )
                injection = (
                    self.server.manager.handle_prediction_alarms(
                        prediction["t"],
                        prediction["predictions"],
                        process_id=process_id,
                    )
                )
                self._send_json({**prediction, **injection})
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=502,
                )
            return
        if parsed.path == "/api/knowledge-graph/graph":
            try:
                query = parse_qs(parsed.query)
                process = query.get("process", ["1"])[0]
                self._send_json(build_process_graph(process))
            except (TypeError, ValueError, FileNotFoundError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/knowledge-graph/guide":
            query = parse_qs(parsed.query)
            process = query.get("process", ["冲压"])[0]
            self._serve_knowledge_graph_guide(process)
            return
        if parsed.path == "/api/kg/health":
            self._send_json(self.server.manager.kg_client.health())
            return
        if parsed.path == "/api/kg/overview":
            payload = self.server.manager.kg_client.overview()
            if payload is None:
                self._send_json(
                    {"success": False, "error": "Knowledge graph service unavailable."},
                    status=503,
                )
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/kg/catalog":
            query = parse_qs(parsed.query)
            pid_raw = query.get("process_id", [None])[0]
            pid = int(pid_raw) if pid_raw not in {None, ""} else None
            payload = self.server.manager.kg_client.catalog(process_id=pid)
            if payload is None:
                self._send_json(
                    {"success": False, "error": "Knowledge graph service unavailable."},
                    status=503,
                )
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/kg/graph":
            query = parse_qs(parsed.query)
            pid = int(query.get("process_id", ["1"])[0])
            severity = query.get("severity", ["all"])[0]
            payload = self.server.manager.kg_client.graph(
                process_id=pid,
                severity=severity,
            )
            if payload is None:
                self._send_json(
                    {"success": False, "error": "Knowledge graph service unavailable."},
                    status=503,
                )
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/kg/case":
            query = parse_qs(parsed.query)
            case_id = query.get("case_id", [""])[0].strip()
            if not case_id:
                self._send_json(
                    {"success": False, "error": "case_id is required."},
                    status=400,
                )
                return
            payload = self.server.manager.kg_client.case(case_id)
            if payload is None:
                self._send_json(
                    {"success": False, "error": "Case not found or KG unavailable."},
                    status=404,
                )
                return
            self._send_json(payload)
            return
        if parsed.path == "/api/kg/event":
            query = parse_qs(parsed.query)
            event_id = query.get("event_id", [None])[0]
            record = self.server.manager.get_kg_event(event_id)
            if record is None:
                self._send_json(
                    {"success": False, "error": "KG event record not found."},
                    status=404,
                )
                return
            self._send_json(record)
            return
        if parsed.path == "/api/kg/records":
            query = parse_qs(parsed.query)
            pid_raw = query.get("process_id", [None])[0]
            pid = int(pid_raw) if pid_raw not in {None, ""} else None
            limit = int(query.get("limit", ["30"])[0])
            sim_records = self.server.manager.list_kg_events(
                process_id=pid,
                limit=limit,
            )
            self._send_json(
                {
                    "count": len(sim_records),
                    "records": sim_records,
                }
            )
            return
        self._serve_static(parsed.path)

    def _send_job_detail(self, job_id):
        try:
            self._send_json(
                self.server.manager.get_job_detail(job_id)
            )
        except KeyError as exc:
            self._send_json(
                {"success": False, "error": str(exc).strip("'")},
                status=404,
            )
        except ValueError as exc:
            self._send_json(
                {"success": False, "error": str(exc)},
                status=400,
            )
        except Exception as exc:
            traceback.print_exc()
            self._send_json(
                {"success": False, "error": str(exc)},
                status=500,
            )

    def do_POST(self):
        parsed = urlparse(self.path)
        body = self._read_json_body()
        if parsed.path == "/api/management-efficiency/run":
            try:
                result = (
                    self.server.manager.run_management_efficiency_comparison(
                        body
                    )
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/start":
            try:
                started = self.server.manager.start(
                    body.get("dataset_id")
                )
                self._send_json(
                    {
                        "started": started,
                        "status": self.server.manager.state.status,
                        "dataset_id": (
                            self.server.manager.selected_source["id"]
                        ),
                    }
                )
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"started": False, "error": str(exc)},
                    status=400,
                )
            return
        if parsed.path in {"/api/construction", "/api/construct-initial"}:
            try:
                result = self.server.manager.construct_schedule(
                    dataset_id=body.get("dataset_id"),
                    method=(
                        body.get("method")
                        or body.get("construction_method")
                        or "InfluenceAwareConstruct"
                    ),
                    process_id=body.get("process_id", 1),
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except FileNotFoundError as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=503,
                )
            except ConstructionError as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/speed":
            try:
                self.server.manager.set_speed(body.get("speed"))
                self._send_json(
                    {
                        "ok": True,
                        "speed": self.server.manager.speed,
                    }
                )
            except (TypeError, ValueError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return
        if parsed.path == "/api/pause":
            try:
                result = self.server.manager.set_paused(
                    body.get("paused")
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            return
        if parsed.path == "/api/stop":
            try:
                self._send_json(self.server.manager.stop())
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/anomalies/machine":
            try:
                anomaly_type = body.get(
                    "anomaly_type",
                    body.get("type"),
                )
                duration = body.get(
                    "duration",
                    body.get("repair_duration"),
                )
                if anomaly_type is not None and duration is not None:
                    command = {
                        "machine_id": body.get("machine_id"),
                        "anomaly_type": anomaly_type,
                        "duration": duration,
                    }
                    if "insert_source" in body:
                        command["insert_source"] = body["insert_source"]
                    result = self.server.manager.handle_machine_anomaly(
                        **command,
                    )
                else:
                    result = (
                        self.server.manager.insert_machine_anomaly_from_kg(
                            body.get("machine_id"),
                            process_id=body.get("process_id"),
                            insert_source=body.get(
                                "insert_source",
                                "manual",
                            ),
                        )
                    )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/display-percent":
            try:
                self.server.manager.set_display_percent(
                    body.get("display_percent")
                )
                self._send_json(
                    {
                        "ok": True,
                        "display_percent": (
                            self.server.manager.state.display_percent
                        ),
                    }
                )
            except (TypeError, ValueError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return
        if parsed.path == "/api/auto-job-submission":
            try:
                self.server.manager.set_auto_job_submission(
                    body.get("enabled")
                )
                self._send_json(
                    {
                        "ok": True,
                        "auto_job_submission": (
                            self.server.manager.state.snapshot()[
                                "auto_job_submission"
                            ]
                        ),
                    }
                )
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"ok": False, "error": str(exc)},
                    status=400,
                )
            return
        if parsed.path == "/api/auto-machine-anomaly":
            try:
                result = self.server.manager.set_auto_machine_anomaly(
                    body.get("enabled")
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"ok": False, "error": str(exc)},
                    status=400,
                )
            return
        if parsed.path == REOPTIMIZATION_API_ENDPOINTS["drl"]:
            try:
                result = self.server.manager.reoptimize(
                    num_samples=body.get("num_samples", 1),
                    seed=body.get("seed", 0),
                    process_id=body.get("process_id", 1),
                    wait_for_animation=bool(
                        body.get("wait_for_animation", False)
                    ),
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == REOPTIMIZATION_API_ENDPOINTS["lns"]:
            try:
                options = {
                    key: body[key]
                    for key in DRL_LNS_CONFIG_FIELDS
                    if key in body
                }
                result = self.server.manager.lns_reoptimize(
                    process_id=body.get("process_id", 1),
                    wait_for_animation=bool(
                        body.get("wait_for_animation", False)
                    ),
                    **options,
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == REOPTIMIZATION_API_ENDPOINTS["hls"]:
            try:
                options = {
                    key: body[key]
                    for key in HLS_OPTION_FIELDS
                    if key in body
                }
                result = self.server.manager.hls_reoptimize(
                    seed=body.get("seed", 0),
                    process_id=body.get("process_id", 1),
                    wait_for_animation=bool(
                        body.get("wait_for_animation", False)
                    ),
                    **options,
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == REOPTIMIZATION_API_ENDPOINTS["iac"]:
            try:
                result = self.server.manager.construction_reoptimize(
                    method=(
                        body.get("method")
                        or "InfluenceAwareConstruct"
                    ),
                    process_id=body.get("process_id", 1),
                    wait_for_animation=bool(
                        body.get("wait_for_animation", False)
                    ),
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/reoptimization-animation-complete":
            try:
                result = (
                    self.server.manager.complete_reoptimization_animation(
                        body.get("animation_id")
                    )
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            return
        if parsed.path == REOPTIMIZATION_API_ENDPOINTS["greedy"]:
            try:
                result = self.server.manager.greedy_reoptimize(
                    process_id=body.get("process_id", 1),
                    wait_for_animation=bool(
                        body.get("wait_for_animation", False)
                    ),
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/reoptimize-command":
            try:
                method = body.get("method", body.get("command"))
                config = body.get("config", body.get("parameters", {}))
                command_options = {
                    "process_id": body.get("process_id", 1),
                }
                if "wait_for_animation" in body:
                    command_options["wait_for_animation"] = bool(
                        body["wait_for_animation"]
                    )
                result = self.server.manager.reoptimize_command(
                    method,
                    config,
                    **command_options,
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/model-test/anomaly":
            try:
                result = self.server.manager.test_anomaly_model(
                    process_id=body.get("process_id", 1),
                    t=body.get("t", 85),
                    machine_id=body.get("machine_id"),
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=502,
                )
            return
        if (
            parsed.path.startswith("/api/model-test/")
            and parsed.path.rsplit("/", 1)[-1] in {"batch", "suite"}
            and parsed.path.split("/")[-2] in LOCAL_INFERENCE_SPECS
        ):
            try:
                kind = parsed.path.split("/")[-2]
                result = self.server.manager.test_local_inference_suite(
                    kind
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except FileNotFoundError as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=503,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=502,
                )
            return
        if (
            parsed.path.startswith("/api/model-test/")
            and parsed.path.rsplit("/", 1)[-1]
            in LOCAL_INFERENCE_SPECS
        ):
            try:
                kind = parsed.path.rsplit("/", 1)[-1]
                result = self.server.manager.test_local_inference_model(
                    kind=kind,
                    case_id=body.get("case_id"),
                    mode=body.get("mode", "control"),
                    impact=body.get("impact") or None,
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except FileNotFoundError as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=503,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=502,
                )
            return
        if parsed.path == "/api/model-test/batch":
            try:
                result = self.server.manager.run_model_test_batch(
                    suite=body.get("suite"),
                    tasks=body.get("tasks"),
                    process_id=body.get("process_id", 1),
                )
                self._send_json(result)
            except (TypeError, ValueError, FileNotFoundError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/model-test/lns":
            try:
                method = body.get("method", "lns")
                method_key = str(method).strip().lower()
                body = {
                    **MODEL_TEST_LNS_METHOD_SOURCES.get(method_key, {}),
                    **body,
                }
                if method in {"nsga2", "nsga3"}:
                    nsga_options = {
                        key: body[key]
                        for key in NSGA_CONFIG_FIELDS
                        if key in body
                    }
                    common_options = {
                        key: body[key]
                        for key in (
                            "dataset_id",
                            "process_id",
                            "solver_root",
                            "config_path",
                            "python_executable",
                            "timeout",
                        )
                        if key in body
                    }
                    common_options["delivery_cost_dir"] = (
                        MODEL_TEST_LNS_DELIVERY_COST_DIR
                    )
                    result = self.server.manager.test_nsga_model(
                        method=method,
                        **common_options,
                        **nsga_options,
                    )
                elif method == "nco":
                    nco_options = {
                        key: body[key]
                        for key in (
                            "dataset_id",
                            "process_id",
                            "solver_root",
                            "model_path",
                            "device",
                            "num_candidates",
                            "seed",
                            "python_executable",
                            "timeout",
                        )
                        if key in body
                    }
                    nco_options["delivery_cost_dir"] = (
                        MODEL_TEST_LNS_DELIVERY_COST_DIR
                    )
                    result = self.server.manager.test_nco_model(
                        **nco_options,
                    )
                elif method_key == "lns":
                    options = {
                        key: body[key]
                        for key in DRL_LNS_CONFIG_FIELDS
                        if key in body
                    }
                    result = self.server.manager.test_lns_model(
                        dataset_id=body.get("dataset_id"),
                        process_id=body.get("process_id", 1),
                        **options,
                    )
                else:
                    raise ValueError(
                        "method must be one of: lns, nco, "
                        "nsga2, nsga3."
                    )
                persist = getattr(
                    self.server.manager,
                    "_persist_model_test_single",
                    None,
                )
                if callable(persist):
                    result["persistence"] = persist(
                        "lns",
                        result.get("dataset_id") or body.get("dataset_id"),
                        method,
                        body.get("process_id", 1),
                        result,
                    )
                self._send_json(result)
            except (TypeError, ValueError, FileNotFoundError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/model-test/hls":
            try:
                options = {
                    key: body[key]
                    for key in HLS_OPTION_FIELDS
                    if key in body
                }
                result = self.server.manager.test_hls_model(
                    dataset_id=body.get("dataset_id"),
                    seed=body.get("seed", 0),
                    method=body.get("method", "hls"),
                    **options,
                )
                persist = getattr(
                    self.server.manager,
                    "_persist_model_test_single",
                    None,
                )
                if callable(persist):
                    result["persistence"] = persist(
                        "hls",
                        result.get("dataset_id") or body.get("dataset_id"),
                        result.get("method") or body.get("method", "hls"),
                        body.get("process_id", 1),
                        result,
                    )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/model-test/construction":
            try:
                result = self.server.manager.test_construction_model(
                    dataset_id=body.get("dataset_id"),
                    method=(
                        body.get("method")
                        or "InfluenceAwareConstruct"
                    ),
                    process_id=body.get("process_id", 1),
                )
                persist = getattr(
                    self.server.manager,
                    "_persist_model_test_single",
                    None,
                )
                if callable(persist):
                    result["persistence"] = persist(
                        "construction",
                        result.get("dataset_id") or body.get("dataset_id"),
                        result.get("method")
                        or body.get("method", "InfluenceAwareConstruct"),
                        body.get("process_id", 1),
                        result,
                    )
                self._send_json(result)
            except (TypeError, ValueError, FileNotFoundError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except ConstructionError as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/jobs/submit":
            try:
                result = self.server.manager.submit_random_jobs(
                    seed=body.get("seed", 0),
                    process_id=body.get("process_id", 1),
                )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path in {"/api/jobs/cancel", "/api/orders/cancel"}:
            try:
                order_ids = body.get("order_ids")
                job_ids = body.get("job_ids")
                if order_ids:
                    result = self.server.manager.cancel_orders(
                        order_ids,
                        job_ids=job_ids,
                        process_id=body.get("process_id", 1),
                    )
                elif job_ids:
                    result = self.server.manager.cancel_jobs(
                        job_ids,
                        process_id=body.get("process_id", 1),
                    )
                else:
                    if (
                        parsed.path == "/api/orders/cancel"
                        and body.get("order_id") is not None
                    ):
                        result = self.server.manager.cancel_order(
                            body["order_id"],
                            process_id=body.get("process_id", 1),
                        )
                    else:
                        result = self.server.manager.cancel_job(
                            body.get("job_id", body.get("order_id")),
                            process_id=body.get("process_id", 1),
                        )
                self._send_json(result)
            except (TypeError, ValueError) as exc:
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=400,
                )
            except Exception as exc:
                traceback.print_exc()
                self._send_json(
                    {"success": False, "error": str(exc)},
                    status=500,
                )
            return
        if parsed.path == "/api/kg/infer":
            if not isinstance(body, dict) or "process_id" not in body or "raw_fault_class" not in body:
                self._send_json(
                    {"success": False, "error": "process_id and raw_fault_class are required."},
                    status=400,
                )
                return
            payload = self.server.manager.kg_client.infer(body, force=True)
            if payload is None:
                self._send_json(
                    {"success": False, "error": "Knowledge graph service unavailable."},
                    status=503,
                )
                return
            self._send_json(payload)
            return
        self._send_json({"error": "Not found."}, status=404)

    def _serve_static(self, request_path):
        relative = "index.html" if request_path == "/" else request_path[1:]
        candidate = (WEB_ROOT / relative).resolve()
        try:
            candidate.relative_to(WEB_ROOT.resolve())
        except ValueError:
            self.send_error(403)
            return

        if not candidate.is_file():
            self.send_error(404)
            return

        content_type = mimetypes.guess_type(candidate.name)[0]
        if content_type is None:
            content_type = "application/octet-stream"
        content = candidate.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _serve_knowledge_graph_guide(self, process):
        process_aliases = {
            "1": "冲压",
            "冲压": "冲压",
            "stamping": "冲压",
            "2": "焊装",
            "焊装": "焊装",
            "welding": "焊装",
            "3": "涂装",
            "涂装": "涂装",
            "painting": "涂装",
            "4": "总装",
            "总装": "总装",
            "assembly": "总装",
        }
        normalized_process = str(process or "").strip().lower()
        process_dir = process_aliases.get(normalized_process)
        if process_dir is None:
            self.send_error(404)
            return
        candidate = (
            KNOWLEDGE_GRAPH_ROOT
            / process_dir
            / "制造异常知识图谱_参考指南.html"
        ).resolve()
        try:
            candidate.relative_to(KNOWLEDGE_GRAPH_ROOT.resolve())
        except ValueError:
            self.send_error(403)
            return
        if not candidate.is_file():
            self.send_error(404)
            return
        content = candidate.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length == 0:
            return {}
        return json.loads(self.rfile.read(content_length))

    def _send_json(self, payload, status=200):
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, message, *args):
        return


def create_dashboard_server(host, port, manager):
    server = ThreadingHTTPServer(
        (host, int(port)),
        DashboardRequestHandler,
    )
    server.manager = manager
    thread = threading.Thread(
        target=server.serve_forever,
        name="dashboard-server",
        daemon=True,
    )
    thread.start()
    return server, thread


def resolve_dashboard_host(bind_host):
    """Return the address clients should use for the running server."""
    if bind_host not in {"", "0.0.0.0", "::"}:
        return bind_host

    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("8.8.8.8", 80))
            address = probe.getsockname()[0]
            if address and not address.startswith("127."):
                return address
        finally:
            probe.close()
    except OSError:
        pass

    try:
        address = socket.gethostbyname(socket.gethostname())
        if address and not address.startswith("127."):
            return address
    except OSError:
        pass

    return "127.0.0.1"


def serve_dashboard(
    config_path,
    host,
    port,
    speed=None,
    display_percent=None,
    real_time_step=None,
    realtime=None,
):
    """Run the dashboard until interrupted; simulations start from the UI."""
    config = load_simulator_config(config_path)
    visualization = config.get("visualization", {})
    host = host or visualization.get("host", "127.0.0.1")
    port = int(port or visualization.get("port", 8000))
    speed = (
        visualization.get("speed", 5.0)
        if speed is None
        else speed
    )
    display_percent = (
        visualization.get("display_percent", 100)
        if display_percent is None
        else display_percent
    )
    manager = SimulationManager(
        config_path=config_path,
        speed=speed,
        display_percent=display_percent,
        real_time_step=real_time_step,
        realtime=realtime,
    )
    server, thread = create_dashboard_server(host, port, manager)
    display_host = resolve_dashboard_host(host)
    print(f"WEB_DASHBOARD=http://{display_host}:{port}", flush=True)
    try:
        manager.preload_scheduler()
        thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return manager


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Launch the production simulator visualization."
    )
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Visualization speed; defaults to visualization.speed.",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    serve_dashboard(
        config_path=args.config,
        host=args.host,
        port=args.port,
        speed=args.speed,
    )


if __name__ == "__main__":
    main()
