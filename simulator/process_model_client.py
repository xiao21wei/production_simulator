"""Interface adapters for the four packaged process anomaly models."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE_TIMEOUT_SECONDS = 600.0
DEFAULT_SUITE_TIMEOUT_SECONDS = 1800.0
PROCESS_MODEL_SEEDS = (42, 142, 242)


PROCESS_MODEL_SPECS = {
    "stamping": {
        "root": PROJECT_ROOT / "冲压",
        "label": "冲压异常检测",
        "model_name": "HPF",
        "process_name": "冲压",
        "default_case_id": 1,
        "max_case_id": 422,
        "supports_mode": False,
        "supports_impact": False,
        "predict_script": "模型/run.py",
        "suite_script": "模型/run.py",
        "interface": "process_package",
        "group_mode": "row",
        "normal_indices": (2, 3, 0, 3),
        "component_names": ("冷却器", "换向阀", "液压泵", "蓄能器"),
    },
    "welding": {
        "root": PROJECT_ROOT / "焊装",
        "label": "焊装异常检测",
        "model_name": "MotorFusionNet",
        "process_name": "焊装",
        "default_case_id": 1,
        "max_case_id": 768,
        "supports_mode": False,
        "supports_impact": False,
        "predict_script": "模型/run.py",
        "suite_script": "模型/run.py",
        "interface": "process_package",
        "group_mode": "group",
        "normal_indices": (14,),
        "component_names": (),
    },
    "coating": {
        "root": PROJECT_ROOT / "涂装",
        "label": "涂装异常检测",
        "model_name": "ThermoFlow-Net",
        "process_name": "涂装",
        "default_case_id": 25,
        "max_case_id": 464,
        "supports_mode": False,
        "supports_impact": False,
        "predict_script": "模型/run.py",
        "suite_script": "模型/run.py",
        "interface": "process_package",
        "group_mode": "group",
        "normal_indices": (0,),
        "component_names": (),
    },
    "final_assembly": {
        "root": PROJECT_ROOT / "总装",
        "label": "总装异常检测",
        "model_name": "StageFusionNet",
        "process_name": "总装",
        "default_case_id": 98,
        "max_case_id": 1000,
        "supports_mode": False,
        "supports_impact": False,
        "predict_script": "模型/run.py",
        "suite_script": "模型/run.py",
        "interface": "process_package",
        "group_mode": "unit",
        "normal_indices": (0,),
        "component_names": (),
    },
}


def get_process_model_spec(kind: str) -> dict[str, Any]:
    """Return the package specification for one process model kind."""
    normalized = str(kind or "").strip().lower()
    spec = PROCESS_MODEL_SPECS.get(normalized)
    if spec is None:
        raise ValueError(
            "kind must be one of: "
            + ", ".join(sorted(PROCESS_MODEL_SPECS))
        )
    return spec


def _model_root(spec: dict[str, Any]) -> Path:
    return Path(spec["root"]) / "模型"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool):
        raise ValueError("seed must be one of 42, 142, 242.")
    try:
        value = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "seed must be one of 42, 142, 242."
        ) from exc
    if value not in PROCESS_MODEL_SEEDS:
        raise ValueError(
            "seed must be one of 42, 142, 242."
        )
    return value


def _timeout_seconds(env_name: str, default: float) -> float:
    raw = os.environ.get(env_name)
    if raw in {None, ""}:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{env_name} must be a positive number."
        ) from exc
    if value <= 0:
        raise ValueError(
            f"{env_name} must be a positive number."
        )
    return value


def _load_package_context(spec: dict[str, Any]) -> dict[str, Any]:
    model_root = _model_root(spec)
    input_dir = model_root / "数据集" / "推理输入"
    labels_path = input_dir / "labels.json"
    truth_path = input_dir / "truth.npy"
    catalog_path = model_root / "类别与图谱.csv"
    severity_path = (
        Path(spec["root"])
        / "知识图谱"
        / "工艺与严重等级索引.json"
    )
    for path in (
        labels_path,
        truth_path,
        catalog_path,
        severity_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Process model metadata not found: {path}"
            )

    labels = _read_json(labels_path)
    class_map: dict[str, dict[str, Any]] = {}
    with catalog_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label = str(row.get("模型标签") or "").strip()
            if not label:
                continue
            class_map[label] = {
                "category": str(
                    row.get("图谱类别") or label
                ).strip(),
                "case_id": str(
                    row.get("案例编号") or ""
                ).strip() or None,
                "name": str(
                    row.get("名称") or label
                ).strip(),
            }

    severity_document = _read_json(severity_path)
    case_map = {
        str(item.get("caseID")): item
        for item in severity_document.get("cases", [])
        if isinstance(item, dict) and item.get("caseID")
    }
    normal_labels = {
        labels[index][int(label_index)]
        for index, label_index in enumerate(spec["normal_indices"])
    }
    return {
        "model_root": model_root,
        "input_dir": input_dir,
        "labels": labels,
        "truth_path": truth_path,
        "class_map": class_map,
        "case_map": case_map,
        "normal_labels": normal_labels,
    }


def _display_class_name(
    label: str,
    class_map: dict[str, dict[str, Any]],
    normal_labels: set[str],
) -> str:
    if label in class_map:
        return str(class_map[label].get("name") or label)
    if label in normal_labels:
        return "正常"
    return label


def _truth_labels_for_case(
    spec: dict[str, Any],
    context: dict[str, Any],
    case_id: int,
) -> tuple[list[int], list[str]]:
    import numpy as np

    truth = np.load(context["truth_path"], allow_pickle=False)
    case_index = case_id - 1
    if case_index < 0 or case_index >= truth.shape[0]:
        raise ValueError(
            f"case_id must be between 1 and {truth.shape[0]}."
        )
    values = truth[case_index]
    if getattr(values, "ndim", 0) == 0:
        indices = [int(values)]
    else:
        indices = [int(value) for value in values]
    labels = context["labels"]
    if len(indices) != len(labels):
        raise ValueError(
            f"Truth shape does not match labels for {spec['label']}."
        )
    true_labels = [
        labels[index][label_index]
        for index, label_index in enumerate(indices)
    ]
    return indices, [str(label) for label in true_labels]


def _select_case_arrays(
    spec: dict[str, Any],
    arrays: dict[str, Any],
    case_id: int,
) -> tuple[dict[str, Any], int]:
    """Build the smallest valid input subset for one displayed case."""
    import numpy as np

    case_index = int(case_id) - 1
    if case_index < 0:
        raise ValueError("case_id must be positive.")
    group_mode = spec.get("group_mode")
    if group_mode == "row":
        if "ix" in arrays and case_index >= len(arrays["ix"]):
            raise ValueError(
                f"case_id must be between 1 and {len(arrays['ix'])}."
            )
        subset = {
            key: value[case_index : case_index + 1]
            for key, value in arrays.items()
        }
        return subset, 0

    if group_mode == "group":
        groups = arrays.get("group")
        if groups is None or case_index >= len(groups):
            raise ValueError(
                "case_id must be between 1 and "
                f"{len(groups) if groups is not None else 0}."
            )
        target_group = groups[case_index]
        members = np.flatnonzero(groups == target_group)
        if len(members) == 0:
            raise ValueError("Selected case has no same-source group.")
        subset = {
            key: value[members]
            for key, value in arrays.items()
        }
        selected_row = int(
            np.flatnonzero(members == case_index)[0]
        )
        return subset, selected_row

    if group_mode == "unit":
        required = {"x", "ranges", "unit", "pos", "part"}
        if not required.issubset(arrays):
            raise ValueError(
                "Assembly package input is missing required fields."
            )
        part = arrays["part"]
        unit = arrays["unit"]
        pos = arrays["pos"]
        if case_index >= len(part):
            raise ValueError(
                f"case_id must be between 1 and {len(part)}."
            )
        item_index = case_index // 2
        target_unit = unit[item_index]
        members = np.flatnonzero(unit == target_unit)
        members = members[
            np.argsort(pos[members], kind="stable")
        ]
        if len(members) != 10:
            raise ValueError(
                "Assembly unit must contain 10 continuous workpieces."
            )
        old_operation_order = []
        rows_by_operation: dict[int, list[int]] = {}
        for item in members:
            for offset in (0, 1):
                operation = int(item) * 2 + offset
                old_operation_order.append(operation)
                rows_by_operation[operation] = []
        for row_index, row in enumerate(arrays["ranges"]):
            operation = int(row[0])
            if operation in rows_by_operation:
                rows_by_operation[operation].append(row_index)
        if any(
            not rows_by_operation[operation]
            for operation in old_operation_order
        ):
            raise ValueError(
                "Assembly package is missing operation step ranges."
            )

        x_source = arrays["x"]
        chunks = []
        new_ranges = []
        offset = 0
        for new_operation, old_operation in enumerate(
            old_operation_order
        ):
            for row_index in rows_by_operation[old_operation]:
                _, step, start, stop = arrays["ranges"][row_index]
                start = int(start)
                stop = int(stop)
                if stop <= start:
                    raise ValueError(
                        "Assembly range must have positive length."
                    )
                chunk = x_source[start:stop]
                chunks.append(chunk)
                length = stop - start
                new_ranges.append(
                    [new_operation, int(step), offset, offset + length]
                )
                offset += length

        pos_subset = pos[members]
        subset = {
            "x": np.concatenate(chunks, axis=0),
            "ranges": np.asarray(
                new_ranges,
                dtype=arrays["ranges"].dtype,
            ),
            "unit": unit[members],
            "pos": pos_subset,
            "part": np.repeat(pos_subset, 2),
        }
        selected_item_position = int(
            np.flatnonzero(members == item_index)[0]
        )
        selected_row = (
            selected_item_position * 2 + (case_index % 2)
        )
        return subset, selected_row

    raise ValueError(
        f"Unsupported process model group mode: {group_mode}"
    )


def _run_package_script(
    spec: dict[str, Any],
    *,
    seed: int,
    output_path: Path,
    input_path: Path | None = None,
    evaluate: bool = False,
    timeout_seconds: float,
    python_executable: str | None = None,
) -> dict[str, Any]:
    model_root = _model_root(spec)
    script = model_root / "run.py"
    if not script.is_file():
        raise FileNotFoundError(
            f"Process model script not found: {script}"
        )
    executable = (
        python_executable
        or os.environ.get("PROCESS_MODEL_PYTHON")
        or sys.executable
    )
    command = [
        str(executable),
        str(script),
        "--process",
        str(spec["process_name"]),
        "--seed",
        str(seed),
        "--output",
        str(output_path),
    ]
    if input_path is not None:
        command.extend(["--input", str(input_path)])
    if evaluate:
        command.append("--evaluate")

    environment = os.environ.copy()
    environment.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        completed = subprocess.run(
            command,
            cwd=model_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=environment,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{spec['label']} exceeded "
            f"{timeout_seconds:g}s."
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"Could not start {spec['label']}: {exc}"
        ) from exc

    if completed.returncode != 0:
        detail = (
            completed.stderr.strip()
            or completed.stdout.strip()
            or "unknown model inference error"
        )
        raise RuntimeError(detail[-4000:])
    if not output_path.is_file():
        raise RuntimeError(
            f"{spec['label']} produced no result file."
        )
    report = _read_json(output_path)
    if not isinstance(report, dict) or not isinstance(
        report.get("结果"), list
    ):
        raise RuntimeError(
            f"{spec['label']} returned an invalid result payload."
        )
    return report


def _normalize_case_payload(
    kind: str,
    spec: dict[str, Any],
    case_id: int,
    seed: int,
    report: dict[str, Any],
    selected_row: int,
    context: dict[str, Any],
    true_labels: list[str],
) -> dict[str, Any]:
    results = report.get("结果", [])
    selected = next(
        (
            row
            for row in results
            if int(row.get("输入行", -1)) == int(selected_row)
        ),
        None,
    )
    if selected is None:
        raise RuntimeError(
            f"{spec['label']} did not return the selected case row."
        )

    labels = context["labels"]
    class_map = context["class_map"]
    case_map = context["case_map"]
    normal_labels = context["normal_labels"]
    top1 = [str(value) for value in selected.get("Top1", [])]
    top5 = [
        item
        for item in selected.get("Top5", [])
        if isinstance(item, dict)
    ]
    diagnosis_entries = [
        item
        for item in selected.get("诊断", [])
        if isinstance(item, dict)
    ]

    top1_display_parts = []
    if len(labels) > 1:
        component_names = spec.get("component_names") or ()
        for index, label in enumerate(top1):
            component = (
                component_names[index]
                if index < len(component_names)
                else f"部件{index + 1}"
            )
            top1_display_parts.append(
                f"{component}："
                f"{_display_class_name(label, class_map, normal_labels)}"
            )
    elif top1:
        top1_display_parts.append(
            _display_class_name(
                top1[0],
                class_map,
                normal_labels,
            )
        )
    top1_display = "；".join(top1_display_parts) or "正常"

    diagnosis_text = "；".join(
        str(
            item.get("名称")
            or item.get("图谱类别")
            or ""
        )
        for item in diagnosis_entries
        if item.get("名称") or item.get("图谱类别")
    ) or "正常"

    top_k = []
    for rank, item in enumerate(top5[:5], start=1):
        label = str(item.get("类别") or "")
        try:
            score = float(item.get("分数"))
        except (TypeError, ValueError):
            score = None
        top_k.append(
            {
                "rank": rank,
                "label": label,
                "diagnosis": _display_class_name(
                    label,
                    class_map,
                    normal_labels,
                ),
                "score": score,
                "caseID": item.get("案例"),
                "isTrueLabel": label in true_labels,
            }
        )

    score = None
    if len(top1) == 1:
        matched = next(
            (
                item["score"]
                for item in top_k
                if item["label"] == top1[0]
                and item.get("score") is not None
            ),
            None,
        )
        if matched is not None:
            score = matched
        elif top_k and top_k[0].get("score") is not None:
            score = top_k[0]["score"]

    top5_labels = {item["label"] for item in top_k}
    if len(labels) > 1:
        top1_hit = top1 == true_labels
        required_true = {
            label
            for label in true_labels
            if label not in normal_labels
        }
        top5_hit = required_true.issubset(top5_labels)
    else:
        top1_hit = bool(top1 and top1[0] == true_labels[0])
        top5_hit = bool(true_labels and true_labels[0] in top5_labels)

    abnormal_true = [
        label
        for label in true_labels
        if label not in normal_labels
    ]
    true_diagnosis = "；".join(
        _display_class_name(label, class_map, normal_labels)
        for label in abnormal_true
    ) or "正常"

    first_diagnosis = (
        diagnosis_entries[0] if diagnosis_entries else {}
    )
    case_id_ref = first_diagnosis.get("案例")
    case_meta = case_map.get(str(case_id_ref), {})
    control = {
        "caseID": case_id_ref,
        "severityGrade": case_meta.get("severityGrade"),
        "severityLevel": case_meta.get("severityLevel"),
        "referenceMeasures": list(
            first_diagnosis.get("参考措施") or []
        ),
    }

    prediction = {
        "model_name": spec["model_name"],
        "model_display_name": spec["model_name"],
        "label": top1[0] if len(top1) == 1 else None,
        "top1": top1,
        "top1_display": top1_display,
        "diagnosis": diagnosis_text,
        "is_abnormal": bool(diagnosis_entries),
        "top_k": top_k,
        "control": control,
        "diagnosis_entries": diagnosis_entries,
        "top1_hit": bool(top1_hit),
        "top5_hit": bool(top5_hit),
    }
    if score is not None:
        prediction["score"] = score

    package_meta = {
        "process": report.get("工艺") or spec["process_name"],
        "version": report.get("方案"),
        "seed": report.get("种子", seed),
        "description": report.get("说明"),
    }
    return {
        "success": True,
        "test_type": kind,
        "model_name": spec["label"],
        "case_id": case_id,
        "seed": seed,
        "mode": None,
        "impact": None,
        "source": "process_package",
        "result": {
            "id": case_id,
            "case_id": case_id,
            "predictions": [prediction],
            "true_label": (
                true_labels[0] if len(true_labels) == 1 else None
            ),
            "true_labels": true_labels,
            "true_diagnosis": true_diagnosis,
            "selected_row": int(selected_row),
            "package": package_meta,
            "package_report": report,
        },
    }


def _normalize_suite_payload(
    kind: str,
    spec: dict[str, Any],
    seed: int,
    report: dict[str, Any],
) -> dict[str, Any]:
    metrics = report.get("评测")
    if not isinstance(metrics, dict):
        raise RuntimeError(
            f"{spec['label']} returned no evaluation metrics."
        )
    results = report.get("结果") or []
    sample_count = len(results)
    evaluated_count = int(
        metrics.get("计分数") or sample_count
    )
    if evaluated_count <= 0:
        raise RuntimeError(
            f"{spec['label']} evaluated no samples."
        )
    top1_hits = int(metrics.get("Top1命中") or 0)
    top5_hits = int(metrics.get("Top5命中") or 0)
    top1_accuracy = round(
        top1_hits / evaluated_count * 100.0,
        4,
    )
    top5_accuracy = round(
        top5_hits / evaluated_count * 100.0,
        4,
    )
    complete_diagnosis_mode = kind == "stamping"
    method = {
        "name": spec["model_name"],
        "display_name": spec["model_name"],
        "method": kind,
        "top1_count": top1_hits,
        "top5_count": top5_hits,
        "top1_accuracy": top1_accuracy,
        "top5_accuracy": top5_accuracy,
        "sample_count": sample_count,
        "evaluated_count": evaluated_count,
        "passed": (
            top1_accuracy >= 75.0
            and top5_accuracy >= 95.0
        ),
    }
    if complete_diagnosis_mode:
        method.update(
            {
                "diagnosis_count": evaluated_count,
                "diagnosis_hits": top1_hits,
                "diagnosis_accuracy": top1_accuracy,
                "top5_full_coverage_count": top5_hits,
                "top5_full_coverage": top5_accuracy,
                "abnormal_count": evaluated_count,
            }
        )
    return {
        "success": True,
        "test_type": f"{kind}_suite",
        "model_name": spec["label"],
        "source": "process_package",
        "result": {
            "seed": seed,
            "seed_label": "训练种子",
            "sample_count": sample_count,
            "evaluated_count": evaluated_count,
            "targets": {
                "diagnosis_percent": 75.0,
                "top5_full_coverage_percent": 95.0,
                "top1_percent": 75.0,
                "top5_percent": 95.0,
            },
            "metric_mode": (
                "complete_diagnosis_top5_full_coverage"
                if complete_diagnosis_mode
                else "top1_top5"
            ),
            "methods": [method],
            "package": {
                "process": (
                    report.get("工艺")
                    or spec["process_name"]
                ),
                "version": report.get("方案"),
                "seed": report.get("种子", seed),
                "description": report.get("说明"),
            },
            "raw_metrics": dict(metrics),
        },
    }


def run_process_model_case(
    kind: str,
    case_id: int,
    *,
    seed: int = 42,
    timeout: float | None = None,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Run one process package on the smallest valid same-source group."""
    spec = get_process_model_spec(kind)
    normalized_kind = str(kind).strip().lower()
    if isinstance(case_id, bool):
        raise ValueError("case_id must be an integer.")
    try:
        normalized_case_id = int(case_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("case_id must be an integer.") from exc
    if not 1 <= normalized_case_id <= int(spec["max_case_id"]):
        raise ValueError(
            f"case_id must be between 1 and {spec['max_case_id']}."
        )
    normalized_seed = _validate_seed(seed)
    context = _load_package_context(spec)
    input_path = context["input_dir"] / "input.npz"
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Process model input not found: {input_path}"
        )
    _, true_labels = _truth_labels_for_case(
        spec,
        context,
        normalized_case_id,
    )

    import numpy as np

    with np.load(input_path, allow_pickle=False) as archive:
        arrays = {
            key: archive[key]
            for key in archive.files
        }
    subset, selected_row = _select_case_arrays(
        spec,
        arrays,
        normalized_case_id,
    )
    del arrays
    timeout_seconds = (
        float(timeout)
        if timeout is not None
        else _timeout_seconds(
            "PROCESS_MODEL_CASE_TIMEOUT",
            DEFAULT_CASE_TIMEOUT_SECONDS,
        )
    )
    with tempfile.TemporaryDirectory(
        prefix=f"process_model_{normalized_kind}_"
    ) as temp_dir:
        root = Path(temp_dir)
        case_input_path = root / "case_input.npz"
        output_path = root / "case_result.json"
        np.savez(case_input_path, **subset)
        del subset
        report = _run_package_script(
            spec,
            seed=normalized_seed,
            output_path=output_path,
            input_path=case_input_path,
            timeout_seconds=timeout_seconds,
            python_executable=python_executable,
        )

    return _normalize_case_payload(
        normalized_kind,
        spec,
        normalized_case_id,
        normalized_seed,
        report,
        selected_row,
        context,
        true_labels,
    )


def run_process_model_suite(
    kind: str,
    *,
    seed: int = 42,
    timeout: float | None = None,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Run the built-in full evaluation for one process package."""
    spec = get_process_model_spec(kind)
    normalized_kind = str(kind).strip().lower()
    normalized_seed = _validate_seed(seed)
    context = _load_package_context(spec)
    input_path = context["input_dir"] / "input.npz"
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Process model input not found: {input_path}"
        )
    timeout_seconds = (
        float(timeout)
        if timeout is not None
        else _timeout_seconds(
            "PROCESS_MODEL_SUITE_TIMEOUT",
            DEFAULT_SUITE_TIMEOUT_SECONDS,
        )
    )
    with tempfile.TemporaryDirectory(
        prefix=f"process_model_suite_{normalized_kind}_"
    ) as temp_dir:
        output_path = Path(temp_dir) / "suite_result.json"
        report = _run_package_script(
            spec,
            seed=normalized_seed,
            output_path=output_path,
            evaluate=True,
            timeout_seconds=timeout_seconds,
            python_executable=python_executable,
        )
    return _normalize_suite_payload(
        normalized_kind,
        spec,
        normalized_seed,
        report,
    )
