"""Knowledge-graph based anomaly disposal decision support.

This module is intentionally placed inside ``knowledge_graph`` so the current
simulator can later import the decision function and replace the simple
``anomaly_type -> disposal action`` mapping with a knowledge-graph assisted
mapping.  The function does not mutate simulator state; it only returns a
structured decision proposal.
"""

from __future__ import annotations

import json
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


KG_ROOT = Path(__file__).resolve().parent

ALL_PROCESSES = ("冲压", "焊装", "涂装", "总装")


class DisposalMethod(str, Enum):
    """Candidate anomaly disposal methods understood by this decision layer."""

    NO_ACTION = "no_action"
    WAIT = "wait"
    MIGRATE = "migrate"
    REOPTIMIZE = "reoptimize"
    DEGRADED_CONTINUE = "degraded_continue"


METHOD_LABELS_ZH: Dict[str, str] = {
    DisposalMethod.NO_ACTION.value: "不处置/观察",
    DisposalMethod.WAIT.value: "工序等待原机恢复",
    DisposalMethod.MIGRATE.value: "工序迁移到替代机器",
    DisposalMethod.REOPTIMIZE.value: "触发重调度",
    DisposalMethod.DEGRADED_CONTINUE.value: "设备降额继续加工",
}

ANOMALY_TYPE_ALIASES: Dict[str, str] = {
    "long_failure": "long_failure",
    "long": "long_failure",
    "long_downtime": "long_failure",
    "failure": "long_failure",
    "short_failure": "short_failure",
    "short": "short_failure",
    "short_downtime": "short_failure",
    "medium_failure": "medium_failure",
    "medium": "medium_failure",
    "medium_downtime": "medium_failure",
    "degraded": "degraded",
    "efficiency_loss": "degraded",
    "performance_degraded": "degraded",
}

PROCESS_ALIASES: Dict[str, str] = {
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

PROCESS_CODES: Dict[str, str] = {
    "冲压": "Stamping",
    "焊装": "Welding",
    "涂装": "Painting",
    "总装": "Assembly",
}

DEFAULT_SEVERITY_BY_ANOMALY: Dict[str, str] = {
    "short_failure": "L2",
    "medium_failure": "L3",
    "long_failure": "L3",
    "degraded": "L1",
}

IMPACT_SCOPE_ALIASES: Dict[str, str] = {
    "none": "none",
    "no_impact": "none",
    "无影响": "none",
    "未影响": "none",
    "current_station": "current_station",
    "current_machine": "current_station",
    "当前工位": "current_station",
    "本工位": "current_station",
    "单工位": "current_station",
    "local": "current_station",
    "transferred_products": "transferred_products",
    "transferred": "transferred_products",
    "已转序": "transferred_products",
    "批次受影响": "transferred_products",
    "batch_affected": "transferred_products",
    "safety_critical": "safety_critical",
    "安全相关": "safety_critical",
    "重大安全": "safety_critical",
}


def _normalize_anomaly_type(value: Any) -> str:
    if isinstance(value, DisposalMethod):
        raise ValueError("anomaly_type should be a machine anomaly type, not a disposal method.")
    if value is None or isinstance(value, bool):
        raise ValueError("anomaly_type must be one of: long_failure, short_failure, medium_failure, degraded.")
    normalized = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if normalized not in ANOMALY_TYPE_ALIASES:
        raise ValueError(
            "anomaly_type must be one of: long_failure, short_failure, medium_failure, degraded."
        )
    return ANOMALY_TYPE_ALIASES[normalized]


def _normalize_process(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("process must be a process id, process name, or process code.")
    if isinstance(value, int):
        value = str(value)
    normalized = str(value).strip().lower()
    if normalized not in PROCESS_ALIASES:
        raise ValueError(
            "process must be one of: 冲压/Stamping, 焊装/Welding, 涂装/Painting, 总装/Assembly."
        )
    return PROCESS_ALIASES[normalized]


def _normalize_severity(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("severity_grade must be one of L1, L2, L3, L4.")
    if isinstance(value, int):
        if not 1 <= value <= 4:
            raise ValueError("severity_grade must be one of L1, L2, L3, L4.")
        return f"L{value}"
    normalized = str(value).strip().upper()
    if normalized in {"1", "L1", "一级", "轻微"}:
        return "L1"
    if normalized in {"2", "L2", "二级", "一般"}:
        return "L2"
    if normalized in {"3", "L3", "三级", "严重"}:
        return "L3"
    if normalized in {"4", "L4", "四级", "重大"}:
        return "L4"
    raise ValueError("severity_grade must be one of L1, L2, L3, L4.")


def _normalize_duration(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("duration must be a non-negative number.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("duration must be a non-negative number.") from exc
    if numeric < 0:
        raise ValueError("duration must be a non-negative number.")
    return numeric


def _as_optional_bool(value: Any, field_name: str) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "有", "是", "可用", "可以"}:
            return True
        if normalized in {"false", "0", "no", "n", "无", "否", "不可用", "不可以"}:
            return False
    raise ValueError(f"{field_name} must be a boolean.")


def _normalize_impact_scope(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("impact_scope must be a string.")
    normalized = str(value).strip().lower()
    if normalized not in IMPACT_SCOPE_ALIASES:
        raise ValueError(
            "impact_scope must be one of: none, current_station, "
            "transferred_products, safety_critical."
        )
    return IMPACT_SCOPE_ALIASES[normalized]


def _normalize_affected_task_count(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("affected_task_count must be a non-negative integer.")
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("affected_task_count must be a non-negative integer.") from exc
    if count < 0:
        raise ValueError("affected_task_count must be a non-negative integer.")
    return count


def _index_path(process: str) -> Path:
    return KG_ROOT / process / "工艺与严重等级索引.json"


@lru_cache(maxsize=8)
def _load_index(process: str) -> Dict[str, Any]:
    path = _index_path(process)
    if not path.exists():
        raise FileNotFoundError(f"Knowledge graph index not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _anomalydata_paths(process: str) -> Tuple[Path, ...]:
    directory = KG_ROOT / process / "Anomalydata"
    if not directory.exists():
        return tuple()
    return tuple(sorted(directory.glob("*.json")))


@lru_cache(maxsize=16)
def _load_anomalydata_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_process_anomalydata(process: str) -> List[Dict[str, Any]]:
    datasets: List[Dict[str, Any]] = []
    for path in _anomalydata_paths(process):
        datasets.append(_load_anomalydata_file(str(path)))
    return datasets


def _processes_to_search(process: Optional[str]) -> Tuple[str, ...]:
    if process is not None:
        return (process,)
    return ALL_PROCESSES


def _scenario_binding_condition(process: str, case: Mapping[str, Any]) -> str:
    index = _load_index(process)
    case_id = case.get("caseID")
    severity_grade = case.get("severityGrade")
    scenarios = index.get("representativeSchedulingScenarios", [])
    for scenario in scenarios:
        if scenario.get("caseID") == case_id:
            return str(scenario.get("scenarioBindingCondition") or "")
    for scenario in scenarios:
        if scenario.get("severityGrade") == severity_grade:
            return str(scenario.get("scenarioBindingCondition") or "")
    return str(case.get("severityAssessmentBasis") or "")


def _case_sort_key(item: Tuple[str, Mapping[str, Any]], severity: Optional[str]) -> Tuple[int, int, str]:
    process, case = item
    score = 0
    if severity and case.get("severityGrade") == severity:
        score -= 10
    if case.get("severityGrade") == severity:
        score -= 5
    return (score, str(case.get("caseID") or ""), process)


def _find_matched_cases(
    *,
    process: Optional[str],
    severity: Optional[str],
    candidate_id: Optional[str],
    source_label: Optional[str],
    business_domain: Optional[str],
) -> List[Tuple[str, Mapping[str, Any]]]:
    candidate_label = candidate_id or source_label
    matched: List[Tuple[str, Mapping[str, Any]]] = []
    for current_process in _processes_to_search(process):
        index = _load_index(current_process)
        cases = index.get("cases", [])
        source_mapping = index.get("sourceLabelToCases") or {}
        mapped_case_ids = set()
        if candidate_label:
            mapped_case_ids.update(
                str(case_id)
                for case_id in source_mapping.get(candidate_label, [])
                if case_id is not None
            )
        for case in cases:
            case_id = str(case.get("caseID") or "")
            case_candidate = str(case.get("candidateID") or "")
            case_source = str(case.get("sourceLabel") or "")
            if candidate_label and (
                case_candidate == candidate_label
                or case_source == candidate_label
                or case_id in mapped_case_ids
            ):
                matched.append((current_process, case))
                continue
            if candidate_label:
                continue
            if severity and case.get("severityGrade") != severity:
                continue
            if business_domain and case.get("businessDomain") != business_domain:
                continue
            matched.append((current_process, case))

    if not matched and candidate_label:
        # Some process indexes do not contain candidateID/sourceLabel, while
        # the full Anomalydata samples do. Resolve those labels through the
        # sample AnomalyEvent attributes before falling back to severity-only
        # matching.
        for current_process in _processes_to_search(process):
            case_ids = _candidate_case_ids_from_anomalydata(
                current_process,
                candidate_label,
            )
            if not case_ids:
                continue
            index = _load_index(current_process)
            for case in index.get("cases", []):
                if str(case.get("caseID") or "") in case_ids:
                    matched.append((current_process, case))

    if not matched and candidate_label:
        # Fall back to process/severity matches when the label is not present.
        for current_process in _processes_to_search(process):
            index = _load_index(current_process)
            for case in index.get("cases", []):
                if severity and case.get("severityGrade") != severity:
                    continue
                if business_domain and case.get("businessDomain") != business_domain:
                    continue
                matched.append((current_process, case))

    deduplicated: List[Tuple[str, Mapping[str, Any]]] = []
    seen_case_ids: set[str] = set()
    for process_name, case in matched:
        case_id = str(case.get("caseID") or "")
        identity = (process_name, case_id)
        if identity in seen_case_ids:
            continue
        seen_case_ids.add(identity)
        deduplicated.append((process_name, case))

    deduplicated.sort(key=lambda item: _case_sort_key(item, severity))
    return deduplicated[:5]


def _entity_by_type(
    entities: Iterable[Mapping[str, Any]],
    type_name: str,
) -> Optional[Mapping[str, Any]]:
    for entity in entities:
        if type_name in set(entity.get("rdf:type", [])):
            return entity
    return None


def _candidate_case_ids_from_anomalydata(
    process: str,
    candidate_label: str,
) -> set[str]:
    """Return sample case IDs whose AnomalyEvent.candidateID matches."""
    case_ids: set[str] = set()
    for dataset in _load_process_anomalydata(process):
        for sample in dataset.get("samples", []):
            output = sample.get("output", {})
            anomaly = _entity_by_type(output.get("entities", []), "AnomalyEvent")
            if anomaly is None:
                continue
            attributes = anomaly.get("attributes", {})
            if str(attributes.get("candidateID") or "") == candidate_label:
                sample_id = str(sample.get("id") or "")
                if sample_id:
                    case_ids.add(sample_id)
    return case_ids


def _extract_case_detail(process: str, case_id: str) -> Dict[str, Any]:
    detail: Dict[str, Any] = {}
    for dataset in _load_process_anomalydata(process):
        for sample in dataset.get("samples", []):
            if str(sample.get("id") or "") != case_id:
                continue
            output = sample.get("output", {})
            entities = output.get("entities", [])
            anomaly = _entity_by_type(entities, "AnomalyEvent")
            anomaly_attributes = (
                anomaly.get("attributes", {}) if anomaly is not None else {}
            )
            world = output.get("world", {})
            operating_context = world.get("operatingContext", {})

            resolution_measures = []
            for entity in entities:
                types = set(entity.get("rdf:type", []))
                if "ResolutionMeasure" not in types:
                    continue
                attributes = entity.get("attributes", {})
                resolution_measures.append(
                    {
                        "measure_id": attributes.get("measureID"),
                        "measure_name": attributes.get("measureName"),
                        "category": attributes.get("measureCategory"),
                        "action_type": attributes.get("actionType"),
                        "description": attributes.get("measureDescription"),
                        "target_object": attributes.get("targetObject"),
                        "execution_status": attributes.get("executionStatus"),
                    }
                )

            containment_measure = next(
                (
                    item.get("description")
                    for item in resolution_measures
                    if item.get("category") == "Mitigation"
                ),
                None,
            )
            primary_measure_id = anomaly_attributes.get("primaryMeasureID")
            primary_measure = next(
                (
                    item.get("description")
                    for item in resolution_measures
                    if item.get("measure_id") == primary_measure_id
                ),
                None,
            )

            recovery_prerequisite = _entity_by_type(
                entities,
                "RecoveryPrerequisite",
            )
            prerequisites = (
                recovery_prerequisite.get("attributes", {}).get("requirements", [])
                if recovery_prerequisite is not None
                else []
            )
            plan_revision = _entity_by_type(entities, "PlanRevision")
            plan_revision_reason = (
                plan_revision.get("attributes", {}).get("reason")
                if plan_revision is not None
                else None
            )
            source_reference = world.get("sourceReference", {})

            detail = {
                "case_id": case_id,
                "process": process,
                "process_code": PROCESS_CODES.get(process),
                "anomaly_name": anomaly_attributes.get("displayName"),
                "primary_type": anomaly_attributes.get("primaryType"),
                "candidate_id": anomaly_attributes.get("candidateID"),
                "actual_impact": operating_context.get("actualImpact"),
                "severity_grade": anomaly_attributes.get("severityGrade"),
                "severity_assessment_basis": anomaly_attributes.get(
                    "severityAssessmentBasis"
                ),
                "containment_measure": containment_measure,
                "primary_measure": primary_measure,
                "recovery_prerequisites": prerequisites,
                "plan_revision_reason": plan_revision_reason,
                "source_reference": source_reference,
                "resolution_measures": resolution_measures,
            }
            break
        if detail:
            break
    return detail


def _select_severity(
    anomaly_type: str,
    explicit_severity: Optional[str],
    matched_cases: Sequence[Tuple[str, Mapping[str, Any]]],
) -> str:
    if explicit_severity is not None:
        return explicit_severity
    if matched_cases:
        grades = {
            str(case.get("severityGrade") or "")
            for _, case in matched_cases
            if str(case.get("severityGrade") or "")
        }
        if len(grades) == 1:
            return next(iter(grades))
    return DEFAULT_SEVERITY_BY_ANOMALY[anomaly_type]


def _score_methods(
    *,
    anomaly_type: str,
    severity: str,
    impact_scope: Optional[str],
    has_alternative_machine: Optional[bool],
    safety_critical: bool,
    affected_task_count: Optional[int],
) -> Dict[str, int]:
    scores = {method.value: 0 for method in DisposalMethod}

    if anomaly_type == "short_failure":
        scores[DisposalMethod.WAIT.value] += 35
        scores[DisposalMethod.NO_ACTION.value] += 10
        scores[DisposalMethod.MIGRATE.value] += 10
    elif anomaly_type == "medium_failure":
        scores[DisposalMethod.WAIT.value] += 25
        scores[DisposalMethod.MIGRATE.value] += 25
        scores[DisposalMethod.REOPTIMIZE.value] += 5
    elif anomaly_type == "long_failure":
        scores[DisposalMethod.REOPTIMIZE.value] += 80
        scores[DisposalMethod.WAIT.value] += 0
        scores[DisposalMethod.MIGRATE.value] += 0
    elif anomaly_type == "degraded":
        scores[DisposalMethod.DEGRADED_CONTINUE.value] += 80
        scores[DisposalMethod.NO_ACTION.value] += 0
        scores[DisposalMethod.WAIT.value] += 0

    severity_weights = {
        "L1": {
            DisposalMethod.NO_ACTION.value: 30,
            DisposalMethod.WAIT.value: 15,
        },
        "L2": {
            DisposalMethod.WAIT.value: 30,
            DisposalMethod.MIGRATE.value: 20,
        },
        "L3": {
            DisposalMethod.MIGRATE.value: 30,
            DisposalMethod.REOPTIMIZE.value: 25,
            DisposalMethod.WAIT.value: 10,
        },
        "L4": {
            DisposalMethod.REOPTIMIZE.value: 50,
            DisposalMethod.NO_ACTION.value: -20,
            DisposalMethod.MIGRATE.value: -10,
            DisposalMethod.DEGRADED_CONTINUE.value: -30,
        },
    }
    for method, weight in severity_weights.get(severity, {}).items():
        scores[method] += weight

    if impact_scope == "none":
        scores[DisposalMethod.NO_ACTION.value] += 25
        scores[DisposalMethod.REOPTIMIZE.value] -= 15
    elif impact_scope == "current_station":
        scores[DisposalMethod.WAIT.value] += 20
        scores[DisposalMethod.MIGRATE.value] += 15
    elif impact_scope == "transferred_products":
        scores[DisposalMethod.REOPTIMIZE.value] += 30
        scores[DisposalMethod.MIGRATE.value] += 10
    elif impact_scope == "safety_critical":
        scores[DisposalMethod.REOPTIMIZE.value] += 40
        scores[DisposalMethod.NO_ACTION.value] -= 30
        scores[DisposalMethod.DEGRADED_CONTINUE.value] -= 30

    if has_alternative_machine is True:
        scores[DisposalMethod.MIGRATE.value] += 25
    elif has_alternative_machine is False:
        scores[DisposalMethod.MIGRATE.value] = -1000
    elif anomaly_type == "medium_failure":
        # Without runtime information, prefer the safe fallback and expose
        # migrate as a conditional candidate.
        scores[DisposalMethod.MIGRATE.value] -= 25

    if affected_task_count is not None:
        if affected_task_count > 5:
            scores[DisposalMethod.REOPTIMIZE.value] += 25
        elif affected_task_count > 1:
            scores[DisposalMethod.REOPTIMIZE.value] += 15

    if safety_critical:
        scores[DisposalMethod.REOPTIMIZE.value] += 40
        scores[DisposalMethod.NO_ACTION.value] -= 50
        scores[DisposalMethod.DEGRADED_CONTINUE.value] -= 50

    return scores


def _method_reasons(
    *,
    anomaly_type: str,
    severity: str,
    impact_scope: Optional[str],
    has_alternative_machine: Optional[bool],
    safety_critical: bool,
    affected_task_count: Optional[int],
) -> Dict[str, List[str]]:
    reasons: Dict[str, List[str]] = {
        method.value: [] for method in DisposalMethod
    }
    common_anomaly_reason = {
        "short_failure": "短故障通常优先等待原设备恢复",
        "medium_failure": "中故障优先尝试迁移到可用替代机器，否则等待",
        "long_failure": "长故障需要重调度未完成工序",
        "degraded": "设备降额运行时优先保持继续加工并延长加工时间",
    }
    for method, reasons_for_method in reasons.items():
        if common_anomaly_reason.get(anomaly_type):
            reasons_for_method.append(
                f"设备异常类型为 {anomaly_type}："
                + common_anomaly_reason[anomaly_type]
            )
    reasons[DisposalMethod.NO_ACTION.value].append(
        "影响尚未形成或仅限首件/准备阶段时可暂缓处置"
    )
    reasons[DisposalMethod.WAIT.value].append(
        "影响限于当前工位且原设备可恢复时，工序等待是低扰动方案"
    )
    reasons[DisposalMethod.MIGRATE.value].append(
        "存在可用替代机器时可减少等待，同时需要考虑运输时间"
    )
    reasons[DisposalMethod.REOPTIMIZE.value].append(
        "影响范围较大、已转序产品或安全风险较高时，应重新生成调度计划"
    )
    reasons[DisposalMethod.DEGRADED_CONTINUE.value].append(
        "设备未完全停机时可在降额条件下继续加工"
    )
    if severity:
        reasons[DisposalMethod.WAIT.value].append(f"知识图谱严重等级为 {severity}")
        reasons[DisposalMethod.MIGRATE.value].append(
            f"知识图谱严重等级为 {severity}"
        )
        reasons[DisposalMethod.REOPTIMIZE.value].append(
            f"知识图谱严重等级为 {severity}"
        )
    if impact_scope == "transferred_products":
        reasons[DisposalMethod.REOPTIMIZE.value].append("存在已转序产品，需要追溯并重新排程")
    if safety_critical:
        reasons[DisposalMethod.REOPTIMIZE.value].append("涉及安全相关功能，应优先隔离并重调度")
    if has_alternative_machine is True:
        reasons[DisposalMethod.MIGRATE.value].append("运行时已确认存在可用替代机器")
    elif has_alternative_machine is False:
        reasons[DisposalMethod.MIGRATE.value].append("无可用替代机器，迁移不可执行")
    if affected_task_count and affected_task_count > 1:
        reasons[DisposalMethod.REOPTIMIZE.value].append(
            f"受影响任务数量为 {affected_task_count}，建议重调度"
        )
    return reasons


def decide_anomaly_disposal(
    anomaly_type: str,
    duration: float,
    *,
    process: Optional[Any] = None,
    severity_grade: Optional[Any] = None,
    impact_scope: Optional[Any] = None,
    has_alternative_machine: Optional[Any] = None,
    safety_critical: Optional[Any] = None,
    affected_task_count: Optional[Any] = None,
    candidate_id: Optional[str] = None,
    source_label: Optional[str] = None,
    business_domain: Optional[str] = None,
    machine_id: Optional[Any] = None,
    available_machine_ids: Optional[Sequence[Any]] = None,
    include_case_details: bool = True,
    knowledge_root: Optional[Any] = None,
) -> Dict[str, Any]:
    """Decide anomaly disposal methods with knowledge-graph support.

    Parameters
    ----------
    anomaly_type:
        Current device anomaly type: ``long_failure``, ``short_failure``,
        ``medium_failure`` or ``degraded``.  Common aliases are accepted.
    duration:
        Anomaly maintenance/recovery duration.  The value is carried into the
        returned result for downstream scheduling use.
    process:
        Optional process stage: 冲压/焊装/涂装/总装, or
        ``Stamping``/``Welding``/``Painting``/``Assembly``, or 1-4.
    severity_grade:
        Optional explicit severity grade ``L1``-``L4``.  If omitted, the
        function uses matched knowledge-graph cases first and falls back to a
        conservative default by anomaly type.
    impact_scope:
        Optional field impact scope: ``none``, ``current_station``,
        ``transferred_products`` or ``safety_critical``.
    has_alternative_machine:
        Whether an alternative eligible machine is currently available.
    safety_critical:
        Whether the anomaly involves a safety-critical function.
    affected_task_count:
        Number of currently affected tasks/operations.
    candidate_id, source_label, business_domain:
        Optional knowledge-graph lookup keys.
    machine_id, available_machine_ids:
        Optional runtime context; currently included in the result and used
        only to make the decision trace self-describing.
    include_case_details:
        When true, load compact ``Anomalydata`` details for matched cases.
    knowledge_root:
        Optional override for the knowledge-graph root directory, mainly for
        tests.
    """

    global KG_ROOT
    original_root = KG_ROOT
    if knowledge_root is not None:
        KG_ROOT = Path(knowledge_root).expanduser().resolve()
        _load_index.cache_clear()
        _load_anomalydata_file.cache_clear()

    try:
        normalized_anomaly = _normalize_anomaly_type(anomaly_type)
        normalized_duration = _normalize_duration(duration)
        normalized_process = _normalize_process(process)
        normalized_severity = _normalize_severity(severity_grade)
        normalized_impact = _normalize_impact_scope(impact_scope)
        normalized_alternative = _as_optional_bool(
            has_alternative_machine,
            "has_alternative_machine",
        )
        normalized_safety = bool(
            _as_optional_bool(safety_critical, "safety_critical") or False
        )
        normalized_affected_count = _normalize_affected_task_count(
            affected_task_count
        )

        matched_cases = _find_matched_cases(
            process=normalized_process,
            severity=normalized_severity,
            candidate_id=str(candidate_id).strip() if candidate_id else None,
            source_label=str(source_label).strip() if source_label else None,
            business_domain=str(business_domain).strip() if business_domain else None,
        )
        selected_severity = _select_severity(
            normalized_anomaly,
            normalized_severity,
            matched_cases,
        )
        scores = _score_methods(
            anomaly_type=normalized_anomaly,
            severity=selected_severity,
            impact_scope=normalized_impact,
            has_alternative_machine=normalized_alternative,
            safety_critical=normalized_safety,
            affected_task_count=normalized_affected_count,
        )
        reason_map = _method_reasons(
            anomaly_type=normalized_anomaly,
            severity=selected_severity,
            impact_scope=normalized_impact,
            has_alternative_machine=normalized_alternative,
            safety_critical=normalized_safety,
            affected_task_count=normalized_affected_count,
        )

        candidate_methods: List[Dict[str, Any]] = []
        for method in DisposalMethod:
            method_value = method.value
            score = scores[method_value]
            available = True
            fallback_method = None
            condition = None
            if method == DisposalMethod.MIGRATE:
                if normalized_alternative is False:
                    available = False
                    fallback_method = DisposalMethod.WAIT.value
                elif normalized_alternative is None:
                    condition = {
                        "has_alternative_machine": "required at runtime",
                    }
                    fallback_method = DisposalMethod.WAIT.value
            candidate_methods.append(
                {
                    "method": method_value,
                    "label_zh": METHOD_LABELS_ZH[method_value],
                    "score": score,
                    "available": available,
                    "fallback_method": fallback_method,
                    "condition": condition,
                    "reasons": reason_map.get(method_value, []),
                }
            )
        candidate_methods.sort(
            key=lambda item: (not item["available"], -item["score"], item["method"])
        )
        recommended = next(
            (item for item in candidate_methods if item["available"]),
            None,
        )

        compact_cases: List[Dict[str, Any]] = []
        for current_process, case in matched_cases:
            compact_case = {
                "case_id": case.get("caseID"),
                "process": current_process,
                "process_code": PROCESS_CODES.get(current_process),
                "name": case.get("name"),
                "candidate_id": case.get("candidateID"),
                "source_label": case.get("sourceLabel"),
                "business_domain": case.get("businessDomain"),
                "severity_grade": case.get("severityGrade"),
                "severity_assessment_basis": case.get("severityAssessmentBasis"),
                "scenario_binding_condition": _scenario_binding_condition(
                    current_process,
                    case,
                ),
            }
            if include_case_details and case.get("caseID") is not None:
                compact_case["detail"] = _extract_case_detail(
                    current_process,
                    str(case.get("caseID")),
                )
            compact_cases.append(compact_case)

        first_detail = next(
            (
                case.get("detail")
                for case in compact_cases
                if case.get("detail")
            ),
            None,
        )
        knowledge_basis: Dict[str, Any] = {
            "process": normalized_process,
            "severity_grade": selected_severity,
            "matched_case_count": len(compact_cases),
            "scenario_binding_conditions": [
                case.get("scenario_binding_condition")
                for case in compact_cases
                if case.get("scenario_binding_condition")
            ],
            "containment_measures": list(
                dict.fromkeys(
                    case.get("detail", {}).get("containment_measure")
                    for case in compact_cases
                    if case.get("detail", {}).get("containment_measure")
                )
            ),
            "recovery_prerequisites": list(
                dict.fromkeys(
                    str(item)
                    for case in compact_cases
                    if case.get("detail")
                    for item in case["detail"].get("recovery_prerequisites", [])
                )
            ),
        }
        if first_detail:
            knowledge_basis["representative_case"] = first_detail

        normalized_machine_id = None
        if machine_id is not None:
            try:
                normalized_machine_id = int(machine_id)
            except (TypeError, ValueError):
                normalized_machine_id = str(machine_id)
        normalized_available_machines = None
        if available_machine_ids is not None:
            normalized_available_machines = [
                int(item) if not isinstance(item, bool) and str(item).isdigit() else item
                for item in available_machine_ids
            ]

        return {
            "recommended_method": (
                recommended["method"] if recommended is not None else None
            ),
            "recommended_label_zh": (
                METHOD_LABELS_ZH[recommended["method"]]
                if recommended is not None
                else None
            ),
            "candidate_methods": candidate_methods,
            "matched_cases": compact_cases,
            "knowledge_basis": knowledge_basis,
            "input": {
                "anomaly_type": normalized_anomaly,
                "duration": normalized_duration,
                "process": normalized_process,
                "severity_grade": selected_severity,
                "impact_scope": normalized_impact,
                "has_alternative_machine": normalized_alternative,
                "safety_critical": normalized_safety,
                "affected_task_count": normalized_affected_count,
                "candidate_id": str(candidate_id).strip() if candidate_id else None,
                "source_label": str(source_label).strip() if source_label else None,
                "business_domain": str(business_domain).strip() if business_domain else None,
                "machine_id": normalized_machine_id,
                "available_machine_ids": normalized_available_machines,
            },
        }
    finally:
        KG_ROOT = original_root
        _load_index.cache_clear()
        _load_anomalydata_file.cache_clear()


if __name__ == "__main__":
    result = decide_anomaly_disposal(
        "medium_failure",
        20,
        process="焊装",
        candidate_id="bearing_ball_H",
        has_alternative_machine=True,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
