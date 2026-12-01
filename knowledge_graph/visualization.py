"""Build a compact graph representation used by the web knowledge-graph view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


KG_ROOT = Path(__file__).resolve().parent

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

SEVERITY_COLORS: Dict[str, str] = {
    "L1": "#4cafaa",
    "L2": "#e0a84c",
    "L3": "#e07856",
    "L4": "#c05299",
}

SEVERITY_NAMES: Dict[str, str] = {
    "L1": "轻微",
    "L2": "一般",
    "L3": "严重",
    "L4": "重大",
}

BUSINESS_DOMAIN_NAMES: Dict[str, str] = {
    "EquipmentTooling": "设备与工装",
    "QualityMeasurement": "质量与测量",
    "UtilityEnvironment": "能源与环境",
}

RELATION_NAMES: Dict[str, str] = {
    "hasCase": "包含案例",
    "hasSeverity": "严重等级",
    "belongsToDomain": "所属业务域",
    "hasSource": "关联来源",
}


def _process_dir(process_id: Any) -> str:
    normalized = str(process_id or "").strip().lower()
    if normalized not in PROCESS_ALIASES:
        raise ValueError(
            "process must be one of: 冲压/Stamping, 焊装/Welding, "
            "涂装/Painting, 总装/Assembly."
        )
    return PROCESS_ALIASES[normalized]


def _load_index(process_dir: str) -> Dict[str, Any]:
    path = KG_ROOT / process_dir / "工艺与严重等级索引.json"
    if not path.exists():
        raise FileNotFoundError(f"Knowledge graph index not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_process_graph(process_id: Any) -> Dict[str, Any]:
    """Return nodes and edges for one process knowledge-graph view."""
    process_dir = _process_dir(process_id)
    process_code = PROCESS_CODES[process_dir]
    index = _load_index(process_dir)
    cases = index.get("cases", [])
    severity_policy = index.get("severityPolicy", {})
    scenarios = {
        str(item.get("caseID") or ""): item.get("scenarioBindingCondition")
        for item in index.get("representativeSchedulingScenarios", [])
    }
    valid_cases = [case for case in cases if case.get("caseID")]
    severity_distribution: Dict[str, int] = {
        grade: sum(
            1
            for case in valid_cases
            if str(case.get("severityGrade") or "") == grade
        )
        for grade in SEVERITY_NAMES
    }
    risk_values = [
        float(case["riskPriorityNumber"])
        for case in valid_cases
        if isinstance(case.get("riskPriorityNumber"), (int, float))
    ]
    business_domains = {
        str(case.get("businessDomain") or "未知业务域")
        for case in valid_cases
    }
    source_values = {
        str(
            case.get("candidateID")
            or case.get("sourceLabel")
            or case.get("processAssignmentBasis")
            or "未标注来源"
        )
        for case in valid_cases
    }

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, str]] = []
    seen_ids: set[str] = set()

    def add_node(node: Dict[str, Any]) -> str:
        node_id = str(node["id"])
        if node_id not in seen_ids:
            seen_ids.add(node_id)
            nodes.append(node)
        return node_id

    def add_edge(source: str, target: str, relation: str) -> None:
        edges.append(
            {
                "source": source,
                "target": target,
                "relation": relation,
                "relationLabel": RELATION_NAMES.get(relation, relation),
            }
        )

    process_node_id = add_node(
        {
            "id": f"process:{process_dir}",
            "type": "process",
            "label": process_dir,
            "subLabel": process_code,
            "severityGrade": None,
            "data": {
                "process": process_dir,
                "processCode": process_code,
                "description": index.get("description"),
                "caseCount": len(valid_cases),
            },
        }
    )

    severity_nodes = {
        grade: add_node(
            {
                "id": f"severity:{grade}",
                "type": "severity",
                "label": grade,
                "subLabel": SEVERITY_NAMES[grade],
                "severityGrade": grade,
                "data": {
                    "grade": grade,
                    "name": SEVERITY_NAMES[grade],
                    "definition": severity_policy.get(grade, {}).get(
                        "definition"
                    ),
                    "caseCount": severity_distribution[grade],
                },
            }
        )
        for grade in SEVERITY_NAMES
    }

    domain_nodes: Dict[str, str] = {}
    source_nodes: Dict[str, str] = {}

    for case in valid_cases:
        case_id = str(case.get("caseID") or "")
        severity_grade = str(case.get("severityGrade") or "L1")
        business_domain = str(case.get("businessDomain") or "未知业务域")
        candidate_id = case.get("candidateID")
        source_label = case.get("sourceLabel")
        source_value = (
            candidate_id
            or source_label
            or case.get("processAssignmentBasis")
            or "未标注来源"
        )

        case_node_id = add_node(
            {
                "id": f"case:{case_id}",
                "type": "case",
                "label": str(case.get("name") or case_id),
                "subLabel": case_id,
                "severityGrade": severity_grade,
                "data": {
                    "caseID": case_id,
                    "name": case.get("name"),
                    "candidateID": candidate_id,
                    "sourceLabel": source_label,
                    "businessDomain": business_domain,
                    "severityGrade": severity_grade,
                    "severityLevel": case.get("severityLevel"),
                    "severityAssessmentBasis": case.get(
                        "severityAssessmentBasis"
                    ),
                    "severityAssessmentMethod": case.get(
                        "severityAssessmentMethod"
                    ),
                    "previousSeverityLevel": case.get(
                        "previousSeverityLevel"
                    ),
                    "riskPriorityNumber": case.get(
                        "riskPriorityNumber"
                    ),
                    "processAssignmentKind": case.get(
                        "processAssignmentKind"
                    ),
                    "processAssignmentBasis": case.get(
                        "processAssignmentBasis"
                    ),
                    "processStages": case.get("processStages"),
                    "scenarioBindingCondition": scenarios.get(case_id),
                },
            }
        )
        add_edge(process_node_id, case_node_id, "hasCase")
        add_edge(
            case_node_id,
            severity_nodes[severity_grade],
            "hasSeverity",
        )

        domain_key = f"domain:{business_domain}"
        domain_node_id = domain_nodes.get(domain_key)
        if domain_node_id is None:
            domain_node_id = add_node(
                {
                    "id": domain_key,
                    "type": "domain",
                    "label": BUSINESS_DOMAIN_NAMES.get(
                        business_domain,
                        business_domain,
                    ),
                    "subLabel": "业务域",
                    "severityGrade": None,
                    "data": {
                        "businessDomain": business_domain,
                        "displayName": BUSINESS_DOMAIN_NAMES.get(
                            business_domain,
                            business_domain,
                        ),
                    },
                }
            )
            domain_nodes[domain_key] = domain_node_id
        add_edge(case_node_id, domain_node_id, "belongsToDomain")

        source_key = f"source:{source_value}"
        source_node_id = source_nodes.get(source_key)
        if source_node_id is None:
            source_node_id = add_node(
                {
                    "id": source_key,
                    "type": "source",
                    "label": str(source_value),
                    "subLabel": (
                        "异常来源标签"
                        if candidate_id or source_label
                        else "工艺对象"
                    ),
                    "severityGrade": None,
                    "data": {
                        "sourceLabel": source_label,
                        "candidateID": candidate_id,
                        "sourceValue": str(source_value),
                    },
                }
            )
            source_nodes[source_key] = source_node_id
        add_edge(case_node_id, source_node_id, "hasSource")

    relation_distribution = {
        relation: sum(
            1 for edge in edges if edge["relation"] == relation
        )
        for relation in RELATION_NAMES
    }
    high_severity_count = sum(
        severity_distribution[grade] for grade in ("L3", "L4")
    )

    return {
        "process": {
            "id": process_dir,
            "code": process_code,
            "name": process_dir,
            "description": index.get("description"),
        },
        "nodes": nodes,
        "edges": edges,
        "statistics": {
            "nodeCount": len(nodes),
            "edgeCount": len(edges),
            "caseCount": len(valid_cases),
            "severityDistribution": severity_distribution,
            "relationDistribution": relation_distribution,
            "highSeverityCaseCount": high_severity_count,
            "businessDomainCount": len(business_domains),
            "sourceCount": len(source_values),
            "averageRiskPriorityNumber": (
                round(sum(risk_values) / len(risk_values), 1)
                if risk_values
                else None
            ),
            "maxRiskPriorityNumber": (
                max(risk_values) if risk_values else None
            ),
            "businessDomains": sorted(
                business_domains
            ),
            "severityPolicy": severity_policy,
        },
    }
