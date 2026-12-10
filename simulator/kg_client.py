"""HTTP client for the 4-process anomaly knowledge graph reasoning service."""

from __future__ import annotations

import json
import re
import threading
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DEFAULT_KG_API_URL = "http://127.0.0.1:8081"
HEALTHY_KG_FAULT_LABELS = {
    "000",
    "health",
    "healthy",
    "l0",
    "normal",
}
KG_FAULT_COMPONENT_ALIASES = {
    "accum": "Accumulator",
    "accumulator": "Accumulator",
    "cooler": "Cooler",
    "pump": "Pump",
    "valve": "Valve",
}


def normalize_kg_fault_label(value):
    """Convert detection/event labels to the class names accepted by KG."""
    if value is None:
        return None
    candidate = str(value).strip()
    if not candidate or candidate.casefold() in HEALTHY_KG_FAULT_LABELS:
        return None
    if ":" in candidate:
        candidate = candidate.split(":", 1)[0].strip()
        if not candidate or candidate.casefold() in HEALTHY_KG_FAULT_LABELS:
            return None
        return candidate
    if "=" in candidate:
        key, raw_value = candidate.split("=", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not key or not raw_value:
            return None
        normalized_key = re.sub(r"[^A-Za-z0-9]+", "", key)
        canonical_key = KG_FAULT_COMPONENT_ALIASES.get(
            normalized_key.casefold(),
            key,
        )
        if canonical_key and canonical_key[0].islower():
            canonical_key = canonical_key[0].upper() + canonical_key[1:]
        return f"{canonical_key}_{raw_value}"
    match = re.fullmatch(r"([A-Za-z]+)[_-]?(\d+)", candidate)
    if match:
        key, code = match.groups()
        canonical_key = KG_FAULT_COMPONENT_ALIASES.get(
            key.casefold(),
            key,
        )
        if canonical_key and canonical_key[0].islower():
            canonical_key = canonical_key[0].upper() + canonical_key[1:]
        return f"{canonical_key}_{code}"
    return candidate


def normalize_kg_fault_context(raw_fault_class, active_fault_labels=None):
    """Return canonical raw class plus non-health active labels."""
    raw_parts = []
    raw_value = (
        str(raw_fault_class).strip()
        if raw_fault_class is not None
        else ""
    )
    for component in re.split(r"[,+]", raw_value):
        normalized = normalize_kg_fault_label(component)
        if normalized and normalized not in raw_parts:
            raw_parts.append(normalized)

    labels = []
    values = (
        active_fault_labels
        if isinstance(active_fault_labels, (list, tuple, set))
        else [active_fault_labels]
    )
    for value in values:
        normalized = normalize_kg_fault_label(value)
        if normalized and normalized not in labels:
            labels.append(normalized)

    if not raw_parts and labels:
        raw_parts.extend(labels)
    for normalized in raw_parts:
        if normalized not in labels:
            labels.append(normalized)
    return "+".join(raw_parts) or None, labels


class KnowledgeGraphClient:
    """Thin resilient client for kg_service with automatic fallback cooldown."""

    def __init__(
        self,
        base_url=DEFAULT_KG_API_URL,
        enabled=True,
        timeout=2.5,
        failure_cooldown_sec=5.0,
    ):
        self.base_url = str(base_url or DEFAULT_KG_API_URL).rstrip("/")
        self.enabled = bool(enabled)
        self.timeout = float(timeout)
        self.failure_cooldown_sec = float(failure_cooldown_sec)
        self._lock = threading.Lock()
        self._unavailable_until = 0.0
        self._last_error = None

    def _is_circuit_open(self) -> bool:
        with self._lock:
            return time.monotonic() < self._unavailable_until

    def _mark_success(self) -> None:
        with self._lock:
            self._unavailable_until = 0.0
            self._last_error = None

    def _mark_failure(self, exc: Exception) -> None:
        with self._lock:
            self._unavailable_until = (
                time.monotonic() + self.failure_cooldown_sec
            )
            self._last_error = str(exc)

    def _request_json(
        self,
        method: str,
        path: str,
        query=None,
        body=None,
        allow_during_cooldown=False,
    ):
        if not self.enabled:
            return None
        if not allow_during_cooldown and self._is_circuit_open():
            return None
        url = f"{self.base_url}{path}"
        if query:
            url += "?" + urlencode(query)
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            self._mark_success()
            return payload
        except Exception as exc:
            self._mark_failure(exc)
            return None

    def health(self):
        if not self.enabled:
            return {"status": "disabled", "enabled": False}
        payload = self._request_json(
            "GET",
            "/health",
            allow_during_cooldown=True,
        )
        if payload is None:
            return {
                "status": "unavailable",
                "enabled": True,
                "base_url": self.base_url,
                "error": self._last_error,
            }
        return {**payload, "enabled": True, "base_url": self.base_url}

    def overview(self):
        return self._request_json(
            "GET",
            "/api/v1/kg/overview",
            allow_during_cooldown=True,
        )

    def catalog(self, process_id=None):
        query = {"process_id": int(process_id)} if process_id is not None else None
        return self._request_json(
            "GET",
            "/api/v1/kg/catalog",
            query=query,
            allow_during_cooldown=True,
        )

    def graph(self, process_id=1, severity="all"):
        return self._request_json(
            "GET",
            "/api/v1/kg/graph",
            query={
                "process_id": int(process_id),
                "severity": str(severity or "all"),
            },
            allow_during_cooldown=True,
        )

    def case(self, case_id):
        return self._request_json(
            "GET",
            f"/api/v1/kg/case/{case_id}",
            allow_during_cooldown=True,
        )

    def records(self, process_id=None, limit=30):
        query = {"limit": int(limit)}
        if process_id is not None:
            query["process_id"] = int(process_id)
        return self._request_json(
            "GET",
            "/api/v1/kg/records",
            query=query,
            allow_during_cooldown=True,
        )

    def infer(self, payload, force=False):
        return self._request_json(
            "POST",
            "/api/v1/kg/infer",
            body=payload,
            allow_during_cooldown=bool(force),
        )
