"""HTTP client for the 4-process anomaly knowledge graph reasoning service."""

from __future__ import annotations

import json
import threading
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


DEFAULT_KG_API_URL = "http://127.0.0.1:8081"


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
