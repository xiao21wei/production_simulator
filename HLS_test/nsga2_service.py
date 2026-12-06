"""Small service wrapper mirroring ``HLSDeploymentService``."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

from nsga2_engine import NSGA2DeploymentEngine


BASE_DIR = Path(__file__).parent


class NSGA2DeploymentService:
    def __init__(self) -> None:
        config_path = BASE_DIR / "config.json"
        with config_path.open(encoding="utf-8") as stream:
            config = json.load(stream)
        self.engine = NSGA2DeploymentEngine(config)
        self.inference_lock = Lock()

    def schedule(self, request: dict[str, Any]) -> dict[str, Any]:
        with self.inference_lock:
            return self.engine.predict(request)
