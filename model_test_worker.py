"""Run one Python-backed model test in an isolated process."""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
import sys
import warnings


warnings.filterwarnings(
    "ignore",
    message=r"The pynvml package is deprecated.*",
    category=FutureWarning,
)

for thread_env in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[thread_env] = "1"

from HLS_test.drl_engine import DRLDeploymentEngine
from HLS_test.hcpga_engine import HCPGADeploymentEngine
from HLS_test.rule_engine import RuleDeploymentEngine


PYTHON_MODEL_METHODS = {
    "drl",
    "hcpga",
    "FIFO_EET",
    "FIFO_SPT",
    "MOPNR_EET",
    "MOPNR_SPT",
    "MWKR_EET",
    "MWKR_SPT",
}


def seed_random_generators(method, seed):
    """Seed every random generator used by a comparison method."""
    seed = int(seed)
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        np.random.seed(seed)
    if method == "drl":
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def build_engine(method):
    if method == "drl":
        return DRLDeploymentEngine({})
    if method == "hcpga":
        return HCPGADeploymentEngine({})
    if method in PYTHON_MODEL_METHODS:
        return RuleDeploymentEngine({}, method)
    raise ValueError(f"Unsupported isolated model method: {method}")


def main():
    payload = json.load(sys.stdin)
    method = str(payload.get("method") or "").strip()
    request = payload.get("request")
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    seed_random_generators(
        method,
        request.get("seed", 0),
    )
    if method == "drl":
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(
            output
        ):
            result = build_engine(method).predict(request)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "success": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "output": output.getvalue()[-4000:],
                },
                ensure_ascii=False,
            )
        )
        return 1
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
