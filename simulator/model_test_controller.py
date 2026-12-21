"""Resource-aware parallel execution for model test jobs."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable


DEFAULT_MAX_PARALLEL = 8
DEFAULT_CPU_PER_RUN = 4
DEFAULT_MEMORY_PER_RUN_GB = 2.0


def _available_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _available_memory_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return max(0.0, float(line.split()[1]) / 1024 / 1024)
    except (OSError, ValueError, IndexError):
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return max(0.0, float(pages * page_size) / 1024**3)
    except (AttributeError, OSError, ValueError):
        return 0.0


def _gpu_count() -> int:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return 0
    try:
        completed = subprocess.run(
            [executable, "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0
    if completed.returncode != 0:
        return 0
    return sum(
        1
        for line in completed.stdout.splitlines()
        if line.strip().startswith("GPU ")
    )


def _positive_number(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


@dataclass(frozen=True)
class ModelTestResourceProfile:
    cpu_count: int
    available_memory_gb: float
    gpu_count: int
    parallel_workers: int
    cpu_per_run: float
    memory_per_run_gb: float
    parallelism_source: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_resource_profile(
    requested_workers: int | None = None,
    max_parallel_limit: int = DEFAULT_MAX_PARALLEL,
) -> ModelTestResourceProfile:
    if isinstance(max_parallel_limit, bool):
        raise ValueError("max parallel limit must be a positive integer")
    try:
        max_parallel_limit = int(max_parallel_limit)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "max parallel limit must be a positive integer"
        ) from exc
    if max_parallel_limit < 1:
        raise ValueError("max parallel limit must be a positive integer")

    cpu_count = _available_cpu_count()
    memory_gb = _available_memory_gb()
    gpu_count = _gpu_count()
    cpu_per_run = _positive_number(
        os.environ.get("MODEL_TEST_CPU_PER_RUN"),
        DEFAULT_CPU_PER_RUN,
    )
    memory_per_run_gb = _positive_number(
        os.environ.get("MODEL_TEST_MEMORY_PER_RUN_GB"),
        DEFAULT_MEMORY_PER_RUN_GB,
    )

    cpu_slots = max(1, int((max(1, cpu_count - 2)) // cpu_per_run))
    memory_slots = (
        max(1, int(memory_gb // memory_per_run_gb))
        if memory_gb > 0
        else DEFAULT_MAX_PARALLEL
    )
    derived_workers = max(
        1,
        min(max_parallel_limit, cpu_slots, memory_slots),
    )

    override = requested_workers
    if override is None:
        override = os.environ.get("MODEL_TEST_MAX_PARALLEL")
    source = "environment"
    if override is None:
        workers = derived_workers
        source = "detected"
    else:
        if isinstance(override, bool):
            raise ValueError("parallel workers must be a positive integer")
        try:
            workers = int(override)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "parallel workers must be a positive integer"
            ) from exc
        if workers < 1:
            raise ValueError("parallel workers must be a positive integer")
        workers = min(workers, max_parallel_limit)

    return ModelTestResourceProfile(
        cpu_count=cpu_count,
        available_memory_gb=round(memory_gb, 2),
        gpu_count=gpu_count,
        parallel_workers=workers,
        cpu_per_run=cpu_per_run,
        memory_per_run_gb=memory_per_run_gb,
        parallelism_source=source,
    )


class ModelTestParallelController:
    """Execute independent experiment jobs with a shared bounded pool."""

    def __init__(
        self,
        max_workers: int | None = None,
        max_parallel_limit: int = DEFAULT_MAX_PARALLEL,
    ) -> None:
        self._requested_workers = max_workers
        self._max_parallel_limit = max_parallel_limit
        self._profile: ModelTestResourceProfile | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._lock = threading.RLock()

    def profile(self) -> ModelTestResourceProfile:
        with self._lock:
            if self._profile is None:
                self._profile = detect_resource_profile(
                    self._requested_workers,
                    self._max_parallel_limit,
                )
            return self._profile

    def close(self) -> None:
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None

    def run(
        self,
        jobs: Iterable[dict[str, Any]],
        runner: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        job_list = list(jobs)
        if not job_list:
            return [], {
                "requested_jobs": 0,
                "completed_jobs": 0,
                "failed_jobs": 0,
                "elapsed_seconds": 0.0,
                **self.profile().as_dict(),
            }

        profile = self.profile()
        started_at = time.monotonic()
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=profile.parallel_workers,
                    thread_name_prefix="model-test",
                )
            executor = self._executor

        results: list[dict[str, Any] | None] = [None] * len(job_list)
        future_map: dict[Future[dict[str, Any]], int] = {}
        for index, job in enumerate(job_list):
            future_map[executor.submit(runner, job)] = index

        for future in as_completed(future_map):
            index = future_map[future]
            job = job_list[index]
            try:
                result = future.result()
                if not isinstance(result, dict):
                    raise TypeError("model test returned a non-object result")
                result.setdefault("dataset_id", job.get("dataset_id"))
                result.setdefault("method", job.get("method"))
                results[index] = result
            except Exception as exc:
                results[index] = {
                    "success": False,
                    "dataset_id": job.get("dataset_id"),
                    "method": job.get("method"),
                    "error": str(exc),
                }

        completed = [result for result in results if result]
        failed = [
            result for result in completed
            if not result.get("success", False)
        ]
        elapsed = round(time.monotonic() - started_at, 3)
        return completed, {
            "requested_jobs": len(job_list),
            "completed_jobs": len(completed) - len(failed),
            "failed_jobs": len(failed),
            "elapsed_seconds": elapsed,
            **profile.as_dict(),
        }
