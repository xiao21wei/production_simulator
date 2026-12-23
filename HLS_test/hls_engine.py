from __future__ import annotations

import json
import math
import ntpath
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

try:
    from .deterministic_hls import solve_deterministic_hls
except ImportError:
    from deterministic_hls import solve_deterministic_hls


_LOCAL_PATH = type(Path())
HLS_ENVIRONMENT = {
    "HLS_ENABLE_GREEDY": "1",
    "HLS_ENABLE_GENETIC": "1",
    "HLS_ENABLE_TABU": "1",
    "HLS_ENABLE_GUIDED_SEARCH": "1",
    "HLS_ENABLE_RESTARTS": "1",
    "HLS_GREEDY_RL": "0",
    "HLS_TABU_RL": "0",
    "HLS_PRINT_RESULT_JSON": "1",
    "HLS_GA_ACTIVE_DECODE": "1",
    "HLS_GA_LOCAL_RESTART": "1",
    "HLS_GA_WORKLOAD_REDISTRIBUTION": "1",
    "HLS_ROUTE_AWARE_METHOD_SELECTION": "1",
    "HLS_RESTART_STAGNATION_CALLS": "8",
    "HLS_TABU_STAGNATION_LIMIT": "20",
    "HLS_TABU_CONTINUOUS_TRAJECTORY": "1",
    "OMP_NUM_THREADS": "1",
}
_WSL_SEMAPHORE = None
_WSL_SEMAPHORE_LOCK = threading.Lock()

# A per-run process group and token allow cleanup without stopping the distro.
_WSL_RUN_SCRIPT = """
import json, os, signal, subprocess, sys
path, token = sys.argv[1:3]
if not os.path.isdir(os.path.dirname(path)) or os.path.exists(path + '.cancel'):
    sys.exit(125)
child = subprocess.Popen(sys.argv[3:], start_new_session=True)
def stop(*args):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
try:
    with open('/proc/%s/stat' % child.pid) as stream:
        start = stream.read().rsplit(')', 1)[1].split()[19]
    with open(path + '.tmp', 'w') as stream:
        json.dump({'pid': child.pid, 'start': start, 'token': token}, stream)
    os.replace(path + '.tmp', path)
    if os.path.exists(path + '.cancel'):
        stop()
    code = child.wait()
finally:
    stop()
sys.exit(code)
"""
_WSL_CLEANUP_SCRIPT = """
import glob, json, os, signal, sys, time
path, token = sys.argv[1:3]
with open(path + '.cancel', 'w') as stream:
    stream.write(token)
if not os.path.isfile(path):
    sys.exit(0)
with open(path) as stream:
    info = json.load(stream)
if info.get('token') != token:
    raise RuntimeError('HLS cleanup token mismatch')
pid = int(info['pid'])
try:
    with open('/proc/%s/stat' % pid) as stream:
        start = stream.read().rsplit(')', 1)[1].split()[19]
    if start != info['start']:
        raise RuntimeError('HLS cleanup process identity changed')
except FileNotFoundError:
    pass
def members():
    found = []
    for path in glob.glob('/proc/[0-9]*/stat'):
        try:
            with open(path) as stream:
                fields = stream.read().rsplit(')', 1)[1].split()
            if int(fields[2]) == pid and fields[0] != 'Z':
                found.append(int(path.split('/')[2]))
        except (OSError, ValueError):
            pass
    return found
for sig, delay in ((signal.SIGTERM, 5), (signal.SIGKILL, 2)):
    if not members():
        break
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        break
    deadline = time.monotonic() + delay
    while members() and time.monotonic() < deadline:
        time.sleep(.05)
if members():
    raise RuntimeError('HLS process group did not exit')
"""


def _get_wsl_semaphore():
    global _WSL_SEMAPHORE
    with _WSL_SEMAPHORE_LOCK:
        if _WSL_SEMAPHORE is None:
            try:
                limit = int(os.environ.get("HLS_WSL_MAX_CONCURRENCY", "4"))
            except ValueError as exc:
                raise ValueError("HLS_WSL_MAX_CONCURRENCY must be an integer >= 1") from exc
            if limit < 1:
                raise ValueError("HLS_WSL_MAX_CONCURRENCY must be >= 1")
            _WSL_SEMAPHORE = threading.BoundedSemaphore(limit)
        return _WSL_SEMAPHORE


class HLSDeploymentEngine:
    def __init__(
        self,
        config: dict[str, Any],
        executable: Path,
    ) -> None:
        self.config = config
        candidate = _LOCAL_PATH(executable).resolve()
        self._use_wsl = os.name == "nt" and self._is_elf(candidate)
        self._wsl_distro = os.environ.get("HLS_WSL_DISTRO", "Ubuntu-22.04")
        if self._use_wsl:
            self._windows_to_wsl_path(candidate)
            self._wsl_semaphore = _get_wsl_semaphore()
        self.executable = self._prepare_executable(executable)

    @staticmethod
    def _is_elf(executable: Path) -> bool:
        if not executable.is_file():
            return False
        with executable.open("rb") as stream:
            return stream.read(4) == b"\x7fELF"

    @staticmethod
    def _prepare_executable(executable: Path) -> Path:
        """Restore the execute bit lost by archive uploads when necessary."""
        executable = _LOCAL_PATH(executable).resolve()
        if not executable.is_file():
            raise FileNotFoundError(f"HLS executable not found: {executable}")
        if os.name == "nt" and HLSDeploymentEngine._is_elf(executable):
            return executable

        if os.access(executable, os.X_OK):
            return executable

        try:
            executable.chmod(
                executable.stat().st_mode
                | stat.S_IXUSR
                | stat.S_IXGRP
                | stat.S_IXOTH
            )
        except OSError:
            pass
        if os.access(executable, os.X_OK):
            return executable

        runtime_dir = Path(tempfile.mkdtemp(prefix="hls_runtime_"))
        copied = runtime_dir / executable.name
        try:
            shutil.copy2(executable, copied)
            copied.chmod(0o755)
        except OSError as exc:
            raise PermissionError(
                f"Could not prepare HLS executable: {executable}"
            ) from exc
        if not os.access(copied, os.X_OK):
            raise PermissionError(
                f"Copied HLS executable is not executable: {copied}"
            )
        return copied

    @staticmethod
    def _windows_to_wsl_path(path) -> str:
        candidate = PureWindowsPath(ntpath.normpath(str(path)))
        if candidate.drive.startswith("\\\\"):
            raise ValueError("UNC paths are not supported by the HLS WSL runner")
        if not candidate.is_absolute() or not re.fullmatch(r"[A-Za-z]:", candidate.drive):
            raise ValueError("HLS WSL paths must be drive-qualified absolute paths")
        return str(PurePosixPath("/mnt", candidate.drive[0].lower(), *candidate.parts[1:]))

    @staticmethod
    def _merge_wslenv(environment) -> None:
        entries = {}
        for entry in environment.get("WSLENV", "").split(":"):
            if entry:
                name, _, flags = entry.partition("/")
                if name in entries:
                    flags = "".join(dict.fromkeys(entries[name] + flags))
                entries[name] = flags
        for name in HLS_ENVIRONMENT:
            flags = entries.get(name, "").replace("w", "")
            entries[name] = "".join(dict.fromkeys(flags + "u"))
        environment["WSLENV"] = ":".join(
            name + ("/" + flags if flags else "") for name, flags in entries.items()
        )

    def _cleanup_wsl_run(self, pid_path, token, environment) -> None:
        completed = subprocess.run(
            ["wsl.exe", "-d", self._wsl_distro, "--exec", "python3", "-c",
             _WSL_CLEANUP_SCRIPT, pid_path, token],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=12, env=environment, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode:
            raise RuntimeError(f"HLS WSL cleanup failed: {completed.stderr[-2000:]}")

    def _run_wsl(self, command, environment, hls_budget):
        self._merge_wslenv(environment)
        mapped = [
            self._windows_to_wsl_path(command[0]),
            self._windows_to_wsl_path(command[1]), *command[2:],
        ]
        with self._wsl_semaphore, tempfile.TemporaryDirectory(prefix="hls_wsl_") as directory:
            pid_path = self._windows_to_wsl_path(_LOCAL_PATH(directory) / "process.json")
            token = uuid.uuid4().hex
            argv = [
                "wsl.exe", "-d", self._wsl_distro, "--exec", "python3", "-c",
                _WSL_RUN_SCRIPT, pid_path, token, "timeout", "--signal=TERM",
                "--kill-after=5", str(hls_budget + 10), *mapped,
            ]
            process = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                stdout, stderr = process.communicate(timeout=hls_budget + 20.0)
            except BaseException as exc:
                cleanup_error = None
                try:
                    self._cleanup_wsl_run(pid_path, token, environment)
                except Exception as error:
                    cleanup_error = error
                finally:
                    if process.poll() is None:
                        process.terminate()
                    try:
                        process.communicate(timeout=7)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.communicate()
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise RuntimeError(
                        f"HLS WSL solver exceeded {hls_budget + 20}s process limit"
                        + (f"; {cleanup_error}" if cleanup_error else "")
                    ) from exc
                if cleanup_error is not None:
                    raise RuntimeError(f"HLS WSL execution and cleanup failed: {cleanup_error}") from exc
                raise
            self._cleanup_wsl_run(pid_path, token, environment)
            return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)

    def predict(self, request: dict[str, Any] | None) -> dict[str, Any]:
        request = request or {}
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")

        inference = self.config["inference"]
        defaults = self.config["search_defaults"]
        raw_lines = self._required_text(request, "raw_lines")
        additional_lines = request.get("additional_lines")
        if additional_lines is not None and not isinstance(additional_lines, str):
            raise ValueError("additional_lines must be a string when provided")
        additional_lines = additional_lines or ""
        total_chars = len(raw_lines) + len(additional_lines)
        if total_chars > int(inference["max_input_chars"]):
            raise ValueError(
                f"input text exceeds {inference['max_input_chars']} characters"
            )

        normalized_raw, dimensions = self._normalize_raw(raw_lines)
        additional_valid = False
        if additional_lines.strip():
            self._validate_additional(
                additional_lines,
                dimensions["num_jobs"],
                dimensions["num_machines"],
                dimensions["job_operation_counts"],
            )
            additional_valid = True

        instance_name = self._safe_instance_name(request.get("instance_name"))
        seed = self._integer(request, "seed", int(defaults["seed"]))
        total_time = self._integer(
            request,
            "total_time_seconds",
            int(inference["default_total_time_seconds"]),
        )
        if not 1 <= total_time <= int(inference["max_total_time_seconds"]):
            raise ValueError(
                "total_time_seconds must be between 1 and "
                f"{inference['max_total_time_seconds']}"
            )
        if not 0 <= seed <= 4294967295:
            raise ValueError("seed must be between 0 and 4294967295")
        search_mode = self._unit_interval(
            request, "search_mode", float(defaults["search_mode"])
        )
        random_strategy = self._unit_interval(
            request, "random_strategy", float(defaults["random_strategy"])
        )
        max_repeat = self._integer(
            request, "max_repeat_count", int(defaults["max_repeat_count"])
        )
        max_iter = self._integer(
            request, "max_iter_count", int(defaults["max_iter_count"])
        )
        population = self._integer(
            request, "population_size", int(defaults["population_size"])
        )
        tabu_length = self._integer(
            request, "tabu_length", int(defaults["tabu_length"])
        )
        if max_repeat <= 0 or max_iter <= 0 or population < 2 or tabu_length <= 0:
            raise ValueError(
                "max_repeat_count, max_iter_count and tabu_length must be positive; "
                "population_size must be at least 2"
            )

        cpsat_enabled = bool(inference.get("cpsat_enabled", False))
        cpsat_result = None
        hls_budget = total_time
        if cpsat_enabled:
            cpsat_budget = min(20, max(1, total_time // 3))
            cpsat_result = self._solve_cpsat(
                normalized_raw,
                dimensions,
                cpsat_budget,
            )
            hls_budget = max(1, total_time - cpsat_budget)

        with tempfile.TemporaryDirectory(prefix="hls_fjsp_") as temp_dir:
            instance_path = Path(temp_dir) / f"{instance_name}.fjs"
            instance_path.write_text(
                self._native_solver_raw(normalized_raw, dimensions),
                encoding="utf-8",
            )
            started_at = time.monotonic()
            portfolio_seeds = self._portfolio_seeds(seed)
            native_results = self._run_native_portfolio(
                instance_path=instance_path,
                seeds=portfolio_seeds,
                search_mode=search_mode,
                random_strategy=random_strategy,
                max_repeat=max_repeat,
                max_iter=max_iter,
                population=population,
                tabu_length=tabu_length,
                hls_budget=hls_budget,
            )
            elapsed = time.monotonic() - started_at

        for candidate in native_results:
            self._validate_schedule(candidate["schedule"], dimensions)
            makespan = float(candidate["makespan"])
            if not math.isfinite(makespan) or makespan <= 0:
                raise RuntimeError("HLS returned a non-positive or non-finite makespan")
        result = min(
            native_results,
            key=lambda item: int(item["makespan"]),
        )
        portfolio_candidates = [
            {
                "seed": int(candidate["seed"]),
                "objectives": {
                    "makespan": int(candidate["makespan"]),
                },
                "schedule": candidate["schedule"],
            }
            for candidate in native_results
        ]
        schedule = result["schedule"]
        native_result = {
            "success": True,
            "instance_name": instance_name,
            "model": self.executable.name,
            "device": "cpu",
            "n_jobs": dimensions["num_jobs"],
            "n_machines": dimensions["num_machines"],
            "n_operations": dimensions["num_operations"],
            "objectives": {"makespan": int(result["makespan"])},
            "runtime_seconds": round(elapsed, 3),
            "seed": int(result["seed"]),
            "seeds_tried": portfolio_seeds,
            "portfolio_candidates": portfolio_candidates,
            "copt_enabled": False,
            "cpsat_enabled": cpsat_enabled,
            "additional_data_used": False,
            "additional_data_valid": additional_valid,
            "feasible": True,
            "schedule": schedule,
        }
        if cpsat_result is not None:
            cpsat_result["instance_name"] = instance_name
            cpsat_result["seed"] = seed
            cpsat_result["cpsat_enabled"] = True
            cpsat_result["seeds_tried"] = portfolio_seeds
            if (
                cpsat_result["objectives"]["makespan"]
                < native_result["objectives"]["makespan"]
            ):
                return cpsat_result
        return native_result

    def predict_deterministic(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run exactly ``max_iter_count`` iterations without wall-clock stopping."""
        inference = self.config["inference"]
        defaults = self.config["search_defaults"]
        raw_lines = self._required_text(request, "raw_lines")
        additional_lines = request.get("additional_lines")
        if additional_lines is not None and not isinstance(additional_lines, str):
            raise ValueError("additional_lines must be a string when provided")
        additional_lines = additional_lines or ""
        total_chars = len(raw_lines) + len(additional_lines)
        if total_chars > int(inference["max_input_chars"]):
            raise ValueError(
                f"input text exceeds {inference['max_input_chars']} characters"
            )

        _, dimensions = self._normalize_raw(raw_lines)
        additional_valid = False
        if additional_lines.strip():
            self._validate_additional(
                additional_lines,
                dimensions["num_jobs"],
                dimensions["num_machines"],
                dimensions["job_operation_counts"],
            )
            additional_valid = True

        instance_name = self._safe_instance_name(request.get("instance_name"))
        seed = self._integer(request, "seed", int(defaults["seed"]))
        if not 0 <= seed <= 4294967295:
            raise ValueError("seed must be between 0 and 4294967295")
        total_time = self._integer(
            request,
            "total_time_seconds",
            int(inference["default_total_time_seconds"]),
        )
        if not 1 <= total_time <= int(inference["max_total_time_seconds"]):
            raise ValueError(
                "total_time_seconds must be between 1 and "
                f"{inference['max_total_time_seconds']}"
            )
        search_mode = self._unit_interval(
            request,
            "search_mode",
            float(defaults["search_mode"]),
        )
        random_strategy = self._unit_interval(
            request,
            "random_strategy",
            float(defaults["random_strategy"]),
        )
        max_repeat = self._integer(
            request,
            "max_repeat_count",
            int(defaults["max_repeat_count"]),
        )
        max_iter = self._integer(
            request,
            "max_iter_count",
            int(defaults["max_iter_count"]),
        )
        population = self._integer(
            request,
            "population_size",
            int(defaults["population_size"]),
        )
        tabu_length = self._integer(
            request,
            "tabu_length",
            int(defaults["tabu_length"]),
        )
        if max_repeat <= 0 or max_iter <= 0 or population < 2 or tabu_length <= 0:
            raise ValueError(
                "max_repeat_count, max_iter_count and tabu_length must be positive; "
                "population_size must be at least 2"
            )

        started_at = time.monotonic()
        solved = solve_deterministic_hls(
            dimensions,
            seed=seed,
            max_iterations=max_iter,
            population_size=population,
            search_mode=search_mode,
            random_strategy=random_strategy,
            tabu_length=tabu_length,
            max_repeat_count=max_repeat,
        )
        elapsed = time.monotonic() - started_at
        schedule = solved["schedule"]
        self._validate_schedule(schedule, dimensions)
        makespan = int(solved["makespan"])
        if makespan <= 0:
            raise RuntimeError("Deterministic HLS returned a non-positive makespan")
        candidate = {
            "seed": seed,
            "objectives": {"makespan": makespan},
            "schedule": schedule,
        }
        return {
            "success": True,
            "instance_name": instance_name,
            "model": "deterministic-hybrid-local-search",
            "device": "cpu",
            "n_jobs": dimensions["num_jobs"],
            "n_machines": dimensions["num_machines"],
            "n_operations": dimensions["num_operations"],
            "objectives": {"makespan": makespan},
            "runtime_seconds": round(elapsed, 3),
            "seed": seed,
            "seeds_tried": [seed],
            "portfolio_candidates": [candidate],
            "execution_mode": "fixed_iterations",
            "deterministic": True,
            "iterations_requested": max_iter,
            "iterations_executed": int(solved["iterations_executed"]),
            "evaluations": int(solved["evaluations"]),
            "time_budget_seconds": total_time,
            "time_budget_ignored": True,
            "copt_enabled": False,
            "cpsat_enabled": False,
            "additional_data_used": False,
            "additional_data_valid": additional_valid,
            "feasible": True,
            "schedule": schedule,
        }

    def _portfolio_seeds(self, requested_seed: int) -> list[int]:
        inference = self.config["inference"]
        configured = inference.get("portfolio_seeds", [])
        if not isinstance(configured, list):
            raise ValueError("inference.portfolio_seeds must be a list")
        seeds = []
        for value in [requested_seed, *configured]:
            candidate = int(value)
            if not 0 <= candidate <= 4294967295:
                raise ValueError("portfolio seeds must be unsigned integers")
            if candidate not in seeds:
                seeds.append(candidate)
        return seeds

    def _run_native_portfolio(
        self,
        *,
        instance_path: Path,
        seeds: list[int],
        search_mode: float,
        random_strategy: float,
        max_repeat: int,
        max_iter: int,
        population: int,
        tabu_length: int,
        hls_budget: int,
    ) -> list[dict[str, Any]]:
        configured_workers = int(
            self.config["inference"].get("max_parallel_runs", 1)
        )
        workers = max(1, min(len(seeds), configured_workers))
        results = []
        errors = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    self._run_native,
                    instance_path,
                    search_mode,
                    random_strategy,
                    max_repeat,
                    max_iter,
                    population,
                    tabu_length,
                    hls_budget,
                    seed,
                ): seed
                for seed in seeds
            }
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as exc:
                    errors.append(
                        f"seed {futures[future]}: {exc}"
                    )
        if not results:
            detail = "; ".join(errors) or "no candidate was produced"
            raise RuntimeError(
                f"All HLS portfolio runs failed: {detail}"
            )
        return results

    def _run_native(
        self,
        instance_path: Path,
        search_mode: float,
        random_strategy: float,
        max_repeat: int,
        max_iter: int,
        population: int,
        tabu_length: int,
        hls_budget: int,
        seed: int,
    ) -> dict[str, Any]:
        command = [
            str(self.executable),
            str(instance_path),
            str(search_mode),
            str(random_strategy),
            str(max_repeat),
            str(max_iter),
            str(population),
            str(tabu_length),
            "0",
            str(hls_budget),
            str(seed),
        ]
        environment = os.environ.copy()
        environment.update(HLS_ENVIRONMENT)
        try:
            if self._use_wsl:
                completed = self._run_wsl(command, environment, hls_budget)
            else:
                completed = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=hls_budget + 20.0,
                    env=environment,
                )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"HLS solver exceeded the "
                f"{hls_budget + 20.0:.0f}s process limit"
            ) from exc
        if completed.returncode != 0:
            detail = f"stderr={completed.stderr[-2000:]!r}; stdout={completed.stdout[-2000:]!r}"
            raise RuntimeError(
                f"HLS solver exited with status "
                f"{completed.returncode}: {detail}"
            )
        try:
            result = self._parse_result(completed.stdout)
            if not isinstance(result, dict) or not isinstance(result.get("schedule"), list):
                raise RuntimeError("HLS returned an invalid result object")
            makespan = float(result["makespan"])
            if not math.isfinite(makespan) or makespan <= 0:
                raise RuntimeError("HLS returned a non-positive or non-finite makespan")
        except (RuntimeError, TypeError, ValueError, KeyError) as exc:
            raise RuntimeError(
                f"{exc}; stderr={completed.stderr[-2000:]!r}; stdout={completed.stdout[-2000:]!r}"
            ) from exc
        result["seed"] = seed
        return result

    @staticmethod
    def _required_text(request: dict[str, Any], field: str) -> str:
        value = request.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        if "\x00" in value:
            raise ValueError(f"{field} must not contain NUL characters")
        return value

    @staticmethod
    def _safe_instance_name(value: Any) -> str:
        candidate = Path(str(value or "instance")).name
        if candidate.lower().endswith(".fjs"):
            candidate = candidate[:-4]
        candidate = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate)
        return candidate[:80] if candidate not in {"", ".", ".."} else "instance"

    @staticmethod
    def _integer(request: dict[str, Any], field: str, default: int) -> int:
        value = request.get(field, default)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer")
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be an integer") from exc
        return parsed

    @staticmethod
    def _number(request: dict[str, Any], field: str, default: float) -> float:
        value = request.get(field, default)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be a number")
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a number") from exc
        return parsed

    def _unit_interval(
        self,
        request: dict[str, Any],
        field: str,
        default: float,
    ) -> float:
        value = self._number(request, field, default)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{field} must be between 0 and 1")
        return value

    def _normalize_raw(self, raw_lines: str) -> tuple[str, dict[str, Any]]:
        text = raw_lines.replace("\r\n", "\n").replace("\r", "\n")
        text = text.lstrip("\ufeff")
        lines = text.splitlines()
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            raise ValueError("raw_lines is empty")
        header = lines[0].split()
        if len(header) < 2:
            raise ValueError(
                "raw_lines header must contain num_jobs and num_machines"
            )
        try:
            num_jobs, num_machines = int(header[0]), int(header[1])
        except ValueError as exc:
            raise ValueError("raw_lines header fields 1 and 2 must be integers") from exc
        if num_jobs <= 0 or num_machines <= 0:
            raise ValueError("num_jobs and num_machines must be positive")
        if len(lines) != num_jobs + 1:
            raise ValueError(
                f"raw_lines declares {num_jobs} jobs but contains {len(lines) - 1} rows"
            )
        metadata = header[2] if len(header) >= 3 else "0"
        try:
            float(metadata)
        except ValueError as exc:
            raise ValueError("raw_lines header metadata must be numeric") from exc

        parsed_jobs: list[list[list[tuple[int, int]]]] = []
        machine_ids: list[int] = []
        for job_index, line in enumerate(lines[1:], start=1):
            try:
                values = [int(value) for value in line.split()]
            except ValueError as exc:
                raise ValueError(f"raw_lines job {job_index} contains a non-integer") from exc
            if not values or values[0] <= 0:
                raise ValueError(f"raw_lines job {job_index} has no operations")
            cursor = 1
            operations = []
            for operation_index in range(values[0]):
                if cursor >= len(values):
                    raise ValueError(
                        f"raw_lines job {job_index} operation {operation_index + 1} is truncated"
                    )
                option_count = values[cursor]
                cursor += 1
                if option_count <= 0 or cursor + 2 * option_count > len(values):
                    raise ValueError(
                        f"raw_lines job {job_index} operation "
                        f"{operation_index + 1} has an invalid option count"
                    )
                options = []
                for _ in range(option_count):
                    machine_id, processing_time = values[cursor : cursor + 2]
                    cursor += 2
                    if processing_time <= 0:
                        raise ValueError("processing times must be positive")
                    machine_ids.append(machine_id)
                    options.append((machine_id, processing_time))
                operations.append(options)
            if cursor != len(values):
                raise ValueError(f"raw_lines job {job_index} has trailing values")
            parsed_jobs.append(operations)

        zero_based = 0 in machine_ids
        normalized_jobs = []
        for operations in parsed_jobs:
            normalized_operations = []
            for options in operations:
                normalized_options = []
                for machine_id, processing_time in options:
                    normalized_machine = machine_id + 1 if zero_based else machine_id
                    if not 1 <= normalized_machine <= num_machines:
                        raise ValueError(
                            f"machine {machine_id} is outside the valid range for "
                            f"{num_machines} machines"
                        )
                    normalized_options.append((normalized_machine, processing_time))
                normalized_operations.append(normalized_options)
            normalized_jobs.append(normalized_operations)

        normalized_lines = [f"{num_jobs} {num_machines} {metadata}"]
        for operations in normalized_jobs:
            values = [str(len(operations))]
            for options in operations:
                values.append(str(len(options)))
                for machine_id, processing_time in options:
                    values.extend((str(machine_id), str(processing_time)))
            normalized_lines.append(" ".join(values))
        return (
            "\n".join(normalized_lines) + "\n",
            {
                "num_jobs": num_jobs,
                "num_machines": num_machines,
                "num_operations": sum(len(job) for job in parsed_jobs),
                "job_operation_counts": tuple(len(job) for job in parsed_jobs),
                "jobs": normalized_jobs,
            },
        )

    @staticmethod
    def _native_solver_raw(
        normalized_raw: str,
        dimensions: dict[str, Any],
    ) -> str:
        """Compact header machine count so native C++ always detects 1-based input.

        The compiled ``production_scheduling`` binary treats an ``.fjs`` file as
        1-based only when the maximum machine ID appearing in the operations
        equals the header's ``num_machines`` field. When trailing machines are
        unused or temporarily excluded during closed-loop reoptimization,
        ``max_used_machine < num_machines`` causes the binary to skip ``-1``
        conversion and emit 1-based machine IDs. Only the temporary native input
        header is compacted; Python-side ``dimensions["num_machines"]``,
        ``n_machines``, validation, and downstream matrices remain unchanged.
        """
        used_machines = [
            machine_id
            for job in dimensions["jobs"]
            for operations in job
            for machine_id, _ in operations
        ]
        if not used_machines:
            return normalized_raw
        max_used_machine = max(used_machines)
        if max_used_machine >= int(dimensions["num_machines"]):
            return normalized_raw
        lines = normalized_raw.splitlines()
        if not lines:
            return normalized_raw
        header = lines[0].split()
        if len(header) < 2:
            return normalized_raw
        header[1] = str(max_used_machine)
        lines[0] = " ".join(header)
        return "\n".join(lines) + ("\n" if normalized_raw.endswith("\n") else "")

    def _solve_cpsat(
        self,
        normalized_raw: str,
        dimensions: dict[str, Any],
        time_limit: int,
    ) -> dict[str, Any] | None:
        try:
            from ortools.sat.python import cp_model
        except ImportError:
            return None

        lines = [
            line for line in normalized_raw.splitlines() if line.strip()
        ]
        header = lines[0].split()
        num_jobs = int(header[0])
        num_machines = int(header[1])
        jobs = []
        for line in lines[1 : num_jobs + 1]:
            values = [int(value) for value in line.split()]
            operation_count = values[0]
            cursor = 1
            operations = []
            for _ in range(operation_count):
                option_count = values[cursor]
                cursor += 1
                options = []
                for _ in range(option_count):
                    machine_id, process_time = values[cursor : cursor + 2]
                    cursor += 2
                    options.append((machine_id, process_time))
                operations.append(options)
            jobs.append(operations)

        horizon = sum(
            max(process_time for _, process_time in options)
            for job in jobs
            for options in job
        )
        model = cp_model.CpModel()
        starts = {}
        ends = {}
        machine_intervals = {
            machine_id: [] for machine_id in range(1, num_machines + 1)
        }
        choices = {}

        for job_id, operations in enumerate(jobs):
            for operation_id, options in enumerate(operations):
                start = model.NewIntVar(
                    0,
                    horizon,
                    f"start_{job_id}_{operation_id}",
                )
                end = model.NewIntVar(
                    0,
                    horizon,
                    f"end_{job_id}_{operation_id}",
                )
                starts[(job_id, operation_id)] = start
                ends[(job_id, operation_id)] = end
                operation_choices = []
                for machine_id, process_time in options:
                    selected = model.NewBoolVar(
                        f"select_{job_id}_{operation_id}_{machine_id}"
                    )
                    interval = model.NewOptionalIntervalVar(
                        start,
                        process_time,
                        end,
                        selected,
                        f"interval_{job_id}_{operation_id}_{machine_id}",
                    )
                    machine_intervals[machine_id].append(interval)
                    choices[(job_id, operation_id, machine_id)] = selected
                    operation_choices.append(selected)
                model.AddExactlyOne(operation_choices)
                if operation_id > 0:
                    model.Add(
                        start >= ends[(job_id, operation_id - 1)]
                    )

        for intervals in machine_intervals.values():
            model.AddNoOverlap(intervals)

        makespan = model.NewIntVar(0, horizon, "makespan")
        model.AddMaxEquality(
            makespan,
            [
                ends[(job_id, len(operations) - 1)]
                for job_id, operations in enumerate(jobs)
            ],
        )
        model.Minimize(makespan)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(time_limit)
        solver.parameters.num_search_workers = min(
            8,
            max(1, os.cpu_count() or 1),
        )
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None

        schedule = []
        for job_id, operations in enumerate(jobs):
            for operation_id, options in enumerate(operations):
                selected_machine = None
                for machine_id, _ in options:
                    if solver.Value(
                        choices[(job_id, operation_id, machine_id)]
                    ):
                        selected_machine = machine_id
                        break
                if selected_machine is None:
                    continue
                start_time = solver.Value(starts[(job_id, operation_id)])
                end_time = solver.Value(ends[(job_id, operation_id)])
                schedule.append(
                    {
                        "job_id": job_id,
                        "operation_index": operation_id,
                        "operation_id": sum(
                            len(jobs[index])
                            for index in range(job_id)
                        )
                        + operation_id,
                        "machine_id": selected_machine - 1,
                        "start_time": start_time,
                        "end_time": end_time,
                        "processing_time": end_time - start_time,
                    }
                )
        self._validate_schedule(schedule, dimensions)
        return {
            "success": True,
            "instance_name": "cp_sat_candidate",
            "model": "HLS+CP-SAT",
            "device": "cpu",
            "n_jobs": dimensions["num_jobs"],
            "n_machines": dimensions["num_machines"],
            "n_operations": dimensions["num_operations"],
            "objectives": {
                "makespan": solver.ObjectiveValue(),
            },
            "runtime_seconds": round(solver.WallTime(), 3),
            "seed": 0,
            "copt_enabled": False,
            "additional_data_used": False,
            "additional_data_valid": False,
            "feasible": True,
            "schedule": schedule,
        }

    @staticmethod
    def _validate_additional(
        additional_lines: str,
        num_jobs: int,
        num_machines: int,
        job_operation_counts: tuple[int, ...],
    ) -> None:
        lines = [
            line
            for line in additional_lines.replace("\r\n", "\n").splitlines()
            if line.strip()
        ]
        expected = 2 * num_jobs + 2 * num_machines
        if len(lines) != expected:
            raise ValueError(
                f"additional_lines must contain {expected} rows for "
                f"{num_jobs} jobs and {num_machines} machines"
            )
        values = []
        for index, line in enumerate(lines, start=1):
            try:
                values.append([int(value) for value in line.split()])
            except ValueError as exc:
                raise ValueError(
                    f"additional_lines row {index} contains a non-integer"
                ) from exc
        cursor = 0
        for job_index, operation_count in enumerate(job_operation_counts):
            row = values[cursor]
            cursor += 1
            if not row or row[0] != operation_count:
                raise ValueError(
                    f"additional_lines energy row {job_index + 1} must declare "
                    f"{operation_count} operations"
                )
            position = 1
            for operation_index in range(operation_count):
                if position >= len(row):
                    raise ValueError(
                        f"additional_lines energy row {job_index + 1} operation "
                        f"{operation_index + 1} is truncated"
                    )
                option_count = row[position]
                position += 1
                if option_count <= 0 or position + 2 * option_count > len(row):
                    raise ValueError(
                        f"additional_lines energy row {job_index + 1} operation "
                        f"{operation_index + 1} has an invalid option count"
                    )
                for _ in range(option_count):
                    machine_id = row[position]
                    position += 2
                    if not 1 <= machine_id <= num_machines:
                        raise ValueError(
                            f"additional_lines energy row {job_index + 1} contains "
                            f"an invalid machine id"
                        )
            if position != len(row):
                raise ValueError(
                    f"additional_lines energy row {job_index + 1} contains "
                    "trailing values"
                )
        for job_index in range(num_jobs):
            if len(values[cursor]) != 5:
                raise ValueError(
                    f"additional_lines feature row {job_index + 1} must contain 5 values"
                )
            cursor += 1
        for matrix_name in ("transport-time", "transport-energy"):
            for row_index in range(num_machines):
                if len(values[cursor]) != num_machines:
                    raise ValueError(
                        f"additional_lines {matrix_name} row {row_index + 1} "
                        f"must contain {num_machines} values"
                    )
                cursor += 1

    @staticmethod
    def _parse_result(stdout: str) -> dict[str, Any]:
        marker = "HLS_RESULT_JSON: "
        for line in reversed(stdout.splitlines()):
            if line.startswith(marker):
                try:
                    return json.loads(line[len(marker) :])
                except json.JSONDecodeError as exc:
                    raise RuntimeError("HLS returned malformed result JSON") from exc
        raise RuntimeError("HLS did not return a machine-readable result")

    @staticmethod
    def _validate_schedule(
        schedule: list[dict[str, Any]],
        dimensions: dict[str, Any],
    ) -> None:
        if not isinstance(schedule, list) or not schedule:
            raise RuntimeError("HLS returned an empty schedule")
        actual = {
            (int(row["job_id"]), int(row["operation_index"]))
            for row in schedule
        }
        if (
            len(actual) != len(schedule)
            or len(schedule) != dimensions["num_operations"]
        ):
            raise RuntimeError("HLS returned duplicate or missing operations")

        by_machine: dict[int, list[dict[str, Any]]] = {}
        by_job: dict[int, list[dict[str, Any]]] = {}
        jobs = dimensions["jobs"]
        for row in schedule:
            start = float(row["start_time"])
            end = float(row["end_time"])
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end < start:
                raise RuntimeError("HLS returned an invalid time interval")
            job_id = int(row["job_id"])
            operation_id = int(row["operation_index"])
            if (
                job_id < 0
                or job_id >= len(jobs)
                or operation_id < 0
                or operation_id >= len(jobs[job_id])
            ):
                raise RuntimeError(
                    "HLS returned an invalid operation identifier"
                )
            machine_id = int(row["machine_id"])
            if not 0 <= machine_id < dimensions["num_machines"]:
                raise RuntimeError("HLS returned an invalid machine identifier")
            options = dict(jobs[job_id][operation_id])
            if machine_id + 1 not in options:
                raise RuntimeError(
                    "HLS selected an ineligible machine"
                )
            if end - start != options[machine_id + 1]:
                raise RuntimeError(
                    "HLS returned an invalid processing duration"
                )
            by_machine.setdefault(machine_id, []).append(row)
            by_job.setdefault(job_id, []).append(row)

        for rows in by_machine.values():
            rows.sort(key=lambda row: (row["start_time"], row["end_time"]))
            if any(
                float(left["end_time"]) > float(right["start_time"])
                for left, right in zip(rows, rows[1:])
            ):
                raise RuntimeError("HLS schedule contains overlapping machine work")
        for rows in by_job.values():
            rows.sort(key=lambda row: row["operation_index"])
            if [row["operation_index"] for row in rows] != list(range(len(rows))):
                raise RuntimeError("HLS returned a gap in job operation indices")
            if any(
                float(left["end_time"]) > float(right["start_time"])
                for left, right in zip(rows, rows[1:])
            ):
                raise RuntimeError("HLS schedule violates job precedence")
