from __future__ import annotations

import copy
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import gym
import numpy as np
import torch

import PPO_model
from common.instance import load_instance
from drl_construct import get_drl_initial_solution, setup_seed
from env.load_data import nums_detec
from eval.env_evaluator import EnvScheduleEvaluator
from eval.fast_scheduler import FastScheduleEvaluator
from eval.moo_metrics import pick_by_fifo_ratio
from eval.schedule_solution import ScheduleSolution, build_fifo_solution
from lns.drl_policies import load_lns_policy
from lns.lns_solver import LNSConfig, run_lns


class DRLLNSScheduler:
    """Load the DRL construction + LNS policy and schedule one FJSP instance."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.engine_dir = Path(__file__).resolve().parent
        self.service_dir = self.engine_dir.parent
        candidates = (
            self.engine_dir,
            self.engine_dir / "model",
            self.service_dir,
            self.service_dir / "model",
        )
        artifact_dirs = tuple(
            dict.fromkeys(candidate.resolve() for candidate in candidates)
        )

        config_path = next(
            (path for path in artifact_dirs if (path / "config.json").is_file()),
            None,
        )
        if config_path is None:
            raise FileNotFoundError(
                "config.json was not found in: "
                + ", ".join(str(path) for path in artifact_dirs)
            )
        with (config_path / "config.json").open("r", encoding="utf-8") as stream:
            config = json.load(stream)

        self.inference_paras = dict(config["inference_paras"])
        self.device = torch.device("cpu")
        torch.set_num_threads(1)

        self.env_paras = dict(config["env_paras"])
        self.env_paras["device"] = self.device

        self.model_paras = dict(config["model_paras"])
        self.model_paras["device"] = self.device
        self.model_paras["actor_in_dim"] = (
            self.model_paras["out_size_ma"] * 2
            + self.model_paras["out_size_ope"] * 2
        )
        self.model_paras["critic_in_dim"] = (
            self.model_paras["out_size_ma"] + self.model_paras["out_size_ope"]
        )
        self.lns_paras = dict(config.get("lns_paras") or {})

        self.model_num_jobs = int(
            config.get("model_num_jobs") or self.env_paras.get("num_jobs", 15)
        )
        self.model_num_mas = int(
            config.get("model_num_mas") or self.env_paras.get("num_mas", 8)
        )
        self.allow_cross_scale = bool(config.get("allow_cross_scale", False))

        self.checkpoint_path = self._find_artifact(
            Path(self.inference_paras["checkpoint"]).name,
            artifact_dirs,
            "construction checkpoint",
        )
        self.lns_policy_path = self._find_artifact(
            Path(self.inference_paras["lns_policy_checkpoint"]).name,
            artifact_dirs,
            "LNS policy checkpoint",
        )

        self.model = self._load_ppo_model()
        self.lns_policy = load_lns_policy(
            str(self.lns_policy_path),
            self.model_num_jobs,
            self.model_num_mas,
            device=str(self.device),
        )

    @staticmethod
    def _find_artifact(
        name: str,
        artifact_dirs: tuple[Path, Path],
        label: str,
    ) -> Path:
        path = next(
            (dir_path / name for dir_path in artifact_dirs if (dir_path / name).is_file()),
            None,
        )
        if path is None:
            raise FileNotFoundError(
                f"{label} {name} was not found in: "
                + ", ".join(str(dir_path) for dir_path in artifact_dirs)
            )
        return path

    def _load_ppo_model(self):
        model = PPO_model.PPO(self.model_paras)
        state_dict = torch.load(self.checkpoint_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.policy_old.eval()
        return model

    @staticmethod
    def _make_env(raw_path: str, env_paras: dict[str, Any], batch_size: int):
        with open(raw_path, "r", encoding="utf-8") as stream:
            lines = stream.readlines()
        num_jobs, num_mas, _ = nums_detec(lines)
        parameters = copy.deepcopy(env_paras)
        parameters["num_jobs"] = num_jobs
        parameters["num_mas"] = num_mas
        parameters["batch_size"] = batch_size
        case = [raw_path] * batch_size
        try:
            return gym.make(
                "fjsp-v0",
                case=case,
                env_paras=parameters,
                data_source="file",
                disable_env_checker=True,
            )
        except TypeError:
            return gym.make(
                "fjsp-v0",
                case=case,
                env_paras=parameters,
                data_source="file",
            )

    @staticmethod
    def _trusted_pick(
        init_sol: ScheduleSolution,
        init_obj: tuple[float, float, float],
        candidates: list[ScheduleSolution],
        env_eval: EnvScheduleEvaluator,
        fast_eval: FastScheduleEvaluator,
        fifo_obj: tuple[float, float, float],
    ) -> tuple[ScheduleSolution, tuple[float, float, float], str]:
        pool: list[tuple[ScheduleSolution, tuple[float, float, float], bool]] = [
            (init_sol.copy(), init_obj, True)
        ]
        seen = {(tuple(init_sol.machines), tuple(init_sol.sequence))}
        for solution in candidates:
            key = (tuple(solution.machines), tuple(solution.sequence))
            if key in seen:
                continue
            seen.add(key)
            simulation = fast_eval.simulate(solution)
            solution.dispatch_order = simulation.dispatch_order
            trusted = env_eval.evaluate(solution, simulation.dispatch_order)
            if trusted[0] == float("inf"):
                if len(simulation.dispatch_order) < len(solution.machines):
                    continue
                trusted = (simulation.makespan, simulation.energy, simulation.penalty)
            pool.append((solution.copy(), trusted, False))

        objectives = [objective for _, objective, _ in pool]
        best_index = pick_by_fifo_ratio(objectives, fifo_obj)
        best_solution, best_objective, is_init = pool[best_index]
        label = "init" if is_init else "lns"
        return best_solution, best_objective, label

    def predict(self, request: dict[str, Any] | None) -> dict[str, Any]:
        request = request or {}
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")

        raw_lines = self._require_text(request, "raw_lines")
        additional_lines = self._require_text(request, "additional_lines")
        instance_name = self._safe_instance_name(request.get("instance_name"))

        num_samples = self._integer(
            request,
            "num_samples",
            int(self.inference_paras["default_num_samples"]),
        )
        max_num_samples = int(self.inference_paras["max_num_samples"])
        if not 1 <= num_samples <= max_num_samples:
            raise ValueError(
                f"num_samples must be between 1 and {max_num_samples}"
            )

        seed = self._integer(request, "seed", 0)
        allow_cross_scale = bool(
            request.get("allow_cross_scale", self.allow_cross_scale)
        )

        lns_time_limit = self._number(
            request,
            "lns_time_limit_seconds",
            float(self.inference_paras["default_lns_time_limit_seconds"]),
        )
        max_lns_time = float(self.inference_paras["max_lns_time_limit_seconds"])
        if not 0.1 <= lns_time_limit <= max_lns_time:
            raise ValueError(
                "lns_time_limit_seconds must be between 0.1 and "
                f"{max_lns_time}"
            )

        max_input_chars = int(self.inference_paras["max_input_chars"])
        if len(raw_lines) + len(additional_lines) > max_input_chars:
            raise ValueError(
                f"input text exceeds the {max_input_chars}-character limit"
            )

        normalized_raw = self._normalize_file_text(raw_lines)
        normalized_additional = self._normalize_file_text(additional_lines)
        raw_file_lines = normalized_raw.splitlines()
        if not raw_file_lines:
            raise ValueError("raw_lines is empty")

        header = raw_file_lines[0].split()
        if len(header) < 2:
            raise ValueError(
                "raw_lines header must contain at least: num_jobs num_machines"
            )
        try:
            num_jobs = int(header[0])
            num_machines = int(header[1])
        except ValueError as exc:
            raise ValueError(
                "raw_lines header fields 1 and 2 must be integers"
            ) from exc
        if num_jobs <= 0 or num_machines <= 0:
            raise ValueError("num_jobs and num_machines must be positive")
        if len(raw_file_lines) - 1 != num_jobs:
            raise ValueError(
                f"raw_lines declares {num_jobs} jobs but contains "
                f"{len(raw_file_lines) - 1} job rows"
            )

        if (
            not allow_cross_scale
            and (num_jobs, num_machines) != (self.model_num_jobs, self.model_num_mas)
        ):
            raise ValueError(
                "instance scale does not match the checkpoint configuration "
                f"({self.model_num_jobs}x{self.model_num_mas}); "
                "set allow_cross_scale=true to override"
            )

        started_at = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="drl_lns_") as temp_dir:
            root = Path(temp_dir)
            raw_dir = root / "raw"
            add_dir = root / "add"
            raw_dir.mkdir()
            add_dir.mkdir()
            raw_path = raw_dir / f"{instance_name}.fjs"
            add_path = add_dir / f"{instance_name}.fjs"
            raw_path.write_text(normalized_raw, encoding="utf-8")
            add_path.write_text(normalized_additional, encoding="utf-8")

            setup_seed(seed)
            instance = load_instance(str(raw_path), str(add_path))

            fifo_solution = build_fifo_solution(instance)
            fifo_objective = fifo_solution.objectives

            sample_env = self._make_env(
                str(raw_path), self.env_paras, num_samples
            )
            init_solution = get_drl_initial_solution(
                sample_env, self.model, None
            )

            fast_eval = FastScheduleEvaluator(instance)
            env_eval = EnvScheduleEvaluator(
                self._make_env(str(raw_path), self.env_paras, 1)
            )
            init_simulation = fast_eval.simulate(init_solution)
            init_solution.dispatch_order = init_simulation.dispatch_order
            init_objective = env_eval.evaluate(
                init_solution, init_solution.dispatch_order
            )
            if init_objective[0] == float("inf"):
                init_objective = (
                    init_simulation.makespan,
                    init_simulation.energy,
                    init_simulation.penalty,
                )
            init_solution.objectives = init_objective

            lns_config = LNSConfig.from_dict(self.lns_paras)
            lns_config.seed = seed
            lns_config.time_limit_sec = lns_time_limit
            lns_result = run_lns(
                instance,
                init_solution,
                fast_eval,
                lns_config,
                lns_policy=self.lns_policy,
            )

            final_solution, final_objective, pick_label = self._trusted_pick(
                init_solution,
                init_objective,
                [lns_result.best] + lns_result.elites,
                env_eval,
                fast_eval,
                fifo_objective,
            )

            final_simulation = fast_eval.simulate(final_solution)
            final_solution.dispatch_order = final_simulation.dispatch_order
            final_solution._starts = final_simulation.ope_start
            final_solution._job_ids = [
                instance.job_id(o) for o in range(instance.num_opes)
            ]
            final_solution._ope_idxs = [
                instance.ope_index_in_job(o) for o in range(instance.num_opes)
            ]

            schedule_rows = []
            for operation_id in range(instance.num_opes):
                end_time = float(final_simulation.ope_end[operation_id])
                machine_id = int(final_simulation.ope_machine[operation_id])
                if end_time < 0 or machine_id < 0:
                    continue
                start_time = float(final_simulation.ope_start[operation_id])
                schedule_rows.append(
                    {
                        "job_id": int(instance.job_id(operation_id)),
                        "operation_index": int(
                            instance.ope_index_in_job(operation_id)
                        ),
                        "operation_id": int(operation_id),
                        "machine_id": machine_id,
                        "start_time": start_time,
                        "end_time": end_time,
                        "processing_time": end_time - start_time,
                    }
                )
            schedule_rows.sort(
                key=lambda row: (
                    row["start_time"],
                    row["machine_id"],
                    row["job_id"],
                    row["operation_index"],
                )
            )

        runtime_seconds = round(time.monotonic() - started_at, 3)
        return {
            "success": True,
            "instance_name": instance_name,
            "model": self.checkpoint_path.name,
            "device": str(self.device),
            "num_samples": num_samples,
            "seed": seed,
            "n_jobs": num_jobs,
            "n_machines": num_machines,
            "n_operations": int(np.sum(instance.nums_ope)),
            "objectives": {
                "makespan": float(final_objective[0]),
                "energy": float(final_objective[1]),
                "penalty": float(final_objective[2]),
            },
            "init_objectives": {
                "makespan": float(init_objective[0]),
                "energy": float(init_objective[1]),
                "penalty": float(init_objective[2]),
            },
            "fifo_objectives": {
                "makespan": float(fifo_objective[0]),
                "energy": float(fifo_objective[1]),
                "penalty": float(fifo_objective[2]),
            },
            "runtime_seconds": runtime_seconds,
            "lns_time_limit_seconds": lns_time_limit,
            "lns_iterations": int(lns_result.iterations),
            "lns_improvements": int(lns_result.improvements),
            "lns_pick": pick_label,
            "feasible": (
                len(schedule_rows) == instance.num_opes
                and final_objective[0] != float("inf")
            ),
            "schedule": schedule_rows,
        }

    @staticmethod
    def _require_text(request: dict[str, Any], field: str) -> str:
        value = request.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        if "\x00" in value:
            raise ValueError(f"{field} must not contain NUL characters")
        return value

    @staticmethod
    def _normalize_file_text(text: str) -> str:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
        return normalized.rstrip() + "\n"

    @staticmethod
    def _safe_instance_name(value: Any) -> str:
        candidate = str(value or "instance").strip()
        candidate = Path(candidate).name
        if candidate.lower().endswith(".fjs"):
            candidate = candidate[:-4]
        candidate = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate)
        if candidate in {"", ".", ".."}:
            return "instance"
        return candidate[:80]

    @staticmethod
    def _integer(request: dict[str, Any], field: str, default: int) -> int:
        value = request.get(field, default)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be an integer")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be an integer") from exc

    @staticmethod
    def _number(request: dict[str, Any], field: str, default: float) -> float:
        value = request.get(field, default)
        if isinstance(value, bool):
            raise ValueError(f"{field} must be a number")
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a number") from exc
