"""Standalone inference API for the single-objective FJSP DRL model.

This package wraps the ``fjsp-drl`` model into a deployable service.  It
solves one FJSP instance by loading the trained HGNN+PPO checkpoint and
returning the obtained makespan and schedule.
"""

import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional


PACKAGE_ROOT = Path(__file__).resolve().parent
LIB_ROOT = PACKAGE_ROOT / "lib"
sys.path.insert(0, str(LIB_ROOT))


def _as_float(value: Any) -> float:
    return float(value)


class DRLSolver:
    """Loads the single-objective FJSP DRL model and solves instances."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        sample: bool = True,
        num_samples: int = 100,
        config_path: Optional[str] = None,
    ) -> None:
        self.device = device or os.getenv("DRL_DEVICE", "cuda")
        self.sample = sample
        self.num_samples = num_samples

        import numpy as np
        import torch

        self._torch = torch
        self._np = np
        self._device = torch.device(self.device)

        # Match the original test script: make newly created tensors live on
        # the selected device by default.
        if self._device.type == "cuda":
            torch.set_default_tensor_type("torch.cuda.FloatTensor")
        else:
            torch.set_default_tensor_type("torch.FloatTensor")

        config_path = config_path or os.getenv(
            "DRL_CONFIG_PATH", str(PACKAGE_ROOT / "config.json")
        )
        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)

        self.env_paras = copy.deepcopy(config["env_paras"])
        self.model_paras = copy.deepcopy(config["model_paras"])
        self.train_paras = copy.deepcopy(config["train_paras"])
        self.model_paras["device"] = self._device
        self.model_paras["actor_in_dim"] = (
            self.model_paras["out_size_ma"] * 2
            + self.model_paras["out_size_ope"] * 2
        )
        self.model_paras["critic_in_dim"] = (
            self.model_paras["out_size_ma"] + self.model_paras["out_size_ope"]
        )

        # Import the packaged code after sys.path and device are configured.
        import PPO_model
        from env.fjsp_env import FJSPEnv
        from env.load_data import nums_detec

        self._PPO_model = PPO_model
        self._FJSPEnv = FJSPEnv
        self._nums_detec = nums_detec

        model_path = model_path or os.getenv(
            "DRL_MODEL_PATH", str(PACKAGE_ROOT / "models" / "save_10_5.pt")
        )
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        self.ppo = PPO_model.PPO(self.model_paras, self.train_paras)
        state_dict = torch.load(model_path, map_location=self._device)
        self.ppo.policy.load_state_dict(state_dict)
        self.ppo.policy_old.load_state_dict(state_dict)
        self.ppo.policy.to(self._device)
        self.ppo.policy_old.to(self._device)
        self.ppo.policy.eval()
        self.ppo.policy_old.eval()

    def _create_env(self, instance_text: str, batch_size: int):
        import torch

        lines = [line.strip() for line in instance_text.splitlines() if line.strip()]
        n_j, n_m, _ = self._nums_detec(lines)

        env_paras = copy.deepcopy(self.env_paras)
        env_paras["device"] = self._device
        env_paras["num_jobs"] = n_j
        env_paras["num_mas"] = n_m
        env_paras["batch_size"] = batch_size

        # ``FJSPEnv(data_source='file')`` loads an instance from disk, so write
        # the supplied text to a short-lived temporary file.
        with tempfile.NamedTemporaryFile(
            "w", suffix=".fjs", delete=False, encoding="utf-8"
        ) as temp_file:
            temp_file.write(instance_text)
            temp_path = temp_file.name

        try:
            env = self._FJSPEnv(
                case=[temp_path] * batch_size,
                env_paras=env_paras,
                data_source="file",
            )
        finally:
            os.unlink(temp_path)
        return env

    def _run(self, env):
        memories = self._PPO_model.Memory()
        state = env.state
        dones = env.done_batch
        while not dones.all():
            with self._torch.no_grad():
                actions = self.ppo.policy_old.act(
                    state,
                    memories,
                    dones,
                    flag_sample=self.sample,
                    flag_train=False,
                )
            state, _, dones = env.step(actions)
        return env

    @staticmethod
    def _schedule_for_batch(env, batch_index: int) -> List[Dict[str, Any]]:
        schedules = env.schedules_batch[batch_index].cpu().numpy()
        num_opes = int(env.nums_opes[batch_index])
        result = []
        for operation_id in range(num_opes):
            machine_id = int(schedules[operation_id][1])
            start_time = _as_float(schedules[operation_id][2])
            end_time = _as_float(schedules[operation_id][3])
            job_id, operation_in_job = env.get_idx(operation_id, batch_index)
            result.append(
                {
                    "operation": operation_id,
                    "job": int(job_id),
                    "operation_in_job": int(operation_in_job),
                    "machine": machine_id,
                    "start": start_time,
                    "end": end_time,
                }
            )
        return result

    def solve(self, instance_text: str, sample: Optional[bool] = None) -> Dict[str, Any]:
        """Solve one instance and return makespan and schedule."""
        if not instance_text.strip():
            raise ValueError("instance_text is empty")
        use_sample = self.sample if sample is None else bool(sample)
        batch_size = self.num_samples if use_sample else 1

        env = self._create_env(instance_text, batch_size=batch_size)
        env = self._run(env)

        makespans = env.makespan_batch.cpu().numpy()
        best_index = int(self._np.argmin(makespans)) if use_sample else 0
        best_makespan = _as_float(makespans[best_index])
        feasible, _ = env.validate_gantt()

        return {
            "objective": "makespan",
            "makespan": best_makespan,
            "sampling": use_sample,
            "num_samples": batch_size,
            "best_batch_index": best_index,
            "feasible": bool(feasible),
            "schedule": self._schedule_for_batch(env, best_index),
            "all_makespans": [_as_float(value) for value in makespans],
        }


def solve_file(
    instance_path: str,
    model_path: Optional[str] = None,
    device: Optional[str] = None,
    sample: bool = True,
    num_samples: int = 100,
) -> Dict[str, Any]:
    """Convenience wrapper for solving an instance file."""
    text = Path(instance_path).read_text(encoding="utf-8")
    solver = DRLSolver(
        model_path=model_path,
        device=device,
        sample=sample,
        num_samples=num_samples,
    )
    return solver.solve(text)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Solve a single-objective FJSP instance with the DRL model"
    )
    parser.add_argument("instance", help="Path to an FJSP instance file")
    parser.add_argument("--model", default=None, help="Checkpoint path")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument("--greedy", action="store_true", help="Use greedy DRL-G mode")
    parser.add_argument("--num-samples", type=int, default=100)
    args = parser.parse_args()

    result = solve_file(
        args.instance,
        model_path=args.model,
        device=args.device,
        sample=not args.greedy,
        num_samples=args.num_samples,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
