"""Standalone inference API for the multi-objective FJSP NCO model.

The folder is intended to be uploaded as an independent deployment package.
It loads the packaged DCAN checkpoint and exposes a small Python API for
solving a single FJSP instance with the objectives:

    makespan, earliness_tardiness_cost, energy_consumption

The returned result contains the full Pareto front obtained by sampling the
preference-conditioned policy, the FIFO baseline, the FIFO-ratio selected
solution and its hypervolume.
"""

import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional


PACKAGE_ROOT = Path(__file__).resolve().parent
SOLVER_ROOT = PACKAGE_ROOT.parent
sys.path.insert(0, str(PACKAGE_ROOT / "nco_lib"))


def _as_float(value: Any) -> float:
    return float(value)


class NCOSolver:
    """Loads the packaged multi-objective NCO model and solves FJSP instances."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        data_source: str = "BenchData",
        num_candidates: int = 105,
        seed: int = 50,
        deadline_alpha: float = 1.0,
    ) -> None:
        self.device = device or os.getenv("NCO_DEVICE", "cuda")
        self.data_source = data_source or os.getenv("NCO_DATA_SOURCE", "BenchData")
        self.num_candidates = num_candidates
        self.seed = seed
        self.deadline_alpha = deadline_alpha

        os.environ["NCO_DEVICE"] = self.device
        os.environ["NCO_DATA_SOURCE"] = self.data_source

        # Import the packaged modules after device/env configuration is set.
        from common_utils import (
            das_dennis,
            find_pareto_efficient_solutions,
            sample_action,
            setup_seed,
        )
        from data_utils import parse_additional_data, text_to_matrix
        from enums import ModelArchitecture, ObjectiveFn
        from model.PPO import PPO
        from mo_fjsp_env_same_op_nums import MOFJSPEnvForSameOpNums

        self._das_dennis = das_dennis
        self._find_pareto = find_pareto_efficient_solutions
        self._sample_action = sample_action
        self._setup_seed = setup_seed
        self._text_to_matrix = text_to_matrix
        self._parse_add_data = parse_additional_data
        self._ObjectiveFn = ObjectiveFn
        self._ModelArchitecture = ModelArchitecture
        self._MOFJSPEnv = MOFJSPEnvForSameOpNums

        objective_fns = [
            ObjectiveFn.MAKESPAN,
            ObjectiveFn.EARLINESS_TARDINESS_COST,
            ObjectiveFn.ENERGY_CONSUMPTION,
        ]
        self.objective_fns = objective_fns

        model_path = model_path or os.getenv(
            "NCO_MODEL_PATH",
            str(
                PACKAGE_ROOT
                / "models"
                / "10x5_mo_daniel_conditional_op_and_mch_mak_ear_tar_cos_ene_con_MO.pth"
            ),
        )
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        config = SimpleNamespace(
            device=self.device,
            fea_j_input_dim=10,
            fea_m_input_dim=8,
            layer_fea_output_dim=[32, 8],
            num_heads_OAB=[4, 4],
            num_heads_MAB=[4, 4],
            dropout_prob=0.0,
            num_mlp_layers_actor=3,
            hidden_dim_actor=64,
            num_mlp_layers_critic=3,
            hidden_dim_critic=64,
            single_value_critic=False,
            objective_fn=objective_fns,
            model_architecture=ModelArchitecture.MO_DANIEL_CONDITIONAL_OP_AND_MCH,
            use_gamma_beta=True,
            # Training-loop fields required by PPO.__init__; inference does not
            # update the network, so these values are only structural.
            lr=3e-4,
            gamma=1.0,
            gae_lambda=0.98,
            eps_clip=0.2,
            k_epochs=4,
            tau=0.0,
            ploss_coef=1.0,
            vloss_coef=0.5,
            entloss_coef=0.01,
            minibatch_size=1024,
        )

        import torch

        self._torch = torch
        self._device = torch.device(self.device)
        self.ppo = PPO(config=config, multi_objective=True)
        state_dict = torch.load(model_path, map_location=self._device)
        self.ppo.policy.load_state_dict(state_dict)
        self.ppo.policy.to(self._device)
        self.ppo.policy.eval()
        self.config = config

    def _preferences(self) -> Any:
        """Return a preference tensor for the current three objectives."""
        import numpy as np
        import torch

        all_prefs = self._das_dennis(13, 3)
        if self.num_candidates > len(all_prefs):
            all_prefs = self._das_dennis(
                max(13, int(np.ceil((self.num_candidates - 1) / 2))), 3
            )
        if len(all_prefs) < self.num_candidates:
            all_prefs = np.resize(all_prefs, (self.num_candidates, 3))
        prefs = np.asarray(all_prefs[: self.num_candidates], dtype=np.float32)
        return torch.from_numpy(prefs).float().to(self._device)

    def _env(
        self,
        n_j: int,
        n_m: int,
        job_length: Any,
        op_pt: Any,
        add_data: Optional[Dict[str, Any]],
        batch_size: int,
    ) -> Any:
        env = self._MOFJSPEnv(
            n_j=n_j,
            n_m=n_m,
            objective_fns=self.objective_fns,
            data_source=self.data_source,
            use_simple_reward=False,
            use_lb_features=True,
        )
        add_data_list = [add_data for _ in range(batch_size)] if add_data else None
        env.set_initial_data(
            [job_length for _ in range(batch_size)],
            [op_pt for _ in range(batch_size)],
            deadline_alpha=self.deadline_alpha,
            add_data_list=add_data_list,
        )
        return env

    def _run_policy(self, env: Any, preferences: Any) -> None:
        import torch

        while True:
            with torch.no_grad():
                pi, _ = self.ppo.policy(
                    fea_j=env.state.fea_j_tensor,
                    op_mask=env.state.op_mask_tensor,
                    candidate=env.state.candidate_tensor,
                    fea_m=env.state.fea_m_tensor,
                    mch_mask=env.state.mch_mask_tensor,
                    comp_idx=env.state.comp_idx_tensor,
                    dynamic_pair_mask=env.state.dynamic_pair_mask_tensor,
                    fea_pairs=env.state.fea_pairs_tensor,
                    preferences=preferences,
                )
            action, _ = self._sample_action(pi)
            _, _, done = env.step(actions=action.cpu().numpy())
            if done.all():
                break

    def _objectives(self, env: Any, batch_size: int) -> Any:
        import numpy as np

        makespan = np.asarray(env.current_makespan[:batch_size], dtype=np.float64)
        cost = np.asarray(
            env.compute_earliness_tardiness_cost()[:batch_size], dtype=np.float64
        )
        energy = np.asarray(
            env.compute_energy_consumption()[:batch_size], dtype=np.float64
        )
        return np.stack([makespan, cost, energy], axis=1)

    @staticmethod
    def _fifo_action(env: Any) -> Any:
        import numpy as np

        unfinished = env.mask[0] == 0
        if not np.any(unfinished):
            raise RuntimeError("FIFO heuristic received a completed environment")
        ready_times = np.where(
            unfinished,
            env.candidate_free_time[0],
            np.inf,
        )
        chosen_job = int(np.argmin(ready_times))
        chosen_op = env.candidate[0, chosen_job]
        feasible_machines = [
            mch
            for mch in range(env.number_of_machines)
            if env.process_relation[0, chosen_op, mch]
        ]
        if not feasible_machines:
            raise RuntimeError("FIFO heuristic found no available machine")
        available_mch = min(
            feasible_machines,
            key=lambda mch: env.op_pt[0, chosen_op, mch],
        )
        return np.array([chosen_job * env.number_of_machines + available_mch])

    @staticmethod
    def _independent_fifo_objective(
        instance_text: str,
        add_data_text: Any,
    ) -> Any:
        """Evaluate the shared repository FIFO+SPT baseline."""
        import numpy as np

        if not add_data_text:
            return None
        if str(SOLVER_ROOT) not in sys.path:
            sys.path.insert(0, str(SOLVER_ROOT))
        from common.instance import load_instance
        from eval.schedule_solution import build_fifo_solution

        with tempfile.TemporaryDirectory(prefix="nco_fifo_") as temp_dir:
            root = Path(temp_dir)
            raw_path = root / "instance.fjs"
            add_path = root / "instance.add.fjs"
            raw_path.write_text(instance_text, encoding="utf-8")
            add_path.write_text(add_data_text, encoding="utf-8")
            instance = load_instance(str(raw_path), str(add_path))
            solution = build_fifo_solution(instance)
        makespan, energy, penalty = solution.objectives
        return np.asarray([makespan, penalty, energy], dtype=np.float64)

    def _fifo_baseline(
        self,
        n_j: int,
        n_m: int,
        job_length: Any,
        op_pt: Any,
        add_data: Optional[Dict[str, Any]],
    ) -> Any:
        env = self._env(n_j, n_m, job_length, op_pt, add_data, batch_size=1)
        while True:
            action = self._fifo_action(env)
            _, _, done = env.step(actions=action)
            if done.all():
                break
        return self._objectives(env, batch_size=1)[0]

    @staticmethod
    def _fifo_ratio_distance(obj: Any, fifo: Any) -> float:
        import numpy as np

        eps = 1e-9
        ratio = np.asarray(obj, dtype=np.float64) / (
            np.asarray(fifo, dtype=np.float64) + eps
        )
        return float(np.sqrt(np.sum(ratio * ratio)))

    @staticmethod
    def _hv_single(obj: Any, fifo: Any, ref_ratio: float = 2.0) -> float:
        import numpy as np

        eps = 1e-9
        ratio = np.asarray(obj, dtype=np.float64) / (
            np.asarray(fifo, dtype=np.float64) + eps
        )
        # Single-point 3D hypervolume below reference (ref_ratio, ref_ratio,
        # ref_ratio). FIFO itself maps to (1, 1, 1) and yields HV = 1.0.
        volume = 1.0
        for value in ratio:
            if value >= ref_ratio:
                return 0.0
            volume *= ref_ratio - value
        return float(volume)

    def parse_instance_text(
        self, text: str, add_data_text: Optional[str] = None
    ) -> Dict[str, Any]:
        """Parse FJSP text (and optional multi-objective additional data)."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Empty FJSP instance text")
        job_length, op_pt = self._text_to_matrix(lines)
        n_j = int(job_length.shape[0])
        n_m = int(op_pt.shape[1])
        add_data = None
        if add_data_text:
            add_lines = [
                line.strip() for line in add_data_text.splitlines() if line.strip()
            ]
            add_data = self._parse_add_data(add_lines, n_j, n_m, job_length)
        return {
            "job_length": job_length,
            "op_pt": op_pt,
            "add_data": add_data,
            "n_j": n_j,
            "n_m": n_m,
        }

    def solve(
        self,
        instance_text: str,
        add_data_text: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Solve one FJSP instance and return a JSON-serializable result."""
        import numpy as np

        self._setup_seed(self.seed if seed is None else seed)
        parsed = self.parse_instance_text(instance_text, add_data_text=add_data_text)
        job_length = parsed["job_length"]
        op_pt = parsed["op_pt"]
        add_data = parsed["add_data"]
        n_j = parsed["n_j"]
        n_m = parsed["n_m"]

        preferences = self._preferences()
        batch_size = preferences.shape[0]

        candidate_env = self._env(
            n_j, n_m, job_length, op_pt, add_data, batch_size=batch_size
        )
        self._run_policy(candidate_env, preferences)
        candidate_objectives = self._objectives(candidate_env, batch_size)

        fifo_baseline_method = "independent_fifo_spt"
        fifo_baseline_error = None
        try:
            fifo_objective = self._independent_fifo_objective(
                instance_text,
                add_data_text,
            )
            if fifo_objective is None:
                raise RuntimeError("Additional data is required for FIFO+SPT")
        except Exception as exc:  # noqa: BLE001
            fifo_objective = self._fifo_baseline(
                n_j, n_m, job_length, op_pt, add_data
            )
            fifo_baseline_method = "nco_environment_fallback"
            fifo_baseline_error = f"{type(exc).__name__}: {exc}"

        pareto_objectives = self._find_pareto(candidate_objectives)

        distances = np.asarray(
            [
                self._fifo_ratio_distance(obj, fifo_objective)
                for obj in candidate_objectives
            ],
            dtype=np.float64,
        )
        selected_index = int(np.argmin(distances))
        selected_objective = candidate_objectives[selected_index]

        def objective_dict(values: Any) -> Dict[str, float]:
            return {
                "makespan": _as_float(values[0]),
                "earliness_tardiness_cost": _as_float(values[1]),
                "energy_consumption": _as_float(values[2]),
            }

        schedule = []
        selected_env = selected_index
        for op_idx in range(int(candidate_env.number_of_ops)):
            machine_id = int(
                candidate_env.op_mch_allocation[selected_env, op_idx]
            )
            if machine_id < 0:
                continue
            end_time = float(
                candidate_env.true_op_ct[selected_env, op_idx]
            )
            processing_time = float(
                candidate_env.true_op_pt[
                    selected_env,
                    op_idx,
                    machine_id,
                ]
            )
            start_time = end_time - processing_time
            job_id = 0
            for j in range(int(candidate_env.number_of_jobs)):
                first = int(
                    candidate_env.job_first_op_id[selected_env, j]
                )
                last = int(
                    candidate_env.job_last_op_id[selected_env, j]
                )
                if first <= op_idx <= last:
                    job_id = j
                    break
            schedule.append(
                {
                    "job_id": job_id,
                    "operation_index": int(
                        op_idx
                        - candidate_env.job_first_op_id[
                            selected_env,
                            job_id,
                        ]
                    ),
                    "operation_id": op_idx,
                    "machine_id": machine_id,
                    "start_time": start_time,
                    "end_time": end_time,
                    "processing_time": processing_time,
                }
            )
        schedule.sort(
            key=lambda row: (
                row["start_time"],
                row["machine_id"],
                row["job_id"],
                row["operation_index"],
            )
        )

        return {
            "objectives": [
                "makespan",
                "earliness_tardiness_cost",
                "energy_consumption",
            ],
            "num_candidates": batch_size,
            "fifo_baseline": objective_dict(fifo_objective),
            "fifo_baseline_method": fifo_baseline_method,
            "fifo_baseline_error": fifo_baseline_error,
            "pareto_front": [
                objective_dict(obj) for obj in pareto_objectives
            ],
            "selected_solution": objective_dict(selected_objective),
            "selected_hypervolume": self._hv_single(
                selected_objective, fifo_objective, ref_ratio=2.0
            ),
            "selected_fifo_ratio_distance": _as_float(
                distances[selected_index]
            ),
            "schedule": schedule,
        }


def solve_file(
    instance_path: str,
    add_data_path: Optional[str] = None,
    device: Optional[str] = None,
    model_path: Optional[str] = None,
    num_candidates: int = 105,
    seed: int = 50,
) -> Dict[str, Any]:
    """Convenience wrapper for solving instance files."""
    instance_text = Path(instance_path).read_text(encoding="utf-8")
    add_data_text = (
        Path(add_data_path).read_text(encoding="utf-8") if add_data_path else None
    )
    solver = NCOSolver(
        model_path=model_path,
        device=device,
        num_candidates=num_candidates,
        seed=seed,
    )
    return solver.solve(instance_text, add_data_text=add_data_text, seed=seed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Solve a multi-objective FJSP instance")
    parser.add_argument("instance", help="Path to an .fjs instance file")
    parser.add_argument("--add-data", default=None, help="Path to optional add-data file")
    parser.add_argument("--model", default=None, help="Checkpoint path")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument("--num-candidates", type=int, default=105)
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()

    result = solve_file(
        args.instance,
        add_data_path=args.add_data,
        device=args.device,
        model_path=args.model,
        num_candidates=args.num_candidates,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
