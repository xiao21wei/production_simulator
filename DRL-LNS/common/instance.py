"""FJSP instance loading for LNS pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch

from env.load_data import load_fjs, nums_detec


@dataclass
class FJSPInstance:
    """Static problem data for one FJSP/MOFJSP instance."""

    raw_path: str
    add_path: str
    num_jobs: int
    num_mas: int
    num_opes: int

    proc_times: np.ndarray          # (num_opes, num_mas)
    ope_ma_adj: np.ndarray          # (num_opes, num_mas) bool/int
    ope_pre_adj: np.ndarray         # (num_opes, num_opes) bool
    opes_appertain: np.ndarray      # (num_opes,) job id
    num_ope_biases: np.ndarray      # (num_jobs,) first ope index
    nums_ope: np.ndarray            # (num_jobs,) ops per job
    end_ope_biases: np.ndarray      # (num_jobs,) last ope index

    proc_energy: np.ndarray         # (num_opes, num_mas)
    job_feat: np.ndarray            # (num_jobs, 5): weight, ready, due, early, tardy
    transport_time: np.ndarray      # (num_mas, num_mas)
    transport_energy: np.ndarray    # (num_mas, num_mas)

    feasible_machines: List[List[int]] = field(default_factory=list)

    def __post_init__(self):
        self.feasible_machines = []
        for o in range(self.num_opes):
            mas = np.where(self.ope_ma_adj[o] > 0)[0].tolist()
            self.feasible_machines.append(mas)

    def job_id(self, ope: int) -> int:
        return int(self.opes_appertain[ope])

    def ope_index_in_job(self, ope: int) -> int:
        j = self.job_id(ope)
        return int(ope - self.num_ope_biases[j])

    def prev_ope(self, ope: int) -> Optional[int]:
        j = self.job_id(ope)
        first = int(self.num_ope_biases[j])
        if ope <= first:
            return None
        return ope - 1


def resolve_add_path(
    raw_path: str,
    add_dir: Optional[str] = None,
    raw_root: Optional[str] = None,
) -> str:
    """Resolve paired add file path from raw path."""
    if add_dir:
        if raw_root:
            rel = os.path.relpath(raw_path, raw_root)
            return os.path.join(add_dir, rel)
        return os.path.join(add_dir, os.path.basename(raw_path))
    return raw_path.replace("/raw/", "/add/").replace("\\raw\\", "\\add\\")


def load_instance(raw_path: str, add_path: Optional[str] = None) -> FJSPInstance:
    """Load one instance from raw/add file pair."""
    add_path = add_path or resolve_add_path(raw_path)
    with open(raw_path, "r") as f:
        raw_lines = f.readlines()
    with open(add_path, "r") as f:
        add_lines = f.readlines()

    num_jobs, num_mas, num_opes = nums_detec(raw_lines)
    tensors = load_fjs(raw_lines, num_mas, num_opes, add_lines)

    proc_times = tensors[0].numpy().astype(np.float64)
    ope_ma_adj = tensors[1].numpy().astype(np.int32)
    ope_pre_adj = tensors[2].numpy().astype(bool)
    opes_appertain = tensors[4].numpy().astype(np.int32)
    num_ope_biases = tensors[5].numpy().astype(np.int32)
    nums_ope = tensors[6].numpy().astype(np.int32)
    proc_energy = tensors[8].numpy().astype(np.float64)

    job_feat = tensors[9].numpy().astype(np.float64) if tensors[9] is not None else np.zeros((num_jobs, 5))
    transport_time = tensors[10].numpy().astype(np.float64) if tensors[10] is not None else np.zeros((num_mas, num_mas))
    transport_energy = tensors[11].numpy().astype(np.float64) if tensors[11] is not None else np.zeros((num_mas, num_mas))

    end_ope_biases = num_ope_biases + nums_ope - 1

    return FJSPInstance(
        raw_path=raw_path,
        add_path=add_path,
        num_jobs=num_jobs,
        num_mas=num_mas,
        num_opes=num_opes,
        proc_times=proc_times,
        ope_ma_adj=ope_ma_adj,
        ope_pre_adj=ope_pre_adj,
        opes_appertain=opes_appertain,
        num_ope_biases=num_ope_biases,
        nums_ope=nums_ope,
        end_ope_biases=end_ope_biases,
        proc_energy=proc_energy,
        job_feat=job_feat,
        transport_time=transport_time,
        transport_energy=transport_energy,
    )
