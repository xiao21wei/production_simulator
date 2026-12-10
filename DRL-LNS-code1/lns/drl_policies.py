"""LNS repair + accept policy networks (separate from construction PPO)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from env.lns_repair_env import LNSGraphState, LNSRepairEnv
from eval.schedule_solution import ScheduleSolution
from graph.lns_hgnn import LNSHGNN


@dataclass
class LNSPolicyConfig:
    hidden: int = 64
    out_dim: int = 32
    num_layers: int = 2
    device: str = "cpu"


class RepairHead(nn.Module):
    """Pick (job, machine) among eligible actions."""

    def __init__(self, embed_dim: int, num_jobs: int, num_mas: int):
        super().__init__()
        self.num_jobs = num_jobs
        self.num_mas = num_mas
        self.scorer = nn.Linear(embed_dim * 2, 1)

    def forward(
        self,
        ope_emb: torch.Tensor,
        ma_emb: torch.Tensor,
        eligible: List[Tuple[int, int, int]],
        job_of_ope: List[int],
    ) -> torch.Tensor:
        """Return logits over eligible actions (len=|eligible|)."""
        if not eligible:
            return torch.zeros(0, device=ope_emb.device)
        logits = []
        for ope, m, j in eligible:
            o_e = ope_emb[ope]
            m_e = ma_emb[m]
            s = self.scorer(torch.cat([o_e, m_e], dim=-1)).squeeze(-1)
            logits.append(s)
        return torch.stack(logits)


class AcceptHead(nn.Module):
    """Accept/reject candidate vs current."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 3 + 3, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, g_cur: torch.Tensor, g_cand: torch.Tensor, delta_obj: torch.Tensor) -> torch.Tensor:
        x = torch.cat([g_cur, g_cand, g_cur - g_cand, delta_obj], dim=-1)
        return self.mlp(x)


class LNSPolicyNetwork(nn.Module):
    """Shared backbone with repair and accept heads."""

    def __init__(self, num_jobs: int, num_mas: int, cfg: Optional[LNSPolicyConfig] = None):
        super().__init__()
        cfg = cfg or LNSPolicyConfig()
        self.cfg = cfg
        self.num_jobs = num_jobs
        self.num_mas = num_mas
        self.encoder = LNSHGNN(
            ope_dim=8,
            ma_dim=4,
            hidden=cfg.hidden,
            out_dim=cfg.out_dim,
            num_layers=cfg.num_layers,
        )
        self.repair_head = RepairHead(cfg.out_dim, num_jobs, num_mas)
        self.accept_head = AcceptHead(cfg.out_dim)

    def encode(self, graph: LNSGraphState):
        return self.encoder(
            graph.feat_opes,
            graph.feat_mas,
            graph.ope_ma_adj,
            graph.ope_pre_adj,
            graph.context,
        )

    def repair_logits(self, graph: LNSGraphState, eligible: List[Tuple[int, int, int]], job_of_ope: List[int]):
        ope_emb, ma_emb, _ = self.encode(graph)
        return self.repair_head(ope_emb, ma_emb, eligible, job_of_ope)

    def accept_logits(
        self,
        graph_cur: LNSGraphState,
        graph_cand: LNSGraphState,
        delta_obj: Tuple[float, float, float],
    ) -> torch.Tensor:
        _, _, g_cur = self.encode(graph_cur)
        _, _, g_cand = self.encode(graph_cand)
        d = torch.tensor(delta_obj, dtype=g_cur.dtype, device=g_cur.device)
        return self.accept_head(g_cur, g_cand, d)

    def should_accept(
        self,
        graph_cur: LNSGraphState,
        graph_cand: LNSGraphState,
        delta_obj: Tuple[float, float, float],
        sample: bool = False,
    ) -> bool:
        logits = self.accept_logits(graph_cur, graph_cand, delta_obj)
        if sample:
            probs = F.softmax(logits, dim=-1)
            return bool(torch.multinomial(probs, 1).item() == 1)
        return bool(logits.argmax().item() == 1)

    @torch.no_grad()
    def pick_repair_action(
        self,
        graph: LNSGraphState,
        eligible: List[Tuple[int, int, int]],
        job_of_ope: List[int],
        sample: bool = False,
    ) -> Tuple[int, int, int]:
        if not eligible:
            raise ValueError("No eligible repair actions")
        logits = self.repair_logits(graph, eligible, job_of_ope)
        if sample:
            idx = int(torch.multinomial(F.softmax(logits, dim=-1), 1).item())
        else:
            idx = int(logits.argmax().item())
        return eligible[idx]


def load_lns_policy(
    path: str,
    num_jobs: int,
    num_mas: int,
    device: str = "cpu",
) -> LNSPolicyNetwork:
    model = LNSPolicyNetwork(num_jobs, num_mas, LNSPolicyConfig(device=device))
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("policy", ckpt)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def save_lns_policy(model: LNSPolicyNetwork, path: str, extra: Optional[dict] = None) -> None:
    payload = {"policy": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def repair_rollout(
    env: LNSRepairEnv,
    policy: LNSPolicyNetwork,
    partial: ScheduleSolution,
    destroyed: set,
    init_baseline: Tuple[float, float, float],
    sample: bool = False,
) -> Optional[ScheduleSolution]:
    """Complete partial schedule using LNSRepairEnv + repair policy."""
    sim = env.evaluator.simulate(partial)
    env.resume_state(partial, sim, destroyed, init_baseline=init_baseline)
    inst = env.inst
    job_of_ope = [inst.job_id(o) for o in range(inst.num_opes)]

    def pick_fn(eligible):
        graph = env.build_graph_state()
        graph = LNSGraphState(
            feat_opes=graph.feat_opes.to(policy.cfg.device),
            feat_mas=graph.feat_mas.to(policy.cfg.device),
            ope_ma_adj=graph.ope_ma_adj.to(policy.cfg.device),
            ope_pre_adj=graph.ope_pre_adj.to(policy.cfg.device),
            eligible_mask=graph.eligible_mask,
            context=graph.context.to(policy.cfg.device),
        )
        return policy.pick_repair_action(graph, eligible, job_of_ope, sample=sample)

    ok = env.step_until_done(pick_fn)
    if not ok or not env.is_done():
        return None
    sol = env.to_solution()
    obj = env.get_objectives()
    sol.objectives = obj
    return sol
