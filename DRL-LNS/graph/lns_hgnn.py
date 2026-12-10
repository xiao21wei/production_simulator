"""LNS-specific heterogeneous graph encoder (independent from construction HGNN)."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class LNSHGNN(nn.Module):
    """Bipartite ope-machine encoder with global context."""

    def __init__(
        self,
        ope_dim: int = 8,
        ma_dim: int = 4,
        hidden: int = 64,
        out_dim: int = 32,
        num_layers: int = 2,
    ):
        super().__init__()
        self.ope_proj = nn.Linear(ope_dim, hidden)
        self.ma_proj = nn.Linear(ma_dim, hidden)
        self.edge_proj = nn.Linear(1, hidden)
        self.layers = nn.ModuleList([
            nn.Linear(hidden, hidden) for _ in range(num_layers)
        ])
        self.ope_out = nn.Linear(hidden, out_dim)
        self.ma_out = nn.Linear(hidden, out_dim)
        self.ctx_proj = nn.Linear(9, hidden)
        self.global_out = nn.Linear(out_dim * 2 + hidden, out_dim)

    def forward(
        self,
        feat_opes: torch.Tensor,
        feat_mas: torch.Tensor,
        ope_ma_adj: torch.Tensor,
        ope_pre_adj: torch.Tensor,
        context: torch.Tensor,
    ):
        """
        Args:
            feat_opes: (n_ope, ope_dim)
            feat_mas: (n_ma, ma_dim)
            ope_ma_adj: (n_ope, n_ma)
            ope_pre_adj: (n_ope, n_ope)
            context: (ctx_dim,) or (1, ctx_dim)
        """
        h_o = F.relu(self.ope_proj(feat_opes))
        h_m = F.relu(self.ma_proj(feat_mas))
        adj = ope_ma_adj.float()
        edge_w = adj.unsqueeze(-1)
        edge_h = self.edge_proj(edge_w)

        for layer in self.layers:
            msg_to_ma = torch.einsum("om,oh->mh", adj, h_o) / (adj.sum(dim=0, keepdim=True).T + 1e-9)
            msg_to_ope = torch.einsum("om,mh->oh", adj, h_m) / (adj.sum(dim=1, keepdim=True) + 1e-9)
            pre_msg = torch.matmul(ope_pre_adj.float(), h_o)
            h_o = F.relu(layer(h_o + msg_to_ope + pre_msg * 0.5))
            h_m = F.relu(layer(h_m + msg_to_ma))

        ope_emb = self.ope_out(h_o)
        ma_emb = self.ma_out(h_m)
        ctx = context.view(-1)
        if ctx.numel() < 9:
            pad = torch.zeros(9 - ctx.numel(), device=ctx.device, dtype=ctx.dtype)
            ctx = torch.cat([ctx, pad])
        ctx_h = F.relu(self.ctx_proj(ctx[:9]))
        g = self.global_out(torch.cat([
            ope_emb.mean(dim=0),
            ma_emb.mean(dim=0),
            ctx_h,
        ]))
        return ope_emb, ma_emb, g
