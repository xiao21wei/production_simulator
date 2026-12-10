"""CPU-only inference networks for the DRL initial-solution constructor."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from graph.hgnn import GATedge, MLPsim
from mlp import MLPCritic, MLPActor


class MLPs(nn.Module):
    """Operation-node MLP stack used by the HGNN encoder."""

    def __init__(self, W_sizes_ope, hidden_size_ope, out_size_ope, num_head, dropout):
        super(MLPs, self).__init__()
        self.in_sizes_ope = W_sizes_ope
        self.hidden_size_ope = hidden_size_ope
        self.out_size_ope = out_size_ope
        self.num_head = num_head
        self.dropout = dropout
        self.gnn_layers = nn.ModuleList()

        for i in range(len(self.in_sizes_ope)):
            self.gnn_layers.append(
                MLPsim(
                    self.in_sizes_ope[i],
                    self.out_size_ope,
                    self.hidden_size_ope,
                    self.num_head,
                    self.dropout,
                    self.dropout,
                )
            )
        self.project = nn.Sequential(
            nn.ELU(),
            nn.Linear(
                self.out_size_ope * len(self.in_sizes_ope),
                self.hidden_size_ope,
            ),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.hidden_size_ope),
            nn.ELU(),
            nn.Linear(self.hidden_size_ope, self.out_size_ope),
        )

    def forward(
        self,
        ope_ma_adj_batch,
        ope_pre_adj_batch,
        ope_sub_adj_batch,
        batch_idxes,
        feats,
    ):
        h = (feats[1], feats[0], feats[0], feats[0])
        self_adj = (
            torch.eye(feats[0].size(-2), dtype=torch.int64)
            .unsqueeze(0)
            .expand_as(ope_pre_adj_batch[batch_idxes])
        )
        adj = (
            ope_ma_adj_batch[batch_idxes],
            ope_pre_adj_batch[batch_idxes],
            ope_sub_adj_batch[batch_idxes],
            self_adj,
        )
        mlp_embeddings = [
            self.gnn_layers[i](h[i], adj[i]) for i in range(len(adj))
        ]
        mlp_embedding_in = torch.cat(mlp_embeddings, dim=-1)
        return self.project(mlp_embedding_in)


class HGNNScheduler(nn.Module):
    """HGNN policy used only for action selection (no training methods)."""

    def __init__(self, model_paras):
        super(HGNNScheduler, self).__init__()
        self.device = model_paras["device"]
        self.in_size_ma = model_paras["in_size_ma"]
        self.out_size_ma = model_paras["out_size_ma"]
        self.in_size_ope = model_paras["in_size_ope"]
        self.out_size_ope = model_paras["out_size_ope"]
        self.hidden_size_ope = model_paras["hidden_size_ope"]
        self.actor_dim = model_paras["actor_in_dim"]
        self.critic_dim = model_paras["critic_in_dim"]
        self.n_latent_actor = model_paras["n_latent_actor"]
        self.n_latent_critic = model_paras["n_latent_critic"]
        self.n_hidden_actor = model_paras["n_hidden_actor"]
        self.n_hidden_critic = model_paras["n_hidden_critic"]
        self.action_dim = model_paras["action_dim"]
        self.num_heads = model_paras["num_heads"]
        self.dropout = model_paras["dropout"]

        self.get_machines = nn.ModuleList()
        self.get_machines.append(
            GATedge(
                (self.in_size_ope, self.in_size_ma),
                self.out_size_ma,
                self.num_heads[0],
                self.dropout,
                self.dropout,
                activation=F.elu,
            )
        )
        for i in range(1, len(self.num_heads)):
            self.get_machines.append(
                GATedge(
                    (self.out_size_ope, self.out_size_ma),
                    self.out_size_ma,
                    self.num_heads[i],
                    self.dropout,
                    self.dropout,
                    activation=F.elu,
                )
            )

        self.get_operations = nn.ModuleList()
        self.get_operations.append(
            MLPs(
                [
                    self.out_size_ma,
                    self.in_size_ope,
                    self.in_size_ope,
                    self.in_size_ope,
                ],
                self.hidden_size_ope,
                self.out_size_ope,
                self.num_heads[0],
                self.dropout,
            )
        )
        for i in range(len(self.num_heads) - 1):
            self.get_operations.append(
                MLPs(
                    [
                        self.out_size_ma,
                        self.out_size_ope,
                        self.out_size_ope,
                        self.out_size_ope,
                    ],
                    self.hidden_size_ope,
                    self.out_size_ope,
                    self.num_heads[i],
                    self.dropout,
                )
            )

        self.actor = MLPActor(
            self.n_hidden_actor,
            self.actor_dim,
            self.n_latent_actor,
            self.action_dim,
        ).to(self.device)
        self.critic = MLPCritic(
            self.n_hidden_critic,
            self.critic_dim,
            self.n_latent_critic,
            1,
        ).to(self.device)

    @staticmethod
    def feature_normalize(data):
        return (data - torch.mean(data)) / (data.std() + 1e-5)

    def get_normalized(
        self,
        raw_opes,
        raw_mas,
        proc_time,
        batch_idxes,
        nums_opes,
        flag_sample=False,
    ):
        batch_size = batch_idxes.size(0)
        if not flag_sample:
            mean_opes = []
            std_opes = []
            for i in range(batch_size):
                mean_opes.append(
                    torch.mean(
                        raw_opes[i, : nums_opes[i], :], dim=-2, keepdim=True
                    )
                )
                std_opes.append(
                    torch.std(
                        raw_opes[i, : nums_opes[i], :], dim=-2, keepdim=True
                    )
                )
                proc_idxes = torch.nonzero(proc_time[i])
                proc_values = proc_time[
                    i, proc_idxes[:, 0], proc_idxes[:, 1]
                ]
                proc_time[i, proc_idxes[:, 0], proc_idxes[:, 1]] = (
                    self.feature_normalize(proc_values)
                )
            mean_opes = torch.stack(mean_opes, dim=0)
            std_opes = torch.stack(std_opes, dim=0)
            mean_mas = torch.mean(raw_mas, dim=-2, keepdim=True)
            std_mas = torch.std(raw_mas, dim=-2, keepdim=True)
            proc_time_norm = proc_time
        else:
            mean_opes = torch.mean(raw_opes, dim=-2, keepdim=True)
            mean_mas = torch.mean(raw_mas, dim=-2, keepdim=True)
            std_opes = torch.std(raw_opes, dim=-2, keepdim=True)
            std_mas = torch.std(raw_mas, dim=-2, keepdim=True)
            proc_time_norm = self.feature_normalize(proc_time)
        return (
            (raw_opes - mean_opes) / (std_opes + 1e-5),
            (raw_mas - mean_mas) / (std_mas + 1e-5),
            proc_time_norm,
        )

    def get_action_prob(
        self, state, memories, flag_sample=False, flag_train=False
    ):
        batch_idxes = state.batch_idxes
        raw_opes = state.feat_opes_batch.transpose(1, 2)[batch_idxes]
        raw_mas = state.feat_mas_batch.transpose(1, 2)[batch_idxes]
        proc_time = state.proc_times_batch[batch_idxes]
        nums_opes = state.nums_opes_batch[batch_idxes]
        features = self.get_normalized(
            raw_opes,
            raw_mas,
            proc_time,
            batch_idxes,
            nums_opes,
            flag_sample,
        )

        for i in range(len(self.num_heads)):
            h_mas = self.get_machines[i](
                state.ope_ma_adj_batch, state.batch_idxes, features
            )
            features = (features[0], h_mas, features[2])
            h_opes = self.get_operations[i](
                state.ope_ma_adj_batch,
                state.ope_pre_adj_batch,
                state.ope_sub_adj_batch,
                state.batch_idxes,
                features,
            )
            features = (h_opes, features[1], features[2])

        h_mas_pooled = h_mas.mean(dim=-2)
        if not flag_sample:
            h_opes_pooled = []
            for i in range(len(batch_idxes)):
                h_opes_pooled.append(
                    torch.mean(h_opes[i, : nums_opes[i], :], dim=-2)
                )
            h_opes_pooled = torch.stack(h_opes_pooled)
        else:
            h_opes_pooled = h_opes.mean(dim=-2)

        ope_step_batch = torch.where(
            state.ope_step_batch > state.end_ope_biases_batch,
            state.end_ope_biases_batch,
            state.ope_step_batch,
        )
        jobs_gather = (
            ope_step_batch[..., :, None]
            .expand(-1, -1, h_opes.size(-1))[batch_idxes]
        )
        h_jobs = h_opes.gather(1, jobs_gather)
        eligible_proc = state.ope_ma_adj_batch[batch_idxes].gather(
            1,
            ope_step_batch[..., :, None]
            .expand(-1, -1, state.ope_ma_adj_batch.size(-1))[batch_idxes],
        )
        h_jobs_padding = h_jobs.unsqueeze(-2).expand(
            -1, -1, state.proc_times_batch.size(-1), -1
        )
        h_mas_padding = h_mas.unsqueeze(-3).expand_as(h_jobs_padding)
        h_mas_pooled_padding = h_mas_pooled[:, None, None, :].expand_as(
            h_jobs_padding
        )
        h_opes_pooled_padding = h_opes_pooled[:, None, None, :].expand_as(
            h_jobs_padding
        )

        ma_eligible = ~state.mask_ma_procing_batch[batch_idxes].unsqueeze(
            1
        ).expand_as(h_jobs_padding[..., 0])
        job_eligible = ~(
            state.mask_job_procing_batch[batch_idxes]
            + state.mask_job_finish_batch[batch_idxes]
        )[:, :, None].expand_as(h_jobs_padding[..., 0])
        eligible = job_eligible & ma_eligible & (eligible_proc == 1)
        if (~eligible).all():
            raise RuntimeError("No eligible O-M pair during DRL construction")

        h_actions = torch.cat(
            (
                h_jobs_padding,
                h_mas_padding,
                h_opes_pooled_padding,
                h_mas_pooled_padding,
            ),
            dim=-1,
        ).transpose(1, 2)
        mask = eligible.transpose(1, 2).flatten(1)
        scores = self.actor(h_actions).flatten(1)
        scores[~mask] = float("-inf")
        action_probs = F.softmax(scores, dim=1)
        return action_probs, ope_step_batch, None

    def act(
        self,
        state,
        memories,
        dones,
        flag_sample=True,
        flag_train=False,
    ):
        action_probs, ope_step_batch, _ = self.get_action_prob(
            state, memories, flag_sample, flag_train
        )
        if flag_sample:
            action_indexes = Categorical(action_probs).sample()
        else:
            action_indexes = action_probs.argmax(dim=1)

        mas = (action_indexes / state.mask_job_finish_batch.size(1)).long()
        jobs = (action_indexes % state.mask_job_finish_batch.size(1)).long()
        opes = ope_step_batch[state.batch_idxes, jobs]
        return torch.stack((opes, mas, jobs), dim=1).t()


class PPO:
    """Minimal inference wrapper exposing ``policy_old.act`` for sampling."""

    def __init__(self, model_paras):
        self.device = model_paras["device"]
        self.policy = HGNNScheduler(model_paras).to(self.device)
        self.policy_old = copy.deepcopy(self.policy)
        self.policy_old.load_state_dict(self.policy.state_dict())

    def load_state_dict(self, state_dict):
        self.policy.load_state_dict(state_dict, strict=True)
        self.policy_old.load_state_dict(state_dict, strict=True)
