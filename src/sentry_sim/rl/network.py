"""Recurrent Masked Actor-Critic (v4: 4-Head Masked Actions + Asymmetric Critic).

4 Factorized Actor Heads:
  1. Masked Node Head (26 logits)
  2. Stance Head (3 logits: mobile / attack / defense)
  3. Fire/Interaction Intent Head (3 logits: combat / siege / interact)
  4. Masked Economy Head (3 logits: hold_gold / 0x0120 buyback / 0x0120 remote_heal)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _ortho_init(module: nn.Module, gain: float = np.sqrt(2.0)) -> nn.Module:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


class RecurrentMaskedActorCritic(nn.Module):
    """Recurrent Masked PPO backbone supporting 4-Head (node, stance, intent, econ) + Asymmetric Critic."""

    def __init__(
        self,
        obs_dim: int,
        critic_dim: int,
        num_nodes: int = 26,
        num_stances: int = 3,
        num_intents: int = 3,
        num_econ: int = 3,
        hidden_dim: int = 128,
        include_stance: bool = True,
        node_feat_dim: int = 0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.critic_dim = critic_dim
        self.num_nodes = num_nodes
        self.num_stances = num_stances
        self.num_intents = num_intents
        self.num_econ = num_econ
        self.hidden_dim = hidden_dim
        self.include_stance = include_stance
        self.node_feat_dim = int(node_feat_dim)

        # --- Actor (Strictly Real-World POMDP) ---
        self.actor_enc = nn.Sequential(
            nn.LayerNorm(obs_dim),
            _ortho_init(nn.Linear(obs_dim, 256)),
            nn.SiLU(),
            _ortho_init(nn.Linear(256, hidden_dim)),
            nn.SiLU(),
        )
        self.actor_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.node_head = _ortho_init(nn.Linear(hidden_dim, num_nodes), gain=0.01)
        if self.node_feat_dim > 0:
            # v8.0 Hybrid Residual Node-Aware Pointer / Cross-Attention Head (ONNX-native!):
            # Combines live geometric/semantic attention (ptr_logits) + fast direct residual (node_head)
            self.node_key_enc = nn.Sequential(
                nn.LayerNorm(self.node_feat_dim),
                _ortho_init(nn.Linear(self.node_feat_dim, 96)),
                nn.SiLU(),
                _ortho_init(nn.Linear(96, hidden_dim)),
            )
            self.node_query_proj = _ortho_init(nn.Linear(hidden_dim, hidden_dim), gain=0.5)
            self.node_score_bias = _ortho_init(nn.Linear(hidden_dim, 1), gain=0.05)
        else:
            self.node_key_enc = None
            self.node_query_proj = None
            self.node_score_bias = None
        # Training-only Auxiliary Supervised Head on Actor GRU hidden state (stripped on ONNX export -> 0 deploy cost!):
        # Predicts [aim_hit_rate_diff, own_fault_active, opp_fault_active, radar_anomaly_active] from pure legal obs!
        self.aux_head = _ortho_init(nn.Linear(hidden_dim, 4), gain=0.5)
        if include_stance:
            self.stance_head = _ortho_init(nn.Linear(hidden_dim, num_stances), gain=0.01)
            self.intent_head = _ortho_init(nn.Linear(hidden_dim, num_intents), gain=0.01)
            self.econ_head = _ortho_init(nn.Linear(hidden_dim, num_econ), gain=0.01)
        else:
            self.stance_head = None
            self.intent_head = None
            self.econ_head = None

        # --- Asymmetric Critic (Training-Only Privileged Global State) ---
        self.critic_enc = nn.Sequential(
            nn.LayerNorm(critic_dim),
            _ortho_init(nn.Linear(critic_dim, 256)),
            nn.SiLU(),
            _ortho_init(nn.Linear(256, hidden_dim)),
            nn.SiLU(),
        )
        self.critic_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.value_head = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

        for gru in (self.actor_gru, self.critic_gru):
            for name, param in gru.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h_a = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        h_c = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        return h_a, h_c

    def _run_gru_seq(
        self,
        gru: nn.GRU,
        x_seq: torch.Tensor,
        h0: torch.Tensor,
        dones_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_len = x_seq.shape[0]
        h = h0
        outs = []
        for t in range(t_len):
            reset_mask = (1.0 - dones_seq[t]).view(1, -1, 1)
            h = h * reset_mask
            out_t, h = gru(x_seq[t : t + 1], h)
            outs.append(out_t)
        return torch.cat(outs, dim=0), h

    def _compute_node_logits(
        self,
        gru_out: torch.Tensor,
        node_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_logits = self.node_head(gru_out)
        if self.node_feat_dim > 0 and self.node_key_enc is not None:
            if node_feats is None:
                raise ValueError("node_feats tensor is required when node_feat_dim > 0")
            keys = self.node_key_enc(node_feats)                  # (..., N, H)
            query = self.node_query_proj(gru_out).unsqueeze(-2)   # (..., 1, H)
            scale = 1.0 / math.sqrt(float(self.hidden_dim))
            ptr_logits = (keys * query).sum(dim=-1) * scale + self.node_score_bias(keys).squeeze(-1)
            return base_logits + ptr_logits
        return base_logits

    def forward_actor_step(
        self,
        obs: torch.Tensor,
        h_a: torch.Tensor,
        done: Optional[torch.Tensor] = None,
        node_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        if done is not None:
            h_a = h_a * (1.0 - done).view(1, -1, 1)
        feat = self.actor_enc(obs).unsqueeze(0)
        out, next_ha = self.actor_gru(feat, h_a)
        out = out.squeeze(0)
        node_logits = self._compute_node_logits(out, node_feats)
        stance_logits = self.stance_head(out) if self.stance_head is not None else None
        intent_logits = self.intent_head(out) if self.intent_head is not None else None
        econ_logits = self.econ_head(out) if self.econ_head is not None else None
        return node_logits, stance_logits, intent_logits, econ_logits, next_ha

    def forward_critic_step(
        self,
        critic_state: torch.Tensor,
        h_c: torch.Tensor,
        done: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if done is not None:
            h_c = h_c * (1.0 - done).view(1, -1, 1)
        feat = self.critic_enc(critic_state).unsqueeze(0)
        out, next_hc = self.critic_gru(feat, h_c)
        val = self.value_head(out.squeeze(0)).squeeze(-1)
        return val, next_hc

    @staticmethod
    def _mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return logits.masked_fill(~mask.bool(), -1e9)

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        critic_state: torch.Tensor,
        action_mask: torch.Tensor,
        h_a: torch.Tensor,
        h_c: torch.Tensor,
        econ_mask: Optional[torch.Tensor] = None,
        done: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        node_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        node_logits, stance_logits, intent_logits, econ_logits, next_ha = self.forward_actor_step(
            obs, h_a, done, node_feats=node_feats
        )
        value, next_hc = self.forward_critic_step(critic_state, h_c, done)

        masked_node = self._mask_logits(node_logits, action_mask)
        node_dist = Categorical(logits=masked_node)
        node_act = masked_node.argmax(dim=-1) if deterministic else node_dist.sample()
        logp = node_dist.log_prob(node_act)

        if self.include_stance and stance_logits is not None and intent_logits is not None and econ_logits is not None:
            stance_dist = Categorical(logits=stance_logits)
            stance_act = stance_logits.argmax(dim=-1) if deterministic else stance_dist.sample()
            intent_dist = Categorical(logits=intent_logits)
            intent_act = intent_logits.argmax(dim=-1) if deterministic else intent_dist.sample()

            if econ_mask is not None:
                masked_econ = self._mask_logits(econ_logits, econ_mask)
            else:
                masked_econ = econ_logits
            econ_dist = Categorical(logits=masked_econ)
            econ_act = masked_econ.argmax(dim=-1) if deterministic else econ_dist.sample()

            logp = logp + stance_dist.log_prob(stance_act) + intent_dist.log_prob(intent_act) + econ_dist.log_prob(econ_act)
            action = torch.stack([node_act, stance_act, intent_act, econ_act], dim=-1)
        else:
            action = node_act

        return action, logp, value, next_ha, next_hc

    def evaluate_sequences(
        self,
        obs_seq: torch.Tensor,
        critic_seq: torch.Tensor,
        mask_seq: torch.Tensor,
        econ_mask_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        dones_seq: torch.Tensor,
        h_a0: torch.Tensor,
        h_c0: torch.Tensor,
        return_aux: bool = False,
        node_feats_seq: Optional[torch.Tensor] = None,
    ):
        enc_a = self.actor_enc(obs_seq)
        gru_a, _ = self._run_gru_seq(self.actor_gru, enc_a, h_a0, dones_seq)

        node_logits = self._mask_logits(self._compute_node_logits(gru_a, node_feats_seq), mask_seq)
        node_dist = Categorical(logits=node_logits)

        if self.include_stance and self.stance_head is not None and self.intent_head is not None and self.econ_head is not None:
            node_act = actions_seq[..., 0].long()
            stance_act = actions_seq[..., 1].long()
            intent_act = actions_seq[..., 2].long()
            econ_act = actions_seq[..., 3].long()

            stance_dist = Categorical(logits=self.stance_head(gru_a))
            intent_dist = Categorical(logits=self.intent_head(gru_a))
            econ_logits = self._mask_logits(self.econ_head(gru_a), econ_mask_seq)
            econ_dist = Categorical(logits=econ_logits)

            logp = (
                node_dist.log_prob(node_act)
                + stance_dist.log_prob(stance_act)
                + intent_dist.log_prob(intent_act)
                + econ_dist.log_prob(econ_act)
            )
            entropy = node_dist.entropy() + stance_dist.entropy() + intent_dist.entropy() + econ_dist.entropy()
        else:
            logp = node_dist.log_prob(actions_seq.long())
            entropy = node_dist.entropy()

        enc_c = self.critic_enc(critic_seq)
        gru_c, _ = self._run_gru_seq(self.critic_gru, enc_c, h_c0, dones_seq)
        values = self.value_head(gru_c).squeeze(-1)

        if return_aux:
            aux_preds = self.aux_head(gru_a)
            return logp, entropy, values, aux_preds
        return logp, entropy, values


class SentryDeployActor(nn.Module):
    """Lightweight Actor-only wrapper for real-time ONNX deployment on the Sentry IPC."""

    def __init__(self, ac: RecurrentMaskedActorCritic) -> None:
        super().__init__()
        self.include_stance = ac.include_stance
        self.node_feat_dim = ac.node_feat_dim
        self.hidden_dim = ac.hidden_dim
        self.actor_enc = ac.actor_enc
        self.actor_gru = ac.actor_gru
        self.node_head = ac.node_head
        self.node_key_enc = ac.node_key_enc
        self.node_query_proj = ac.node_query_proj
        self.node_score_bias = ac.node_score_bias
        self.stance_head = ac.stance_head
        self.intent_head = ac.intent_head
        self.econ_head = ac.econ_head

    def _finish(
        self,
        out: torch.Tensor,
        node_logits: torch.Tensor,
        action_mask: torch.Tensor,
        econ_mask: torch.Tensor,
        h_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mask_f = action_mask.to(node_logits.dtype)
        node_logits = node_logits * mask_f + (1.0 - mask_f) * (-1e9)
        if self.stance_head is not None and self.intent_head is not None and self.econ_head is not None:
            stance_logits = self.stance_head(out)
            intent_logits = self.intent_head(out)
            econ_raw = self.econ_head(out)
            ef = econ_mask.to(econ_raw.dtype)
            econ_logits = econ_raw * ef + (1.0 - ef) * (-1e9)
        else:
            zeros = torch.zeros((out.shape[0], 3), dtype=node_logits.dtype, device=node_logits.device)
            stance_logits, intent_logits, econ_logits = zeros, zeros, zeros
        return node_logits, stance_logits, intent_logits, econ_logits, h_out

    def forward(
        self,
        obs: torch.Tensor,                      # (1, obs_dim)
        action_mask: torch.Tensor,              # (1, num_nodes) float 0/1
        econ_mask: torch.Tensor,                # (1, 3) float 0/1
        h_in: torch.Tensor,                     # (1, 1, hidden_dim)
        node_feats: Optional[torch.Tensor] = None,  # (1, num_nodes, node_feat_dim) when pointer head active
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.actor_enc(obs).unsqueeze(0)
        out, h_out = self.actor_gru(feat, h_in)
        out = out.squeeze(0)
        node_logits = self.node_head(out)
        if self.node_feat_dim > 0 and self.node_key_enc is not None:
            assert node_feats is not None
            keys = self.node_key_enc(node_feats)
            query = self.node_query_proj(out).unsqueeze(-2)
            scale = 1.0 / math.sqrt(float(self.hidden_dim))
            ptr_logits = (keys * query).sum(dim=-1) * scale + self.node_score_bias(keys).squeeze(-1)
            node_logits = node_logits + ptr_logits
        return self._finish(out, node_logits, action_mask, econ_mask, h_out)
