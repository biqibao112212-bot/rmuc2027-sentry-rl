"""Stage 2 Self-Play Historical Opponent Wrapper (v2: Pure-Win 145D obs)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from sentry_sim.engine import RMUC2027Engine
from sentry_sim.gym_env import build_sentry_node_feats, build_sentry_obs
from sentry_sim.rl.network import RecurrentMaskedActorCritic


class HistoricalSentryOpponent:
    """Runs a frozen RL Sentry checkpoint as the enemy team's sentry (exact mirrored symmetry!)."""

    def __init__(self, checkpoint_path: str | Path, enemy_team: str = "blue", device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.enemy_team = enemy_team
        self.opp_of_enemy = "red" if enemy_team == "blue" else "blue"

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = RecurrentMaskedActorCritic(**ckpt["arch"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.h_a, _ = self.model.init_hidden(1, self.device)
        self.last_t: float = 1e9
        self._last_ego_node: int = -1
        self._steps_since_target_change: int = 0

    def reset_hidden(self) -> None:
        self.h_a, _ = self.model.init_hidden(1, self.device)
        self._last_ego_node = -1
        self._steps_since_target_change = 0

    def _norm_xy(self, eng: RMUC2027Engine, x: float, y: float) -> Tuple[float, float]:
        w, h = eng.graph.width_m, eng.graph.height_m
        if self.enemy_team == "red":
            return x / w, y / h
        return (w - x) / w, (h - y) / h

    def _to_ego_node(self, eng: RMUC2027Engine, world_idx: int) -> int:
        """Map world node index into Red-centric ego node index (0..half-1 = own half, half..N-1 = enemy half)."""
        if self.enemy_team == "red":
            return world_idx
        n = eng.graph.num_nodes
        return (world_idx + (n // 2)) % n

    def _from_ego_node(self, eng: RMUC2027Engine, ego_idx: int) -> int:
        """Map Red-centric ego node index back into world node index for Blue team."""
        if self.enemy_team == "red":
            return ego_idx
        n = eng.graph.num_nodes
        return (ego_idx + (n // 2)) % n

    def _build_enemy_obs(self, eng: RMUC2027Engine) -> np.ndarray:
        return build_sentry_obs(
            eng,
            self.enemy_team,
            steps_since_target_change=self._steps_since_target_change,
        )

    @torch.no_grad()
    def __call__(self, eng: RMUC2027Engine) -> Tuple[int, int, int, int]:
        if eng.t < self.last_t:
            self.reset_hidden()
        self.last_t = eng.t

        s = eng.robots[f"{self.enemy_team}_sentry"]
        n_nodes = eng.graph.num_nodes
        if s.alive and s.weakened:
            own_ts = eng.teams[self.enemy_team]
            own_terr = eng.territories.get(f"{self.enemy_team}_outpost_territory")
            valid_world = [
                eng.graph.resolve_anchor(self.enemy_team, "OWN_SUPPLY"),
                eng.graph.resolve_anchor(self.enemy_team, "OWN_BASE"),
            ]
            if (own_ts.outpost_alive and own_ts.outpost_owner == self.enemy_team) or (
                own_terr is not None and own_terr.controller == self.enemy_team and own_terr.status == "full_control"
            ):
                valid_world.append(eng.graph.resolve_anchor(self.enemy_team, "OWN_OUTPOST"))
            valid_ego = {self._to_ego_node(eng, w) for w in valid_world}
            ego_mask_np = np.array([i in valid_ego for i in range(n_nodes)], dtype=bool)
        else:
            src_idx = s.current_node_idx
            forbid_tag = f"forbidden_{self.enemy_team}"
            ego_mask_np = np.array(
                [
                    (forbid_tag not in eng.graph.nodes[self._from_ego_node(eng, ego_i)].tags)
                    and (
                        self._from_ego_node(eng, ego_i) == src_idx
                        or math.isfinite(
                            eng.graph.shortest_cost(src_idx, self._from_ego_node(eng, ego_i), s.capabilities)
                        )
                    )
                    for ego_i in range(n_nodes)
                ],
                dtype=bool,
            )

        obs = self._build_enemy_obs(eng)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        nf_t = None
        if self.model.node_feat_dim > 0:
            nf = build_sentry_node_feats(eng, self.enemy_team, action_mask=ego_mask_np)
            nf_t = torch.as_tensor(nf, dtype=torch.float32, device=self.device).unsqueeze(0)

        node_logits, stance_logits, intent_logits, econ_logits, self.h_a = self.model.forward_actor_step(
            obs_t, self.h_a, node_feats=nf_t
        )
        rmask = torch.as_tensor(ego_mask_np, dtype=torch.bool, device=self.device).unsqueeze(0)
        masked_n = self.model._mask_logits(node_logits, rmask)
        ego_idx = int(torch.distributions.Categorical(logits=masked_n).sample().item())
        if ego_idx == self._last_ego_node:
            self._steps_since_target_change = min(30, self._steps_since_target_change + 1)
        else:
            self._steps_since_target_change = 0
            self._last_ego_node = ego_idx
        node_idx = self._from_ego_node(eng, ego_idx)

        stance_idx = int(torch.distributions.Categorical(logits=stance_logits).sample().item()) if stance_logits is not None else 0
        intent_idx = int(torch.distributions.Categorical(logits=intent_logits).sample().item()) if intent_logits is not None else 0
        econ_idx = 0
        if econ_logits is not None:
            emask = torch.tensor([[True, eng.can_buyback(s), eng.can_remote_heal(s)]], dtype=torch.bool, device=self.device)
            masked_e = self.model._mask_logits(econ_logits, emask)
            econ_idx = int(torch.distributions.Categorical(logits=masked_e).sample().item())
        return node_idx, stance_idx, intent_idx, econ_idx
