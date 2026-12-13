"""Hard Pre-Match Mission Queue Controller with Seamless RL Handoff.

Executes explicit human pre-match scripted directives in order (e.g.,
"1. Activate small rune -> 2. Push through doghole & destroy enemy outpost ->
 3. Hand over full autonomous control to RL policy") while keeping the RL
actor's GRU hidden state continuously warmed up so handoff is zero-shock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import yaml

from sentry_sim.gym_env import FIRE_INTENTS, STANCES, SentryTacticsEnv
from sentry_sim.rl.network import RecurrentMaskedActorCritic


@dataclass
class MissionStep:
    task: str                        # ACTIVATE_SMALL_RUNE, DESTROY_ENEMY_OUTPOST, BREACH_ENEMY_FORTRESS, HOLD_NODE, RL_AUTONOMOUS
    target: Optional[str] = None
    timeout_s: float = 90.0
    abort_hp_frac: float = 0.25      # Abort step early & advance if sentry drops below this HP
    wait_node: str = "OWN_CENTRAL_BUFF"  # Where to stage if waiting for rune window to open


class MissionQueueController:
    """Wraps a trained RL Sentry Actor with an ordered pre-match hard mission queue."""

    def __init__(
        self,
        model: RecurrentMaskedActorCritic,
        steps: List[MissionStep],
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.model = model
        self.steps = steps
        self.device = device
        self.current_idx: int = 0
        self.step_elapsed_s: float = 0.0
        self.handoff_time_s: Optional[float] = None
        self.completed_log: List[str] = []
        self.h_a, self.h_c = model.init_hidden(1, device)

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        mission_name: str,
        model: RecurrentMaskedActorCritic,
        device: torch.device = torch.device("cpu"),
    ) -> "MissionQueueController":
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)["missions"]
        if mission_name not in data:
            raise KeyError(f"Unknown mission '{mission_name}'. Available: {list(data.keys())}")
        steps = [MissionStep(**s) for s in data[mission_name]["steps"]]
        return cls(model=model, steps=steps, device=device)

    def reset(self) -> None:
        self.current_idx = 0
        self.step_elapsed_s = 0.0
        self.handoff_time_s = None
        self.completed_log = []
        self.h_a, self.h_c = self.model.init_hidden(1, self.device)

    def _advance(self, t: float, reason: str) -> None:
        cur = self.steps[self.current_idx]
        self.completed_log.append(f"[{t:.0f}s] {cur.task} -> {reason}")
        self.current_idx = min(len(self.steps) - 1, self.current_idx + 1)
        self.step_elapsed_s = 0.0
        if self.steps[self.current_idx].task == "RL_AUTONOMOUS" and self.handoff_time_s is None:
            self.handoff_time_s = t

    @torch.no_grad()
    def select_action(
        self,
        env: SentryTacticsEnv,
        obs: np.ndarray,
        info: dict,
        deterministic: bool = True,
    ) -> np.ndarray:
        """Always updates RL GRU hidden state (warm-up!), overrides output during hard steps."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        emask_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
        nf_t = (
            torch.as_tensor(info["node_feats"], dtype=torch.float32, device=self.device).unsqueeze(0)
            if self.model.node_feat_dim > 0 and "node_feats" in info
            else None
        )

        # Warm up GRU every single second even while scripted mission steps execute!
        rl_act, _, _, self.h_a, self.h_c = self.model.act(
            obs_t,
            cs_t,
            mask_t,
            self.h_a,
            self.h_c,
            econ_mask=emask_t,
            deterministic=deterministic,
            node_feats=nf_t,
        )
        rl_act_np = rl_act.squeeze(0).cpu().numpy()

        eng = env.engine
        team = env.agent_team
        opp = env.enemy_team
        sentry = eng.robots[f"{team}_sentry"]
        own_ts = eng.teams[team]
        opp_ts = eng.teams[opp]

        cur = self.steps[self.current_idx]
        if cur.task == "RL_AUTONOMOUS":
            if self.handoff_time_s is None:
                self.handoff_time_s = eng.t
            return rl_act_np

        self.step_elapsed_s += eng.decision_dt

        # Global step abort on timeout or critical low HP (safety)
        if self.step_elapsed_s >= cur.timeout_s:
            self._advance(eng.t, "timeout")
            return self._current_action_or_rl(env, rl_act_np)
        if sentry.alive and (sentry.hp / sentry.max_hp) < cur.abort_hp_frac:
            self._advance(eng.t, "low_hp_abort")
            return self._current_action_or_rl(env, rl_act_np)

        if cur.task == "ACTIVATE_SMALL_RUNE":
            if own_ts.rune_buff_timer_s > 0.0:
                self._advance(eng.t, "small_rune_activated")
                return self._current_action_or_rl(env, rl_act_np)
            rw = eng.current_rune_window()
            if rw is not None and rw[0] == "small" and eng.is_rune_unclaimed_for(team):
                node_idx = eng.graph.resolve_anchor(team, "OWN_RUNE_ZONE")
                return np.array([node_idx, STANCES.index("defense"), FIRE_INTENTS.index("interact"), 0], dtype=np.int64)
            # If first small rune window (60-95s) already passed unclaimed/missed, move on
            if eng.t > 96.0:
                self._advance(eng.t, "window_closed")
                return self._current_action_or_rl(env, rl_act_np)
            # Pre-position at wait_node (or rune zone if window opens within 8s)
            anchor = "OWN_RUNE_ZONE" if eng.t >= 52.0 else cur.wait_node
            node_idx = eng.graph.resolve_anchor(team, anchor)
            return np.array([node_idx, STANCES.index("mobile"), FIRE_INTENTS.index("combat"), 0], dtype=np.int64)

        if cur.task == "DESTROY_ENEMY_OUTPOST":
            if not opp_ts.outpost_alive:
                self._advance(eng.t, "enemy_outpost_destroyed")
                return self._current_action_or_rl(env, rl_act_np)
            node_idx = eng.graph.resolve_anchor(team, "ENEMY_OUTPOST")
            stance = "attack" if not sentry.is_moving else "mobile"
            return np.array([node_idx, STANCES.index(stance), FIRE_INTENTS.index("siege"), 0], dtype=np.int64)

        if cur.task == "BREACH_ENEMY_FORTRESS":
            if opp_ts.base_armor_open or opp_ts.base_force_open_timer_s > 0.0:
                self._advance(eng.t, "enemy_base_armor_opened")
                return self._current_action_or_rl(env, rl_act_np)
            node_idx = eng.graph.resolve_anchor(team, "ENEMY_FORTRESS")
            stance = "defense" if sentry.current_node_idx == node_idx else "mobile"
            return np.array([node_idx, STANCES.index(stance), FIRE_INTENTS.index("interact"), 0], dtype=np.int64)

        if cur.task == "HOLD_NODE":
            node_idx = eng.graph.resolve_anchor(team, cur.target or "OWN_CENTRAL_BUFF")
            return np.array([node_idx, STANCES.index("defense"), FIRE_INTENTS.index("combat"), 0], dtype=np.int64)

        return rl_act_np

    def _current_action_or_rl(self, env: SentryTacticsEnv, rl_act_np: np.ndarray) -> np.ndarray:
        if self.steps[self.current_idx].task == "RL_AUTONOMOUS":
            return rl_act_np
        # Immediately return RL for this single transition tick; next tick runs next task cleanly
        return rl_act_np
