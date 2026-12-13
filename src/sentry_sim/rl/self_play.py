"""Stage 2 Self-Play Historical Opponent Wrapper (v2: Pure-Win 145D obs)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from sentry_sim.engine import RMUC2027Engine
from sentry_sim.gym_env import CAP_ORDER, FIRE_INTENTS, STANCES
from sentry_sim.rl.network import RecurrentMaskedActorCritic


class HistoricalSentryOpponent:
    """Runs a frozen v2 RL Sentry checkpoint as the enemy team's sentry."""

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

    def reset_hidden(self) -> None:
        self.h_a, _ = self.model.init_hidden(1, self.device)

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
        own_ts = eng.teams[self.enemy_team]
        opp_ts = eng.teams[self.opp_of_enemy]
        breach_req = float(eng.rules["structures"].get("fortress_breach_time_s", 4.0))
        own_base = eng.graph.nodes[eng.graph.resolve_anchor(self.enemy_team, "OWN_BASE")]

        own_hp_sum = sum(r.hp for r in eng.robots.values() if r.team == self.enemy_team and r.alive)
        opp_hp_sum = sum(r.hp for r in eng.robots.values() if r.team == self.opp_of_enemy and r.alive)
        own_alive = sum(1 for r in eng.robots.values() if r.team == self.enemy_team and r.alive)
        opp_alive = sum(1 for r in eng.robots.values() if r.team == self.opp_of_enemy and r.alive)

        max_threat = 0.0
        for slot in ("heavy", "infantry_1", "infantry_2", "sentry"):
            e = eng.robots[f"{self.opp_of_enemy}_{slot}"]
            if e.alive:
                d = math.hypot(e.x - own_base.x, e.y - own_base.y)
                max_threat = max(max_threat, max(0.0, 1.0 - d / 16.0))

        rw = eng.current_rune_window()
        feats = [
            eng.t / eng.duration_s,
            1.0 if eng.t >= eng.decisive_unlock_s else 0.0,
            own_ts.base_hp / own_ts.base_max_hp,
            opp_ts.base_hp / opp_ts.base_max_hp,
            1.0 if (own_ts.base_armor_open or own_ts.base_force_open_timer_s > 0.0) else 0.0,
            1.0 if (opp_ts.base_armor_open or opp_ts.base_force_open_timer_s > 0.0) else 0.0,
            1.0 if own_ts.outpost_alive else 0.0,
            own_ts.outpost_hp / own_ts.outpost_max_hp,
            1.0 if own_ts.outpost_buff_disabled_timer_s > 0.0 else 0.0,
            1.0 if opp_ts.outpost_alive else 0.0,
            opp_ts.outpost_hp / opp_ts.outpost_max_hp,
            float(np.clip((own_ts.control_degree - opp_ts.control_degree) / 150.0, -1.5, 1.5)),
            own_ts.tech_core_level / 4.0,
            opp_ts.tech_core_level / 4.0,
            own_ts.rune_buff_timer_s / 45.0,
            opp_ts.rune_buff_timer_s / 45.0,
            1.0 if (rw is not None and rw[0] == "small") else 0.0,
            1.0 if (rw is not None and rw[0] == "large") else 0.0,
            1.0 if eng.is_rune_unclaimed_for(self.enemy_team) else 0.0,
            min(1.0, opp_ts.fortress_breach_progress_s / breach_req),
            min(1.0, own_ts.fortress_breach_progress_s / breach_req),
            float(np.clip((own_hp_sum - opp_hp_sum) / 1350.0, -1.5, 1.5)),
            (own_alive - opp_alive) / 4.0,
            float(np.clip(max_threat, 0.0, 1.5)),
            own_ts.radar_coverage,
            own_ts.radar_double_vuln_timer_s / 30.0,
            opp_ts.radar_double_vuln_timer_s / 30.0,
            own_ts.darts_remaining / 4.0,
            opp_ts.darts_remaining / 4.0,
            min(1.0, own_ts.dart_hits_landed / 4.0),
            min(1.0, opp_ts.dart_hits_landed / 4.0),
        ]
        # 0x0208 Team Economy, Tech Core Natural Income & Base Logistics Lambda (10)
        s = eng.robots[f"{self.enemy_team}_sentry"]
        es = eng.robots[f"{self.opp_of_enemy}_sentry"]
        bb_cost = eng.buyback_cost_for(s)
        allies_low_ammo = sum(
            1 for slot in ("heavy", "infantry_1", "infantry_2")
            if eng.robots[f"{self.enemy_team}_{slot}"].ammo / max(1.0, eng.robots[f"{self.enemy_team}_{slot}"].ammo_max) < 0.35
        ) / 3.0
        feats.extend(
            [
                min(2.0, own_ts.gold / 800.0),
                min(2.0, bb_cost / 500.0),
                1.0 if eng.can_buyback(s) else 0.0,
                1.0 if eng.can_remote_heal(s) else 0.0,
                min(1.5, s.buyback_count / 3.0),
                min(1.5, s.respawn_timer_s / 60.0),
                allies_low_ammo,
                min(1.5, own_ts.tech_core_income_per_10s / 120.0),
                min(1.0, own_ts.fortress_reserve_ammo / 500.0),
                eng.base_logistics_lambda(self.enemy_team),
            ]
        )
        for tkey in (
            f"{self.enemy_team}_outpost_territory",
            f"{self.opp_of_enemy}_outpost_territory",
            f"{self.enemy_team}_base_territory",
            f"{self.opp_of_enemy}_base_territory",
        ):
            tr = eng.territories[tkey]
            feats.extend([1.0 if tr.controller == self.enemy_team else -1.0, 1.0 if tr.contested else 0.0, tr.capture_progress_s / 5.0])

        sx, sy = self._norm_xy(eng, s.x, s.y)
        st_norm = STANCES.index(s.stance) / max(1.0, float(len(STANCES) - 1)) if s.stance in STANCES else 0.0
        in_norm = FIRE_INTENTS.index(s.fire_intent) / 2.0 if s.fire_intent in FIRE_INTENTS else 0.0
        n_nodes = eng.graph.num_nodes
        decay_t = float(eng.rules.get("sentry_stance_rules", {}).get("decay_threshold_s", 180.0))
        enh_cap = float(eng.rules.get("sentry_stance_rules", {}).get("enhanced_budget_s", 15.0))
        cd_max = float(eng.rules.get("sentry_stance_rules", {}).get("switch_cooldown_s", 5.0))
        feats.extend(
            [
                sx, sy, s.z / 1.0, s.hp / s.max_hp, s.ammo / max(1.0, s.ammo_max),
                min(1.5, s.ammo / 500.0),
                1.0 if s.alive else 0.0, 1.0 if s.weakened else 0.0, 1.0 if es.weakened else 0.0,
                1.0 if s.is_moving else 0.0, 1.0 if s.crossing_buff_timer_s > 0.0 else 0.0,
                self._to_ego_node(eng, s.current_node_idx) / max(1, n_nodes - 1),
                self._to_ego_node(eng, s.target_node_idx) / max(1, n_nodes - 1),
                st_norm, in_norm, max(0.0, min(1.0, s.rune_attempt_progress_s / 6.5)), 0.5,
                min(1.0, s.stance_switch_cd_s / max(1.0, cd_max)),
                max(0.0, 1.0 - s.stance_mobile_used_s / max(1.0, decay_t)),
                max(0.0, 1.0 - s.stance_attack_used_s / max(1.0, decay_t)),
                max(0.0, 1.0 - s.stance_defense_used_s / max(1.0, decay_t)),
                max(0.0, 1.0 - s.enh_mobile_used_s / max(1.0, enh_cap)),
                max(0.0, 1.0 - s.enh_attack_used_s / max(1.0, enh_cap)),
                max(0.0, 1.0 - s.enh_defense_used_s / max(1.0, enh_cap)),
                1.0 if eng.is_out_of_combat(s) else 0.0,
                1.0 if s.remote_heal_pending_s > 0.0 else 0.0,
                1.0 if eng.is_fortress_active(self.enemy_team) else 0.0,
                1.0 if eng.is_respawn_accelerated(s) else 0.0,
            ]
        )
        feats.extend(
            [
                eng.robots[f"{self.enemy_team}_infantry_1"].level / 10.0,
                eng.robots[f"{self.enemy_team}_infantry_2"].level / 10.0,
                eng.robots[f"{self.opp_of_enemy}_infantry_1"].level / 10.0,
                eng.robots[f"{self.opp_of_enemy}_infantry_2"].level / 10.0,
            ]
        )

        for slot in ("heavy", "infantry_1", "infantry_2"):
            r = eng.robots[f"{self.enemy_team}_{slot}"]
            rx, ry = self._norm_xy(eng, r.x, r.y)
            busy = 1.0 if (r.assembly_remaining_s > 0 or r.tech_core_progress_s > 0 or r.rune_attempt_progress_s > 0) else 0.0
            feats.extend([rx, ry, r.hp / r.max_hp, r.ammo / r.ammo_max, 1.0 if r.alive else 0.0, busy])
            feats.extend([1.0 if c in r.capabilities else 0.0 for c in CAP_ORDER])

        for slot in ("heavy", "infantry_1", "infantry_2", "sentry"):
            e = eng.robots[f"{self.opp_of_enemy}_{slot}"]
            ex, ey = self._norm_xy(eng, e.x, e.y)
            d_base = math.hypot(e.x - own_base.x, e.y - own_base.y)
            feats.extend([ex, ey, 0.0, 0.0, min(1.0, d_base / 28.0), 0.0, 0.8, 0.05, 1.0 if e.alive else 0.0, 1.0, 1.0 if e.alive else 0.0, e.hp / e.max_hp])
            feats.extend([1.0 if c in e.capabilities else 0.0 for c in CAP_ORDER])

        return np.asarray(feats, dtype=np.float32)

    @torch.no_grad()
    def __call__(self, eng: RMUC2027Engine) -> Tuple[int, int, int, int]:
        if eng.t < self.last_t:
            self.reset_hidden()
        self.last_t = eng.t

        obs = self._build_enemy_obs(eng)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        node_logits, stance_logits, intent_logits, econ_logits, self.h_a = self.model.forward_actor_step(obs_t, self.h_a)
        s = eng.robots[f"{self.enemy_team}_sentry"]
        if s.alive and s.weakened:
            # Official Sec 5.3.2: pick best valid Weakened cure node in ego frame, then map to world index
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
            wmask = torch.tensor([[i in valid_ego for i in range(eng.graph.num_nodes)]], dtype=torch.bool, device=self.device)
            masked_n = self.model._mask_logits(node_logits, wmask)
            ego_idx = int(torch.distributions.Categorical(logits=masked_n).sample().item())
            node_idx = self._from_ego_node(eng, ego_idx)
        else:
            src_idx = s.current_node_idx
            rmask = torch.tensor(
                [[
                    self._from_ego_node(eng, ego_i) == src_idx
                    or math.isfinite(eng.graph.shortest_cost(src_idx, self._from_ego_node(eng, ego_i), s.capabilities))
                    for ego_i in range(eng.graph.num_nodes)
                ]],
                dtype=torch.bool,
                device=self.device,
            )
            masked_n = self.model._mask_logits(node_logits, rmask)
            ego_idx = int(torch.distributions.Categorical(logits=masked_n).sample().item())
            node_idx = self._from_ego_node(eng, ego_idx)
        stance_idx = int(torch.distributions.Categorical(logits=stance_logits).sample().item()) if stance_logits is not None else 0
        intent_idx = int(torch.distributions.Categorical(logits=intent_logits).sample().item()) if intent_logits is not None else 0
        econ_idx = 0
        if econ_logits is not None:
            emask = torch.tensor([[True, eng.can_buyback(s), eng.can_remote_heal(s)]], dtype=torch.bool, device=self.device)
            masked_e = self.model._mask_logits(econ_logits, emask)
            econ_idx = int(torch.distributions.Categorical(logits=masked_e).sample().item())
        return node_idx, stance_idx, intent_idx, econ_idx
