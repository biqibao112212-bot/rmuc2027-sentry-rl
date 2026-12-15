"""Frozen-v8.0-Sentry + 2-Infantry Cooperative CTDE MAPPO Environment & Human Pilot Advisor.

Trains a shared-weight Hybrid Residual Pointer policy controlling BOTH friendly Infantry
(red_infantry_1 & red_infantry_2 across tunnel/leg/hybrid/standard chassis) while keeping
our v8.0 Sentry (pretrained/v8_0_rmuc2027_pointer_heat/best.pt) FROZEN as the autonomous teammate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from sentry_sim.engine import RMUC2027Engine, ScenarioConfig
from sentry_sim.gym_env import (
    ECON_CMDS,
    FIRE_INTENTS,
    NODE_FEAT_DIM,
    STANCES,
    build_sentry_obs,
)
from sentry_sim.rl.network import RecurrentMaskedActorCritic
from sentry_sim.rl.self_play import HistoricalSentryOpponent

INFANTRY_SLOTS: Tuple[str, str] = ("infantry_1", "infantry_2")
INFANTRY_EXTRA_OBS_DIM = 28
INFANTRY_OBS_DIM = 201 + INFANTRY_EXTRA_OBS_DIM  # 229D 100% legal RMUC 2027 POMDP obs

_COVER_TAGS = frozenset({"cover", "pillar_peek", "ooc_cover", "fortress_flank", "base_flank", "ambush"})


def build_infantry_obs(
    eng: RMUC2027Engine,
    team: str,
    slot: str,
    steps_since_target_change: int = 0,
) -> np.ndarray:
    """Build 229D 100% legal RMUC 2027 Infantry POMDP observation (Ego-mirrored for Red/Blue).

    Combines the strict Info-Wave-gated 201D global/radar/sentry backbone with 28D legal
    Infantry ego state, chassis capabilities, and 0x0301 friendly Sentry + mate Infantry intent.
    """
    base = build_sentry_obs(
        eng,
        team=team,
        steps_since_target_change=steps_since_target_change,
    )
    inf = eng.robots[f"{team}_{slot}"]
    other_slot = "infantry_2" if slot == "infantry_1" else "infantry_1"
    mate = eng.robots[f"{team}_{other_slot}"]
    sentry = eng.robots[f"{team}_sentry"]
    w, h = eng.graph.width_m, eng.graph.height_m

    def _norm_xy(x: float, y: float) -> Tuple[float, float]:
        if team == "red":
            return x / w, y / h
        return (w - x) / w, (h - y) / h

    def _norm_vxy(vx: float, vy: float) -> Tuple[float, float]:
        sign = 1.0 if team == "red" else -1.0
        return float(np.clip(sign * vx / 4.0, -1.5, 1.5)), float(np.clip(sign * vy / 4.0, -1.5, 1.5))

    ix, iy = _norm_xy(inf.x, inf.y)
    itgt = eng.graph.nodes[inf.target_node_idx]
    itx, ity = _norm_xy(itgt.x, itgt.y)
    ivx = float(np.clip(itx - ix, -1.0, 1.0)) if inf.is_moving else 0.0
    ivy = float(np.clip(ity - iy, -1.0, 1.0)) if inf.is_moving else 0.0
    s_tgt = eng.graph.nodes[sentry.target_node_idx]
    stx, sty = _norm_xy(s_tgt.x, s_tgt.y)
    m_tgt = eng.graph.nodes[mate.target_node_idx]
    mtx, mty = _norm_xy(m_tgt.x, m_tgt.y)

    xp_next = max(1.0, float(eng.rules.get("experience", {}).get("xp_per_level", 100.0)))
    heat_lim = max(1.0, float(getattr(inf, "barrel_heat_limit", 260.0)))
    bb_cost = eng.buyback_cost_for(inf)

    extra = [
        # Slot ID (1)
        1.0 if slot == "infantry_2" else 0.0,
        # Chassis capability bits (4) — enables 1 shared policy for tunnel/leg/hybrid/standard!
        1.0 if "CRAWL_TUNNEL" in inf.capabilities else 0.0,
        1.0 if "VAULT_TUNNEL" in inf.capabilities else 0.0,
        1.0 if "JUMP_HIGHLAND" in inf.capabilities else 0.0,
        1.0 if "DROP_STEP2" in inf.capabilities else 0.0,
        # Own live state (14)
        ix,
        iy,
        inf.z,
        ivx,
        ivy,
        inf.hp / max(1.0, inf.max_hp),
        1.0 if inf.alive else 0.0,
        1.0 if inf.weakened else 0.0,
        min(1.0, inf.level / 10.0),
        min(1.0, (inf.xp % xp_next) / xp_next),
        inf.ammo / max(1.0, inf.ammo_max),
        min(1.5, float(getattr(inf, "barrel_heat", 0.0)) / heat_lim),
        min(1.0, inf.crossing_def_bonus / 0.50),
        1.0 if inf.tunnel_cooling_timer_s > 0.0 else 0.0,
        # Own economy & respawn (4)
        min(1.0, inf.respawn_timer_s / 40.0),
        1.0 if eng.can_buyback(inf) else 0.0,
        1.0 if eng.can_remote_heal(inf) else 0.0,
        min(1.5, bb_cost / 400.0),
        # Frozen friendly Sentry live target node via 0x0301 (3)
        stx,
        sty,
        s_tgt.z,
        # Teammate Infantry live target node via 0x0301 (2)
        mtx,
        mty,
    ]
    arr = np.concatenate([base, np.asarray(extra, dtype=np.float32)], axis=0)
    return np.clip(arr, -2.5, 2.5)


def get_infantry_action_mask(eng: RMUC2027Engine, team: str, slot: str) -> np.ndarray:
    """Return Ego-indexed [num_nodes] boolean legal mask for Infantry (R57 + Weakened + Chassis)."""
    g = eng.graph
    n = g.num_nodes
    half = n // 2
    inf = eng.robots[f"{team}_{slot}"]

    def _to_ego(world_i: int) -> int:
        return world_i if team == "red" else (world_i + half) % n

    # Official Sec 5.3.2: while Weakened, allow only legal cure locations
    if inf.alive and inf.weakened:
        mask = np.zeros(n, dtype=bool)
        mask[_to_ego(g.resolve_anchor(team, "OWN_SUPPLY"))] = True
        mask[_to_ego(g.resolve_anchor(team, "OWN_BASE"))] = True
        if eng.territories[f"{team}_outpost_territory"].controller == team:
            mask[_to_ego(g.resolve_anchor(team, "OWN_OUTPOST"))] = True
        return mask

    mask = np.ones(n, dtype=bool)
    forbid_tag = f"forbidden_{team}"
    for world_i, node in enumerate(g.nodes):
        ego_i = _to_ego(world_i)
        if forbid_tag in node.tags:
            mask[ego_i] = False
        elif "vantage" in node.tags and "JUMP_HIGHLAND" not in inf.capabilities:
            mask[ego_i] = False
    if not mask.any():
        mask[_to_ego(g.resolve_anchor(team, "OWN_SUPPLY"))] = True
    return mask


def get_infantry_econ_mask(eng: RMUC2027Engine, team: str, slot: str) -> np.ndarray:
    inf = eng.robots[f"{team}_{slot}"]
    return np.array(
        [True, eng.can_buyback(inf), eng.can_remote_heal(inf)],
        dtype=bool,
    )


def build_infantry_node_feats(
    eng: RMUC2027Engine,
    team: str,
    slot: str,
    action_mask_ego: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build [num_nodes, 24] ego-mirrored per-node features tailored to THIS Infantry's chassis."""
    g = eng.graph
    n_nodes = g.num_nodes
    half = n_nodes // 2
    w, h = g.width_m, g.height_m
    inf = eng.robots[f"{team}_{slot}"]
    sentry = eng.robots[f"{team}_sentry"]
    opp = "blue" if team == "red" else "red"
    beliefs = eng.enemy_beliefs_by_team[team]

    def _norm_xy(x: float, y: float) -> Tuple[float, float]:
        if team == "red":
            return x / w, y / h
        return (w - x) / w, (h - y) / h

    ix_ego, iy_ego = _norm_xy(inf.x, inf.y)

    terr_opp = np.zeros(n_nodes, dtype=np.float32)
    for tr in eng.territories.values():
        if tr.controller != team:
            for ni in tr.buff_node_indices:
                terr_opp[ni] = 1.0

    fresh_enemies = [
        (b.est_x, b.est_y)
        for b in beliefs.values()
        if b.est_alive and b.confidence > 0.25 and b.age_s <= 6.0
    ]
    alive_allies = [
        r for r in eng.robots.values() if r.team == team and r.alive and r.robot_id != inf.robot_id
    ]

    out = np.zeros((n_nodes, NODE_FEAT_DIM), dtype=np.float32)
    for world_i, node in enumerate(g.nodes):
        ego_i = world_i if team == "red" else (world_i + half) % n_nodes
        nx_ego, ny_ego = _norm_xy(node.x, node.y)

        cost = g.shortest_cost(inf.current_node_idx, world_i, inf.capabilities)
        travel_norm = 1.5 if math.isinf(cost) else min(1.5, cost / 22.0)

        allies_near = 0.0
        for al in alive_allies:
            if (al.x - node.x) ** 2 + (al.y - node.y) ** 2 <= 16.0:
                allies_near += 1.0
        if sentry.alive and sentry.target_node_idx == world_i:
            allies_near += 1.25  # Synergy cue: Frozen Sentry is rotating/holding here!

        enemies_near = 0
        closest_e = None
        closest_d2 = 72.25
        for ex, ey in fresh_enemies:
            d2 = (ex - node.x) ** 2 + (ey - node.y) ** 2
            if d2 <= 16.0:
                enemies_near += 1
            if d2 < closest_d2:
                closest_d2 = d2
                closest_e = (ex, ey)

        has_los_enemy = 0.0
        if closest_e is not None and g.has_los(node.x, node.y, node.z, closest_e[0], closest_e[1], 0.2):
            has_los_enemy = 1.0

        is_legal = 1.0
        if action_mask_ego is not None and ego_i < len(action_mask_ego):
            is_legal = 1.0 if bool(action_mask_ego[ego_i]) else 0.0

        tags = node.tags
        out[ego_i, 0] = nx_ego
        out[ego_i, 1] = ny_ego
        out[ego_i, 2] = node.z
        out[ego_i, 3] = nx_ego - ix_ego
        out[ego_i, 4] = ny_ego - iy_ego
        out[ego_i, 5] = travel_norm
        out[ego_i, 6] = 1.0 if world_i == inf.current_node_idx else 0.0
        out[ego_i, 7] = 1.0 if world_i == inf.target_node_idx else 0.0
        out[ego_i, 8] = 1.0 if ego_i < half else 0.0
        out[ego_i, 9] = 1.0 if "supply" in tags else 0.0
        out[ego_i, 10] = 1.0 if "base" in tags else 0.0
        out[ego_i, 11] = 1.0 if "fortress" in tags else 0.0
        out[ego_i, 12] = 1.0 if "outpost" in tags else 0.0
        out[ego_i, 13] = 1.0 if ("central_buff_red" in tags or "central_buff_blue" in tags) else 0.0
        out[ego_i, 14] = 1.0 if "rune_activation" in tags else 0.0
        out[ego_i, 15] = 1.0 if ("spawn_camp" in tags or "choke" in tags) else 0.0
        out[ego_i, 16] = 1.0 if "outpost_siege" in tags else 0.0
        out[ego_i, 17] = 1.0 if (tags & _COVER_TAGS) else 0.0
        out[ego_i, 18] = 1.0 if "highland" in tags else 0.0
        out[ego_i, 19] = terr_opp[world_i]
        out[ego_i, 20] = min(1.5, allies_near / 3.0)
        out[ego_i, 21] = enemies_near / 4.0
        out[ego_i, 22] = has_los_enemy
        out[ego_i, 23] = is_legal

    return out


def build_infantry_critic_state(
    eng: RMUC2027Engine,
    team: str,
    slot: str,
    obs: np.ndarray,
    play_names: List[str],
) -> np.ndarray:
    """Asymmetric centralized Critic state: legal 229D obs + privileged world truth (53 + 2*(N_plays+1))."""
    opp = "blue" if team == "red" else "red"
    own_ts = eng.teams[team]
    opp_ts = eng.teams[opp]
    w, h = eng.graph.width_m, eng.graph.height_m

    def _norm_xy(x: float, y: float) -> Tuple[float, float]:
        if team == "red":
            return x / w, y / h
        return (w - x) / w, (h - y) / h

    priv: List[float] = []
    for s in ("heavy", "infantry_1", "infantry_2", "sentry"):
        er = eng.robots[f"{opp}_{s}"]
        ex, ey = _norm_xy(er.x, er.y)
        priv.extend(
            [
                ex,
                ey,
                er.hp / max(1.0, er.max_hp),
                1.0 if er.alive else 0.0,
                1.0 if er.weakened else 0.0,
                er.ammo / max(1.0, er.ammo_max),
                min(1.0, er.level / 10.0),
                1.0 if er.fault_type != "none" else 0.0,
            ]
        )
    own_faults = sum(1 for r in eng.robots.values() if r.team == team and r.fault_type != "none")
    opp_faults = sum(1 for r in eng.robots.values() if r.team == opp and r.fault_type != "none")
    own_hvy = eng.robots[f"{team}_heavy"]
    opp_hvy = eng.robots[f"{opp}_heavy"]
    priv.extend(
        [
            opp_ts.base_hp / max(1.0, opp_ts.base_max_hp),
            opp_ts.outpost_hp / max(1.0, opp_ts.outpost_max_hp),
            1.0 if opp_ts.outpost_alive else 0.0,
            opp_ts.gold / 1000.0,
            opp_ts.tech_core_level / 4.0,
            own_ts.team_hit_rate,
            opp_ts.team_hit_rate,
            own_ts.team_hit_rate - opp_ts.team_hit_rate,
            float(own_faults) / 4.0,
            float(opp_faults) / 4.0,
            1.0 if own_hvy.heavy_mech_damaged else 0.0,
            1.0 if opp_hvy.heavy_mech_damaged else 0.0,
            1.0 if own_ts.radar_dropout_timer_s > 0.0 else 0.0,
            1.0 if own_ts.radar_ghost_active_timer_s > 0.0 else 0.0,
            own_ts.radar_noise_std_m / 3.0,
            own_ts.radar_coverage,
            1.0 if own_ts.jam_wave_level > 1 else 0.0,
            1.0 if opp_ts.jam_wave_level > 1 else 0.0,
            1.0 if opp_ts.radar_profile == "offline" else 0.0,
            1.0 if own_hvy.assembly_remaining_s > 0.0 else 0.0,
            1.0 if opp_hvy.assembly_remaining_s > 0.0 else 0.0,
        ]
    )
    for tname in (team, opp):
        act_play = eng.teams[tname].active_play
        one_hot = [0.0] * (len(play_names) + 1)
        if act_play in play_names:
            one_hot[play_names.index(act_play)] = 1.0
        else:
            one_hot[-1] = 1.0
        priv.extend(one_hot)
    return np.concatenate([obs, np.asarray(priv, dtype=np.float32)], axis=0)


def classify_macro_directive(
    eng: RMUC2027Engine,
    team: str,
    slot: str,
    target_node_idx: int,
    fire_intent: str,
    econ_cmd: int,
    top1_prob: float,
    top2_prob: float,
) -> Dict[str, Any]:
    """Translate Infantry RL policy output into a human-pilot macro directive + Silent-by-Default urgency."""
    g = eng.graph
    node = g.nodes[target_node_idx]
    inf = eng.robots[f"{team}_{slot}"]
    sentry = eng.robots[f"{team}_sentry"]
    own_ts = eng.teams[team]
    tags = node.tags
    nid = node.id

    if econ_cmd == 1:
        label, code = "立即买活支援", "BUYBACK"
    elif econ_cmd == 2:
        label, code = "脱战远程回血", "REMOTE_HEAL"
    elif inf.weakened:
        label, code = "回点解除虚弱", "CURE_WEAKENED"
    elif "rune_activation" in tags and node.team == team and eng.is_rune_unclaimed_for(team):
        label, code = "抢开大小能量机关", "ACTIVATE_RUNE"
    elif "supply" in tags and node.team == team:
        label, code = "回补给区买弹/回血", "RESUPPLY"
    elif ("base" in tags or "base_flank" in tags or "fortress" in tags) and node.team == team:
        label, code = "回防基地/守堡垒", "DEFEND_BASE"
    elif "fortress" in tags and node.team != team and fire_intent == "interact":
        label, code = "绕后偷敌堡垒开护甲", "BREACH_FORTRESS"
    elif ("outpost" in tags or "outpost_siege" in tags) and node.team != team:
        label, code = "强拆敌方前哨站", "SIEGE_OUTPOST"
    elif "vantage" in tags:
        label, code = "占制高点架枪压制", "VANTAGE_OVERWATCH"
    elif "central_highland" in tags:
        if sentry.alive and g.nodes[sentry.target_node_idx].tags & {"central_highland"}:
            label, code = "配合哨兵夹击中央高地", "COOP_HIGHLAND"
        else:
            label, code = "抢占中央高地控分", "TAKE_HIGHLAND"
    elif "spawn_camp" in tags and node.team != team:
        label, code = "压制敌方补给卡口", "SPAWN_PRESSURE"
    else:
        label, code = f"转点侧翼控图 ({nid})", "ROTATE_FLANK"

    # Silent-by-Default urgency heuristic: trigger HUD alert when policy strongly commits or match is critical
    margin = max(0.0, top1_prob - top2_prob)
    urgent_event = (
        code in ("DEFEND_BASE", "ACTIVATE_RUNE", "BUYBACK", "CURE_WEAKENED", "BREACH_FORTRESS")
        or own_ts.base_hp < 5000.0
        or eng.t >= 360.0
    )
    urgency = float(np.clip(0.55 * top1_prob + 0.45 * margin + (0.20 if urgent_event else 0.0), 0.0, 1.0))
    return {
        "slot": slot,
        "code": code,
        "label": label,
        "target_node_id": nid,
        "target_xy": (round(node.x, 2), round(node.y, 2), round(node.z, 2)),
        "fire_intent": fire_intent,
        "econ_cmd": ECON_CMDS[econ_cmd],
        "confidence": round(float(top1_prob), 3),
        "urgency": round(urgency, 3),
        "should_alert": bool(urgency >= 0.48),
    }


class HistoricalInfantryTeamOpponent:
    """Runs a frozen RL Infantry checkpoint to control BOTH infantry_1 and infantry_2 of a team."""

    def __init__(self, checkpoint_path: str | Path, team: str = "blue", device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.team = team
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = RecurrentMaskedActorCritic(**ckpt["arch"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.hidden: Dict[str, torch.Tensor] = {}
        self._last_ego_node: Dict[str, int] = {}
        self._steps_since: Dict[str, int] = {}
        self.reset_hidden()

    def reset_hidden(self) -> None:
        for slot in INFANTRY_SLOTS:
            h_a, _ = self.model.init_hidden(1, self.device)
            self.hidden[slot] = h_a
            self._last_ego_node[slot] = -1
            self._steps_since[slot] = 0

    def act(
        self,
        eng: RMUC2027Engine,
        deterministic: bool = False,
    ) -> Dict[str, Tuple[int, Optional[str], str, int]]:
        n = eng.graph.num_nodes
        half = n // 2
        out: Dict[str, Tuple[int, Optional[str], str, int]] = {}
        for slot in INFANTRY_SLOTS:
            obs = build_infantry_obs(eng, self.team, slot, self._steps_since[slot])
            nmask = get_infantry_action_mask(eng, self.team, slot)
            emask = get_infantry_econ_mask(eng, self.team, slot)
            nf = build_infantry_node_feats(eng, self.team, slot, nmask)

            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            nf_t = torch.as_tensor(nf, dtype=torch.float32, device=self.device).unsqueeze(0)
            nm_t = torch.as_tensor(nmask, dtype=torch.bool, device=self.device).unsqueeze(0)
            em_t = torch.as_tensor(emask, dtype=torch.bool, device=self.device).unsqueeze(0)

            with torch.no_grad():
                n_l, _, i_l, e_l, h_next = self.model.forward_actor_step(obs_t, self.hidden[slot], node_feats=nf_t)
                self.hidden[slot] = h_next
                mn = self.model._mask_logits(n_l, nm_t)
                me = self.model._mask_logits(e_l, em_t)
                if deterministic:
                    ego_node = int(torch.argmax(mn, dim=-1).item())
                    i_idx = int(torch.argmax(i_l, dim=-1).item())
                    e_idx = int(torch.argmax(me, dim=-1).item())
                else:
                    ego_node = int(torch.distributions.Categorical(logits=mn).sample().item())
                    i_idx = int(torch.distributions.Categorical(logits=i_l).sample().item())
                    e_idx = int(torch.distributions.Categorical(logits=me).sample().item())

            if ego_node == self._last_ego_node[slot]:
                self._steps_since[slot] += 1
            else:
                self._steps_since[slot] = 0
                self._last_ego_node[slot] = ego_node

            world_node = ego_node if self.team == "red" else (ego_node + half) % n
            out[f"{self.team}_{slot}"] = (world_node, None, FIRE_INTENTS[i_idx], e_idx)
        return out


class InfantryCoopEnv:
    """2-Agent Cooperative MAPPO Environment: Frozen v8.0 Sentry + 2 Controlled Red Infantry.

    Returns batched arrays of shape [2, ...] for (red_infantry_1, red_infantry_2) each step.
    """

    def __init__(
        self,
        configs_dir: str | Path | None = None,
        frozen_sentry_ckpt: str | Path | None = None,
        blue_sentry_rl_prob: float = 0.80,
        human_noise_prob: float = 0.08,
        force_full_match: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        root = Path(__file__).resolve().parents[2]
        self.configs_dir = Path(configs_dir) if configs_dir is not None else (root / "configs")
        self.frozen_sentry_ckpt = (
            Path(frozen_sentry_ckpt)
            if frozen_sentry_ckpt is not None
            else (root / "pretrained" / "v8_0_rmuc2027_pointer_heat" / "best.pt")
        )
        self.blue_sentry_rl_prob = float(blue_sentry_rl_prob)
        self.human_noise_prob = float(human_noise_prob)
        self.force_full_match = bool(force_full_match)
        self.rng = np.random.default_rng(seed)

        self.engine = RMUC2027Engine(
            rules_path=self.configs_dir / "rules_rmuc2027.yaml",
            map_path=self.configs_dir / "map_rmuc2027.yaml",
            playbooks_path=self.configs_dir / "playbooks.yaml",
            agent_team="red",
            seed=seed,
        )
        self._play_names = list(self.engine.playbooks_cfg["plays"].keys())
        self.num_agents = 2
        self.num_nodes = self.engine.graph.num_nodes
        self.num_stances = 1  # Infantry has no Sentry 6-stance system -> 1-class zero-entropy dummy
        self.num_intents = len(FIRE_INTENTS)
        self.num_econ = len(ECON_CMDS)
        self.obs_dim = INFANTRY_OBS_DIM
        self.node_feat_dim = NODE_FEAT_DIM
        self.priv_dim = 53 + 2 * (len(self._play_names) + 1)
        self.critic_dim = self.obs_dim + self.priv_dim

        # Frozen v8.0 Sentry agents (Red always frozen to v8.0; Blue uses v8.0 with prob blue_sentry_rl_prob)
        self._red_sentry_policy = HistoricalSentryOpponent(self.frozen_sentry_ckpt, enemy_team="red", device="cpu")
        self._blue_sentry_policy = HistoricalSentryOpponent(self.frozen_sentry_ckpt, enemy_team="blue", device="cpu")
        self._use_blue_rl_sentry: bool = True
        self._blue_infantry_opp: Optional[HistoricalInfantryTeamOpponent] = None

        self._steps_since = [0, 0]
        self._last_node = [-1, -1]
        self._prev_obs_batch: Optional[np.ndarray] = None

    def set_enemy_infantry_policy(self, opp: Optional[HistoricalInfantryTeamOpponent]) -> None:
        self._blue_infantry_opp = opp

    def _sample_scenario(self) -> ScenarioConfig:
        # Match real RMUC 2027 & Godot lineup (60% tunnel+leg, 40% diverse configs)
        def _pick_inf_pair() -> Tuple[str, str]:
            r = float(self.rng.random())
            if r < 0.60:
                return ("tunnel", "leg") if self.rng.random() < 0.5 else ("leg", "tunnel")
            if r < 0.75:
                return ("leg", "hybrid")
            if r < 0.90:
                return ("tunnel", "tunnel")
            return ("standard", "leg")

        radar_choices = ["offline", "weak", "medium", "strong"]
        radar_probs = [0.12, 0.23, 0.35, 0.30]
        dart_choices = ["weak", "medium", "strong"]
        skill_choices = ["weak", "medium", "strong"]

        start_mode = "full_match"
        start_time_s = 0.0
        if not self.force_full_match:
            u = float(self.rng.random())
            if u < 0.16:
                start_mode = "midgame_snapshot"
                start_time_s = float(self.rng.uniform(315.0, 365.0))  # Endgame clutch!
            elif u < 0.34:
                start_mode = "midgame_snapshot"
                start_time_s = float(self.rng.uniform(75.0, 290.0))

        return ScenarioConfig(
            red_infantry_configs=_pick_inf_pair(),
            blue_infantry_configs=_pick_inf_pair(),
            red_sentry_config="tunnel",
            blue_sentry_config="tunnel",
            red_radar_profile=str(self.rng.choice(radar_choices, p=radar_probs)),
            blue_radar_profile=str(self.rng.choice(radar_choices, p=radar_probs)),
            red_dart_profile=str(self.rng.choice(dart_choices)),
            blue_dart_profile=str(self.rng.choice(dart_choices)),
            red_skill_tier=str(self.rng.choice(skill_choices)),
            blue_skill_tier=str(self.rng.choice(skill_choices)),
            start_mode=start_mode,
            start_time_s=start_time_s,
        )

    def _collect_batch(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_list, cs_list, nm_list, em_list, nf_list = [], [], [], [], []
        for idx, slot in enumerate(INFANTRY_SLOTS):
            o = build_infantry_obs(self.engine, "red", slot, self._steps_since[idx])
            nm = get_infantry_action_mask(self.engine, "red", slot)
            em = get_infantry_econ_mask(self.engine, "red", slot)
            nf = build_infantry_node_feats(self.engine, "red", slot, nm)
            cs = build_infantry_critic_state(self.engine, "red", slot, o, self._play_names)
            obs_list.append(o)
            cs_list.append(cs)
            nm_list.append(nm)
            em_list.append(em)
            nf_list.append(nf)

        # Shared 4D auxiliary ground-truth targets for GRU supervised head
        red_ts = self.engine.teams["red"]
        blue_ts = self.engine.teams["blue"]
        aim_diff = float(np.clip(red_ts.team_hit_rate - blue_ts.team_hit_rate, -0.6, 0.6))
        own_fault = 1.0 if any(r.fault_type != "none" for r in self.engine.robots.values() if r.team == "red") else 0.0
        opp_fault = 1.0 if any(r.fault_type != "none" for r in self.engine.robots.values() if r.team == "blue") else 0.0
        radar_anom = 1.0 if (red_ts.radar_profile == "offline" or red_ts.radar_dropout_timer_s > 0.0 or red_ts.radar_ghost_active_timer_s > 0.0) else 0.0
        aux = np.array([[aim_diff, own_fault, opp_fault, radar_anom]] * 2, dtype=np.float32)

        return (
            np.stack(obs_list, axis=0),
            np.stack(cs_list, axis=0),
            np.stack(nm_list, axis=0),
            np.stack(em_list, axis=0),
            np.stack(nf_list, axis=0),
            aux,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        scenario: Optional[ScenarioConfig] = None,
        force_blue_rl_sentry: Optional[bool] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        sc = scenario if scenario is not None else self._sample_scenario()
        self.engine.reset(seed=int(self.rng.integers(0, 2**31 - 1)), scenario=sc)
        self._red_sentry_policy.reset_hidden()
        self._blue_sentry_policy.reset_hidden()
        if self._blue_infantry_opp is not None:
            self._blue_infantry_opp.reset_hidden()
        if force_blue_rl_sentry is not None:
            self._use_blue_rl_sentry = bool(force_blue_rl_sentry)
        else:
            self._use_blue_rl_sentry = bool(self.rng.random() < self.blue_sentry_rl_prob)
        self._steps_since = [0, 0]
        self._last_node = [-1, -1]

        obs, cs, nm, em, nf, aux = self._collect_batch()
        return obs, {
            "critic_state": cs,
            "action_mask": nm,
            "econ_mask": em,
            "node_feats": nf,
            "aux_targets": aux,
        }

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, Dict[str, Any]]:
        """Step environment with actions of shape [2, 4]: (node, stance_dummy, intent, econ) for inf_1 & inf_2."""
        # 1. Query FROZEN Red v8.0 Sentry (convert stance/intent int indices -> strings for engine.step!)
        r_s_node, r_s_st_i, r_s_in_i, r_s_econ = self._red_sentry_policy(self.engine)
        r_s_stance = STANCES[int(r_s_st_i)]
        r_s_intent = FIRE_INTENTS[int(r_s_in_i)]

        # 2. Query Blue Sentry (v8.0 RL or rule baseline)
        blue_s_act = None
        if self._use_blue_rl_sentry:
            b_s_node, b_s_st_i, b_s_in_i, b_s_econ = self._blue_sentry_policy(self.engine)
            blue_s_act = (int(b_s_node), STANCES[int(b_s_st_i)], FIRE_INTENTS[int(b_s_in_i)], int(b_s_econ))

        # 3. Build Infantry overrides for Red (and Blue if self-play opp active)
        overrides: Dict[str, Tuple[int, Optional[str], str, int]] = {}
        inf_objs = [self.engine.robots["red_infantry_1"], self.engine.robots["red_infantry_2"]]
        prev_stats = [
            (
                r.kills,
                r.deaths,
                r.damage_dealt_robots,
                r.damage_dealt_structures,
                r.runes_activated,
                r.fortress_breaches,
                r.outposts_destroyed,
                r.weakened,
                r.xp,
            )
            for r in inf_objs
        ]
        prev_tc = self.engine.teams["red"].tech_core_level

        for idx, slot in enumerate(INFANTRY_SLOTS):
            n_act = int(actions[idx, 0])
            i_act = int(actions[idx, 2])
            e_act = int(actions[idx, 3])
            # Optional mild human-deviation noise during training (human stays on prev target 1 tick)
            if (
                self.human_noise_prob > 0.0
                and self._last_node[idx] >= 0
                and not inf_objs[idx].weakened
                and float(self.rng.random()) < self.human_noise_prob
            ):
                n_act = self._last_node[idx]
            if n_act == self._last_node[idx]:
                self._steps_since[idx] += 1
            else:
                self._steps_since[idx] = 0
                self._last_node[idx] = n_act
            overrides[f"red_{slot}"] = (n_act, None, FIRE_INTENTS[i_act], e_act)

        if self._blue_infantry_opp is not None:
            overrides.update(self._blue_infantry_opp.act(self.engine, deterministic=False))

        done, st = self.engine.step(
            sentry_target_node_idx=r_s_node,
            sentry_stance=r_s_stance,
            sentry_fire_intent=r_s_intent,
            sentry_econ_cmd=r_s_econ,
            use_director_for_agent_sentry=False,
            enemy_sentry_action=blue_s_act,
            robot_overrides=overrides,
        )

        # 4. Compute Team-Shared + Clean Individual Credit Rewards [2]
        ctrl_delta = float(st.get("control_delta_diff", 0.0))
        own_base_dmg = float(st.get("own_base_dmg", 0.0))
        enemy_base_dmg = float(st.get("enemy_base_dmg", 0.0))
        terr_for = float(st.get("territory_flipped_for_us", 0.0))
        terr_against = float(st.get("territory_flipped_against_us", 0.0))
        tc_gain = max(0, self.engine.teams["red"].tech_core_level - prev_tc)

        team_r = (
            0.090 * ctrl_delta
            + 0.0022 * enemy_base_dmg
            - 0.0026 * own_base_dmg
            + 1.30 * terr_for
            - 1.30 * terr_against
            + 1.80 * float(tc_gain)
        )
        if done:
            if self.engine.winner == "red":
                team_r += 18.0
            elif self.engine.winner == "blue":
                team_r -= 18.0

        rewards = np.zeros(2, dtype=np.float32)
        total_inf_kills = 0
        total_inf_deaths = 0
        total_inf_runes = 0
        for idx, r in enumerate(inf_objs):
            pk, pd, pdr, pds, pru, pfb, pod, pwk, pxp = prev_stats[idx]
            dk = r.kills - pk
            dd = r.deaths - pd
            ddr = r.damage_dealt_robots - pdr
            dds = r.damage_dealt_structures - pds
            dru = r.runes_activated - pru
            dfb = r.fortress_breaches - pfb
            dod = r.outposts_destroyed - pod
            cured = 1.0 if (pwk and not r.weakened and r.alive) else 0.0
            dxp = max(0.0, r.xp - pxp)

            indiv_r = (
                0.85 * dk
                - 0.70 * dd
                + 0.0020 * ddr
                + 0.0032 * dds
                + 2.40 * dru
                + 3.00 * dfb
                + 2.50 * dod
                + 0.65 * cured
                + 0.004 * dxp
            )
            rewards[idx] = float(team_r + indiv_r)
            total_inf_kills += r.kills
            total_inf_deaths += r.deaths
            total_inf_runes += r.runes_activated

        obs, cs, nm, em, nf, aux = self._collect_batch()
        red_ts = self.engine.teams["red"]
        blue_ts = self.engine.teams["blue"]
        info = {
            "critic_state": cs,
            "action_mask": nm,
            "econ_mask": em,
            "node_feats": nf,
            "aux_targets": aux,
            "winner": self.engine.winner,
            "red_control": red_ts.control_degree,
            "blue_control": blue_ts.control_degree,
            "inf_kills": total_inf_kills,
            "inf_deaths": total_inf_deaths,
            "inf_runes": total_inf_runes,
            "sentry_kills": self.engine.robots["red_sentry"].kills,
            "sentry_deaths": self.engine.robots["red_sentry"].deaths,
        }
        return obs, rewards, done, info
