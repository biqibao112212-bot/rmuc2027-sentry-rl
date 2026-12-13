"""Gymnasium RL Environment wrapper (v4: Official RMUC 2027 Economy 0x0208/0x0120,
In-Place Weakened Respawn, Outpost Frontline Supply, 500-Round Sentry Cap,
Central Rune Blocker, 4-Head Masked Actions, Compatible with Hard Mission Queues)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sentry_sim.engine import RMUC2027Engine, ScenarioConfig

CAP_ORDER = ("CRAWL_TUNNEL", "DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL")
STANCES = ("mobile", "attack", "defense", "enh_mobile", "enh_attack", "enh_defense")
FIRE_INTENTS = ("combat", "siege", "interact")
ECON_CMDS = ("hold_gold", "buyback", "remote_heal")
NODE_FEAT_DIM = 24

_COVER_TAGS = frozenset({"cover", "pillar_peek", "fortress_flank", "base_flank", "ooc_cover", "ambush"})
_OBJECTIVE_TAGS = frozenset(
    {
        "outpost",
        "central_buff_red",
        "central_buff_blue",
        "fortress",
        "base",
        "rune_activation",
        "supply",
    }
)
_TACTICAL_DUEL_TAGS = frozenset({"spawn_camp", "outpost_siege", "duel", "highland", "choke"})


def build_sentry_obs(
    eng: RMUC2027Engine,
    team: str,
    steps_since_target_change: int = 7,
    no_cross_midfield_before_s: float = 0.0,
    num_forbidden_nodes: int = 0,
    gold_reserve_floor: float = 0.0,
) -> np.ndarray:
    """Canonical 189D RMUC 2027 V1.0.0 Legal POMDP Observation (100% Symmetric Ego-Mirrored for Red & Blue).

    Strictly enforces official information boundaries:
    - Unconditional (Referee regular link 0x0001/0x0003/0x0101/0x0201-0x020D + Sentry 9.5m LOS):
      own HP/ammo/stances/gold/lambda, own teammates xy/HP/levels, public territories/control/runes,
      and Sentry's own rolling 15s combat trade efficiency telemetry.
    - Conditional (Official Sec 5.7.4 Radar Info Wave '信息波'):
      enemy exact robot HP/alive/levels/weakened, enemy base/outpost HP, enemy tech core level,
      enemy gold, and enemy fortress breach progress are STRICTLY MASKED to 0.0 when Info Wave is absent/stale!
    """
    opp = "blue" if team == "red" else "red"
    own_ts = eng.teams[team]
    opp_ts = eng.teams[opp]
    beliefs = eng.enemy_beliefs_by_team[team]
    breach_req = float(eng.rules["structures"].get("fortress_breach_time_s", 10.0))
    n_nodes = eng.graph.num_nodes
    w, h = eng.graph.width_m, eng.graph.height_m

    def _norm_xy(x: float, y: float) -> Tuple[float, float]:
        if team == "red":
            return x / w, y / h
        return (w - x) / w, (h - y) / h

    def _norm_vxy(vx: float, vy: float) -> Tuple[float, float]:
        sign = 1.0 if team == "red" else -1.0
        return float(np.clip(sign * vx / 4.0, -1.5, 1.5)), float(np.clip(sign * vy / 4.0, -1.5, 1.5))

    def _to_ego_node(world_idx: int) -> int:
        if team == "red":
            return world_idx
        return (world_idx + (n_nodes // 2)) % n_nodes

    info_fresh = eng.is_info_wave_fresh(team)
    radar_recent = 1.0 if (eng.is_radar_online(team) and (eng.t - own_ts.radar_last_packet_t) <= 4.5) else 0.0

    own_hp_sum = sum(r.hp for r in eng.robots.values() if r.team == team and r.alive)
    opp_hp_sum = sum(r.hp for r in eng.robots.values() if r.team == opp and r.alive)
    own_alive = sum(1 for r in eng.robots.values() if r.team == team and r.alive)
    opp_alive = sum(1 for r in eng.robots.values() if r.team == opp and r.alive)

    max_base_threat = 0.0
    for b in beliefs.values():
        if b.est_alive and b.confidence > 0.15:
            prox = max(0.0, 1.0 - b.dist_to_own_base / 16.0)
            closing = max(0.0, b.base_closing_speed / 3.5)
            threat = b.confidence * (0.65 * prox + 0.35 * closing)
            max_base_threat = max(max_base_threat, threat)

    feats = []
    # 1. Global referee, public 0x0101 events & Info-Wave-gated enemy macro (24)
    rw = eng.current_rune_window()
    hp_balance_feat = (
        float(np.clip((own_hp_sum - opp_hp_sum) / 1350.0, -1.5, 1.5))
        if info_fresh
        else float(np.clip(own_hp_sum / 1350.0, 0.0, 1.5))
    )
    alive_balance_feat = ((own_alive - opp_alive) / 4.0) if info_fresh else (own_alive / 4.0)
    feats.extend(
        [
            eng.t / eng.duration_s,
            1.0 if eng.t >= eng.decisive_unlock_s else 0.0,
            own_ts.base_hp / own_ts.base_max_hp,
            (opp_ts.base_hp / opp_ts.base_max_hp) if info_fresh else 0.0,
            1.0 if (own_ts.base_armor_open or own_ts.base_force_open_timer_s > 0.0) else 0.0,
            1.0 if (opp_ts.base_armor_open or opp_ts.base_force_open_timer_s > 0.0) else 0.0,
            1.0 if own_ts.outpost_alive else 0.0,
            own_ts.outpost_hp / own_ts.outpost_max_hp,
            1.0 if own_ts.outpost_buff_disabled_timer_s > 0.0 else 0.0,
            1.0 if opp_ts.outpost_alive else 0.0,
            (opp_ts.outpost_hp / opp_ts.outpost_max_hp) if info_fresh else 0.0,
            float(np.clip((own_ts.control_degree - opp_ts.control_degree) / 150.0, -1.5, 1.5)),
            own_ts.tech_core_level / 4.0,
            (opp_ts.tech_core_level / 4.0) if info_fresh else 0.0,
            own_ts.rune_buff_timer_s / 45.0,
            opp_ts.rune_buff_timer_s / 45.0,
            1.0 if (rw is not None and rw[0] == "small") else 0.0,
            1.0 if (rw is not None and rw[0] == "large") else 0.0,
            1.0 if eng.is_rune_unclaimed_for(team) else 0.0,
            min(1.0, opp_ts.fortress_breach_progress_s / breach_req) if info_fresh else 0.0,
            min(1.0, own_ts.fortress_breach_progress_s / breach_req),
            hp_balance_feat,
            alive_balance_feat,
            float(np.clip(max_base_threat, 0.0, 1.5)),
        ]
    )

    # 2. Radar, Official Sec 5.7.4 Info/Jam Waves & Dart intelligence (9)
    feats.extend(
        [
            radar_recent,
            1.0 if info_fresh else 0.0,
            own_ts.jam_wave_level / 3.0,
            own_ts.radar_double_vuln_timer_s / 30.0,
            opp_ts.radar_double_vuln_timer_s / 30.0,
            own_ts.darts_remaining / 4.0,
            min(1.0, own_ts.dart_hits_landed / 4.0),
            min(1.0, opp_ts.dart_hits_landed / 4.0),
            min(2.0, opp_ts.gold / 800.0) if info_fresh else 0.0,
        ]
    )

    # 2b. 100% Real-Robot Legal Multi-Time-Scale Combat & Team Attrition Telemetry (9)
    #     - ZERO dps_dealt leak when Info Wave offline! Uses 5s/25s/90s own damage taken + spike ratio,
    #       15s/60s own team HP loss & ally death rate (0x0003), own ammo expenditure (0x0208),
    #       and official Table 5-14 own infantry XP growth rate!
    s = eng.robots[f"{team}_sentry"]
    es = eng.robots[f"{opp}_sentry"]
    burst_spike = float(np.clip(s.dps_taken_ema_5s / (s.dps_taken_ema_90s + 12.0) / 3.0, 0.0, 2.0))
    output_proxy = (
        min(2.0, s.dps_dealt_ema / 80.0)
        if info_fresh
        else min(2.0, own_ts.team_inf_xp_rate_60s / 120.0)
    )
    feats.extend(
        [
            min(2.0, s.dps_taken_ema_5s / 80.0),
            min(2.0, s.dps_taken_ema_25s / 80.0),
            min(2.0, s.dps_taken_ema_90s / 80.0),
            burst_spike,
            min(2.0, own_ts.team_hp_loss_ema_15s / 120.0),
            min(2.0, own_ts.team_hp_loss_ema_60s / 120.0),
            min(2.0, own_ts.team_ally_deaths_60s_ema / 2.0),
            min(2.0, s.ammo_spent_ema_15s / 6.0),
            output_proxy,
        ]
    )

    # 3. Official 0x0208 Team Shared Economy, Free Supply Ammo Bank, Tech Core Income & Logistics Lambda (11)
    bb_cost = eng.buyback_cost_for(s)
    allies_low_ammo = sum(
        1
        for slot in ("heavy", "infantry_1", "infantry_2")
        if eng.robots[f"{team}_{slot}"].ammo / max(1.0, eng.robots[f"{team}_{slot}"].ammo_max) < 0.35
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
            eng.base_logistics_lambda(team),
            min(1.5, s.sentry_free_ammo_bank / 300.0),
        ]
    )

    # 4. Territory states (4 official RMUC 2027 territories x 3 = 12)
    for tkey in (
        f"{team}_outpost_territory",
        f"{opp}_outpost_territory",
        f"{team}_base_territory",
        f"{opp}_base_territory",
    ):
        tr = eng.territories[tkey]
        feats.extend(
            [
                1.0 if tr.controller == team else -1.0,
                1.0 if tr.contested else 0.0,
                tr.capture_progress_s / 5.0,
            ]
        )

    # 5. Own Sentry state + Official RMUC 2027 Stance CD/Decay, 3x 15s Enhanced Budgets, OOC & 4x Respawn (28)
    sx, sy = _norm_xy(s.x, s.y)
    stance_norm = STANCES.index(s.stance) / max(1.0, float(len(STANCES) - 1)) if s.stance in STANCES else 0.0
    intent_norm = FIRE_INTENTS.index(s.fire_intent) / 2.0 if s.fire_intent in FIRE_INTENTS else 0.0
    decay_t = float(eng.rules.get("sentry_stance_rules", {}).get("decay_threshold_s", 180.0))
    enh_cap = float(eng.rules.get("sentry_stance_rules", {}).get("enhanced_budget_s", 15.0))
    cd_max = float(eng.rules.get("sentry_stance_rules", {}).get("switch_cooldown_s", 5.0))
    feats.extend(
        [
            sx,
            sy,
            s.z / 1.0,
            s.hp / s.max_hp,
            s.ammo / max(1.0, s.ammo_max),
            min(1.5, s.ammo / 500.0),
            1.0 if s.alive else 0.0,
            1.0 if s.weakened else 0.0,
            1.0 if (info_fresh and es.weakened) else 0.0,
            1.0 if s.is_moving else 0.0,
            1.0 if s.crossing_buff_timer_s > 0.0 else 0.0,
            _to_ego_node(s.current_node_idx) / max(1, n_nodes - 1),
            _to_ego_node(s.target_node_idx) / max(1, n_nodes - 1),
            stance_norm,
            intent_norm,
            max(0.0, min(1.0, s.rune_attempt_progress_s / 6.5)),
            min(1.0, steps_since_target_change / 15.0),
            min(1.0, s.stance_switch_cd_s / max(1.0, cd_max)),
            max(0.0, 1.0 - s.stance_mobile_used_s / max(1.0, decay_t)),
            max(0.0, 1.0 - s.stance_attack_used_s / max(1.0, decay_t)),
            max(0.0, 1.0 - s.stance_defense_used_s / max(1.0, decay_t)),
            max(0.0, 1.0 - s.enh_mobile_used_s / max(1.0, enh_cap)),
            max(0.0, 1.0 - s.enh_attack_used_s / max(1.0, enh_cap)),
            max(0.0, 1.0 - s.enh_defense_used_s / max(1.0, enh_cap)),
            1.0 if eng.is_out_of_combat(s) else 0.0,
            1.0 if s.remote_heal_pending_s > 0.0 else 0.0,
            1.0 if eng.is_fortress_active(team) else 0.0,
            1.0 if eng.is_respawn_accelerated(s) else 0.0,
        ]
    )

    # 5b. Infantry Levels (4 dims: own 2 unconditional; enemy 2 STRICTLY gated by Info Wave!)
    b_e1 = beliefs[f"{opp}_infantry_1"]
    b_e2 = beliefs[f"{opp}_infantry_2"]
    feats.extend(
        [
            eng.robots[f"{team}_infantry_1"].level / 10.0,
            eng.robots[f"{team}_infantry_2"].level / 10.0,
            (b_e1.est_level / 10.0) if b_e1.has_hp_info else 0.0,
            (b_e2.est_level / 10.0) if b_e2.has_hp_info else 0.0,
        ]
    )

    # 6. Friendly teammates (3 x 10 = 30, from Referee 0x020B + 0x0003)
    for slot in ("heavy", "infantry_1", "infantry_2"):
        r = eng.robots[f"{team}_{slot}"]
        rx, ry = _norm_xy(r.x, r.y)
        busy = (
            1.0
            if (
                r.assembly_remaining_s > 0
                or r.tech_core_progress_s > 0
                or r.rune_attempt_progress_s > 0
            )
            else 0.0
        )
        feats.extend([rx, ry, r.hp / r.max_hp, r.ammo / r.ammo_max, 1.0 if r.alive else 0.0, busy])
        feats.extend([1.0 if c in r.capabilities else 0.0 for c in CAP_ORDER])

    # 7. Enemy POMDP Beliefs from Sentry LOS + Radar + Conditional Info Wave (4 x 17 = 68)
    for slot in ("heavy", "infantry_1", "infantry_2", "sentry"):
        rid = f"{opp}_{slot}"
        b = beliefs[rid]
        real_e = eng.robots[rid]
        ex, ey = _norm_xy(b.est_x, b.est_y)
        evx, evy = _norm_vxy(b.est_vx, b.est_vy)
        feats.extend(
            [
                ex,
                ey,
                evx,
                evy,
                min(1.0, b.dist_to_own_base / 28.0),
                float(np.clip(b.base_closing_speed / 4.0, -1.2, 1.2)),
                b.confidence,
                min(1.0, b.age_s / 15.0),
                1.0 if b.visible_now else 0.0,
                1.0 if b.seen_by_radar else 0.0,
                1.0 if b.has_hp_info else 0.0,
                1.0 if b.est_alive else 0.0,
                b.est_hp_frac,
            ]
        )
        feats.extend([1.0 if c in real_e.capabilities else 0.0 for c in CAP_ORDER])

    # 8. v8.0 Official 0x0202 17mm Barrel Heat (2) + Active Pre-Match Hard Constraints (4) = 6D (100% legal!)
    heat_frac = float(np.clip(s.barrel_heat / max(1.0, s.barrel_heat_limit), 0.0, 1.5))
    heat_headroom = float(np.clip(1.0 - heat_frac, 0.0, 1.0))
    no_cross_rem = float(np.clip((no_cross_midfield_before_s - eng.t) / 120.0, 0.0, 1.5))
    feats.extend(
        [
            heat_frac,
            heat_headroom,
            no_cross_rem,
            1.0 if num_forbidden_nodes > 0 else 0.0,
            min(1.0, float(num_forbidden_nodes) / max(1.0, float(n_nodes))),
            min(1.5, float(gold_reserve_floor) / 400.0),
        ]
    )

    return np.asarray(feats, dtype=np.float32)


def build_sentry_node_feats(
    eng: RMUC2027Engine,
    team: str,
    action_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build (num_nodes, 16) 100% legal ego-mirrored geometric & tactical node features for Node-Aware Pointer Head.

    Indexed in Red-centric ego frame: ego_i in 0..half-1 is own half, half..N-1 is enemy half.
    Uses ONLY real-robot legal information (static map + own pos/caps + 0x0101 territories + 0x020B allies + Radar/LOS beliefs).
    """
    g = eng.graph
    n_nodes = g.num_nodes
    half = n_nodes // 2
    w, h = g.width_m, g.height_m
    s = eng.robots[f"{team}_sentry"]
    opp = "blue" if team == "red" else "red"
    beliefs = eng.enemy_beliefs_by_team[team]

    sx_ego = (s.x / w) if team == "red" else ((w - s.x) / w)
    sy_ego = (s.y / h) if team == "red" else ((h - s.y) / h)

    # Pre-collect alive allies & fresh believed enemies (fast O(4) loops)
    allies_xy = [
        (eng.robots[f"{team}_{sl}"].x, eng.robots[f"{team}_{sl}"].y)
        for sl in ("heavy", "infantry_1", "infantry_2")
        if eng.robots[f"{team}_{sl}"].alive
    ]
    fresh_enemies = [
        (b.est_x, b.est_y)
        for b in beliefs.values()
        if b.age_s < 8.0 and b.confidence > 0.25
    ]

    # Pre-compute territory opportunity per world node index
    terr_opp = np.zeros(n_nodes, dtype=np.float32)
    for tr in eng.territories.values():
        val = 1.0 if tr.controller != team else (0.5 if tr.contested else -0.2)
        for b_idx in tr.buff_node_indices:
            terr_opp[b_idx] = max(terr_opp[b_idx], val)

    # Cache shortest costs from Sentry's current node
    g._ensure_cached(s.capabilities)
    cost_row = g._sp_cache[s.capabilities][0][s.current_node_idx]

    out = np.zeros((n_nodes, NODE_FEAT_DIM), dtype=np.float32)
    for ego_i in range(n_nodes):
        world_i = ego_i if team == "red" else ((ego_i + half) % n_nodes)
        n = g.nodes[world_i]
        nx_ego = (n.x / w) if team == "red" else ((w - n.x) / w)
        ny_ego = (n.y / h) if team == "red" else ((h - n.y) / h)

        c = cost_row[world_i]
        travel_norm = 2.0 if not np.isfinite(c) else min(2.0, float(c) / 20.0)

        allies_near = 0
        for ax, ay in allies_xy:
            if (ax - n.x) ** 2 + (ay - n.y) ** 2 <= 12.25:  # 3.5m^2
                allies_near += 1

        enemies_near = 0
        closest_e = None
        closest_d2 = 72.25  # 8.5m^2
        for ex, ey in fresh_enemies:
            d2 = (ex - n.x) ** 2 + (ey - n.y) ** 2
            if d2 <= 16.0:  # 4.0m^2
                enemies_near += 1
            if d2 < closest_d2:
                closest_d2 = d2
                closest_e = (ex, ey)

        has_los_enemy = 0.0
        if closest_e is not None and g.has_los(n.x, n.y, n.z, closest_e[0], closest_e[1], 0.2):
            has_los_enemy = 1.0

        is_legal = 1.0
        if action_mask is not None:
            # Note: action_mask for Red is world-indexed (same as ego); for Blue ego-indexed if passed in ego frame
            mask_idx = world_i if team == "red" else ego_i
            if mask_idx < len(action_mask):
                is_legal = 1.0 if bool(action_mask[mask_idx]) else 0.0

        tags = n.tags
        out[ego_i, 0] = nx_ego
        out[ego_i, 1] = ny_ego
        out[ego_i, 2] = n.z
        out[ego_i, 3] = nx_ego - sx_ego
        out[ego_i, 4] = ny_ego - sy_ego
        out[ego_i, 5] = travel_norm
        out[ego_i, 6] = 1.0 if world_i == s.current_node_idx else 0.0
        out[ego_i, 7] = 1.0 if world_i == s.target_node_idx else 0.0
        # Explicit functional role bits (11D) so Pointer Attention never confuses Base/Outpost/Supply/Buff/Cover!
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
        # Live dynamic tactical state (5D)
        out[ego_i, 19] = terr_opp[world_i]
        out[ego_i, 20] = allies_near / 3.0
        out[ego_i, 21] = enemies_near / 4.0
        out[ego_i, 22] = has_los_enemy
        out[ego_i, 23] = is_legal

    return out


class SentryTacticsEnv(gym.Env):
    """RMUC 2027 Sentry RL Environment (v4).

    Factorized 4-Head Action Space (when include_stance=True):
      0. target_node (0..25) : Masked by human commander hard constraints
      1. stance      (0..2)  : mobile / attack / defense
      2. fire_intent (0..2)  : combat / siege / interact
      3. econ_cmd    (0..2)  : hold_gold / 0x0120 buyback / 0x0120 remote_heal (Masked by legality!)
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        configs_dir: str | Path | None = None,
        agent_team: str = "red",
        include_stance: bool = True,
        force_full_match: bool = False,
        augment_human_directives: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if configs_dir is None:
            configs_dir = Path(__file__).resolve().parents[2] / "configs"
        configs_dir = Path(configs_dir)

        self.engine = RMUC2027Engine(
            rules_path=configs_dir / "rules_rmuc2027.yaml",
            map_path=configs_dir / "map_rmuc2027.yaml",
            playbooks_path=configs_dir / "playbooks.yaml",
            agent_team=agent_team,
            seed=seed,
        )
        self.agent_team = agent_team
        self.enemy_team = "blue" if agent_team == "red" else "red"
        self.include_stance = include_stance
        self.force_full_match = force_full_match
        self.augment_human_directives = augment_human_directives

        self.num_nodes = self.engine.graph.num_nodes
        self.num_stances = len(STANCES)
        self.num_intents = len(FIRE_INTENTS)
        self.num_econ = len(ECON_CMDS)
        if include_stance:
            self.action_space = spaces.MultiDiscrete(
                [self.num_nodes, self.num_stances, self.num_intents, self.num_econ]
            )
        else:
            self.action_space = spaces.Discrete(self.num_nodes)

        # Actor POMDP observation layout (201 dims — 100% real-robot legal RMUC 2027 V1.0.0!):
        #   24 global referee, public 0x0101 & Info-Wave-gated enemy macro
        # + 9  radar freshness, Sec 5.7.4 Info/Jam Waves, double-vuln, darts & Info-Wave enemy gold
        # + 9  100% legal multi-time-scale damage/attrition telemetry (5s/25s/90s own dmg + spike + team 0x0003 + ammo + XP rate)
        # + 11 0x0208 team gold economy, Tech Core natural income, fortress reserve ammo, logistics lambda, free ammo bank
        # + 12 territory states (4 official territories: 2 Outpost + 2 Base x 3)
        # + 28 own sentry state (weakened, finite ammo/500, stance CD/decay, 3x 15s enhanced budgets, OOC, fortress, 4x respawn)
        # + 4  Infantry levels (own 2 unconditional + enemy 2 strictly Info-Wave gated)
        # + 30 friendly teammates (3 x 10, from Referee 0x020B + 0x0003)
        # + 68 enemy POMDP beliefs (4 x 17: pos, vel, base dist/closing speed, conf, age, LOS/radar/has_hp_info, HP, caps)
        # + 6  v8.0 Official 0x0202 17mm barrel heat (2) + active pre-match hard constraints (4)
        # = 201 float32 features (+ 56 x 16D per-node legal geometric features in info["node_feats"]!)
        self.obs_dim = 24 + 9 + 9 + 11 + 12 + 28 + 4 + 30 + 68 + 6
        self.node_feat_dim = NODE_FEAT_DIM
        self.observation_space = spaces.Box(
            low=-2.5, high=2.5, shape=(self.obs_dim,), dtype=np.float32
        )

        self._play_names = list(self.engine.playbooks_cfg["plays"].keys())
        # Privileged Critic extras (53 + 2*(N_plays+1)): true enemy pos/HP/alive/level/faults + true team hit rates + radar ghost/dropout
        self.priv_dim = 53 + 2 * (len(self._play_names) + 1)
        self.critic_dim = self.obs_dim + self.priv_dim

        self.forbidden_node_indices: set[int] = set()
        self.no_cross_midfield_before_s: float = 0.0
        self.gold_reserve_floor: float = 0.0
        self._steps_since_target_change: int = 0
        self._last_node_action: int = -1
        self._enemy_sentry_override_fn = None

    def set_enemy_sentry_policy(self, policy_fn) -> None:
        self._enemy_sentry_override_fn = policy_fn

    def set_hard_constraints(
        self,
        forbidden_nodes: Optional[Iterable[str]] = None,
        no_cross_midfield_before_s: float = 0.0,
        gold_reserve_floor: float = 0.0,
    ) -> None:
        if forbidden_nodes is not None:
            self.forbidden_node_indices = {
                self.engine.graph.resolve_anchor(self.agent_team, n) for n in forbidden_nodes
            }
        else:
            self.forbidden_node_indices = set()
        self.no_cross_midfield_before_s = float(no_cross_midfield_before_s)
        self.gold_reserve_floor = max(0.0, float(gold_reserve_floor))

    def get_action_mask(self) -> np.ndarray:
        sentry = self.engine.robots[f"{self.agent_team}_sentry"]
        # Official RMUC 2027 Sec 5.3.2 safety layer: while Weakened (gun locked & capture disabled),
        # allow only valid Weakened cure points: OWN_SUPPLY, OWN_BASE, and friendly controlled OWN_OUTPOST.
        if sentry.alive and sentry.weakened:
            node_mask = np.zeros(self.num_nodes, dtype=bool)
            node_mask[self.engine.graph.resolve_anchor(self.agent_team, "OWN_SUPPLY")] = True
            node_mask[self.engine.graph.resolve_anchor(self.agent_team, "OWN_BASE")] = True
            own_ts = self.engine.teams[self.agent_team]
            own_terr = self.engine.territories.get(f"{self.agent_team}_outpost_territory")
            if (own_ts.outpost_alive and own_ts.outpost_owner == self.agent_team) or (
                own_terr is not None and own_terr.controller == self.agent_team and own_terr.status == "full_control"
            ):
                node_mask[self.engine.graph.resolve_anchor(self.agent_team, "OWN_OUTPOST")] = True
            return node_mask

        node_mask = np.ones(self.num_nodes, dtype=bool)
        # Official RMUC 2027 Table 7-4 (R57): Unilateral Forbidden Zones (ENEMY_SUPPLY & ENEMY_ASSEMBLY).
        # Entering enemy Supply or enemy Assembly > 3s incurs yellow/red cards; hard-mask permanently!
        forbid_tag = f"forbidden_{self.agent_team}"
        # Mask out any node physically unreachable by Sentry's chassis capabilities (e.g., 3-step Vantage Point)
        src_idx = sentry.current_node_idx
        for n in self.engine.graph.nodes:
            if forbid_tag in n.tags:
                node_mask[n.idx] = False
                continue
            if n.idx != src_idx and not np.isfinite(
                self.engine.graph.shortest_cost(src_idx, n.idx, sentry.capabilities)
            ):
                node_mask[n.idx] = False

        for idx in self.forbidden_node_indices:
            node_mask[idx] = False

        if self.engine.t < self.no_cross_midfield_before_s:
            mid_x = self.engine.graph.symmetry_center[0]
            for n in self.engine.graph.nodes:
                across = (n.x > mid_x + 0.5) if self.agent_team == "red" else (n.x < mid_x - 0.5)
                if across:
                    node_mask[n.idx] = False

        if not np.any(node_mask):
            node_mask[self.engine.graph.resolve_anchor(self.agent_team, "OWN_BASE")] = True
        return node_mask

    def get_econ_mask(self) -> np.ndarray:
        """Boolean mask (3,) for 0x0120 economy commands: [hold_gold, buyback, remote_heal]."""
        s = self.engine.robots[f"{self.agent_team}_sentry"]
        own_gold = self.engine.teams[self.agent_team].gold
        can_bb = self.engine.can_buyback(s) and (
            own_gold - self.engine.buyback_cost_for(s) >= self.gold_reserve_floor - 1e-6
        )
        can_rh = self.engine.can_remote_heal(s) and (
            own_gold - self.engine.remote_heal_cost_for(s) >= self.gold_reserve_floor - 1e-6
        )
        return np.array([True, can_bb, can_rh], dtype=bool)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        scenario: Optional[ScenarioConfig] = options.get("scenario")
        record_replay: bool = bool(options.get("record_replay", False))
        force_full = bool(options.get("force_full_match", self.force_full_match))

        self.engine.reset(
            seed=seed,
            scenario=scenario,
            force_full_match=force_full,
            record_replay=record_replay,
        )
        self._steps_since_target_change = 0
        self._last_node_action = self.engine.robots[f"{self.agent_team}_sentry"].current_node_idx
        self.forbidden_node_indices = set()
        self.no_cross_midfield_before_s = 0.0
        self.gold_reserve_floor = 0.0

        if "forbidden_nodes" in options or "no_cross_midfield_before_s" in options or "gold_reserve_floor" in options:
            self.set_hard_constraints(
                forbidden_nodes=options.get("forbidden_nodes"),
                no_cross_midfield_before_s=float(options.get("no_cross_midfield_before_s", 0.0)),
                gold_reserve_floor=float(options.get("gold_reserve_floor", 0.0)),
            )
        elif self.augment_human_directives and self.engine.rng.random() < 0.25:
            roll = self.engine.rng.random()
            if roll < 0.40:
                self.no_cross_midfield_before_s = float(self.engine.rng.uniform(35.0, 120.0))
            elif roll < 0.80:
                own_base = self.engine.graph.resolve_anchor(self.agent_team, "OWN_BASE")
                own_sup = self.engine.graph.resolve_anchor(self.agent_team, "OWN_SUPPLY")
                forbid_tag = f"forbidden_{self.agent_team}"
                pool = [
                    i
                    for i in range(self.num_nodes)
                    if i not in (own_base, own_sup) and forbid_tag not in self.engine.graph.nodes[i].tags
                ]
                k = int(self.engine.rng.integers(1, 4))
                chosen = self.engine.rng.choice(pool, size=k, replace=False)
                self.forbidden_node_indices = {int(c) for c in chosen}
            else:
                self.gold_reserve_floor = float(self.engine.rng.choice([150.0, 250.0, 350.0]))

        obs = self._build_obs()
        info = self._build_info({}, obs)
        return obs, info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        mask = self.get_action_mask()
        emask = self.get_econ_mask()

        if self.include_stance:
            node_idx = int(action[0])
            stance = STANCES[int(np.clip(action[1], 0, self.num_stances - 1))]
            intent = FIRE_INTENTS[int(np.clip(action[2], 0, self.num_intents - 1))]
            econ_cmd = int(np.clip(action[3], 0, self.num_econ - 1)) if len(action) >= 4 else 0
            if not emask[econ_cmd]:
                econ_cmd = 0
        else:
            node_idx = int(action)
            stance = "mobile"
            intent = "combat"
            econ_cmd = 0

        if node_idx < 0 or node_idx >= self.num_nodes or not mask[node_idx]:
            legal = np.flatnonzero(mask)
            node_idx = int(legal[0])

        if node_idx == self._last_node_action:
            self._steps_since_target_change = min(30, self._steps_since_target_change + 1)
        else:
            self._steps_since_target_change = 0
            self._last_node_action = node_idx

        enemy_action_tuple = None
        if self._enemy_sentry_override_fn is not None:
            e_node, e_stance_i, e_intent_i, e_econ = self._enemy_sentry_override_fn(self.engine)
            e_stance = STANCES[int(np.clip(e_stance_i, 0, self.num_stances - 1))]
            e_intent = FIRE_INTENTS[int(np.clip(e_intent_i, 0, self.num_intents - 1))]
            enemy_action_tuple = (int(e_node), e_stance, e_intent, int(e_econ))

        done, stats = self.engine.step(
            sentry_target_node_idx=node_idx,
            sentry_stance=stance,
            sentry_fire_intent=intent,
            sentry_econ_cmd=econ_cmd,
            use_director_for_agent_sentry=False,
            enemy_sentry_action=enemy_action_tuple,
        )

        reward = self._compute_reward(stats, done)
        obs = self._build_obs()
        info = self._build_info(stats, obs)
        return obs, float(reward), bool(done), False, info

    def _compute_reward(self, stats: Dict[str, float], done: bool) -> float:
        """Pure-win RMUC 2027 tactical reward with natural economic opportunity cost."""
        r = 0.0

        # 1. Core RMUC 2027 V1.0.0 Territory & Control Degree (4 territories: +1/s both outposts, +3/s both bases)
        r += 0.080 * stats.get("control_delta_diff", 0.0)
        r += 0.55 * stats.get("territory_flipped_for_us", 0.0)
        r -= 0.45 * stats.get("territory_flipped_against_us", 0.0)

        # 2. Combat, Survival & Weakened Cure (stronger survival incentive vs high-level infantry!)
        r += 0.0038 * stats.get("sentry_dmg_dealt", 0.0)
        r += 0.45 * stats.get("sentry_kills", 0.0)
        r -= 0.0026 * stats.get("sentry_dmg_taken", 0.0)
        r -= 0.78 * stats.get("sentry_died", 0.0)
        r += 0.45 * stats.get("sentry_cured_weakened", 0.0)

        # Economic opportunity-cost shaping grounded in official V1.0.0 shared gold & 4x respawn rules:
        if stats.get("sentry_buyback", 0.0) > 0.0:
            own_ts = self.engine.teams[self.agent_team]
            s = self.engine.robots[f"{self.agent_team}_sentry"]
            r -= 0.25
            inf_low = any(
                self.engine.robots[f"{self.agent_team}_{sl}"].ammo < 70.0
                for sl in ("infantry_1", "infantry_2")
            )
            # Strongly penalize draining team gold when infantry need 17mm resupply or early in match!
            if own_ts.gold < 220.0 and inf_low:
                r -= 0.85
            if self.engine.t < 150.0 and own_ts.gold < 320.0:
                r -= 0.45
            # Extra penalty if buying back right next to OWN_SUPPLY or when base<4000 (4x free respawn!)
            if self.engine.is_respawn_accelerated(s):
                r -= 0.50
        r -= 0.12 * stats.get("sentry_remote_heal", 0.0)

        # 3. Proactive Base Defense & Early Radar Interception (scaled for official 10,000 HP base)
        r -= 0.0015 * stats.get("own_base_dmg", 0.0)
        r += 0.0040 * stats.get("sentry_base_intercept_dmg", 0.0)
        r += 0.60 * stats.get("sentry_base_intercept_kill", 0.0)

        # 4. Strategic Objectives: Outpost (1000 HP), Base (10000 HP), Tech Core Disrupt, Runes
        # (No artificial fortress-breach shaping — 10k base rarely dies; control degree is primary per Sec 5.8!)
        r += 0.0035 * stats.get("sentry_outpost_dmg", 0.0)
        r += 1.25 * stats.get("sentry_outpost_destroyed", 0.0)
        r += 0.0012 * stats.get("enemy_base_dmg", 0.0)
        r += 0.80 * stats.get("sentry_fortress_breach", 0.0)
        r += 0.80 * stats.get("sentry_disrupt_event", 0.0)
        r += 0.22 * stats.get("sentry_rune_progress_delta", 0.0)
        r += 2.40 * stats.get("sentry_rune_small", 0.0)
        r += 3.80 * stats.get("sentry_rune_large", 0.0)

        # 5. Anti-oscillation penalty
        if stats.get("switched_target", 0.0) > 0.0 and self._steps_since_target_change == 0:
            r -= 0.012

        # 6. Dominant Terminal Match Outcome
        if done:
            if self.engine.winner == self.agent_team:
                r += 8.0
            elif self.engine.winner == self.enemy_team:
                r -= 8.0
        return r

    def _norm_xy(self, x: float, y: float) -> Tuple[float, float]:
        w = self.engine.graph.width_m
        h = self.engine.graph.height_m
        if self.agent_team == "red":
            return x / w, y / h
        return (w - x) / w, (h - y) / h

    def _norm_vxy(self, vx: float, vy: float) -> Tuple[float, float]:
        sign = 1.0 if self.agent_team == "red" else -1.0
        return float(np.clip(sign * vx / 4.0, -1.5, 1.5)), float(np.clip(sign * vy / 4.0, -1.5, 1.5))

    def _build_obs(self) -> np.ndarray:
        return build_sentry_obs(
            self.engine,
            self.agent_team,
            self._steps_since_target_change,
            no_cross_midfield_before_s=self.no_cross_midfield_before_s,
            num_forbidden_nodes=len(self.forbidden_node_indices),
            gold_reserve_floor=self.gold_reserve_floor,
        )

    def _build_node_feats(self, action_mask: np.ndarray) -> np.ndarray:
        # Note: convert world-indexed mask into ego-indexed mask when agent_team == "blue"
        if self.agent_team == "red":
            ego_mask = action_mask
        else:
            half = self.num_nodes // 2
            ego_mask = np.roll(action_mask, -half)
        return build_sentry_node_feats(self.engine, self.agent_team, action_mask=ego_mask)

    def _build_privileged_state(self, obs: np.ndarray) -> np.ndarray:
        eng = self.engine
        own_ts = eng.teams[self.agent_team]
        opp_ts = eng.teams[self.enemy_team]
        priv = []
        # 4 enemy robots x 10 = 40 ground-truth privileged dims (stripped at ONNX export!)
        for slot in ("heavy", "infantry_1", "infantry_2", "sentry"):
            e = eng.robots[f"{self.enemy_team}_{slot}"]
            ex, ey = self._norm_xy(e.x, e.y)
            priv.extend(
                [
                    ex,
                    ey,
                    e.z / 1.0,
                    e.hp / max(1.0, e.max_hp),
                    1.0 if e.alive else 0.0,
                    e.level / 10.0,
                    e.ammo / max(1.0, e.ammo_max),
                    min(1.0, e.tech_core_progress_s / 16.0),
                    1.0 if e.is_moving else 0.0,
                    1.0 if (e.fault_timer_s > 0.0 and e.fault_type != "none") else 0.0,
                ]
            )
        # 12 macro ground-truth privileged dims (true hit rates, hidden enemy base/outpost/TC/gold, faults, radar dropout)
        own_faults = sum(
            1 for r in eng.robots.values() if r.team == self.agent_team and r.fault_timer_s > 0.0 and r.fault_type != "none"
        )
        opp_faults = sum(
            1 for r in eng.robots.values() if r.team == self.enemy_team and r.fault_timer_s > 0.0 and r.fault_type != "none"
        )
        priv.extend(
            [
                own_ts.team_hit_rate,
                opp_ts.team_hit_rate,
                own_ts.adaptive_armor_mult,
                opp_ts.adaptive_armor_mult,
                opp_ts.base_hp / opp_ts.base_max_hp,
                opp_ts.outpost_hp / opp_ts.outpost_max_hp,
                opp_ts.tech_core_level / 4.0,
                min(2.0, opp_ts.gold / 800.0),
                1.0 if own_ts.radar_dropout_timer_s > 0.0 else 0.0,
                1.0 if opp_ts.radar_dropout_timer_s > 0.0 else 0.0,
                own_faults / 3.0,
                opp_faults / 3.0,
                1.0 if own_ts.radar_ghost_active_timer_s > 0.0 else 0.0,
            ]
        )
        for team_key in (self.enemy_team, self.agent_team):
            play = eng.teams[team_key].active_play
            priv.extend([1.0 if p == play else 0.0 for p in self._play_names])
            priv.append(1.0 if play.startswith("proc_") else 0.0)
        return np.concatenate([obs, np.asarray(priv, dtype=np.float32)], axis=0)

    def _build_info(self, stats: Dict[str, float], obs: np.ndarray) -> Dict[str, Any]:
        sentry = self.engine.robots[f"{self.agent_team}_sentry"]
        sx, _ = self._norm_xy(sentry.x, sentry.y)
        amask = self.get_action_mask()
        return {
            "t": self.engine.t,
            "winner": self.engine.winner,
            "win_reason": self.engine.win_reason,
            "action_mask": amask,
            "econ_mask": self.get_econ_mask(),
            "node_feats": self._build_node_feats(amask),
            "critic_state": self._build_privileged_state(obs),
            "red_control": self.engine.teams["red"].control_degree,
            "blue_control": self.engine.teams["blue"].control_degree,
            "red_base_hp": self.engine.teams["red"].base_hp,
            "blue_base_hp": self.engine.teams["blue"].base_hp,
            "red_gold": self.engine.teams["red"].gold,
            "blue_gold": self.engine.teams["blue"].gold,
            "sentry_forward_depth": sx,
            "sentry_kills": sentry.kills,
            "sentry_deaths": sentry.deaths,
            "sentry_buybacks": sentry.buyback_count,
            "sentry_remote_heals": sentry.remote_heal_uses,
            "sentry_special_edges": sentry.special_edges_used,
            "sentry_runes": sentry.runes_activated,
            "sentry_breaches": sentry.fortress_breaches,
            "sentry_outposts": sentry.outposts_destroyed,
            "events": list(self.engine.step_events),
            "step_stats": stats,
        }
