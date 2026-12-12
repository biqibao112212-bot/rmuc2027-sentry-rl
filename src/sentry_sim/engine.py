"""Core 2D RMUC 2027 Tactical Simulation Engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from sentry_sim.map_graph import ArenaGraph
from sentry_sim.playbooks import ARCHETYPES, TeamDirector
from sentry_sim.state import (
    ActiveCombatLine,
    EnemyBelief,
    MatchSnapshot,
    RobotState,
    TeamState,
    TerritoryState,
)


@dataclass
class ScenarioConfig:
    """Explicit specification of a match scenario (supports orthogonal randomization)."""

    red_infantry_configs: Tuple[str, str] = ("tunnel", "leg")
    blue_infantry_configs: Tuple[str, str] = ("leg", "hybrid")
    red_sentry_config: str = "tunnel"
    blue_sentry_config: str = "tunnel"
    red_radar_profile: str = "medium"
    blue_radar_profile: str = "medium"
    red_dart_profile: str = "medium"
    blue_dart_profile: str = "medium"
    red_skill_tier: str = "medium"
    blue_skill_tier: str = "medium"
    red_initial_play: Optional[str] = None
    blue_initial_play: Optional[str] = None
    fixed_sentry_ammo: Optional[float] = None  # None -> randomized [350, 650]; set 500.0 for deterministic eval
    start_mode: str = "full_match"   # "full_match" or "midgame_snapshot"
    start_time_s: float = 0.0


class RMUC2027Engine:
    """High-speed 2D tactical RMUC 2027 simulator with full domain randomization."""

    def __init__(
        self,
        rules_path: str | Path,
        map_path: str | Path,
        playbooks_path: str | Path,
        agent_team: str = "red",
        seed: Optional[int] = None,
    ) -> None:
        with open(rules_path, "r", encoding="utf-8") as f:
            self.rules: dict = yaml.safe_load(f)
        with open(playbooks_path, "r", encoding="utf-8") as f:
            self.playbooks_cfg: dict = yaml.safe_load(f)

        self.graph = ArenaGraph.from_yaml(map_path)
        self.agent_team = agent_team
        self.enemy_team = "blue" if agent_team == "red" else "red"
        self.rng = np.random.default_rng(seed)

        self.sim_dt: float = float(self.rules["match"]["sim_dt_s"])
        self.decision_dt: float = float(self.rules["match"]["decision_dt_s"])
        self.duration_s: float = float(self.rules["match"]["duration_s"])
        self.decisive_unlock_s: float = float(self.rules["match"]["decisive_unlock_s"])

        self.t: float = 0.0
        self.done: bool = False
        self.winner: Optional[str] = None
        self.win_reason: str = ""
        self.scenario: ScenarioConfig = ScenarioConfig()

        self.robots: Dict[str, RobotState] = {}
        self.teams: Dict[str, TeamState] = {}
        self.territories: Dict[str, TerritoryState] = {}
        self.directors: Dict[str, TeamDirector] = {}

        self._dart_queue: List[Tuple[float, str]] = []
        self._rune_claimed_windows: set = set()
        self.enemy_beliefs: Dict[str, EnemyBelief] = {}
        self._delayed_sightings: List[Tuple[float, str, float, float, float, bool, bool]] = []

        self.step_events: List[str] = []
        self.active_combat_lines: List[ActiveCombatLine] = []
        self.step_stats: Dict[str, float] = {}
        self.replay_frames: List[MatchSnapshot] = []
        self.record_replay: bool = False

    def _sample_weighted_profile(self, profiles_dict: dict) -> str:
        names = list(profiles_dict.keys())
        weights = np.array([float(profiles_dict[k]["weight"]) for k in names], dtype=float)
        weights /= weights.sum()
        return str(self.rng.choice(names, p=weights))

    def sample_scenario(self, force_full_match: bool = False) -> ScenarioConfig:
        """Orthogonally sample a diverse match scenario across all tactical dimensions."""
        inf_cfgs = list(self.rules["robot_classes"]["infantry"]["allowed_configs"])
        tiers = ["weak", "medium", "strong"]

        dr = self.rules["domain_randomization"]
        mid_prob = 0.0 if force_full_match else float(dr.get("midgame_snapshot_prob", 0.45))
        start_mode = "midgame_snapshot" if self.rng.random() < mid_prob else "full_match"
        start_t = float(self.rng.uniform(55.0, 345.0)) if start_mode == "midgame_snapshot" else 0.0

        return ScenarioConfig(
            red_infantry_configs=(str(self.rng.choice(inf_cfgs)), str(self.rng.choice(inf_cfgs))),
            blue_infantry_configs=(str(self.rng.choice(inf_cfgs)), str(self.rng.choice(inf_cfgs))),
            red_sentry_config=self.rules["robot_classes"]["sentry"]["default_config"],
            blue_sentry_config=self.rules["robot_classes"]["sentry"]["default_config"],
            red_radar_profile=self._sample_weighted_profile(self.rules["radar_profiles"]),
            blue_radar_profile=self._sample_weighted_profile(self.rules["radar_profiles"]),
            red_dart_profile=self._sample_weighted_profile(self.rules["darts"]["quality_profiles"]),
            blue_dart_profile=self._sample_weighted_profile(self.rules["darts"]["quality_profiles"]),
            red_skill_tier=str(self.rng.choice(tiers, p=[0.28, 0.44, 0.28])),
            blue_skill_tier=str(self.rng.choice(tiers, p=[0.28, 0.44, 0.28])),
            start_mode=start_mode,
            start_time_s=start_t,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        scenario: Optional[ScenarioConfig] = None,
        force_full_match: bool = False,
        record_replay: bool = False,
    ) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.scenario = scenario if scenario is not None else self.sample_scenario(force_full_match)
        self.t = float(self.scenario.start_time_s)
        self.done = False
        self.winner = None
        self.win_reason = ""
        self.record_replay = record_replay
        self.replay_frames = []
        self.step_events = []
        self.active_combat_lines = []
        self._rune_claimed_windows = set()
        self._delayed_sightings = []

        # 1. Initialize Teams
        self.teams = {}
        ec = self.rules.get("economy", {})
        st = self.rules["structures"]
        tc = self.rules["tech_core"]
        cap_probs = np.asarray(tc.get("team_cap_level_probs", [0.05, 0.10, 0.35, 0.38, 0.12]), dtype=float)
        cap_probs /= cap_probs.sum()
        spd_lo, spd_hi = tc.get("team_speed_scale_range", [0.75, 1.45])
        for team in ("red", "blue"):
            radar_name = self.scenario.red_radar_profile if team == "red" else self.scenario.blue_radar_profile
            dart_name = self.scenario.red_dart_profile if team == "red" else self.scenario.blue_dart_profile
            rprof = self.rules["radar_profiles"][radar_name]
            dprof = self.rules["darts"]["quality_profiles"][dart_name]
            rune_lo, rune_hi = self.rules["energy_mechanism"]["team_skill_range"]
            if "initial_gold_range" in ec and self.scenario.start_mode != "midgame_snapshot":
                g_lo, g_hi = ec["initial_gold_range"]
                init_gold = float(round(self.rng.uniform(float(g_lo), float(g_hi))))
            else:
                init_gold = float(ec.get("initial_gold", 300.0))

            cap_lvl = int(self.rng.choice(np.arange(len(cap_probs)), p=cap_probs))
            tc_spd = float(self.rng.uniform(float(spd_lo), float(spd_hi)))

            self.teams[team] = TeamState(
                team=team,
                base_hp=float(st["base_max_hp"]),
                base_max_hp=float(st["base_max_hp"]),
                fortress_reserve_ammo=float(st.get("fortress_reserve_ammo", 300.0)),
                outpost_hp=float(st["outpost_max_hp"]),
                outpost_max_hp=float(st["outpost_max_hp"]),
                outpost_alive=True,
                outpost_owner=team,
                outpost_ever_destroyed=False,
                base_hp_loss_milestone=float(st["base_max_hp"]),
                tech_core_cap_level=cap_lvl,
                tech_core_speed_scale=tc_spd,
                gold=init_gold,
                gold_earned_total=init_gold,
                rune_skill=float(self.rng.uniform(rune_lo, rune_hi)),
                dart_profile=dart_name,
                dart_hit_prob=float(dprof["hit_prob"]),
                darts_remaining=int(self.rules["darts"].get("total_darts_per_match", 4)),
                radar_profile=radar_name,
                radar_coverage=float(rprof["coverage_prob"]),
                radar_delay_s=float(rprof["delay_s"]),
                radar_noise_std_m=float(rprof["pos_noise_std_m"]),
                radar_double_vuln_charges=int(rprof["double_vuln_triggers"]),
                radar_double_vuln_mult=float(rprof["double_vuln_mult"]),
                radar_next_trigger_s=float(self.rng.uniform(45.0, 95.0)),
                ally_coop_rate=float(self.rng.uniform(*self.rules["domain_randomization"].get("ally_coop_rate_range", [0.25, 0.90]))),
            )

        # 2. Initialize Territories
        self.territories = {}
        for tname, tcfg in self.graph.territories.items():
            owner = tcfg["owner_init"]
            b0 = self.graph.node_by_id[tcfg["buff_nodes"][0]].idx
            b1 = self.graph.node_by_id[tcfg["buff_nodes"][1]].idx
            self.territories[tname] = TerritoryState(
                name=tname,
                home_team=owner,
                controller=owner,
                status="full_control",
                buff_node_indices=(b0, b1),
            )

        # 3. Initialize 4v4 Ground Robots with chassis configs, archetypes & DR
        self.robots = {}
        dr = self.rules["domain_randomization"]
        tier_dps_bias = {"weak": 0.84, "medium": 1.00, "strong": 1.18}
        tier_spd_bias = {"weak": 0.93, "medium": 1.00, "strong": 1.07}

        for team in ("red", "blue"):
            tier = self.scenario.red_skill_tier if team == "red" else self.scenario.blue_skill_tier
            inf_cfgs = self.scenario.red_infantry_configs if team == "red" else self.scenario.blue_infantry_configs
            sentry_cfg = self.scenario.red_sentry_config if team == "red" else self.scenario.blue_sentry_config

            slot_specs = [
                ("heavy", "heavy", "standard", "OWN_BASE"),
                ("infantry_1", "infantry", inf_cfgs[0], "OWN_SUPPLY"),
                ("infantry_2", "infantry", inf_cfgs[1], "OWN_BASE"),
                ("sentry", "sentry", sentry_cfg, "OWN_BASE"),
            ]
            for slot, rclass, ccfg_name, spawn_anchor in slot_specs:
                rc = self.rules["robot_classes"][rclass]
                cc = self.rules["chassis_configs"][ccfg_name]
                spawn_idx = self.graph.resolve_anchor(team, spawn_anchor)
                node = self.graph.nodes[spawn_idx]

                spd_jitter = float(self.rng.uniform(*dr["speed_scale"])) * tier_spd_bias[tier]
                dps_jitter = float(self.rng.uniform(*dr["dps_scale"])) * tier_dps_bias[tier]
                asm_scale = float(self.rng.uniform(*dr["assembly_time_scale"]))

                arch = str(self.rng.choice(ARCHETYPES))
                retreat_hp = (
                    float(self.rng.uniform(0.14, 0.25))
                    if arch == "berserker"
                    else float(self.rng.uniform(0.32, 0.52))
                    if arch == "camper"
                    else float(self.rng.uniform(0.22, 0.42))
                )

                max_hp = float(rc["max_hp"]) * float(cc["hp_mult"])
                finite_ammo = bool(rc.get("finite_match_ammo", False))
                if rclass == "sentry":
                    if self.scenario.fixed_sentry_ammo is not None:
                        ammo_cap = float(self.scenario.fixed_sentry_ammo)
                    else:
                        alo, ahi = rc.get("ammo_budget_range", [350.0, 650.0])
                        ammo_cap = float(self.rng.uniform(float(alo), float(ahi)))
                    init_ammo = ammo_cap
                else:
                    ammo_cap = float(rc["ammo_max"])
                    init_ammo = float(rc.get("initial_ammo", 0.0))

                rid = f"{team}_{slot}"
                self.robots[rid] = RobotState(
                    robot_id=rid,
                    team=team,
                    slot=slot,
                    robot_class=rclass,
                    chassis_config=ccfg_name,
                    capabilities=frozenset(cc["capabilities"]),
                    x=node.x,
                    y=node.y,
                    z=node.z,
                    current_node_idx=spawn_idx,
                    target_node_idx=spawn_idx,
                    max_hp=max_hp,
                    hp=max_hp,
                    ammo_max=ammo_cap,
                    ammo=init_ammo,
                    finite_match_ammo=finite_ammo,
                    speed_mps=float(rc["speed_mps"]) * float(cc["speed_mult"]) * spd_jitter,
                    dps_robot=float(rc["dps_robot"]) * dps_jitter,
                    dps_structure=float(rc["dps_structure"]) * dps_jitter,
                    ammo_per_s=float(rc["ammo_per_s"]),
                    attack_range_m=float(rc["attack_range_m"]),
                    vision_range_m=float(rc["vision_range_m"]),
                    assembly_remaining_s=float(rc["assembly_time_s"]) * asm_scale,
                    archetype=arch,
                    retreat_hp_frac=retreat_hp,
                    retreat_ammo_frac=float(self.rng.uniform(0.08, 0.22)),
                    aggression_bias=float(self.rng.uniform(0.20, 0.90)),
                )

        # 4. Initialize Team Directors (Curated + 45% Procedural Random Plays)
        self.directors = {}
        for team in ("red", "blue"):
            tier = self.scenario.red_skill_tier if team == "red" else self.scenario.blue_skill_tier
            init_play = self.scenario.red_initial_play if team == "red" else self.scenario.blue_initial_play
            director = TeamDirector(
                team, self.graph, self.playbooks_cfg, self.rng, skill_tier=tier, procedural_prob=0.45
            )
            play_name = director.reset(init_play)
            self.teams[team].active_play = play_name
            self.directors[team] = director

        # 5. Mid/End-game snapshot state injection
        if self.scenario.start_mode == "midgame_snapshot":
            self._inject_midgame_snapshot()

        # 6. Schedule remaining Dart Salvo windows
        self._schedule_darts()

        # 7. Initialize Fog-of-War beliefs for Sentry agent
        self.enemy_beliefs = {}
        own_base_node = self.graph.nodes[self.graph.resolve_anchor(self.agent_team, "OWN_BASE")]
        for rid, r in self.robots.items():
            if r.team == self.enemy_team:
                enemy_base = self.graph.nodes[self.graph.resolve_anchor(self.enemy_team, "OWN_BASE")]
                d_base = math.hypot(enemy_base.x - own_base_node.x, enemy_base.y - own_base_node.y)
                self.enemy_beliefs[rid] = EnemyBelief(
                    robot_id=rid,
                    slot=r.slot,
                    chassis_config=r.chassis_config,
                    visible_now=False,
                    est_x=enemy_base.x,
                    est_y=enemy_base.y,
                    prev_est_x=enemy_base.x,
                    prev_est_y=enemy_base.y,
                    dist_to_own_base=d_base,
                    base_closing_speed=0.0,
                    last_sighting_t=self.t - 15.0,
                    est_hp_frac=1.0,
                    est_alive=True,
                    age_s=15.0,
                    confidence=0.0,
                )
        self._update_sentry_beliefs(0.0)

        if self.record_replay:
            self._record_snapshot()

    def set_match_time(self, t_s: float) -> None:
        """Safely jump match clock (for scenario setups/probes) without triggering backlog gold dumps."""
        self.t = float(t_s)
        interval = float(self.rules.get("economy", {}).get("periodic_interval_s", 60.0))
        idx = int(self.t // max(1.0, interval))
        for ts in self.teams.values():
            ts.next_gold_grant_idx = idx

    def _inject_midgame_snapshot(self) -> None:
        elapsed = self.t
        prog = elapsed / self.duration_s
        tc_incomes = [float(x) for x in self.rules["tech_core"].get("level_income_per_10s", [5.0, 10.0, 15.0, 50.0])]

        for team in ("red", "blue"):
            ts = self.teams[team]
            ts.control_degree = float(max(0.0, elapsed * self.rng.uniform(0.35, 1.15)))
            if self.rng.random() < min(0.75, prog * 0.9):
                ts.outpost_alive = False
                ts.outpost_hp = 0.0
                ts.outpost_ever_destroyed = True
                base_loss = float(self.rng.uniform(0.0, 3600.0 * prog))
                ts.base_hp = max(350.0, ts.base_max_hp - base_loss)
                ts.base_armor_open = ts.base_hp <= float(self.rules["structures"]["base_armor_open_hp"])
                ts.base_hp_loss_milestone = ts.base_hp
            else:
                ts.outpost_hp = float(self.rng.uniform(250.0, ts.outpost_max_hp))

            ts.tech_core_level = int(self.rng.integers(0, min(ts.tech_core_cap_level + 1, int(prog * 4) + 2)))
            ts.tech_core_income_per_10s = float(sum(tc_incomes[: ts.tech_core_level]))
            ts.tech_core_cooldown_s = float(self.rng.uniform(0.0, 25.0))
            ts.radar_next_trigger_s = self.t + float(self.rng.uniform(15.0, 60.0))
            # Realistic midgame gold balance (covers broke, tight, and rich economy states)
            ts.gold = float(self.rng.uniform(35.0, 520.0))
            ts.gold_earned_total = max(250.0, ts.gold + elapsed * 1.4)
            interval = float(self.rules.get("economy", {}).get("periodic_interval_s", 60.0))
            ts.next_gold_grant_idx = int(elapsed // interval)

        for terr in self.territories.values():
            if self.rng.random() < 0.35:
                opp = "blue" if terr.home_team == "red" else "red"
                terr.controller = opp
                terr.status = "temp_control"

        for r in self.robots.values():
            r.assembly_remaining_s = 0.0
            if r.robot_class == "sentry":
                r.stance_attack_used_s = float(self.rng.uniform(0.0, min(210.0, elapsed * 0.65)))
                r.stance_defense_used_s = float(self.rng.uniform(0.0, min(210.0, elapsed * 0.45)))
            # Give agent Sentry higher dead-snapshot coverage (28%) across rich/poor & 4x/1x respawn
            # so 0x0120 buyback rationality gets rich, balanced gradient signal!
            dead_p = 0.28 if r.robot_id == f"{self.agent_team}_sentry" else 0.18
            if self.rng.random() < dead_p:
                r.alive = False
                r.hp = 0.0
                r.respawn_timer_s = float(self.rng.uniform(8.0, 38.0))
                if self.rng.random() < 0.45:
                    # Near OWN_SUPPLY (4x accelerated free respawn -> usually better to HOLD gold!)
                    n_idx = self.graph.resolve_anchor(r.team, "OWN_SUPPLY")
                else:
                    n_idx = int(self.rng.integers(0, self.graph.num_nodes))
                r.current_node_idx = n_idx
                r.target_node_idx = n_idx
                r.x, r.y, r.z = (
                    self.graph.nodes[n_idx].x,
                    self.graph.nodes[n_idx].y,
                    self.graph.nodes[n_idx].z,
                )
            else:
                node_idx = int(self.rng.integers(0, self.graph.num_nodes))
                node = self.graph.nodes[node_idx]
                r.current_node_idx = node_idx
                r.target_node_idx = node_idx
                r.x, r.y, r.z = node.x, node.y, node.z
                r.hp = r.max_hp * float(self.rng.uniform(0.28, 1.0))
                r.ammo = r.ammo_max * float(self.rng.uniform(0.15, 1.0))

    def _schedule_darts(self) -> None:
        """Schedule at most 4 darts TOTAL per team for the entire match (1x4 or 2x2 windows)."""
        self._dart_queue = []
        d_cfg = self.rules["darts"]
        if not d_cfg["enabled"]:
            return
        total_darts = int(d_cfg.get("total_darts_per_match", 4))
        w_lo, w_hi = [float(x) for x in d_cfg.get("window_range_s", [65.0, 340.0])]
        salvo_int = float(d_cfg["salvo_interval_s"])

        for team in ("red", "blue"):
            if self.scenario.start_mode == "midgame_snapshot":
                # Some darts may already have been fired earlier in the match
                used_est = int(round(total_darts * (self.t / self.duration_s) * self.rng.uniform(0.3, 1.1)))
                rem = max(0, total_darts - used_est)
            else:
                rem = total_darts
            self.teams[team].darts_remaining = rem
            if rem <= 0:
                continue

            lo = max(w_lo, self.t + 8.0)
            hi = min(w_hi, self.duration_s - 15.0)
            if lo >= hi:
                continue

            # Randomly fire either in 1 full burst or split across 2 windows (e.g. 2 + 2)
            if rem >= 2 and self.rng.random() < 0.55 and (hi - lo) > 70.0:
                first_n = rem // 2
                second_n = rem - first_n
                t1 = float(self.rng.uniform(lo, min(hi - 50.0, lo + (hi - lo) * 0.45)))
                t2 = float(self.rng.uniform(t1 + 45.0, hi))
                for k in range(first_n):
                    self._dart_queue.append((t1 + k * salvo_int, team))
                for k in range(second_n):
                    self._dart_queue.append((t2 + k * salvo_int, team))
            else:
                t1 = float(self.rng.uniform(lo, hi))
                for k in range(rem):
                    self._dart_queue.append((t1 + k * salvo_int, team))
        self._dart_queue.sort(key=lambda x: x[0])

    def current_rune_window(self) -> Optional[Tuple[str, int]]:
        em = self.rules["energy_mechanism"]
        if not em["enabled"]:
            return None
        for rtype in ("small", "large"):
            key = f"{rtype}_rune"
            for idx, (t0, t1) in enumerate(em[key]["windows_s"]):
                if float(t0) <= self.t <= float(t1):
                    return rtype, idx
        return None

    def is_rune_unclaimed_for(self, team: str) -> bool:
        rw = self.current_rune_window()
        if rw is None:
            return False
        return (team, rw[0], rw[1]) not in self._rune_claimed_windows

    def is_out_of_combat(self, r: RobotState) -> bool:
        """Official RMUC: alive and >= 6 consecutive seconds without firing OR taking damage."""
        delay = float(self.rules["supply_and_respawn"].get("out_of_combat_delay_s", 6.0))
        return r.alive and r.time_since_combat_s >= delay

    def is_fortress_active(self, team: str) -> bool:
        """Official RMUC: fortress buff point activates ONLY after own outpost is destroyed the first time."""
        return self.teams[team].outpost_ever_destroyed

    def is_at_own_active_fortress(self, r: RobotState) -> bool:
        if not r.alive or r.weakened or r.robot_class not in ("infantry", "sentry"):
            return False
        if not self.is_fortress_active(r.team):
            return False
        bnode = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_BASE")]
        rad = float(self.rules["structures"].get("fortress_breach_radius_m", 2.0))
        return math.hypot(r.x - bnode.x, r.y - bnode.y) <= rad

    def is_at_active_friendly_outpost_buff(self, r: RobotState) -> bool:
        if not r.alive or r.weakened:
            return False
        rad = float(self.rules["supply_and_respawn"]["supply_radius_m"])
        for site_team in ("red", "blue"):
            sts = self.teams[site_team]
            if sts.outpost_alive and sts.outpost_owner == r.team and sts.outpost_buff_disabled_timer_s <= 0.0:
                onode = self.graph.nodes[self.graph.resolve_anchor(site_team, "OWN_OUTPOST")]
                if math.hypot(r.x - onode.x, r.y - onode.y) <= rad:
                    return True
        return False

    def is_respawn_accelerated(self, r: RobotState) -> bool:
        """Official RMUC: 4x respawn progress at OWN_SUPPLY or when own base HP < 2000."""
        ts = self.teams[r.team]
        if ts.base_hp < float(self.rules["structures"]["base_armor_open_hp"]):
            return True
        own_supply = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_SUPPLY")]
        rad = float(self.rules["supply_and_respawn"]["supply_radius_m"])
        return math.hypot(r.x - own_supply.x, r.y - own_supply.y) <= rad

    def apply_sentry_stance(self, r: RobotState, desired_stance: str) -> bool:
        """Official RMUC Sentry stance switch: free (user confirmed), enforced 5s cooldown."""
        if r.robot_class != "sentry" or not r.alive or r.weakened:
            return False
        if desired_stance not in self.rules["sentry_stances"] or desired_stance == r.stance:
            return False
        if r.stance_switch_cd_s > 0.0:
            return False
        sr = self.rules.get("sentry_stance_rules", {})
        r.stance = desired_stance
        r.stance_switch_cd_s = float(sr.get("switch_cooldown_s", 5.0))
        return True

    def _sentry_stance_stats(self, r: RobotState) -> Tuple[float, float, float, float]:
        """Return (speed_mult, dps_mult, defense_bonus, vuln_mult) accounting for 180s cumulative decay."""
        st_cfg = self.rules["sentry_stances"][r.stance]
        thresh = float(self.rules.get("sentry_stance_rules", {}).get("decay_threshold_s", 180.0))
        decayed = (
            (r.stance == "attack" and r.stance_attack_used_s > thresh)
            or (r.stance == "defense" and r.stance_defense_used_s > thresh)
        )
        spd = float(st_cfg["speed_mult"])
        dps = float(st_cfg["dps_mult_decayed"] if decayed else st_cfg["dps_mult"])
        def_b = float(st_cfg["defense_bonus_decayed"] if decayed else st_cfg["defense_bonus"])
        vuln = float(st_cfg.get("vuln_mult", 1.0))
        return spd, dps, def_b, vuln

    def buyback_cost_for(self, r: RobotState) -> float:
        ec = self.rules.get("economy", {})
        return (
            float(ec.get("buyback_base_cost", 100.0))
            + float(ec.get("buyback_time_cost_rate", 0.35)) * self.t
            + float(ec.get("buyback_count_cost_step", 60.0)) * r.buyback_count
        )

    def can_buyback(self, r: RobotState) -> bool:
        ec = self.rules.get("economy", {})
        if not ec.get("enabled", True):
            return False
        if r.alive:
            return False
        return self.teams[r.team].gold >= self.buyback_cost_for(r)

    def can_remote_heal(self, r: RobotState) -> bool:
        """Official RMUC: Remote heal requires Out-of-Combat (6s), no pending heal, cooldown ready, gold >= 150."""
        ec = self.rules.get("economy", {})
        if not ec.get("enabled", True):
            return False
        if not r.alive or r.weakened or not self.is_out_of_combat(r):
            return False
        if r.remote_heal_pending_s > 0.0:
            return False
        if r.hp / r.max_hp >= 0.78:
            return False
        if r.remote_heal_cooldown_s > 0.0 or r.remote_heal_uses >= int(ec.get("remote_heal_max_uses", 3)):
            return False
        return self.teams[r.team].gold >= float(ec.get("remote_heal_cost", 150.0))

    def execute_buyback(self, r: RobotState) -> bool:
        """Official 0x0120 Buyback: 100% HP in-place, NO Weakened, 3s invuln, 4s double power."""
        if not self.can_buyback(r):
            return False
        ec = self.rules["economy"]
        cost = self.buyback_cost_for(r)
        ts = self.teams[r.team]
        ts.gold -= cost
        ts.gold_spent_buyback += cost

        r.alive = True
        r.weakened = False
        r.hp = r.max_hp
        r.respawn_timer_s = 0.0
        r.invuln_timer_s = float(ec.get("buyback_invuln_s", 3.0))
        r.weakened_invuln_elapsed_s = 0.0
        r.buyback_speed_boost_timer_s = float(ec.get("buyback_speed_boost_s", 4.0))
        r.buyback_count += 1
        r.edge_u_idx = None
        r.edge_v_idx = None
        r.is_moving = False
        nearest_idx = self.graph.nearest_node_idx(r.x, r.y)
        r.current_node_idx = nearest_idx
        r.target_node_idx = nearest_idx

        if r.robot_id == f"{self.agent_team}_sentry":
            self.step_stats["sentry_buyback"] += 1.0
        self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 花费 {cost:.0f} 金币立即买活 (满血无虚弱)!")
        return True

    def execute_remote_heal(self, r: RobotState) -> bool:
        """Official 0x0120 Remote Heal: deducts gold now, heals after 6s delay if unbroken by damage/death."""
        if not self.can_remote_heal(r):
            return False
        ec = self.rules["economy"]
        cost = float(ec.get("remote_heal_cost", 150.0))
        ts = self.teams[r.team]
        ts.gold -= cost
        ts.gold_spent_remote_heal += cost

        r.remote_heal_pending_s = float(ec.get("remote_heal_delay_s", 6.0))
        r.remote_heal_cooldown_s = float(ec.get("remote_heal_cooldown_s", 35.0))
        r.remote_heal_uses += 1
        if r.robot_id == f"{self.agent_team}_sentry":
            self.step_stats["sentry_remote_heal"] += 1.0
        self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 花费 {cost:.0f} 金币发起远程回血 ({r.remote_heal_pending_s:.0f}s延迟)!")
        return True

    def step(
        self,
        sentry_target_node_idx: Optional[int] = None,
        sentry_stance: str = "mobile",
        sentry_fire_intent: str = "combat",
        sentry_econ_cmd: int = 0,
        use_director_for_agent_sentry: bool = False,
    ) -> Tuple[bool, Dict[str, float]]:
        """Advance simulation by one decision step (decision_dt_s)."""
        if self.done:
            return True, {}

        self.step_events = []
        self.active_combat_lines = []
        self.step_stats = {
            "sentry_dmg_dealt": 0.0,
            "sentry_dmg_taken": 0.0,
            "sentry_kills": 0.0,
            "sentry_died": 0.0,
            "sentry_cured_weakened": 0.0,
            "sentry_buyback": 0.0,
            "sentry_remote_heal": 0.0,
            "sentry_base_intercept_dmg": 0.0,
            "sentry_base_intercept_kill": 0.0,
            "sentry_disrupt_event": 0.0,
            "sentry_outpost_dmg": 0.0,
            "sentry_outpost_destroyed": 0.0,
            "sentry_rune_small": 0.0,
            "sentry_rune_large": 0.0,
            "sentry_fortress_breach": 0.0,
            "control_delta_diff": 0.0,
            "own_base_dmg": 0.0,
            "enemy_base_dmg": 0.0,
            "territory_flipped_for_us": 0.0,
            "territory_flipped_against_us": 0.0,
            "switched_target": 0.0,
            "special_edge_used": 0.0,
        }

        agent_sentry = self.robots[f"{self.agent_team}_sentry"]
        if not use_director_for_agent_sentry:
            if sentry_econ_cmd == 1:
                self.execute_buyback(agent_sentry)
            elif sentry_econ_cmd == 2:
                self.execute_remote_heal(agent_sentry)
            if sentry_target_node_idx is not None:
                if agent_sentry.target_node_idx != sentry_target_node_idx:
                    self.step_stats["switched_target"] = 1.0
                agent_sentry.target_node_idx = int(sentry_target_node_idx)
                self.apply_sentry_stance(agent_sentry, sentry_stance)
                if sentry_fire_intent in ("combat", "siege", "interact"):
                    agent_sentry.fire_intent = sentry_fire_intent

        prev_ctrl_diff = (
            self.teams[self.agent_team].control_degree - self.teams[self.enemy_team].control_degree
        )

        rw_info = self.current_rune_window()
        rw_type = rw_info[0] if rw_info else None

        for team in ("red", "blue"):
            opp = "blue" if team == "red" else "red"
            own_base_node = self.graph.nodes[self.graph.resolve_anchor(team, "OWN_BASE")]
            under_threat = any(
                r.alive and r.team == opp and math.hypot(r.x - own_base_node.x, r.y - own_base_node.y) < 7.5
                for r in self.robots.values()
            )
            self.directors[team].update_play(
                self.decision_dt,
                self.t,
                self.duration_s,
                self.teams[team],
                self.teams[opp],
                self.robots,
                rw_type,
                under_threat,
            )
            skip = {"sentry"} if (team == self.agent_team and not use_director_for_agent_sentry) else set()
            bot_actions = self.directors[team].decide_actions(
                self.decision_dt,
                self.teams[team],
                self.teams[opp],
                self.robots,
                self.territories,
                rw_type,
                self.is_rune_unclaimed_for(team),
                skip_slots=skip,
            )
            for rid, (tgt, stance, intent) in bot_actions.items():
                self.robots[rid].target_node_idx = tgt
                if self.robots[rid].robot_class == "sentry":
                    self.apply_sentry_stance(self.robots[rid], stance)
                else:
                    self.robots[rid].stance = stance
                self.robots[rid].fire_intent = intent

        n_sub = max(1, int(round(self.decision_dt / self.sim_dt)))
        dt = self.decision_dt / n_sub
        for _ in range(n_sub):
            if self.done:
                break
            self._substep(dt)

        new_ctrl_diff = (
            self.teams[self.agent_team].control_degree - self.teams[self.enemy_team].control_degree
        )
        self.step_stats["control_delta_diff"] = new_ctrl_diff - prev_ctrl_diff

        self._update_sentry_beliefs(self.decision_dt)

        if self.record_replay:
            self._record_snapshot()

        return self.done, dict(self.step_stats)

    def _substep(self, dt: float) -> None:
        self.t += dt

        for team in ("red", "blue"):
            ts = self.teams[team]
            if ts.rune_buff_timer_s > 0.0:
                ts.rune_buff_timer_s = max(0.0, ts.rune_buff_timer_s - dt)
                if ts.rune_buff_timer_s <= 0.0:
                    ts.rune_active_type = None
                    ts.rune_atk_mult = 1.0
                    ts.rune_def_mult = 1.0
            if ts.radar_double_vuln_timer_s > 0.0:
                ts.radar_double_vuln_timer_s = max(0.0, ts.radar_double_vuln_timer_s - dt)
            if ts.outpost_buff_disabled_timer_s > 0.0:
                ts.outpost_buff_disabled_timer_s = max(0.0, ts.outpost_buff_disabled_timer_s - dt)
            if ts.base_force_open_timer_s > 0.0:
                ts.base_force_open_timer_s = max(0.0, ts.base_force_open_timer_s - dt)
            if ts.tech_core_cooldown_s > 0.0:
                ts.tech_core_cooldown_s = max(0.0, ts.tech_core_cooldown_s - dt)

        self._tick_economy(dt)
        self._tick_radar_double_vuln()
        self._tick_darts()

        for r in self.robots.values():
            self._tick_robot_lifecycle_and_move(r, dt)

        self._tick_fortress_breach(dt)
        self._tick_combat(dt)
        self._tick_territories_and_outpost_rebuild(dt)

        for team in ("red", "blue"):
            opp = "blue" if team == "red" else "red"
            self.teams[team].max_control_deficit = max(
                self.teams[team].max_control_deficit,
                self.teams[opp].control_degree - self.teams[team].control_degree,
            )
            self.teams[team].max_base_hp_deficit = max(
                self.teams[team].max_base_hp_deficit,
                self.teams[opp].base_hp - self.teams[team].base_hp,
            )

        self._check_termination()

    def _tick_economy(self, dt: float) -> None:
        """Official RMUC periodic base gold + Tech Core /10s natural income + prudent bot buyback."""
        ec = self.rules.get("economy", {})
        if not ec.get("enabled", True):
            return
        interval = float(ec.get("periodic_interval_s", 60.0))
        grants = [float(x) for x in ec.get("periodic_grants", [50.0, 50.0, 50.0, 50.0, 50.0, 150.0])]
        tc = self.rules.get("tech_core", {})
        tc_interval = float(tc.get("income_interval_s", 10.0))
        lv4_pen = float(tc.get("lv4_fail_penalty_per_10s", 25.0))

        for team in ("red", "blue"):
            ts = self.teams[team]
            while ts.next_gold_grant_idx < len(grants) and self.t >= (ts.next_gold_grant_idx + 1) * interval:
                amt = grants[ts.next_gold_grant_idx]
                ts.gold += amt
                ts.gold_earned_total += amt
                ts.next_gold_grant_idx += 1

            # Official Tech Core permanent natural gold income every 10s
            if ts.tech_core_lv4_penalty_timer_s > 0.0:
                ts.tech_core_lv4_penalty_timer_s = max(0.0, ts.tech_core_lv4_penalty_timer_s - dt)
            if ts.tech_core_income_per_10s > 0.0 or ts.tech_core_lv4_penalty_timer_s > 0.0:
                ts.tech_core_income_timer_s += dt
                while ts.tech_core_income_timer_s >= tc_interval:
                    ts.tech_core_income_timer_s -= tc_interval
                    net = ts.tech_core_income_per_10s - (lv4_pen if ts.tech_core_lv4_penalty_timer_s > 0.0 else 0.0)
                    if net > 0.0:
                        ts.gold += net
                        ts.gold_earned_total += net

        # Prudent non-RL bot buyback: skip if 4x accelerated free respawn applies, protect infantry 17mm reserve!
        for r in self.robots.values():
            if r.robot_id == f"{self.agent_team}_sentry":
                continue
            if not r.alive and self.can_buyback(r) and not self.is_respawn_accelerated(r):
                ts = self.teams[r.team]
                cost = self.buyback_cost_for(r)
                if (ts.gold >= cost + 160.0 and r.respawn_timer_s >= 16.0 and r.buyback_count < 2) or (
                    self.t >= 355.0 and ts.gold >= cost + 50.0 and r.respawn_timer_s >= 12.0
                ):
                    if self.rng.random() < 0.06:
                        self.execute_buyback(r)

    def _tick_fortress_breach(self, dt: float) -> None:
        """Enemy presence in a team's fortress/base forces its base armor open for 25s!"""
        st = self.rules["structures"]
        rad = float(st.get("fortress_breach_radius_m", 2.0))
        req_s = float(st.get("fortress_breach_time_s", 4.0))
        dur_s = float(st.get("fortress_breach_duration_s", 25.0))

        for team in ("red", "blue"):
            opp = "blue" if team == "red" else "red"
            ts = self.teams[team]
            bnode = self.graph.nodes[self.graph.resolve_anchor(team, "OWN_BASE")]

            defenders = [
                r for r in self.robots.values()
                if r.alive and not r.weakened and r.team == team and math.hypot(r.x - bnode.x, r.y - bnode.y) <= rad
            ]
            breachers = [
                r for r in self.robots.values()
                if r.alive and not r.weakened and r.team == opp and math.hypot(r.x - bnode.x, r.y - bnode.y) <= rad
            ]

            if breachers and not defenders:
                ts.fortress_breach_progress_s += dt
                if ts.fortress_breach_progress_s >= req_s:
                    ts.fortress_breach_progress_s = 0.0
                    ts.base_force_open_timer_s = max(ts.base_force_open_timer_s, dur_s)
                    for b in breachers:
                        b.fortress_breaches += 1
                        if b.robot_id == f"{self.agent_team}_sentry":
                            self.step_stats["sentry_fortress_breach"] += 1.0
                    self.step_events.append(
                        f"[{self.t:.0f}s] {opp.upper()} 占领 {team.upper()} 堡垒，强制展开基地护甲 ({dur_s:.0f}s)!"
                    )
            elif not breachers:
                ts.fortress_breach_progress_s = max(0.0, ts.fortress_breach_progress_s - 0.75 * dt)

    def _tick_radar_double_vuln(self) -> None:
        for team in ("red", "blue"):
            ts = self.teams[team]
            opp = "blue" if team == "red" else "red"
            if ts.radar_double_vuln_charges <= 0 or ts.radar_double_vuln_timer_s > 0.0:
                continue
            if self.t < ts.radar_next_trigger_s:
                continue
            opp_spawn = self.graph.resolve_anchor(opp, "OWN_SUPPLY")
            exposed = sum(
                1 for r in self.robots.values() if r.team == opp and r.alive and r.current_node_idx != opp_spawn
            )
            if exposed >= 2:
                prof = self.rules["radar_profiles"][ts.radar_profile]
                dur = float(prof["double_vuln_duration_s"])
                if dur > 0.0:
                    ts.radar_double_vuln_charges -= 1
                    ts.radar_double_vuln_timer_s = dur
                    ts.radar_next_trigger_s = self.t + dur + float(self.rng.uniform(45.0, 85.0))
                    self.step_events.append(f"[{self.t:.0f}s] {team.upper()} 雷达触发双倍易伤 ({dur:.0f}s)")

    def _tick_darts(self) -> None:
        d_cfg = self.rules["darts"]
        while self._dart_queue and self._dart_queue[0][0] <= self.t:
            _, firing_team = self._dart_queue.pop(0)
            target_team = "blue" if firing_team == "red" else "red"
            fts = self.teams[firing_team]
            tts = self.teams[target_team]
            if fts.darts_remaining <= 0:
                continue
            fts.darts_remaining -= 1

            if self.rng.random() >= fts.dart_hit_prob:
                continue

            fts.dart_hits_landed += 1
            hit_outpost = tts.outpost_alive and tts.outpost_owner == target_team and (self.rng.random() < 0.60)
            src_node = self.graph.nodes[self.graph.resolve_anchor(firing_team, "OWN_BASE")]
            if hit_outpost:
                dmg = float(d_cfg["damage_outpost"])
                tts.outpost_hp = max(0.0, tts.outpost_hp - dmg)
                tts.outpost_buff_disabled_timer_s = float(d_cfg["outpost_buff_disable_s"])
                if tts.outpost_hp <= 0.0:
                    tts.outpost_alive = False
                    tts.outpost_ever_destroyed = True
                    self.step_events.append(f"[{self.t:.0f}s] {firing_team.upper()} 飞镖击毁 {target_team.upper()} 前哨站!")
                else:
                    self.step_events.append(
                        f"[{self.t:.0f}s] {firing_team.upper()} 飞镖命中 {target_team.upper()} 前哨站 (-{dmg:.0f}, 增益失效)"
                    )
                tgt_node = self.graph.nodes[self.graph.resolve_anchor(target_team, "OWN_OUTPOST")]
                self.active_combat_lines.append(
                    ActiveCombatLine(f"{firing_team}_dart", f"{target_team}_outpost", src_node.x, src_node.y, tgt_node.x, tgt_node.y, "dart")
                )
            else:
                dmg = float(d_cfg["damage_base"])
                tts.base_hp = max(0.0, tts.base_hp - dmg)
                tts.base_force_open_timer_s = max(tts.base_force_open_timer_s, float(d_cfg["base_armor_force_open_s"]))
                self._check_base_thresholds(tts)
                if target_team == self.agent_team:
                    self.step_stats["own_base_dmg"] += dmg
                else:
                    self.step_stats["enemy_base_dmg"] += dmg
                self.step_events.append(f"[{self.t:.0f}s] {firing_team.upper()} 飞镖命中 {target_team.upper()} 基地 (-{dmg:.0f} HP)")
                tgt_node = self.graph.nodes[self.graph.resolve_anchor(target_team, "OWN_BASE")]
                self.active_combat_lines.append(
                    ActiveCombatLine(f"{firing_team}_dart", f"{target_team}_base", src_node.x, src_node.y, tgt_node.x, tgt_node.y, "dart")
                )

    def _check_base_thresholds(self, ts: TeamState) -> None:
        st = self.rules["structures"]
        if ts.base_hp <= float(st["base_armor_open_hp"]):
            ts.base_armor_open = True

    def _tick_robot_lifecycle_and_move(self, r: RobotState, dt: float) -> None:
        sr = self.rules["supply_and_respawn"]
        ec = self.rules.get("economy", {})
        ts = self.teams[r.team]

        if r.invuln_timer_s > 0.0:
            r.invuln_timer_s = max(0.0, r.invuln_timer_s - dt)
            r.weakened_invuln_elapsed_s += dt
        if r.buyback_speed_boost_timer_s > 0.0:
            r.buyback_speed_boost_timer_s = max(0.0, r.buyback_speed_boost_timer_s - dt)
        if r.remote_heal_cooldown_s > 0.0:
            r.remote_heal_cooldown_s = max(0.0, r.remote_heal_cooldown_s - dt)
        if r.stance_switch_cd_s > 0.0:
            r.stance_switch_cd_s = max(0.0, r.stance_switch_cd_s - dt)
        if r.crossing_buff_timer_s > 0.0:
            r.crossing_buff_timer_s = max(0.0, r.crossing_buff_timer_s - dt)
            if r.crossing_buff_timer_s <= 0.0:
                r.crossing_def_bonus = 0.0
        if r.tunnel_cooling_timer_s > 0.0:
            r.tunnel_cooling_timer_s = max(0.0, r.tunnel_cooling_timer_s - dt)
        if r.highway_buff_cd_s > 0.0:
            r.highway_buff_cd_s = max(0.0, r.highway_buff_cd_s - dt)
        r.time_since_combat_s += dt

        # Official RMUC 0x0120 pending Remote Heal (6s delay; cancelled if hit/killed)
        if r.alive and r.remote_heal_pending_s > 0.0:
            r.remote_heal_pending_s = max(0.0, r.remote_heal_pending_s - dt)
            if r.remote_heal_pending_s <= 0.0:
                r.hp = min(r.max_hp, r.hp + r.max_hp * float(ec.get("remote_heal_hp_frac", 0.50)))
                self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 远程回血生效 (+50% HP)!")

        if not r.alive:
            accel = float(sr.get("respawn_accel_mult", 4.0)) if self.is_respawn_accelerated(r) else 1.0
            r.respawn_timer_s -= dt * accel
            if r.respawn_timer_s <= 0.0:
                r.alive = True
                r.invuln_timer_s = float(sr.get("respawn_invuln_s", 30.0))
                r.weakened_invuln_elapsed_s = 0.0
                r.edge_u_idx = None
                r.edge_v_idx = None
                r.is_moving = False
                if sr.get("respawn_in_place", True):
                    # Official RMUC: revive IN PLACE at 10% HP in Weakened state (30s invuln, cure at OWN_SUPPLY)
                    r.hp = r.max_hp * float(sr.get("respawn_hp_frac", 0.10))
                    r.weakened = True
                    nearest_idx = self.graph.nearest_node_idx(r.x, r.y)
                    r.current_node_idx = nearest_idx
                    r.target_node_idx = nearest_idx
                else:
                    r.hp = r.max_hp
                    r.weakened = False
                    spawn_idx = self.graph.resolve_anchor(r.team, "OWN_SUPPLY")
                    node = self.graph.nodes[spawn_idx]
                    r.current_node_idx = spawn_idx
                    r.target_node_idx = spawn_idx
                    r.x, r.y, r.z = node.x, node.y, node.z
            return

        # Official RMUC cumulative stance duration tracking (decays after 180s)
        if not r.weakened and r.robot_class == "sentry":
            if r.stance == "attack":
                r.stance_attack_used_s += dt
            elif r.stance == "defense":
                r.stance_defense_used_s += dt

        eff_speed = r.speed_mps
        if r.weakened:
            eff_speed *= float(sr.get("weakened_speed_mult", 0.72))
        elif r.robot_class == "sentry":
            s_spd, _, _, _ = self._sentry_stance_stats(r)
            eff_speed *= s_spd
        if r.buyback_speed_boost_timer_s > 0.0:
            eff_speed *= float(ec.get("buyback_speed_boost_mult", 1.35))
        if r.crossing_buff_timer_s > 0.0:
            eff_speed *= 1.0 + float(self.rules["terrain_buffs"]["crossing_speed_bonus"])

        own_base_idx = self.graph.resolve_anchor(r.team, "OWN_BASE")
        own_assembly_idx = self.graph.resolve_anchor(r.team, "OWN_ASSEMBLY")
        if r.robot_class == "heavy" and r.assembly_remaining_s > 0.0 and r.current_node_idx == own_base_idx and not r.is_moving:
            r.assembly_remaining_s = max(0.0, r.assembly_remaining_s - dt)
            if r.assembly_remaining_s <= 0.0:
                self.step_events.append(f"[{self.t:.0f}s] {r.team.upper()} 重装完成 42mm 发射机构装配")
        else:
            if r.edge_v_idx is None:
                if r.current_node_idx != r.target_node_idx:
                    edge = self.graph.next_edge(r.current_node_idx, r.target_node_idx, r.capabilities)
                    if edge is not None:
                        r.edge_u_idx = edge.u_idx
                        r.edge_v_idx = edge.v_idx
                        r.edge_type = edge.edge_type
                        r.edge_progress = 0.0
                        r.edge_grants_buff = edge.grants_crossing_buff
                        r.edge_crossing_buff_type = edge.crossing_buff_type
                        r.edge_travel_time_s = max(
                            0.2,
                            edge.distance_m / max(0.3, eff_speed * edge.speed_factor) + edge.penalty_s,
                        )
                        r.is_moving = True
                        r.rune_attempt_progress_s = 0.0
            if r.edge_v_idx is not None:
                r.edge_progress += dt / max(0.15, r.edge_travel_time_s)
                u_node = self.graph.nodes[r.edge_u_idx]
                v_node = self.graph.nodes[r.edge_v_idx]
                if r.edge_progress >= 1.0:
                    r.current_node_idx = r.edge_v_idx
                    r.x, r.y, r.z = v_node.x, v_node.y, v_node.z
                    if r.edge_grants_buff:
                        tb = self.rules["terrain_buffs"]
                        ctype = r.edge_crossing_buff_type
                        if ctype == "tunnel":
                            # RMUC 2027 Tunnel Crossing Buff: 50% defense (10s) + 1.5x cooling (120s)!
                            r.crossing_def_bonus = max(r.crossing_def_bonus, float(tb.get("tunnel_def_bonus", 0.50)))
                            r.crossing_buff_timer_s = max(r.crossing_buff_timer_s, float(tb.get("tunnel_def_duration_s", 10.0)))
                            r.tunnel_cooling_timer_s = float(tb.get("tunnel_cooling_duration_s", 120.0))
                        elif ctype == "vault_tunnel":
                            # RMUC 2027 Vault-Tunnel Crossing Buff: 50% defense (10s)
                            r.crossing_def_bonus = max(r.crossing_def_bonus, float(tb.get("vault_tunnel_def_bonus", 0.50)))
                            r.crossing_buff_timer_s = max(r.crossing_buff_timer_s, float(tb.get("vault_tunnel_duration_s", 10.0)))
                        elif ctype == "highland":
                            # Official Highland Crossing Buff (low->high): 25% defense (30s)
                            r.crossing_def_bonus = max(r.crossing_def_bonus, float(tb.get("highland_cross_def_bonus", 0.25)))
                            r.crossing_buff_timer_s = max(r.crossing_buff_timer_s, float(tb.get("highland_cross_duration_s", 30.0)))
                        elif ctype == "highway":
                            # Official Highway Crossing Buff: 25% defense (5s) with 15s anti-farm CD
                            if r.highway_buff_cd_s <= 0.0:
                                r.crossing_def_bonus = max(r.crossing_def_bonus, float(tb.get("highway_cross_def_bonus", 0.25)))
                                r.crossing_buff_timer_s = max(r.crossing_buff_timer_s, float(tb.get("highway_cross_duration_s", 5.0)))
                                r.highway_buff_cd_s = float(tb.get("highway_cross_cooldown_s", 15.0))
                        else:
                            r.crossing_def_bonus = max(r.crossing_def_bonus, float(tb["crossing_def_bonus"]))
                            r.crossing_buff_timer_s = max(r.crossing_buff_timer_s, float(tb["crossing_buff_duration_s"]))
                        r.special_edges_used += 1
                        if r.robot_id == f"{self.agent_team}_sentry":
                            self.step_stats["special_edge_used"] += 1.0
                    r.edge_u_idx = None
                    r.edge_v_idx = None
                    r.edge_type = "idle"
                    r.edge_crossing_buff_type = "none"
                    r.edge_progress = 0.0
                    r.is_moving = False
                else:
                    p = r.edge_progress
                    r.x = u_node.x + (v_node.x - u_node.x) * p
                    r.y = u_node.y + (v_node.y - u_node.y) * p
                    r.z = u_node.z + (v_node.z - u_node.z) * p

        own_supply_node = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_SUPPLY")]
        at_supply = math.hypot(r.x - own_supply_node.x, r.y - own_supply_node.y) <= float(sr["supply_radius_m"])
        at_outpost_buff = self.is_at_active_friendly_outpost_buff(r)

        def _purchase_ammo_with_team_gold(rate_per_s: float) -> None:
            if r.finite_match_ammo:
                return
            # Realistic operator clip discipline: when team treasury < 260g, buy an ~82-rd tactical clip
            # instead of hoarding full 150-rd hopper and draining gold to 0!
            target_cap = r.ammo_max if ts.gold >= 260.0 else r.ammo_max * 0.55
            if r.ammo >= target_cap - 1e-3:
                return
            want = min(target_cap - r.ammo, rate_per_s * dt)
            if not ec.get("enabled", True):
                r.ammo += want
                return
            unit_cost = float(ec["ammo_42mm_gold_cost"]) if r.robot_class == "heavy" else float(ec["ammo_17mm_gold_cost"])
            affordable = ts.gold / max(0.01, unit_cost)
            bought = min(want, affordable)
            if bought > 0.0:
                r.ammo += bought
                spent = bought * unit_cost
                ts.gold = max(0.0, ts.gold - spent)
                ts.gold_spent_ammo += spent

        if at_supply:
            if r.weakened:
                r.weakened = False
                # Official RMUC: invuln ends when cured AND >= 10s of invuln have elapsed
                min_inv = float(sr.get("respawn_min_invuln_after_cure_s", 10.0))
                r.invuln_timer_s = min(r.invuln_timer_s, max(0.0, min_inv - r.weakened_invuln_elapsed_s))
                if r.robot_id == f"{self.agent_team}_sentry":
                    self.step_stats["sentry_cured_weakened"] += 1.0
                    self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 返回补给区解除虚弱状态")
            # Official RMUC Supply Zone healing: 10%/s always; >=4min (240s) + Out-of-Combat (6s) -> 25%/s!
            if self.t >= float(sr.get("supply_ooc_4min_time_s", 240.0)) and self.is_out_of_combat(r):
                heal_frac = float(sr.get("supply_ooc_4min_heal_frac_per_s", 0.25))
            else:
                heal_frac = float(sr.get("supply_base_heal_frac_per_s", 0.10))
            r.hp = min(r.max_hp, r.hp + r.max_hp * heal_frac * dt)
            _purchase_ammo_with_team_gold(float(sr["ammo_per_s"]))
        elif at_outpost_buff:
            # Official RMUC active own Outpost Buff Point: frontline ammo purchase + modest healing + cooling
            outpost_heal = r.max_hp * float(sr.get("outpost_heal_frac_per_s", 0.03))
            r.hp = min(r.max_hp, r.hp + outpost_heal * dt)
            _purchase_ammo_with_team_gold(float(sr["ammo_per_s"]) * 0.75)
        elif not r.weakened and self.is_out_of_combat(r):
            r.hp = min(r.max_hp, r.hp + float(sr["out_of_combat_heal_per_s"]) * dt)

        # Official RMUC Tech Core Exchange with realistic per-team skill cap, tiered duration & mechanical failure!
        tc = self.rules["tech_core"]
        eff_max_level = min(int(tc["max_level"]), int(ts.tech_core_cap_level))
        can_try_next = (
            ts.tech_core_level < eff_max_level
            and not (ts.tech_core_level == 3 and ts.tech_core_lv4_failed)
        )
        if (
            tc["enabled"]
            and not r.weakened
            and r.robot_class == "heavy"
            and r.assembly_remaining_s <= 0.0
            and can_try_next
            and ts.tech_core_cooldown_s <= 0.0
            and r.current_node_idx == own_assembly_idx
            and not r.is_moving
        ):
            lvl_idx = ts.tech_core_level
            time_table = [float(x) for x in tc.get("exchange_times_by_level_s", [14.0, 24.0, 36.0, 50.0])]
            req_time = time_table[min(lvl_idx, len(time_table) - 1)] * max(0.5, ts.tech_core_speed_scale)
            r.tech_core_progress_s += dt
            if r.tech_core_progress_s >= req_time:
                r.tech_core_progress_s = 0.0
                r.tech_core_dmg_taken_window = 0.0
                fail_table = [float(x) for x in tc.get("level_fail_probs", [0.02, 0.06, 0.14, 0.30])]
                fail_p = fail_table[min(lvl_idx, len(fail_table) - 1)]
                if self.rng.random() < fail_p:
                    if lvl_idx == 3:
                        ts.tech_core_lv4_failed = True
                        ts.tech_core_lv4_penalty_timer_s = float(tc.get("lv4_fail_penalty_duration_s", 60.0))
                        self.step_events.append(f"[{self.t:.0f}s] {r.team.upper()} 重装挑战四级科技核心失败 (-25金币/10s惩罚)!")
                    else:
                        ts.tech_core_cooldown_s = float(tc.get("retry_cooldown_s", 12.0))
                        self.step_events.append(f"[{self.t:.0f}s] {r.team.upper()} 重装装配科技核心 Lv.{lvl_idx+1} 失误重试")
                else:
                    ts.tech_core_level += 1
                    ts.tech_core_cooldown_s = float(tc["cooldown_s"])
                    inc_table = [float(x) for x in tc.get("level_income_per_10s", [5.0, 10.0, 15.0, 50.0])]
                    bon_table = [float(x) for x in tc.get("level_first_bonus_gold", [5.0, 25.0, 15.0, 0.0])]
                    add_inc = inc_table[min(lvl_idx, len(inc_table) - 1)]
                    add_bon = bon_table[min(lvl_idx, len(bon_table) - 1)]
                    ts.tech_core_income_per_10s += add_inc
                    if add_bon > 0.0:
                        ts.gold += add_bon
                        ts.gold_earned_total += add_bon
                    self.step_events.append(
                        f"[{self.t:.0f}s] {r.team.upper()} 重装完成科技核心 Lv.{ts.tech_core_level} (+{add_inc:.0f}金币/10s自然经济)!"
                    )
        else:
            r.tech_core_progress_s = 0.0
            r.tech_core_dmg_taken_window = 0.0

        # Small / Large Energy Mechanism Activation (Infantry OR Sentry, not Weakened!)
        rw = self.current_rune_window()
        own_rune_idx = self.graph.resolve_anchor(r.team, "OWN_RUNE_ZONE")
        if (
            rw is not None
            and not r.weakened
            and r.robot_class in ("infantry", "sentry")
            and r.current_node_idx == own_rune_idx
            and not r.is_moving
            and r.ammo > 15.0
            and (r.team, rw[0], rw[1]) not in self._rune_claimed_windows
        ):
            rtype, widx = rw
            rcfg = self.rules["energy_mechanism"][f"{rtype}_rune"]
            # Focus bonus: setting fire_intent == "interact" activates rune 15% faster
            rate = 1.15 if r.fire_intent == "interact" else 1.0
            r.rune_attempt_progress_s += dt * rate
            r.ammo = max(0.0, r.ammo - 3.0 * dt)
            if r.rune_attempt_progress_s >= float(rcfg["activation_time_s"]):
                if self.rng.random() < ts.rune_skill:
                    r.rune_attempt_progress_s = 0.0
                    self._rune_claimed_windows.add((r.team, rtype, widx))
                    ts.rune_active_type = rtype
                    ts.rune_buff_timer_s = float(rcfg["duration_s"])
                    ts.rune_atk_mult = float(rcfg["atk_mult"])
                    ts.rune_def_mult = float(rcfg["def_mult"])
                    ts.control_degree += float(rcfg["control_bonus"])
                    r.runes_activated += 1
                    if r.robot_id == f"{self.agent_team}_sentry":
                        self.step_stats[f"sentry_rune_{rtype}"] += 1.0
                    label = "大能量机关" if rtype == "large" else "小能量机关"
                    self.step_events.append(
                        f"[{self.t:.0f}s] {r.robot_id} 成功激活{label}! ({rcfg['duration_s']:.0f}s)"
                    )
                else:
                    # Official RMUC: failed activation resets rune with short ~4s cooldown; window stays open!
                    r.rune_attempt_progress_s = -4.0
                    self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 能量机关击打失误 (冷却后可重试)")
        else:
            r.rune_attempt_progress_s = max(0.0, r.rune_attempt_progress_s - dt)

    def _defense_multiplier(self, r: RobotState) -> float:
        ts = self.teams[r.team]
        opp_ts = self.teams["blue" if r.team == "red" else "red"]
        tb = self.rules["terrain_buffs"]

        def_bonus = 0.0
        node = self.graph.nodes[r.current_node_idx]
        if r.crossing_buff_timer_s > 0.0:
            def_bonus += r.crossing_def_bonus if r.crossing_def_bonus > 0.0 else float(tb["crossing_def_bonus"])
        if "highland" in node.tags and not r.is_moving:
            def_bonus += float(tb["highland_def_bonus"])
        if self.is_at_own_active_fortress(r):
            def_bonus += float(tb["fortress_def_bonus"])

        vuln_mult = 1.0
        if r.robot_class == "sentry":
            _, _, s_def, s_vuln = self._sentry_stance_stats(r)
            def_bonus += s_def
            vuln_mult *= s_vuln

        # Official RMUC additive defense capped at 75% damage reduction, multiplied by vulnerability
        mult = max(0.25, 1.0 - min(0.75, def_bonus)) * vuln_mult
        mult /= max(1.0, ts.rune_def_mult)
        if r.edge_type == "tunnel":
            mult *= float(self.rules["combat"]["tunnel_cover_mult"])
        if r.is_moving:
            mult *= float(self.rules["combat"]["moving_evasion_mult"])
        if opp_ts.radar_double_vuln_timer_s > 0.0:
            mult *= opp_ts.radar_double_vuln_mult
        return mult

    def _find_structure_target(self, r: RobotState, opp_team: str) -> Optional[Tuple[str, str, float]]:
        # Can shoot ANY alive outpost currently owned by the opponent (including a rebuilt outpost!)
        for site_team in (opp_team, r.team):
            sts = self.teams[site_team]
            if sts.outpost_alive and sts.outpost_owner == opp_team:
                onode = self.graph.nodes[self.graph.resolve_anchor(site_team, "OWN_OUTPOST")]
                d = math.hypot(onode.x - r.x, onode.y - r.y)
                if d <= r.attack_range_m and self.graph.has_los(r.x, r.y, r.z, onode.x, onode.y, onode.z):
                    return ("outpost", site_team, d)

        opp_ts = self.teams[opp_team]
        bnode = self.graph.nodes[self.graph.resolve_anchor(opp_team, "OWN_BASE")]
        d = math.hypot(bnode.x - r.x, bnode.y - r.y)
        # Base is shootable if opponent's OWN outpost is not alive/owned by opponent, OR base armor forced open!
        own_outpost_intact = opp_ts.outpost_alive and opp_ts.outpost_owner == opp_team
        can_hit_base = (
            (not own_outpost_intact)
            or (opp_ts.base_force_open_timer_s > 0.0)
            or (not self.rules["structures"]["base_outpost_invuln"])
        )
        if can_hit_base and d <= r.attack_range_m and self.graph.has_los(r.x, r.y, r.z, bnode.x, bnode.y, bnode.z):
            return ("base", opp_team, d)
        return None

    def _find_robot_target(self, r: RobotState, opp_team: str) -> Optional[Tuple[RobotState, float]]:
        best_target: Optional[RobotState] = None
        best_score = -1e9
        for e in self.robots.values():
            if e.team != opp_team or not e.alive or e.invuln_timer_s > 0.0:
                continue
            dist = math.hypot(e.x - r.x, e.y - r.y)
            if dist > r.attack_range_m:
                continue
            if not self.graph.has_los(r.x, r.y, r.z, e.x, e.y, e.z):
                continue
            score = -dist + (1.0 - e.hp / e.max_hp) * 4.5
            if e.tech_core_progress_s > 0.0 or e.rune_attempt_progress_s > 0.0:
                score += 3.5
            if score > best_score:
                best_score = score
                best_target = e
        if best_target is None:
            return None
        return best_target, math.hypot(best_target.x - r.x, best_target.y - r.y)

    def _tick_combat(self, dt: float) -> None:
        cb = self.rules["combat"]
        tb = self.rules["terrain_buffs"]
        focus_counts: Dict[str, int] = {}

        engagements: List[Tuple[RobotState, str, object, float]] = []
        for r in self.robots.values():
            has_fortress_res = self.is_at_own_active_fortress(r) and self.teams[r.team].fortress_reserve_ammo > 0.5
            if not r.alive or r.weakened or (r.ammo <= 0.5 and not has_fortress_res) or r.assembly_remaining_s > 0.0:
                continue
            # fire_intent == "interact": hold fire to focus on rune activation, fortress breach, or stealth sprint
            if r.fire_intent == "interact":
                continue

            opp_team = "blue" if r.team == "red" else "red"

            if r.fire_intent == "siege":
                # Prioritize outpost/base first, fallback to enemy robot if no structure in range
                st_hit = self._find_structure_target(r, opp_team)
                if st_hit is not None:
                    engagements.append((r, st_hit[0], st_hit[1], st_hit[2]))
                    continue
                rb_hit = self._find_robot_target(r, opp_team)
                if rb_hit is not None:
                    engagements.append((r, "robot", rb_hit[0], rb_hit[1]))
                    focus_counts[rb_hit[0].robot_id] = focus_counts.get(rb_hit[0].robot_id, 0) + 1
            else:
                # Default "combat": prioritize enemy robot first, fallback to structure
                rb_hit = self._find_robot_target(r, opp_team)
                if rb_hit is not None:
                    engagements.append((r, "robot", rb_hit[0], rb_hit[1]))
                    focus_counts[rb_hit[0].robot_id] = focus_counts.get(rb_hit[0].robot_id, 0) + 1
                    continue
                st_hit = self._find_structure_target(r, opp_team)
                if st_hit is not None:
                    engagements.append((r, st_hit[0], st_hit[1], st_hit[2]))

        for r, kind, target, dist in engagements:
            ts = self.teams[r.team]
            atk_mult = ts.rune_atk_mult
            # Official RMUC cooling interaction:
            # 1) External zone/tunnel cooling buffs take max() (non-stacking).
            # 2) Sentry Defense Stance 1/3 cooling penalty MULTIPLIES after external buffs (cannot be bypassed by tunnel!).
            # 3) Sentry Attack Stance cooling bonus takes max() with external cooling buffs.
            zone_cooling = 1.0
            if r.tunnel_cooling_timer_s > 0.0:
                zone_cooling = max(zone_cooling, 1.0 + float(tb.get("tunnel_cooling_atk_bonus", 0.25)))
            if self.is_at_active_friendly_outpost_buff(r):
                zone_cooling = max(zone_cooling, 1.0 + float(tb["outpost_buff_atk_bonus"]))
            if self.is_at_own_active_fortress(r):
                loss_frac = max(0.0, (ts.base_max_hp - ts.base_hp) / max(1.0, ts.base_max_hp))
                f_cool = min(float(self.rules["structures"].get("fortress_max_cooling_atk_bonus", 0.30)), loss_frac * 0.40)
                zone_cooling = max(zone_cooling, 1.0 + f_cool)

            if r.robot_class == "sentry":
                _, s_dps, _, _ = self._sentry_stance_stats(r)
                if r.stance == "defense":
                    cooling_mult = zone_cooling * s_dps
                else:
                    cooling_mult = max(zone_cooling, s_dps)
            else:
                cooling_mult = zone_cooling
            atk_mult *= cooling_mult

            range_factor = 1.0 if dist <= 4.5 else max(0.55, 1.0 - 0.45 * (dist - 4.5) / max(1.0, r.attack_range_m - 4.5))
            ammo_cost = r.ammo_per_s * dt
            # Official RMUC: occupying own active fortress consumes fortress reserve ammo BEFORE own hopper!
            if self.is_at_own_active_fortress(r) and ts.fortress_reserve_ammo > 0.0:
                from_res = min(ts.fortress_reserve_ammo, ammo_cost)
                ts.fortress_reserve_ammo -= from_res
                ammo_cost -= from_res
            if ammo_cost > 0.0:
                r.ammo = max(0.0, r.ammo - ammo_cost)
            r.time_since_combat_s = 0.0

            if kind == "robot":
                e: RobotState = target  # type: ignore[assignment]
                # Realistic bidirectional gimbal pitch limit: close-range elevation diff hurts BOTH uphill and downhill!
                elev_mult = 1.0
                if abs(r.z - e.z) > 0.3 and dist < float(cb.get("close_elev_dist_m", 3.8)):
                    elev_mult = float(cb.get("close_elev_dps_mult", 0.76))

                syn = float(cb["focus_fire_synergy"]) ** max(0, focus_counts.get(e.robot_id, 1) - 1)
                dmg = r.dps_robot * atk_mult * range_factor * elev_mult * syn * self._defense_multiplier(e) * dt

                e.hp = max(0.0, e.hp - dmg)
                e.time_since_combat_s = 0.0
                # Official RMUC: taking damage interrupts pending remote heal with NO gold refund!
                if e.remote_heal_pending_s > 0.0:
                    e.remote_heal_pending_s = 0.0
                    self.step_events.append(f"[{self.t:.0f}s] {e.robot_id} 受击导致远程回血失效 (金币不退)!")
                r.damage_dealt_robots += dmg

                if e.tech_core_progress_s > 0.0:
                    e.tech_core_dmg_taken_window += dmg
                    if e.tech_core_dmg_taken_window >= float(self.rules["tech_core"]["interrupt_damage_threshold"]):
                        e.tech_core_progress_s = 0.0
                        e.tech_core_dmg_taken_window = 0.0
                        ets = self.teams[e.team]
                        if ets.tech_core_level == 3:
                            ets.tech_core_lv4_failed = True
                            ets.tech_core_lv4_penalty_timer_s = float(self.rules["tech_core"].get("lv4_fail_penalty_duration_s", 60.0))
                            self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 打断了 {e.robot_id} 四级科技核心 (触发-25金币/10s惩罚)!")
                        else:
                            self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 打断了 {e.robot_id} 科技核心兑换!")
                        if r.robot_id == f"{self.agent_team}_sentry":
                            self.step_stats["sentry_disrupt_event"] += 1.0

                if r.robot_id == f"{self.agent_team}_sentry":
                    self.step_stats["sentry_dmg_dealt"] += dmg
                    own_bnode = self.graph.nodes[self.graph.resolve_anchor(self.agent_team, "OWN_BASE")]
                    if math.hypot(e.x - own_bnode.x, e.y - own_bnode.y) <= 10.5:
                        self.step_stats["sentry_base_intercept_dmg"] += dmg
                if e.robot_id == f"{self.agent_team}_sentry":
                    self.step_stats["sentry_dmg_taken"] += dmg

                self.active_combat_lines.append(
                    ActiveCombatLine(r.robot_id, e.robot_id, r.x, r.y, e.x, e.y, "gunfire")
                )

                if e.hp <= 0.0 and e.alive:
                    self._handle_robot_death(e, killer=r)
                    if r.robot_id == f"{self.agent_team}_sentry":
                        own_bnode = self.graph.nodes[self.graph.resolve_anchor(self.agent_team, "OWN_BASE")]
                        if math.hypot(e.x - own_bnode.x, e.y - own_bnode.y) <= 10.5:
                            self.step_stats["sentry_base_intercept_kill"] += 1.0

            elif kind == "outpost":
                site_team: str = target  # type: ignore[assignment]
                site_ts = self.teams[site_team]
                dmg = r.dps_structure * atk_mult * range_factor * dt
                site_ts.outpost_hp = max(0.0, site_ts.outpost_hp - dmg)
                r.damage_dealt_structures += dmg
                if r.robot_id == f"{self.agent_team}_sentry":
                    self.step_stats["sentry_outpost_dmg"] += dmg
                onode = self.graph.nodes[self.graph.resolve_anchor(site_team, "OWN_OUTPOST")]
                self.active_combat_lines.append(
                    ActiveCombatLine(r.robot_id, f"{site_team}_outpost", r.x, r.y, onode.x, onode.y, "siege")
                )
                if site_ts.outpost_hp <= 0.0 and site_ts.outpost_alive:
                    site_ts.outpost_alive = False
                    if site_ts.outpost_owner == site_team:
                        site_ts.outpost_ever_destroyed = True
                    r.outposts_destroyed += 1
                    if r.robot_id == f"{self.agent_team}_sentry":
                        self.step_stats["sentry_outpost_destroyed"] += 1.0
                    self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 击毁了 {site_ts.outpost_owner.upper()} 前哨站!")

            elif kind == "base":
                opp_team = target  # type: ignore[assignment]
                opp_ts = self.teams[opp_team]
                st = self.rules["structures"]
                opp_terr = self.territories[f"{opp_team}_outpost_territory"]
                base_mult = 1.0
                # Base defense buff applies ONLY when armor is NOT forced open by fortress breach/dart
                if (
                    opp_terr.controller == opp_team
                    and opp_terr.status == "full_control"
                    and opp_ts.base_force_open_timer_s <= 0.0
                ):
                    base_mult *= 1.0 - float(st["base_full_control_def_buff"])
                if opp_ts.base_armor_open or opp_ts.base_force_open_timer_s > 0.0:
                    base_mult *= float(st["base_armor_open_vuln_mult"])

                dmg = r.dps_structure * atk_mult * range_factor * base_mult * dt
                opp_ts.base_hp = max(0.0, opp_ts.base_hp - dmg)
                r.damage_dealt_structures += dmg
                self._check_base_thresholds(opp_ts)
                if opp_team == self.agent_team:
                    self.step_stats["own_base_dmg"] += dmg
                else:
                    self.step_stats["enemy_base_dmg"] += dmg
                bnode = self.graph.nodes[self.graph.resolve_anchor(opp_team, "OWN_BASE")]
                self.active_combat_lines.append(
                    ActiveCombatLine(r.robot_id, f"{opp_team}_base", r.x, r.y, bnode.x, bnode.y, "siege")
                )

    def _handle_robot_death(self, victim: RobotState, killer: RobotState) -> None:
        sr = self.rules["supply_and_respawn"]
        victim.alive = False
        victim.deaths += 1
        victim.tech_core_progress_s = 0.0
        victim.rune_attempt_progress_s = 0.0
        victim.remote_heal_pending_s = 0.0
        # Official RMUC respawn duration formula: round(10 + elapsed / 10 + 20 * buyback_count)
        raw_respawn = (
            float(sr["respawn_base_s"])
            + self.t / float(sr.get("respawn_elapsed_div", 10.0))
            + float(sr.get("respawn_buyback_penalty_s", 20.0)) * victim.buyback_count
        )
        victim.respawn_timer_s = float(min(float(sr["respawn_max_s"]), round(raw_respawn)))
        killer.kills += 1
        if killer.robot_id == f"{self.agent_team}_sentry":
            self.step_stats["sentry_kills"] += 1.0
        if victim.robot_id == f"{self.agent_team}_sentry":
            self.step_stats["sentry_died"] += 1.0
        self.step_events.append(f"[{self.t:.0f}s] {killer.robot_id} 击毁 {victim.robot_id}")

    def _tick_territories_and_outpost_rebuild(self, dt: float) -> None:
        tcfg = self.rules["territory"]
        st = self.rules["structures"]
        rad = float(tcfg["activation_radius_m"])
        cap_s = float(tcfg["capture_time_s"])
        reclaim_s = float(tcfg["reclaim_time_s"])

        for terr in self.territories.values():
            red_active = False
            blue_active = False
            for b_idx in terr.buff_node_indices:
                bnode = self.graph.nodes[b_idx]
                for r in self.robots.values():
                    if not r.alive or r.weakened:
                        continue
                    if math.hypot(r.x - bnode.x, r.y - bnode.y) <= rad:
                        if r.team == "red":
                            red_active = True
                        else:
                            blue_active = True

            if red_active and blue_active:
                terr.contested = True
            else:
                terr.contested = False
                sole_team = "red" if red_active else ("blue" if blue_active else None)
                if sole_team is not None and sole_team != terr.controller:
                    if terr.capturing_team != sole_team:
                        terr.capturing_team = sole_team
                        terr.capture_progress_s = 0.0
                    terr.capture_progress_s += dt
                    req = reclaim_s if sole_team == terr.home_team else cap_s
                    if terr.capture_progress_s >= req:
                        terr.controller = sole_team
                        terr.status = "full_control" if sole_team == terr.home_team else "temp_control"
                        terr.capture_progress_s = 0.0
                        terr.capturing_team = None
                        self.step_events.append(
                            f"[{self.t:.0f}s] {sole_team.upper()} 夺取 {terr.name} ({terr.status})"
                        )
                        if sole_team == self.agent_team:
                            self.step_stats["territory_flipped_for_us"] += 1.0
                        else:
                            self.step_stats["territory_flipped_against_us"] += 1.0

                        # Official RMUC 2027 Outpost Rebuild: flipping a destroyed outpost's territory
                        # rebuilds that outpost for the capturing team with 500 HP (repeatable, no limit)!
                        site_ts = self.teams[terr.home_team]
                        if st.get("outpost_rebuild_enabled", True) and not site_ts.outpost_alive:
                            site_ts.outpost_alive = True
                            site_ts.outpost_owner = sole_team
                            site_ts.outpost_hp = float(st.get("outpost_rebuild_hp", 500.0))
                            self.step_events.append(
                                f"[{self.t:.0f}s] {sole_team.upper()} 重建 {terr.home_team.upper()} 侧前哨站 ({site_ts.outpost_hp:.0f} HP)!"
                            )
                else:
                    terr.capture_progress_s = max(0.0, terr.capture_progress_s - 0.5 * dt)

            ctrl_ts = self.teams[terr.controller]
            if terr.controller == terr.home_team:
                ctrl_ts.control_degree += float(tcfg["control_rate_own_full"]) * dt
            else:
                ctrl_ts.control_degree += float(tcfg["control_rate_enemy_temp"]) * dt

        cb_nodes = [
            self.graph.node_by_id["R_CENTRAL_BUFF"],
            self.graph.node_by_id["B_CENTRAL_BUFF"],
        ]
        red_c = sum(
            1 for r in self.robots.values() if r.alive and not r.weakened and r.team == "red"
            and any(math.hypot(r.x - n.x, r.y - n.y) <= rad for n in cb_nodes)
        )
        blue_c = sum(
            1 for r in self.robots.values() if r.alive and not r.weakened and r.team == "blue"
            and any(math.hypot(r.x - n.x, r.y - n.y) <= rad for n in cb_nodes)
        )
        if red_c > blue_c:
            self.teams["red"].control_degree += float(tcfg["control_rate_central_bonus"]) * dt
        elif blue_c > red_c:
            self.teams["blue"].control_degree += float(tcfg["control_rate_central_bonus"]) * dt

    def _apply_belief_update(self, b: EnemyBelief, nx: float, ny: float, is_direct_los: bool, is_radar: bool) -> None:
        """Update enemy belief position + compute estimated velocity and base closing speed."""
        own_base = self.graph.nodes[self.graph.resolve_anchor(self.agent_team, "OWN_BASE")]
        dt_obs = self.t - b.last_sighting_t
        if 0.3 <= dt_obs <= 6.0 and b.age_s < 6.0:
            raw_vx = (nx - b.est_x) / dt_obs
            raw_vy = (ny - b.est_y) / dt_obs
            # Light exponential smoothing so noisy radar doesn't spike velocity
            alpha = 0.65 if is_direct_los else 0.45
            b.est_vx = float(np.clip(alpha * raw_vx + (1.0 - alpha) * b.est_vx, -4.5, 4.5))
            b.est_vy = float(np.clip(alpha * raw_vy + (1.0 - alpha) * b.est_vy, -4.5, 4.5))
        else:
            b.est_vx = 0.0
            b.est_vy = 0.0

        b.prev_est_x, b.prev_est_y = b.est_x, b.est_y
        b.est_x, b.est_y = nx, ny
        b.last_sighting_t = self.t
        b.age_s = 0.0
        b.visible_now = is_direct_los
        b.seen_by_radar = is_radar

        dx = own_base.x - nx
        dy = own_base.y - ny
        dist = math.hypot(dx, dy)
        b.dist_to_own_base = dist
        if dist > 0.1:
            # Positive closing speed = enemy is moving TOWARD our base!
            b.base_closing_speed = float(np.clip((b.est_vx * dx + b.est_vy * dy) / dist, -4.5, 4.5))
        else:
            b.base_closing_speed = 0.0

    def _update_sentry_beliefs(self, dt: float) -> None:
        """Strict RoboMaster Sentry Perception: Referee (exact HP/alive) + Radar + Sentry Self LOS ONLY."""
        fow = self.rules["fog_of_war"]
        sentry = self.robots[f"{self.agent_team}_sentry"]
        ts = self.teams[self.agent_team]
        timeout = float(fow["stale_memory_timeout_s"])

        for b in self.enemy_beliefs.values():
            b.age_s += dt
            b.visible_now = False
            b.seen_by_radar = False
            # Decay velocity estimates when sighting goes stale
            b.est_vx *= 0.85
            b.est_vy *= 0.85
            b.base_closing_speed *= 0.85

        for rid, e in self.robots.items():
            if e.team != self.enemy_team:
                continue
            b = self.enemy_beliefs[rid]
            if not fow["enabled"]:
                self._apply_belief_update(b, e.x, e.y, is_direct_los=True, is_radar=False)
                continue

            # 1. Sentry direct onboard vision LOS (zero latency, zero noise)
            if sentry.alive and e.alive:
                d = math.hypot(e.x - sentry.x, e.y - sentry.y)
                if d <= sentry.vision_range_m and self.graph.has_los(sentry.x, sentry.y, sentry.z, e.x, e.y, e.z):
                    self._apply_belief_update(b, e.x, e.y, is_direct_los=True, is_radar=False)
                    continue

            # 2. Parameterized Radar station upload (delayed + noisy per match radar_profile)
            if e.alive and ts.radar_coverage > 0.0 and self.rng.random() < ts.radar_coverage:
                nx = float(np.clip(e.x + self.rng.normal(0.0, ts.radar_noise_std_m), 0.0, self.graph.width_m))
                ny = float(np.clip(e.y + self.rng.normal(0.0, ts.radar_noise_std_m), 0.0, self.graph.height_m))
                self._delayed_sightings.append(
                    (self.t + ts.radar_delay_s, rid, nx, ny, e.hp / e.max_hp, e.alive, True)
                )

        # Deliver ready delayed radar packets
        remaining = []
        for deliver_t, rid, nx, ny, hp_f, alive_f, is_radar in self._delayed_sightings:
            if deliver_t <= self.t:
                b = self.enemy_beliefs[rid]
                if not b.visible_now:
                    self._apply_belief_update(b, nx, ny, is_direct_los=False, is_radar=is_radar)
            else:
                remaining.append((deliver_t, rid, nx, ny, hp_f, alive_f, is_radar))
        self._delayed_sightings = remaining

        # Referee 0x0003 always provides exact HP & alive status for every robot!
        for rid, b in self.enemy_beliefs.items():
            real_e = self.robots[rid]
            b.est_alive = real_e.alive
            b.est_hp_frac = real_e.hp / real_e.max_hp
            b.confidence = max(0.0, 1.0 - b.age_s / timeout)
            if not real_e.alive:
                b.est_vx = 0.0
                b.est_vy = 0.0
                b.base_closing_speed = 0.0

    def _check_termination(self) -> None:
        if self.teams["red"].base_hp <= 0.0:
            self.done = True
            self.winner = "blue"
            self.win_reason = "red_base_destroyed"
            return
        if self.teams["blue"].base_hp <= 0.0:
            self.done = True
            self.winner = "red"
            self.win_reason = "blue_base_destroyed"
            return
        if self.t >= self.duration_s:
            self.done = True
            rc = self.teams["red"].control_degree
            bc = self.teams["blue"].control_degree
            if abs(rc - bc) > 1e-3:
                self.winner = "red" if rc > bc else "blue"
                self.win_reason = "control_degree"
            elif abs(self.teams["red"].base_hp - self.teams["blue"].base_hp) > 1e-3:
                self.winner = "red" if self.teams["red"].base_hp > self.teams["blue"].base_hp else "blue"
                self.win_reason = "base_hp_tiebreak"
            else:
                self.winner = "draw"
                self.win_reason = "exact_draw"

    def _record_snapshot(self) -> None:
        rw = self.current_rune_window()
        self.replay_frames.append(
            MatchSnapshot(
                t=round(self.t, 1),
                robots=[
                    {
                        "id": r.robot_id,
                        "team": r.team,
                        "slot": r.slot,
                        "config": r.chassis_config,
                        "x": round(r.x, 2),
                        "y": round(r.y, 2),
                        "z": round(r.z, 2),
                        "hp": round(r.hp, 1),
                        "max_hp": round(r.max_hp, 1),
                        "ammo": round(r.ammo, 1),
                        "alive": r.alive,
                        "edge_type": r.edge_type,
                        "crossing_buff": r.crossing_buff_timer_s > 0.0,
                        "tech_core_prog": round(r.tech_core_progress_s, 1),
                        "rune_prog": round(r.rune_attempt_progress_s, 1),
                        "target_node": self.graph.nodes[r.target_node_idx].id,
                    }
                    for r in self.robots.values()
                ],
                teams={
                    k: {
                        "base_hp": round(ts.base_hp, 1),
                        "outpost_hp": round(ts.outpost_hp, 1),
                        "outpost_alive": ts.outpost_alive,
                        "control_degree": round(ts.control_degree, 1),
                        "tech_core_level": ts.tech_core_level,
                        "rune_active": ts.rune_active_type,
                        "rune_timer": round(ts.rune_buff_timer_s, 1),
                        "radar_profile": ts.radar_profile,
                        "double_vuln": round(ts.radar_double_vuln_timer_s, 1),
                        "dart_profile": ts.dart_profile,
                        "dart_hits": ts.dart_hits_landed,
                        "active_play": ts.active_play,
                    }
                    for k, ts in self.teams.items()
                },
                territories={
                    k: {
                        "controller": tr.controller,
                        "status": tr.status,
                        "contested": tr.contested,
                        "progress": round(tr.capture_progress_s, 1),
                    }
                    for k, tr in self.territories.items()
                },
                combat_lines=[
                    {
                        "ax": round(c.ax, 2),
                        "ay": round(c.ay, 2),
                        "tx": round(c.tx, 2),
                        "ty": round(c.ty, 2),
                        "kind": c.kind,
                    }
                    for c in self.active_combat_lines
                ],
                events=list(self.step_events),
                rune_window=rw[0] if rw else None,
            )
        )
