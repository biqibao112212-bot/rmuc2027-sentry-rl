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
    red_hit_rate: Optional[float] = None          # Override team-correlated auto-aim hit rate [0.20, 0.75]
    blue_hit_rate: Optional[float] = None
    red_info_wave_profile: Optional[str] = None   # Override Sec 5.7.4 Info Wave ("none"/"intermittent"/"stable")
    blue_info_wave_profile: Optional[str] = None
    disable_random_faults: bool = False           # Disable random radar/robot faults for clean deterministic tests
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
        self.enemy_beliefs_by_team: Dict[str, Dict[str, EnemyBelief]] = {"red": {}, "blue": {}}
        self.enemy_beliefs: Dict[str, EnemyBelief] = self.enemy_beliefs_by_team[self.agent_team]
        self._delayed_sightings_by_team: Dict[str, List[Tuple[float, str, float, float, bool]]] = {"red": [], "blue": []}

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
        if start_mode == "midgame_snapshot":
            # v8.0 Endgame Clutch Curriculum: ~35% of midgame snapshots (~16% of all episodes) start in final 55-105s!
            if self.rng.random() < 0.35:
                start_t = float(self.rng.uniform(315.0, 365.0))
            else:
                start_t = float(self.rng.uniform(55.0, 315.0))
        else:
            start_t = 0.0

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
        # v8.0 Sim-to-Real Domain Randomization: per-episode U-turn/replan braking lag [0.08, 0.25]s (0 when disable_random_faults)
        self.nav_lag_s: float = (
            0.0 if self.scenario.disable_random_faults else float(self.rng.uniform(0.08, 0.25))
        )
        self.record_replay = record_replay
        self.replay_frames = []
        self.step_events = []
        self.active_combat_lines = []
        self._rune_claimed_windows = set()
        self._delayed_sightings_by_team = {"red": [], "blue": []}

        # 1. Initialize Teams (with Team-Correlated Auto-Aim Hit Rate, Info/Jam Waves & Radar Dropout)
        self.teams = {}
        ec = self.rules.get("economy", {})
        st = self.rules["structures"]
        tc = self.rules["tech_core"]
        aa_cfg = self.rules.get("auto_aim", {})
        em_cfg = self.rules.get("radar_em_waves", {})
        rf_cfg = self.rules.get("radar_faults", {})
        cap_probs = np.asarray(tc.get("team_cap_level_probs", [0.10, 0.14, 0.34, 0.32, 0.10]), dtype=float)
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

            # Team-correlated auto-aim hit rate (typical ~30%, solid ~45%, elite 52-72%)
            hr_override = self.scenario.red_hit_rate if team == "red" else self.scenario.blue_hit_rate
            if hr_override is not None:
                team_hr = float(hr_override)
            elif "team_hit_rate_tiers" in aa_cfg:
                hr_tier = self._sample_weighted_profile(aa_cfg["team_hit_rate_tiers"])
                h_lo, h_hi = aa_cfg["team_hit_rate_tiers"][hr_tier]["range"]
                team_hr = float(self.rng.uniform(float(h_lo), float(h_hi)))
            else:
                team_hr = 0.40

            # Official RMUC 2027 Sec 5.7.4 Info Wave profile (requires online radar hardware!)
            iw_override = self.scenario.red_info_wave_profile if team == "red" else self.scenario.blue_info_wave_profile
            if radar_name == "offline":
                iw_name = "none"
                iw_prob = 0.0
            elif iw_override is not None and iw_override in em_cfg.get("info_wave_profiles", {}):
                iw_name = iw_override
                iw_prob = float(em_cfg["info_wave_profiles"][iw_name]["decode_prob"])
            elif "info_wave_profiles" in em_cfg:
                iw_name = self._sample_weighted_profile(em_cfg["info_wave_profiles"])
                iw_prob = float(em_cfg["info_wave_profiles"][iw_name]["decode_prob"])
            else:
                iw_name = "none"
                iw_prob = 0.0

            # Optional mid-match radar crash/dropout
            drop_t, drop_dur = -1.0, 0.0
            if (
                not self.scenario.disable_random_faults
                and rf_cfg.get("enabled", True)
                and float(rprof["coverage_prob"]) > 0.0
                and self.rng.random() < float(rf_cfg.get("midgame_dropout_prob", 0.16))
            ):
                dt_lo, dt_hi = rf_cfg.get("midgame_dropout_time_range_s", [60.0, 300.0])
                dd_lo, dd_hi = rf_cfg.get("midgame_dropout_dur_range_s", [60.0, 240.0])
                drop_t = float(self.rng.uniform(float(dt_lo), float(dt_hi)))
                drop_dur = float(self.rng.uniform(float(dd_lo), float(dd_hi)))

            self.teams[team] = TeamState(
                team=team,
                base_hp=float(st["base_max_hp"]),
                base_max_hp=float(st["base_max_hp"]),
                base_min_hp=float(st["base_max_hp"]),
                fortress_reserve_ammo=float(st.get("fortress_reserve_ammo_base", 100.0)),
                fortress_reserve_ammo_used=0.0,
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
                radar_double_vuln_bonus=float(rprof.get("double_vuln_bonus", 0.15)),
                radar_double_vuln_mult=1.0 + float(rprof.get("double_vuln_bonus", 0.15)),
                radar_next_trigger_s=float(self.rng.uniform(45.0, 95.0)),
                radar_dropout_t=drop_t,
                radar_dropout_dur_s=drop_dur,
                info_wave_profile=iw_name,
                info_wave_decode_prob=iw_prob,
                info_wave_last_t=-99.0,
                jam_wave_level=1,
                team_hit_rate=team_hr,
                adaptive_armor_mult=1.0,
                adaptive_armor_next_t=float(aa_cfg.get("adaptive_armor_interval_s", 60.0)),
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

        # 3. Initialize 4v4 Ground Robots with Team-Correlated Auto-Aim Hit Rate & DR
        self.robots = {}
        dr = self.rules["domain_randomization"]
        tier_spd_bias = {"weak": 0.93, "medium": 1.00, "strong": 1.07}
        base_hr = float(aa_cfg.get("baseline_hit_rate", 0.40))
        hr_j_lo, hr_j_hi = aa_cfg.get("per_robot_jitter", [0.90, 1.10])

        for team in ("red", "blue"):
            tier = self.scenario.red_skill_tier if team == "red" else self.scenario.blue_skill_tier
            inf_cfgs = self.scenario.red_infantry_configs if team == "red" else self.scenario.blue_infantry_configs
            sentry_cfg = self.scenario.red_sentry_config if team == "red" else self.scenario.blue_sentry_config
            team_hr = self.teams[team].team_hit_rate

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
                robot_hr = float(np.clip(team_hr * self.rng.uniform(float(hr_j_lo), float(hr_j_hi)), 0.16, 0.80))
                dps_jitter = robot_hr / max(0.05, base_hr)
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
                        init_ammo = ammo_cap
                    else:
                        alo, ahi = rc.get("ammo_budget_range", [450.0, 650.0])
                        ammo_cap = float(self.rng.uniform(float(alo), float(ahi)))
                        # Official RMUC 2027 Table 3-6: 300 free preloaded allowable ammo at match start!
                        init_ammo = min(ammo_cap, float(rc.get("initial_free_ammo", 300.0)))
                else:
                    ammo_cap = float(rc["ammo_max"])
                    init_ammo = float(rc.get("initial_ammo", 0.0))

                rid = f"{team}_{slot}"
                ch_prio = str(self.rng.choice(["hp_priority", "power_priority"])) if rclass == "infantry" else "hp_priority"
                sh_prio = str(self.rng.choice(["cooling_priority", "burst_priority"])) if rclass == "infantry" else "cooling_priority"
                rob = RobotState(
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
                    level=1,
                    xp=0.0,
                    chassis_priority=ch_prio,
                    shooter_priority=sh_prio,
                    hit_rate=robot_hr,
                    base_speed_scale=spd_jitter,
                    base_dps_scale=dps_jitter,
                    chassis_hp_mult=float(cc["hp_mult"]),
                    chassis_spd_mult=float(cc["speed_mult"]),
                    ammo_max=ammo_cap,
                    ammo=init_ammo,
                    finite_match_ammo=finite_ammo,
                    speed_mps=float(rc["speed_mps"]) * float(cc["speed_mult"]) * spd_jitter,
                    dps_robot=float(rc["dps_robot"]) * dps_jitter,
                    dps_structure=float(rc["dps_structure"]) * dps_jitter,
                    ammo_per_s=float(rc["ammo_per_s"]),
                    attack_range_m=float(rc["attack_range_m"]),
                    vision_range_m=float(rc["vision_range_m"]),
                    assembly_remaining_s=0.0,
                    heavy_42mm_unlocked=(rclass != "heavy"),
                    archetype=arch,
                    retreat_hp_frac=retreat_hp,
                    retreat_ammo_frac=float(self.rng.uniform(0.08, 0.22)),
                    aggression_bias=float(self.rng.uniform(0.20, 0.90)),
                )
                if rclass == "infantry":
                    self._apply_infantry_level_stats(rob, grant_hp_delta=False)
                    rob.hp = rob.max_hp
                self.robots[rid] = rob

        # 4. Initialize Team Directors (Curated + 70% Procedural Random & Counter-Sentry Plays)
        self.directors = {}
        for team in ("red", "blue"):
            tier = self.scenario.red_skill_tier if team == "red" else self.scenario.blue_skill_tier
            init_play = self.scenario.red_initial_play if team == "red" else self.scenario.blue_initial_play
            director = TeamDirector(
                team, self.graph, self.playbooks_cfg, self.rng, skill_tier=tier, procedural_prob=0.70
            )
            play_name = director.reset(init_play)
            self.teams[team].active_play = play_name
            self.directors[team] = director

        # 5. Mid/End-game snapshot state injection
        if self.scenario.start_mode == "midgame_snapshot":
            self._inject_midgame_snapshot()

        # 6. Schedule remaining Dart Salvo windows
        self._schedule_darts()

        # 6b. Schedule optional Official Sec 5.1.5 mid-match hardware/module fault on 1 random non-Sentry robot
        rf_mod = self.rules.get("robot_faults", {})
        if (
            not self.scenario.disable_random_faults
            and rf_mod.get("enabled", True)
            and self.rng.random() < float(rf_mod.get("match_fault_prob", 0.24))
        ):
            candidates = [r for r in self.robots.values() if r.robot_class != "sentry"]
            victim = candidates[int(self.rng.integers(0, len(candidates)))]
            tw = rf_mod.get("type_weights", {"main_offline": 0.55, "shooter_locked": 0.25, "loc_offline": 0.20})
            ftypes = list(tw.keys())
            fprobs = np.asarray([float(tw[k]) for k in ftypes], dtype=float)
            fprobs /= fprobs.sum()
            ftype = str(self.rng.choice(ftypes, p=fprobs))
            t_lo, t_hi = rf_mod.get("trigger_time_range_s", [35.0, 280.0])
            d_lo, d_hi = rf_mod.get(f"{ftype}_dur_range_s", [90.0, 300.0])
            victim.scheduled_fault_t = max(self.t + 5.0, float(self.rng.uniform(float(t_lo), float(t_hi))))
            victim.scheduled_fault_type = ftype
            victim.scheduled_fault_dur_s = float(self.rng.uniform(float(d_lo), float(d_hi)))

        # 7. Initialize Symmetric Fog-of-War & Info-Wave Beliefs for BOTH Teams (100% Fair Self-Play!)
        self.enemy_beliefs_by_team = {"red": {}, "blue": {}}
        for team in ("red", "blue"):
            opp = "blue" if team == "red" else "red"
            own_base_node = self.graph.nodes[self.graph.resolve_anchor(team, "OWN_BASE")]
            enemy_base = self.graph.nodes[self.graph.resolve_anchor(opp, "OWN_BASE")]
            d_base = math.hypot(enemy_base.x - own_base_node.x, enemy_base.y - own_base_node.y)
            for rid, r in self.robots.items():
                if r.team == opp:
                    self.enemy_beliefs_by_team[team][rid] = EnemyBelief(
                        robot_id=rid,
                        slot=r.slot,
                        chassis_config=r.chassis_config,
                        visible_now=False,
                        seen_by_radar=False,
                        seen_by_info_wave=False,
                        has_hp_info=False,
                        est_x=enemy_base.x,
                        est_y=enemy_base.y,
                        prev_est_x=enemy_base.x,
                        prev_est_y=enemy_base.y,
                        dist_to_own_base=d_base,
                        base_closing_speed=0.0,
                        last_sighting_t=self.t - 15.0,
                        est_hp_frac=0.0,
                        est_alive=False,
                        est_weakened=False,
                        est_ammo_frac=0.0,
                        est_level=0,
                        age_s=15.0,
                        confidence=0.0,
                    )
        self.enemy_beliefs = self.enemy_beliefs_by_team[self.agent_team]
        self._update_sentry_beliefs(0.0)

        if self.record_replay:
            self._record_snapshot()

    def infantry_level_cap(self, team: str) -> int:
        """Official Table 5-12: Infantry level cap unlocked by team Tech Core level (5 / 5 / 7 / 10 / 10)."""
        xp_cfg = self.rules.get("experience_system", {})
        caps = [int(x) for x in xp_cfg.get("level_caps_by_tech_core", [5, 5, 7, 10, 10])]
        lvl = self.teams[team].tech_core_level
        return caps[min(lvl, len(caps) - 1)]

    def _apply_infantry_level_stats(self, r: RobotState, grant_hp_delta: bool = True) -> None:
        """Official Sec 5.5.2 (Table 5-17 / 5-18): Update Infantry HP, power->speed, cooling->DPS for current level."""
        xp_cfg = self.rules.get("experience_system", {})
        if not xp_cfg.get("enabled", True) or r.robot_class != "infantry":
            return
        idx = max(0, min(9, r.level - 1))
        ch_cfg = xp_cfg["infantry_chassis_types"][r.chassis_priority]
        sh_cfg = xp_cfg["infantry_shooter_types"][r.shooter_priority]

        new_max_hp = float(ch_cfg["hp"][idx]) * r.chassis_hp_mult
        if grant_hp_delta and new_max_hp > r.max_hp and r.alive:
            r.hp = min(new_max_hp, r.hp + (new_max_hp - r.max_hp))
        r.max_hp = new_max_hp

        power_w = float(ch_cfg["power_w"][idx])
        # Map 45W..100W -> 2.30..3.25 m/s base speed (Lv.10 100W infantry is fast & agile!)
        base_spd = 2.30 + 0.95 * max(0.0, (power_w - 45.0) / 55.0)
        r.speed_mps = base_spd * r.chassis_spd_mult * r.base_speed_scale

        cooling = float(sh_cfg["cooling_per_s"][idx])
        dps_scale = float(sh_cfg.get("dps_scale", 1.0))
        # Official cooling growth (12->30/s for cooling_priority, 5->20/s * 1.38 for burst_priority):
        # Lv.1 ~ 38 DPS (loses 1v1 to Sentry); Lv.5 ~ 62 DPS; Lv.10 ~ 95 DPS + 400 HP (beats solo Sentry 1v1!)
        eff_cool = cooling * dps_scale
        r.dps_robot = (26.0 + 2.35 * eff_cool) * r.base_dps_scale
        r.dps_structure = (15.0 + 1.35 * eff_cool) * r.base_dps_scale
        r.ammo_per_s = max(1.8, 0.17 * cooling * (1.20 if r.shooter_priority == "burst_priority" else 1.0))

    def grant_infantry_xp(self, r: RobotState, raw_xp: float) -> None:
        """Official Sec 5.5.1 & 5.6.3: Award XP to Infantry (with Small Rune 2x bonus up to 1200 cap & Tech Core level cap)."""
        xp_cfg = self.rules.get("experience_system", {})
        if not xp_cfg.get("enabled", True) or r.robot_class != "infantry" or raw_xp <= 0.0:
            return
        cap = self.infantry_level_cap(r.team)
        if r.level >= cap:
            return

        ts = self.teams[r.team]
        total_xp = raw_xp
        ts.team_inf_xp_rate_60s += total_xp / 60.0
        # Official Sec 5.6.3: Small Rune doubles infantry XP gain up to 1200 bonus XP per activation!
        if ts.rune_active_type == "small" and ts.rune_buff_timer_s > 0.0 and ts.small_rune_bonus_xp_remaining > 0.0:
            bonus = min(raw_xp, ts.small_rune_bonus_xp_remaining)
            ts.small_rune_bonus_xp_remaining = max(0.0, ts.small_rune_bonus_xp_remaining - bonus)
            total_xp += bonus

        thresholds = [float(x) for x in xp_cfg.get("level_xp_thresholds", [0, 550, 1100, 1650, 2200, 2750, 3300, 3850, 4400, 5000])]
        r.xp += total_xp
        old_lvl = r.level
        while r.level < cap and r.level < len(thresholds) and r.xp >= thresholds[r.level]:
            r.level += 1
        if r.level > old_lvl:
            self._apply_infantry_level_stats(r, grant_hp_delta=True)
            self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 升级至 Lv.{r.level} ({r.max_hp:.0f} HP)!")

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
        tc_incomes = [float(x) for x in self.rules["tech_core"].get("level_income_per_10s", [40.0, 20.0, 20.0, 40.0])]
        unlock_ts = [float(x) for x in self.rules["tech_core"].get("unlock_times_s", [0.0, 60.0, 120.0, 180.0])]

        for team in ("red", "blue"):
            ts = self.teams[team]
            # Tight endgame parity for clutch curriculum (t >= 315s -> narrow control gap [-65, +65])
            if elapsed >= 315.0 and team == "blue":
                red_ctrl = self.teams["red"].control_degree
                ts.control_degree = float(max(0.0, red_ctrl + self.rng.uniform(-65.0, 65.0)))
            else:
                ts.control_degree = float(max(0.0, elapsed * self.rng.uniform(0.05, 0.65)))
            if self.rng.random() < min(0.75, prog * 0.9):
                ts.outpost_alive = False
                ts.outpost_hp = 0.0
                ts.outpost_ever_destroyed = True
                base_loss = float(self.rng.uniform(0.0, 6800.0 * prog))
                ts.base_hp = max(500.0, ts.base_max_hp - base_loss)
                ts.base_min_hp = ts.base_hp
                ts.base_armor_open = ts.base_hp <= float(self.rules["structures"]["base_armor_open_hp"])
                ts.base_hp_loss_milestone = ts.base_hp
            else:
                ts.outpost_hp = float(self.rng.uniform(180.0, ts.outpost_max_hp))
            ts.fortress_reserve_ammo = self.fortress_reserve_remaining(team)

            max_unlocked = sum(1 for ut in unlock_ts if elapsed >= ut)
            cap_now = min(ts.tech_core_cap_level, max_unlocked)
            ts.tech_core_level = int(self.rng.integers(0, cap_now + 1)) if cap_now > 0 else 0
            ts.tech_core_income_per_10s = float(sum(tc_incomes[: ts.tech_core_level]))
            ts.tech_core_cooldown_s = float(self.rng.uniform(0.0, 18.0))
            ts.radar_next_trigger_s = self.t + float(self.rng.uniform(15.0, 60.0))
            # Realistic midgame gold balance (covers tight and rich RMUC 2027 economy states)
            ts.gold = float(self.rng.uniform(90.0, 950.0))
            ts.gold_earned_total = max(800.0, ts.gold + elapsed * 2.5)
            interval = float(self.rules.get("economy", {}).get("periodic_interval_s", 60.0))
            ts.next_gold_grant_idx = int(elapsed // interval)

        for terr in self.territories.values():
            flip_p = 0.35 if "outpost" in terr.name else 0.12
            if self.rng.random() < flip_p:
                opp = "blue" if terr.home_team == "red" else "red"
                terr.controller = opp
                terr.status = "temp_control"

        for r in self.robots.values():
            r.assembly_remaining_s = 0.0
            if r.robot_class == "heavy":
                lvl = self.teams[r.team].tech_core_level
                hp_by_lvl = [400.0, 450.0, 500.0, 600.0, 600.0]
                r.max_hp = hp_by_lvl[min(lvl, 4)]
                r.heavy_42mm_unlocked = (lvl >= 3) or (elapsed >= self.decisive_unlock_s)
            elif r.robot_class == "infantry":
                cap = self.infantry_level_cap(r.team)
                est_max = max(1, min(cap, int(1 + prog * cap * 1.15)))
                r.level = int(self.rng.integers(1, est_max + 1))
                thresholds = [float(x) for x in self.rules.get("experience_system", {}).get("level_xp_thresholds", [0, 550, 1100, 1650, 2200, 2750, 3300, 3850, 4400, 5000])]
                r.xp = thresholds[min(r.level - 1, len(thresholds) - 1)]
                self._apply_infantry_level_stats(r, grant_hp_delta=False)
            if r.robot_class == "sentry":
                r.stance_mobile_used_s = float(self.rng.uniform(0.0, min(200.0, elapsed * 0.45)))
                r.stance_attack_used_s = float(self.rng.uniform(0.0, min(200.0, elapsed * 0.55)))
                r.stance_defense_used_s = float(self.rng.uniform(0.0, min(200.0, elapsed * 0.40)))
                r.enh_mobile_used_s = float(self.rng.uniform(0.0, min(15.0, elapsed * 0.04)))
                r.enh_attack_used_s = float(self.rng.uniform(0.0, min(15.0, elapsed * 0.05)))
                r.enh_defense_used_s = float(self.rng.uniform(0.0, min(15.0, elapsed * 0.05)))

            # Only place robot on nodes reachable by its chassis capabilities AND outside R57 forbidden zones!
            base_idx = self.graph.resolve_anchor(r.team, "OWN_BASE")
            forbid_tag = f"forbidden_{r.team}"
            reachable = [
                n.idx for n in self.graph.nodes
                if (forbid_tag not in n.tags)
                and (n.idx == base_idx or math.isfinite(self.graph.shortest_cost(base_idx, n.idx, r.capabilities)))
            ]
            dead_p = 0.25 if r.robot_id == f"{self.agent_team}_sentry" else 0.18
            if self.rng.random() < dead_p:
                r.alive = False
                r.hp = 0.0
                r.respawn_timer_s = float(self.rng.uniform(8.0, 42.0))
                if self.rng.random() < 0.45:
                    n_idx = self.graph.resolve_anchor(r.team, "OWN_SUPPLY")
                else:
                    n_idx = int(self.rng.choice(reachable))
                r.current_node_idx = n_idx
                r.target_node_idx = n_idx
                r.x, r.y, r.z = (
                    self.graph.nodes[n_idx].x,
                    self.graph.nodes[n_idx].y,
                    self.graph.nodes[n_idx].z,
                )
            else:
                node_idx = int(self.rng.choice(reachable))
                node = self.graph.nodes[node_idx]
                r.current_node_idx = node_idx
                r.target_node_idx = node_idx
                r.x, r.y, r.z = node.x, node.y, node.z
                r.hp = r.max_hp * float(self.rng.uniform(0.28, 1.0))
                r.ammo = r.ammo_max * float(self.rng.uniform(0.15, 1.0))

        # High-value Rune curriculum snapshot (12% of midgame starts) to let RL discover Small/Large Rune value!
        s_agent = self.robots[f"{self.agent_team}_sentry"]
        if s_agent.alive and self.rng.random() < 0.12:
            if self.t < 170.0:
                self.set_match_time(float(self.rng.uniform(10.0, 155.0)))
            else:
                self.set_match_time(float(self.rng.uniform(185.0, 385.0)))
            rn_idx = self.graph.resolve_anchor(self.agent_team, "OWN_RUNE_ZONE")
            rn = self.graph.nodes[rn_idx]
            s_agent.current_node_idx = rn_idx
            s_agent.target_node_idx = rn_idx
            s_agent.x, s_agent.y, s_agent.z = rn.x, rn.y, rn.z
            s_agent.hp = max(s_agent.hp, s_agent.max_hp * 0.65)
            s_agent.ammo = max(s_agent.ammo, 120.0)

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

    def base_logistics_lambda(self, team: str) -> float:
        """Official Table 5-19: lambda = 1 - Delta / 20000 (clamped to >= 0.5)."""
        ts = self.teams[team]
        div = float(self.rules["structures"].get("base_logistics_divisor", 20000.0))
        delta = max(0.0, ts.base_max_hp - ts.base_hp)
        return max(0.50, 1.0 - delta / max(1.0, div))

    def fortress_reserve_remaining(self, team: str) -> float:
        """Official Sec 5.6.4.9: N = min(500, 100 + floor(Delta / 15)) - used."""
        ts = self.teams[team]
        st = self.rules["structures"]
        delta = max(0.0, ts.base_max_hp - ts.base_min_hp)
        cap = min(
            float(st.get("fortress_reserve_ammo_max", 500.0)),
            float(st.get("fortress_reserve_ammo_base", 100.0)) + math.floor(delta / max(1.0, float(st.get("fortress_reserve_ammo_div", 15.0)))),
        )
        return max(0.0, cap - ts.fortress_reserve_ammo_used)

    def team_tech_core_def_bonus(self, team: str) -> float:
        """Official Table 5-12: Lv.3 -> 25% permanent def; Lv.4 -> 50% permanent def (robots+outpost+base)."""
        lvl = self.teams[team].tech_core_level
        if lvl <= 0:
            return 0.0
        table = [float(x) for x in self.rules["tech_core"].get("level_team_def_bonus", [0.0, 0.0, 0.25, 0.50])]
        return table[min(lvl - 1, len(table) - 1)]

    def is_fortress_active(self, team: str) -> bool:
        """Official Sec 5.6.4.9: fortress buff point activates when own Outpost Territory is NOT controlled by own team."""
        terr = self.territories.get(f"{team}_outpost_territory")
        if terr is not None:
            return terr.controller != team
        return self.teams[team].outpost_ever_destroyed

    def is_at_own_active_fortress(self, r: RobotState) -> bool:
        if not r.alive or r.weakened:
            return False
        if not self.is_fortress_active(r.team):
            return False
        fnode = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_FORTRESS")]
        rad = float(self.rules["structures"].get("fortress_breach_radius_m", 2.0))
        return math.hypot(r.x - fnode.x, r.y - fnode.y) <= rad

    def is_at_own_base_buff(self, r: RobotState) -> bool:
        if not r.alive or r.weakened:
            return False
        bnode = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_BASE")]
        rad = float(self.rules["supply_and_respawn"]["supply_radius_m"])
        return math.hypot(r.x - bnode.x, r.y - bnode.y) <= rad

    def is_at_own_vantage(self, r: RobotState) -> bool:
        if not r.alive or r.weakened:
            return False
        vnode = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_VANTAGE")]
        rad = float(self.rules["territory"].get("activation_radius_m", 1.8))
        return math.hypot(r.x - vnode.x, r.y - vnode.y) <= rad

    def is_at_central_highland_buff(self, r: RobotState) -> bool:
        """Official Sec 5.6.4.4: 25% def at Central Highland buff strip (exclusive: disabled if enemy also on same strip)."""
        if not r.alive or r.weakened:
            return False
        rad = float(self.rules["territory"].get("activation_radius_m", 1.8))
        for nid in ("R_CENTRAL_BUFF", "B_CENTRAL_BUFF"):
            n = self.graph.node_by_id[nid]
            if math.hypot(r.x - n.x, r.y - n.y) <= rad:
                opp_here = any(
                    o.alive and not o.weakened and o.team != r.team and math.hypot(o.x - n.x, o.y - n.y) <= rad
                    for o in self.robots.values()
                )
                return not opp_here
        return False

    def is_breaching_enemy_fortress(self, r: RobotState) -> bool:
        """Official Sec 5.6.4.9: +100% vuln while holding enemy fortress after 3min & enemy outpost territory captured."""
        if not r.alive or r.weakened:
            return False
        st = self.rules["structures"]
        if self.t < float(st.get("fortress_breach_unlock_s", 180.0)):
            return False
        opp = "blue" if r.team == "red" else "red"
        opp_ts = self.teams[opp]
        if opp_ts.base_armor_open:
            return False
        opp_terr = self.territories.get(f"{opp}_outpost_territory")
        if opp_terr is None or opp_terr.controller != r.team:
            return False
        fnode = self.graph.nodes[self.graph.resolve_anchor(opp, "OWN_FORTRESS")]
        rad = float(st.get("fortress_breach_radius_m", 2.0))
        return math.hypot(r.x - fnode.x, r.y - fnode.y) <= rad

    def is_at_active_friendly_outpost_buff(self, r: RobotState) -> bool:
        """Official Sec 5.6.4.6: active when own team has FULL control of that outpost territory (and not dart-disabled)."""
        if not r.alive or r.weakened:
            return False
        rad = float(self.rules["supply_and_respawn"]["supply_radius_m"])
        for site_team in ("red", "blue"):
            sts = self.teams[site_team]
            terr = self.territories.get(f"{site_team}_outpost_territory")
            fully_owned = (
                (sts.outpost_alive and sts.outpost_owner == r.team)
                or (terr is not None and terr.controller == r.team and terr.status == "full_control")
            )
            if fully_owned and sts.outpost_buff_disabled_timer_s <= 0.0:
                onode = self.graph.nodes[self.graph.resolve_anchor(site_team, "OWN_OUTPOST")]
                if math.hypot(r.x - onode.x, r.y - onode.y) <= rad:
                    return True
        return False

    def is_respawn_accelerated(self, r: RobotState) -> bool:
        """Official Sec 5.3.2: 4x respawn progress at OWN_SUPPLY or when own base HP < 4000."""
        ts = self.teams[r.team]
        if ts.base_hp < float(self.rules["structures"]["base_armor_open_hp"]):
            return True
        own_supply = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_SUPPLY")]
        rad = float(self.rules["supply_and_respawn"]["supply_radius_m"])
        return math.hypot(r.x - own_supply.x, r.y - own_supply.y) <= rad

    def is_enhanced_stance_available(self, r: RobotState, stance_name: str) -> bool:
        budget = float(self.rules.get("sentry_stance_rules", {}).get("enhanced_budget_s", 15.0))
        if stance_name == "enh_mobile":
            return r.enh_mobile_used_s < budget
        if stance_name == "enh_attack":
            return r.enh_attack_used_s < budget
        if stance_name == "enh_defense":
            return r.enh_defense_used_s < budget
        return True

    def apply_sentry_stance(self, r: RobotState, desired_stance: str) -> bool:
        """Official RMUC 2027 Sentry stance switch (Table 5-28): free, 5s CD, 15s cap per enhanced stance."""
        if r.robot_class != "sentry" or not r.alive or r.weakened:
            return False
        if desired_stance not in self.rules["sentry_stances"]:
            return False
        # Graceful fallback to base stance if requested enhanced stance exhausted its 15s cap
        if self.rules["sentry_stances"][desired_stance].get("enhanced", False):
            if not self.is_enhanced_stance_available(r, desired_stance):
                desired_stance = str(self.rules["sentry_stances"][desired_stance].get("base_stance", "mobile"))
        if desired_stance == r.stance:
            return False
        if r.stance_switch_cd_s > 0.0:
            return False
        sr = self.rules.get("sentry_stance_rules", {})
        r.stance = desired_stance
        r.stance_switch_cd_s = float(sr.get("switch_cooldown_s", 5.0))
        return True

    def _sentry_stance_stats(self, r: RobotState) -> Tuple[float, float, float, float, bool]:
        """Return (speed_mult, dps_mult, defense_bonus, vuln_bonus, cooling_is_penalty) per Table 5-28."""
        st_cfg = self.rules["sentry_stances"][r.stance]
        thresh = float(self.rules.get("sentry_stance_rules", {}).get("decay_threshold_s", 180.0))
        decayed = (
            (r.stance == "mobile" and r.stance_mobile_used_s > thresh)
            or (r.stance == "attack" and r.stance_attack_used_s > thresh)
            or (r.stance == "defense" and r.stance_defense_used_s > thresh)
        )
        spd = float(st_cfg.get("speed_mult_decayed", st_cfg["speed_mult"]) if decayed else st_cfg["speed_mult"])
        dps = float(st_cfg["dps_mult_decayed"] if decayed else st_cfg["dps_mult"])
        def_b = float(st_cfg["defense_bonus_decayed"] if decayed else st_cfg["defense_bonus"])
        vuln_b = float(st_cfg.get("vuln_bonus", 0.0))
        cool_pen = bool(st_cfg.get("cooling_is_penalty", False))
        return spd, dps, def_b, vuln_b, cool_pen

    def buyback_cost_for(self, r: RobotState) -> float:
        """Official Table 5-7: ceil(elapsed / 60) * 80 + level * 20 (Sentry = Lv.1, Infantry = actual level)."""
        ec = self.rules.get("economy", {})
        mins = max(1, math.ceil(max(1.0, self.t) / 60.0))
        level = 1 if r.robot_class == "sentry" else (r.level if r.robot_class == "infantry" else 3)
        return float(mins * float(ec.get("buyback_min_step_cost", 80.0)) + level * float(ec.get("buyback_level_cost", 20.0)))

    def remote_heal_cost_for(self, r: RobotState) -> float:
        """Official Table 5-7: 50 + ceil(elapsed / 60) * 20."""
        ec = self.rules.get("economy", {})
        mins = max(1, math.ceil(max(1.0, self.t) / 60.0))
        return float(ec.get("remote_heal_base_cost", 50.0)) + float(mins * float(ec.get("remote_heal_min_step_cost", 20.0)))

    def is_radar_online(self, team: str) -> bool:
        ts = self.teams[team]
        return ts.radar_coverage > 0.0 and ts.radar_dropout_timer_s <= 0.0

    def is_info_wave_fresh(self, team: str) -> bool:
        """Official RMUC 2027 Sec 5.7.4: True ONLY when radar Info Wave was decoded recently."""
        ts = self.teams[team]
        if not self.is_radar_online(team):
            return False
        timeout = float(self.rules.get("radar_em_waves", {}).get("info_wave_fresh_timeout_s", 4.5))
        return (self.t - ts.info_wave_last_t) <= timeout

    def can_buyback(self, r: RobotState) -> bool:
        ec = self.rules.get("economy", {})
        if not ec.get("enabled", True):
            return False
        if r.alive or r.fault_type == "main_offline":
            return False
        return self.teams[r.team].gold >= self.buyback_cost_for(r)

    def can_remote_heal(self, r: RobotState) -> bool:
        """Official Sec 5.3.1 / Table 5-7: Remote heal requires Out-of-Combat (6s), no pending heal, enough gold."""
        ec = self.rules.get("economy", {})
        if not ec.get("enabled", True):
            return False
        if not r.alive or r.weakened or r.fault_type == "main_offline" or not self.is_out_of_combat(r):
            return False
        if r.remote_heal_pending_s > 0.0:
            return False
        if r.hp / r.max_hp >= 0.78:
            return False
        if r.remote_heal_cooldown_s > 0.0 or r.remote_heal_uses >= int(ec.get("remote_heal_max_uses", 5)):
            return False
        return self.teams[r.team].gold >= self.remote_heal_cost_for(r)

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
        r.barrel_heat = 0.0
        nearest_idx = self.graph.nearest_node_idx(r.x, r.y, exclude_tag=f"forbidden_{r.team}")
        r.current_node_idx = nearest_idx
        r.target_node_idx = nearest_idx

        if r.robot_id == f"{self.agent_team}_sentry":
            self.step_stats["sentry_buyback"] += 1.0
        self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 花费 {cost:.0f} 金币立即买活 (满血无虚弱)!")
        return True

    def execute_remote_heal(self, r: RobotState) -> bool:
        """Official 0x0120 Remote Heal: deducts gold now (50+ceil(t/60)*20), heals 60%*lambda after 6s delay."""
        if not self.can_remote_heal(r):
            return False
        ec = self.rules["economy"]
        cost = self.remote_heal_cost_for(r)
        ts = self.teams[r.team]
        ts.gold -= cost
        ts.gold_spent_remote_heal += cost

        r.remote_heal_pending_s = float(ec.get("remote_heal_delay_s", 6.0))
        r.remote_heal_cooldown_s = float(ec.get("remote_heal_cooldown_s", 30.0))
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
        enemy_sentry_action: Optional[Tuple[int, str, str, int]] = None,
        robot_overrides: Optional[Dict[str, Tuple[int, Optional[str], str, int]]] = None,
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
            "sentry_rune_progress_delta": 0.0,
            "sentry_fortress_breach": 0.0,
            "sentry_breach_progress_delta": 0.0,
            "sentry_breach_in_def": 0.0,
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

        if enemy_sentry_action is not None:
            e_node, e_stance, e_intent, e_econ = enemy_sentry_action
            enemy_sentry = self.robots[f"{self.enemy_team}_sentry"]
            if e_econ == 1:
                self.execute_buyback(enemy_sentry)
            elif e_econ == 2:
                self.execute_remote_heal(enemy_sentry)
            enemy_sentry.target_node_idx = int(e_node)
            self.apply_sentry_stance(enemy_sentry, e_stance)
            if e_intent in ("combat", "siege", "interact"):
                enemy_sentry.fire_intent = e_intent

        override_slots_by_team: Dict[str, set[str]] = {"red": set(), "blue": set()}
        self._manual_econ_robot_ids: set[str] = {f"{self.agent_team}_sentry"}
        if enemy_sentry_action is not None:
            self._manual_econ_robot_ids.add(f"{self.enemy_team}_sentry")
        if robot_overrides:
            for rid, (o_node, o_stance, o_intent, o_econ) in robot_overrides.items():
                if rid not in self.robots:
                    continue
                r_obj = self.robots[rid]
                override_slots_by_team[r_obj.team].add(r_obj.slot)
                self._manual_econ_robot_ids.add(rid)
                if o_econ == 1:
                    self.execute_buyback(r_obj)
                elif o_econ == 2:
                    self.execute_remote_heal(r_obj)
                r_obj.target_node_idx = int(o_node)
                if r_obj.robot_class == "sentry" and o_stance is not None:
                    self.apply_sentry_stance(r_obj, o_stance)
                elif o_stance is not None:
                    r_obj.stance = o_stance
                if o_intent in ("combat", "siege", "interact"):
                    r_obj.fire_intent = o_intent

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
            skip = set(override_slots_by_team[team])
            if team == self.agent_team and not use_director_for_agent_sentry:
                skip.add("sentry")
            if team == self.enemy_team and enemy_sentry_action is not None:
                skip.add("sentry")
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
                    ts.rune_def_bonus = 0.0
                    ts.rune_cooling_mult = 1.0
            ts.fortress_reserve_ammo = self.fortress_reserve_remaining(team)
            if ts.radar_double_vuln_timer_s > 0.0:
                ts.radar_double_vuln_timer_s = max(0.0, ts.radar_double_vuln_timer_s - dt)
            if ts.outpost_buff_disabled_timer_s > 0.0:
                ts.outpost_buff_disabled_timer_s = max(0.0, ts.outpost_buff_disabled_timer_s - dt)
            if ts.base_force_open_timer_s > 0.0:
                ts.base_force_open_timer_s = max(0.0, ts.base_force_open_timer_s - dt)
            if ts.tech_core_cooldown_s > 0.0:
                ts.tech_core_cooldown_s = max(0.0, ts.tech_core_cooldown_s - dt)

        self._tick_faults_and_waves(dt)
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

    def _tick_faults_and_waves(self, dt: float) -> None:
        """Tick Sec 5.1.5 hardware/module faults, Sec 5.7.4 radar dropout & jam waves, Sec 5.2 adaptive armor, and trade EMAs."""
        em_cfg = self.rules.get("radar_em_waves", {})
        aa_cfg = self.rules.get("auto_aim", {})
        jam_max = int(em_cfg.get("jam_wave_max_level", 3))
        jam_probs = em_cfg.get("jam_escalate_prob_per_s", {})
        decay_5s = math.exp(-dt / 5.0)
        decay_15s = math.exp(-dt / 15.0)
        decay_25s = math.exp(-dt / 25.0)
        decay_60s = math.exp(-dt / 60.0)
        decay_90s = math.exp(-dt / 90.0)
        sentry_free_per_min = float(self.rules["robot_classes"]["sentry"].get("supply_free_ammo_per_min", 100.0))

        for team in ("red", "blue"):
            ts = self.teams[team]
            opp_ts = self.teams["blue" if team == "red" else "red"]
            ts.team_hp_loss_ema *= decay_15s
            ts.team_hp_loss_ema_15s *= decay_15s
            ts.team_hp_loss_ema_60s *= decay_60s
            ts.team_ally_deaths_60s_ema *= decay_60s
            ts.team_inf_xp_rate_60s *= decay_60s
            if ts.radar_ghost_active_timer_s > 0.0:
                ts.radar_ghost_active_timer_s = max(0.0, ts.radar_ghost_active_timer_s - dt)

            # Official RMUC 2027 Sec 5.4.2 (p.78): every 60s, Sentry accrues +100 free allowable ammo claimable at OWN_SUPPLY
            s_rob = self.robots.get(f"{team}_sentry")
            if s_rob is not None and sentry_free_per_min > 0.0:
                expected_grants = int(self.t // 60.0)
                if expected_grants > s_rob.sentry_free_ammo_grants:
                    delta_g = expected_grants - s_rob.sentry_free_ammo_grants
                    s_rob.sentry_free_ammo_bank += delta_g * sentry_free_per_min
                    s_rob.sentry_free_ammo_grants = expected_grants

            # Mid-match radar dropout trigger & decay
            if ts.radar_dropout_t >= 0.0 and self.t >= ts.radar_dropout_t:
                ts.radar_dropout_timer_s = ts.radar_dropout_dur_s
                ts.radar_dropout_t = -1.0
                ts.radar_double_vuln_timer_s = 0.0
                self.step_events.append(
                    f"[{self.t:.0f}s] {team.upper()} 雷达突发掉线故障 ({ts.radar_dropout_dur_s:.0f}s)!"
                )
            if ts.radar_dropout_timer_s > 0.0:
                ts.radar_dropout_timer_s = max(0.0, ts.radar_dropout_timer_s - dt)

            # Official Sec 5.7.4: Radar decodes opponent Jam Wave key -> escalates opponent's Jam Wave difficulty
            if self.is_radar_online(team) and opp_ts.jam_wave_level < jam_max:
                p_esc = float(jam_probs.get(ts.radar_profile, 0.0)) * dt
                if p_esc > 0.0 and self.rng.random() < p_esc:
                    opp_ts.jam_wave_level += 1
                    self.step_events.append(
                        f"[{self.t:.0f}s] {team.upper()} 雷达解析干扰波成功，对方干扰波升至 Lv.{opp_ts.jam_wave_level}!"
                    )

            # Official Sec 5.2 Adaptive Armor: every 60s, relative accuracy shifts reinforced armor damage multiplier
            if aa_cfg.get("adaptive_armor_enabled", True) and self.t >= ts.adaptive_armor_next_t:
                interval = float(aa_cfg.get("adaptive_armor_interval_s", 60.0))
                ts.adaptive_armor_next_t += interval
                ratio = ts.team_hit_rate / max(0.10, opp_ts.team_hit_rate)
                # Higher own relative hit rate -> larger reinforced area (0.5x) -> lower incoming damage mult
                raw_mult = 1.0 - 0.16 * math.log(max(0.35, min(2.8, ratio)))
                lo_m = float(aa_cfg.get("adaptive_armor_min_mult", 0.82))
                hi_m = float(aa_cfg.get("adaptive_armor_max_mult", 1.18))
                ts.adaptive_armor_mult = float(np.clip(raw_mult, lo_m, hi_m))

        # Official Sec 5.1.5 mid-match robot faults + multi-scale legal EMA decay
        for r in self.robots.values():
            r.dps_dealt_ema *= decay_15s
            r.dps_taken_ema *= decay_15s
            r.dps_taken_ema_5s *= decay_5s
            r.dps_taken_ema_25s *= decay_25s
            r.dps_taken_ema_90s *= decay_90s
            r.ammo_spent_ema_15s *= decay_15s

            if r.scheduled_fault_t >= 0.0 and self.t >= r.scheduled_fault_t:
                r.fault_type = r.scheduled_fault_type
                r.fault_timer_s = r.scheduled_fault_dur_s
                r.scheduled_fault_t = -1.0
                r.tech_core_progress_s = 0.0
                r.rune_attempt_progress_s = 0.0
                flabel = {
                    "main_offline": "主控异常离线 (断电扣血停复活)",
                    "shooter_locked": "测速模块离线 (发射机构锁定)",
                    "loc_offline": "定位模块离线 (雷达永久精准易伤)",
                }.get(r.fault_type, r.fault_type)
                self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 突发故障: {flabel} ({r.fault_timer_s:.0f}s)!")

            if r.fault_timer_s > 0.0:
                r.fault_timer_s = max(0.0, r.fault_timer_s - dt)
                if r.fault_timer_s <= 0.0:
                    old_f = r.fault_type
                    r.fault_type = "none"
                    self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 故障恢复 ({old_f})!")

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
        manual_ids = getattr(self, "_manual_econ_robot_ids", {f"{self.agent_team}_sentry"})
        for r in self.robots.values():
            if r.robot_id in manual_ids:
                continue
            if not r.alive and self.can_buyback(r) and not self.is_respawn_accelerated(r) and r.respawn_timer_s <= 120.0:
                ts = self.teams[r.team]
                cost = self.buyback_cost_for(r)
                if (ts.gold >= cost + 160.0 and r.respawn_timer_s >= 16.0 and r.buyback_count < 2) or (
                    self.t >= 355.0 and ts.gold >= cost + 50.0 and r.respawn_timer_s >= 12.0
                ):
                    if self.rng.random() < 0.06:
                        self.execute_buyback(r)

    def _tick_fortress_breach(self, dt: float) -> None:
        """Official Sec 5.6.4.9: After 3min & opponent outpost territory captured, holding enemy FORTRESS 10s unfolds base armor!
        Progress pauses/is retained for 3s if breachers leave or die."""
        st = self.rules["structures"]
        rad = float(st.get("fortress_breach_radius_m", 2.0))
        unlock_s = float(st.get("fortress_breach_unlock_s", 180.0))
        req_s = float(st.get("fortress_breach_time_s", 10.0))
        retain_s = float(st.get("fortress_breach_retain_s", 3.0))
        dur_s = float(st.get("fortress_breach_duration_s", 420.0))

        for team in ("red", "blue"):
            opp = "blue" if team == "red" else "red"
            ts = self.teams[team]
            if ts.base_armor_open:
                continue
            opp_terr = self.territories.get(f"{team}_outpost_territory")
            can_breach = (self.t >= unlock_s) and (opp_terr is not None and opp_terr.controller == opp)
            fnode = self.graph.nodes[self.graph.resolve_anchor(team, "OWN_FORTRESS")]

            breachers = [
                r for r in self.robots.values()
                if r.alive and not r.weakened and r.team == opp and math.hypot(r.x - fnode.x, r.y - fnode.y) <= rad
            ]

            if can_breach and breachers:
                ts.fortress_breach_retain_timer_s = retain_s
                ts.fortress_breach_progress_s += dt
                for b in breachers:
                    if b.robot_id == f"{self.agent_team}_sentry":
                        self.step_stats["sentry_breach_progress_delta"] += dt
                        if b.stance in ("defense", "enh_defense"):
                            self.step_stats["sentry_breach_in_def"] += dt
                if ts.fortress_breach_progress_s >= req_s:
                    ts.fortress_breach_progress_s = 0.0
                    ts.fortress_breach_retain_timer_s = 0.0
                    ts.base_armor_open = True
                    ts.base_force_open_timer_s = max(ts.base_force_open_timer_s, dur_s)
                    for b in breachers:
                        b.fortress_breaches += 1
                        if b.robot_id == f"{self.agent_team}_sentry":
                            self.step_stats["sentry_fortress_breach"] += 1.0
                    self.step_events.append(
                        f"[{self.t:.0f}s] {opp.upper()} 占领 {team.upper()} 堡垒满10s，永久展开基地护甲!"
                    )
            else:
                if ts.fortress_breach_retain_timer_s > 0.0:
                    ts.fortress_breach_retain_timer_s = max(0.0, ts.fortress_breach_retain_timer_s - dt)
                else:
                    ts.fortress_breach_progress_s = max(0.0, ts.fortress_breach_progress_s - dt)

    def _tick_radar_double_vuln(self) -> None:
        for team in ("red", "blue"):
            ts = self.teams[team]
            opp = "blue" if team == "red" else "red"
            opp_ts = self.teams[opp]
            if not self.is_radar_online(team):
                continue
            # Official RMUC 2027 p.115: when our jam wave difficulty > opponent's, our radar CANNOT accumulate/trigger vuln!
            # (Note: opp_ts.jam_wave_level is difficulty of opponent's jammer; ts.jam_wave_level is difficulty WE face!)
            if ts.jam_wave_level > opp_ts.jam_wave_level:
                continue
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
        ts.base_min_hp = min(ts.base_min_hp, ts.base_hp)
        ts.fortress_reserve_ammo = self.fortress_reserve_remaining(ts.team)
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
                if r.tunnel_cooling_timer_s <= 0.0:
                    r.crossing_buff_source = "none"
        if r.tunnel_cooling_timer_s > 0.0:
            r.tunnel_cooling_timer_s = max(0.0, r.tunnel_cooling_timer_s - dt)
            if r.tunnel_cooling_timer_s <= 0.0 and r.crossing_buff_timer_s <= 0.0:
                r.crossing_buff_source = "none"
        if r.highway_buff_cd_s > 0.0:
            r.highway_buff_cd_s = max(0.0, r.highway_buff_cd_s - dt)
        r.time_since_combat_s += dt

        # Official RMUC 2027 0x0120 pending Remote Heal (6s delay, scaled by base logistics lambda)
        if r.alive and r.remote_heal_pending_s > 0.0:
            r.remote_heal_pending_s = max(0.0, r.remote_heal_pending_s - dt)
            if r.remote_heal_pending_s <= 0.0:
                lam = self.base_logistics_lambda(r.team)
                heal_frac = float(ec.get("remote_heal_hp_frac", 0.60)) * lam
                r.hp = min(r.max_hp, r.hp + r.max_hp * heal_frac)
                self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 远程回血生效 (+{heal_frac*100:.0f}% HP)!")

        # Official Table 5-4 Main Control Offline: chassis/gimbal/shooter powered down, -5% maxHP/s to 0, respawn bar frozen!
        if r.fault_type == "main_offline" and r.fault_timer_s > 0.0:
            r.is_moving = False
            r.edge_u_idx = None
            r.edge_v_idx = None
            r.tech_core_progress_s = 0.0
            r.rune_attempt_progress_s = 0.0
            r.remote_heal_pending_s = 0.0
            if r.alive:
                drain = 0.05 * r.max_hp * dt
                r.hp = max(0.0, r.hp - drain)
                ts.team_hp_loss_ema += drain / max(1e-3, dt) * (dt / 15.0)
                if r.hp <= 0.0:
                    r.alive = False
                    r.deaths += 1
                    r.respawn_timer_s = max(r.respawn_timer_s, 15.0)
            return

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
                    r.barrel_heat = 0.0
                    nearest_idx = self.graph.nearest_node_idx(r.x, r.y, exclude_tag=f"forbidden_{r.team}")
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

        # Official RMUC 2027 Table 5-28: explicit 17mm barrel heat cooling for Sentry (base 30 heat/s)
        if r.robot_class == "sentry" and r.barrel_heat > 0.0:
            tb_c = self.rules["terrain_buffs"]
            st_cfg_c = self.rules["structures"]
            zone_c = 1.0
            if r.tunnel_cooling_timer_s > 0.0:
                zone_c = max(zone_c, float(tb_c.get("tunnel_cooling_mult", 1.50)))
            if ts.rune_buff_timer_s > 0.0 and ts.rune_cooling_mult > 1.0:
                zone_c = max(zone_c, ts.rune_cooling_mult)
            if self.is_at_own_active_fortress(r):
                delta_c = max(0.0, ts.base_max_hp - ts.base_min_hp)
                w_c = min(
                    float(st_cfg_c.get("fortress_cooling_max_w", 75.0)),
                    math.floor(delta_c / max(1.0, float(st_cfg_c.get("fortress_cooling_div", 80.0)))),
                )
                zone_c = max(zone_c, 1.0 + (w_c / 30.0) * 0.45)
            _, s_dps_c, _, _, cool_pen_c = self._sentry_stance_stats(r)
            cool_mult = (zone_c * s_dps_c) if cool_pen_c else max(zone_c, s_dps_c)
            # Base cooling 30 heat/s * official stance & zone cooling multiplier
            r.barrel_heat = max(0.0, r.barrel_heat - 30.0 * cool_mult * dt)

        # Official RMUC 2027 Table 5-28 cumulative stance & 15s enhanced-stance budget tracking
        if not r.weakened and r.robot_class == "sentry":
            enh_cap = float(self.rules.get("sentry_stance_rules", {}).get("enhanced_budget_s", 15.0))
            if r.stance == "mobile":
                r.stance_mobile_used_s += dt
            elif r.stance == "attack":
                r.stance_attack_used_s += dt
            elif r.stance == "defense":
                r.stance_defense_used_s += dt
            elif r.stance == "enh_mobile":
                r.enh_mobile_used_s += dt
                if r.enh_mobile_used_s >= enh_cap:
                    r.stance = "mobile"
            elif r.stance == "enh_attack":
                r.enh_attack_used_s += dt
                if r.enh_attack_used_s >= enh_cap:
                    r.stance = "attack"
            elif r.stance == "enh_defense":
                r.enh_defense_used_s += dt
                if r.enh_defense_used_s >= enh_cap:
                    r.stance = "defense"

        # Official Sec 5.7.1: Heavy 42mm modular launcher unlock check (Lv.3 OR time formula)
        if r.robot_class == "heavy" and not r.heavy_42mm_unlocked:
            unlock_t = max(
                60.0,
                300.0 - ts.max_base_hp_deficit / 50.0 - (2.0 * ts.max_control_deficit) / 3.0,
            )
            if ts.tech_core_level >= 3 or self.t >= unlock_t:
                r.heavy_42mm_unlocked = True
                hp_gain = max(0.0, 600.0 - r.max_hp)
                r.max_hp = max(r.max_hp, 600.0)
                r.hp = min(r.max_hp, r.hp + hp_gain)
                self.step_events.append(f"[{self.t:.0f}s] {r.team.upper()} 重装解锁模块化 42mm 发射机构 (600 HP)!")

        eff_speed = r.speed_mps
        if r.weakened:
            eff_speed *= float(sr.get("weakened_speed_mult", 0.72))
        elif r.robot_class == "sentry":
            s_spd, _, _, _, _ = self._sentry_stance_stats(r)
            eff_speed *= s_spd
        if r.buyback_speed_boost_timer_s > 0.0:
            eff_speed *= float(ec.get("buyback_speed_boost_mult", 1.35))
        if r.crossing_buff_timer_s > 0.0:
            eff_speed *= 1.0 + float(self.rules["terrain_buffs"]["crossing_speed_bonus"])

        own_assembly_idx = self.graph.resolve_anchor(r.team, "OWN_ASSEMBLY")
        # v8.0 Sim-to-Real Nav Replanning Lag: brief braking overhead [0.08, 0.25]s on target switch (added to edge travel time, never dead-freezing!)
        switched_cmd = (r.last_cmd_target_idx >= 0) and (r.target_node_idx != r.last_cmd_target_idx)
        r.last_cmd_target_idx = r.target_node_idx

        if True:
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
                        # Official Table 5-28 50W vs 150W/200W uphill climb physics for Sentry
                        uphill_factor = 1.0
                        u_n = self.graph.nodes[edge.u_idx]
                        v_n = self.graph.nodes[edge.v_idx]
                        if r.robot_class == "sentry" and not r.weakened and (v_n.z > u_n.z + 0.12):
                            st_cfg = self.rules["sentry_stances"].get(r.stance, self.rules["sentry_stances"]["mobile"])
                            uphill_factor = float(st_cfg.get("uphill_mult", 1.0))
                        replan_pen = self.nav_lag_s if switched_cmd else 0.0
                        r.edge_travel_time_s = max(
                            0.2,
                            edge.distance_m / max(0.3, eff_speed * edge.speed_factor * uphill_factor)
                            + edge.penalty_s
                            + replan_pen,
                        )
                        r.is_moving = True
                        r.rune_attempt_progress_s = 0.0
            if r.edge_v_idx is not None:
                u_node = self.graph.nodes[r.edge_u_idx]
                v_node = self.graph.nodes[r.edge_v_idx]
                # v8.0 Narrow-Choke & Tunnel Body-Blocking Congestion (realistic physical bottleneck!)
                choke_mult = 1.0
                if (
                    r.edge_type in ("tunnel", "vault_tunnel")
                    or "choke" in v_node.tags
                    or "tunnel_entry" in u_node.tags
                ):
                    crowd = sum(
                        1
                        for other in self.robots.values()
                        if other.robot_id != r.robot_id
                        and other.alive
                        and math.hypot(other.x - r.x, other.y - r.y) < 1.65
                    )
                    if crowd == 1:
                        choke_mult = 0.70
                    elif crowd >= 2:
                        choke_mult = 0.50
                r.edge_progress += (dt * choke_mult) / max(0.15, r.edge_travel_time_s)
                if r.edge_progress >= 1.0:
                    r.current_node_idx = r.edge_v_idx
                    r.x, r.y, r.z = v_node.x, v_node.y, v_node.z
                    if r.edge_grants_buff:
                        tb = self.rules["terrain_buffs"]
                        ctype = r.edge_crossing_buff_type
                        had_other_crossing = (
                            r.crossing_buff_source != "none"
                            and r.crossing_buff_source != ctype
                            and (r.crossing_buff_timer_s > 0.0 or (r.crossing_buff_source == "tunnel" and r.tunnel_cooling_timer_s > 0.0))
                        )
                        triggered = False
                        new_def = 0.0
                        new_dur = 0.0
                        if ctype == "tunnel":
                            # Official Table 5-27 Crawl-Tunnel (end-inner-end): 1.5x cooling (120s)
                            r.tunnel_cooling_timer_s = float(tb.get("tunnel_cooling_duration_s", 120.0))
                            new_def = float(tb.get("tunnel_def_bonus", 0.0))
                            new_dur = float(tb.get("tunnel_def_duration_s", 10.0))
                            triggered = True
                        elif ctype == "vault_tunnel":
                            # Official Table 5-27 Vault-Tunnel (end-end): 25% defense (30s)
                            new_def = float(tb.get("vault_tunnel_def_bonus", 0.25))
                            new_dur = float(tb.get("vault_tunnel_duration_s", 30.0))
                            triggered = True
                        elif ctype == "highland":
                            # Official Sec 5.6.4.5 Highland Crossing (low->high): 25% defense (30s)
                            new_def = float(tb.get("highland_cross_def_bonus", 0.25))
                            new_dur = float(tb.get("highland_cross_duration_s", 30.0))
                            triggered = True
                        elif ctype == "highway":
                            # Official Sec 5.6.4.5 Highway Crossing: 25% defense (5s, 15s CD)
                            if r.highway_buff_cd_s <= 0.0:
                                new_def = float(tb.get("highway_cross_def_bonus", 0.25))
                                new_dur = float(tb.get("highway_cross_duration_s", 5.0))
                                r.highway_buff_cd_s = float(tb.get("highway_cross_cooldown_s", 15.0))
                                triggered = True
                        else:
                            new_def = float(tb["crossing_def_bonus"])
                            new_dur = float(tb["crossing_buff_duration_s"])
                            triggered = True

                        if triggered:
                            if had_other_crossing:
                                # Official Sec 5.6.4.5 Combo: chaining 2 distinct crossing buffs -> 50% defense!
                                combo_def = float(tb.get("combo_crossing_def_bonus", 0.50))
                                r.crossing_def_bonus = max(r.crossing_def_bonus, combo_def)
                                eff_dur = new_dur if new_dur > 0.0 else float(tb.get("tunnel_def_duration_s", 10.0))
                                r.crossing_buff_timer_s = max(r.crossing_buff_timer_s, eff_dur)
                            elif new_def > 0.0:
                                r.crossing_def_bonus = max(r.crossing_def_bonus, new_def)
                                r.crossing_buff_timer_s = max(r.crossing_buff_timer_s, new_dur)
                            r.crossing_buff_source = ctype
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
        own_base_node = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_BASE")]
        at_supply = math.hypot(r.x - own_supply_node.x, r.y - own_supply_node.y) <= float(sr["supply_radius_m"])
        at_base_buff = math.hypot(r.x - own_base_node.x, r.y - own_base_node.y) <= float(sr["supply_radius_m"])
        at_vantage = self.is_at_own_vantage(r)
        at_outpost_buff = self.is_at_active_friendly_outpost_buff(r)
        # Official Sec 5.3.2: Weakened can be cured at OWN_SUPPLY, OWN_BASE, OR friendly controlled OWN_OUTPOST!
        at_friendly_outpost_for_cure = False
        if r.weakened:
            for site_team in ("red", "blue"):
                sts = self.teams[site_team]
                terr = self.territories.get(f"{site_team}_outpost_territory")
                fully_owned = (
                    (sts.outpost_alive and sts.outpost_owner == r.team)
                    or (terr is not None and terr.controller == r.team and terr.status == "full_control")
                )
                if fully_owned and sts.outpost_buff_disabled_timer_s <= 0.0:
                    onode = self.graph.nodes[self.graph.resolve_anchor(site_team, "OWN_OUTPOST")]
                    if math.hypot(r.x - onode.x, r.y - onode.y) <= float(sr["supply_radius_m"]):
                        at_friendly_outpost_for_cure = True
                        break

        if r.weakened and (at_supply or at_base_buff or at_friendly_outpost_for_cure):
            r.weakened = False
            min_inv = float(sr.get("respawn_min_invuln_after_cure_s", 10.0))
            r.invuln_timer_s = min(r.invuln_timer_s, max(0.0, min_inv - r.weakened_invuln_elapsed_s))
            if r.robot_id == f"{self.agent_team}_sentry":
                self.step_stats["sentry_cured_weakened"] += 1.0
                cure_loc = "补给区" if at_supply else ("基地" if at_base_buff else "前哨站")
                self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 在{cure_loc}解除虚弱状态")

        def _purchase_ammo_with_team_gold(rate_per_s: float) -> None:
            if r.finite_match_ammo:
                return
            if r.robot_class == "heavy" and not r.heavy_42mm_unlocked:
                return
            target_cap = r.ammo_max if ts.gold >= 320.0 else r.ammo_max * 0.55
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

        lam = self.base_logistics_lambda(r.team)
        if self.t >= float(sr.get("supply_ooc_4min_time_s", 240.0)) and self.is_out_of_combat(r):
            supply_heal_frac = float(sr.get("supply_ooc_4min_heal_frac_per_s", 0.25)) * lam
        else:
            supply_heal_frac = float(sr.get("supply_base_heal_frac_per_s", 0.10)) * lam

        if at_supply:
            r.hp = min(r.max_hp, r.hp + r.max_hp * supply_heal_frac * dt)
            # Official Sec 5.4.2 (p.78): Sentry claims accumulated free +100/min ammo at OWN_SUPPLY (0 gold, capped by hopper!)
            if r.robot_class == "sentry" and r.sentry_free_ammo_bank > 0.5 and r.ammo < r.ammo_max - 0.5:
                claim = min(r.sentry_free_ammo_bank, r.ammo_max - r.ammo)
                r.ammo += claim
                r.sentry_free_ammo_bank -= claim
                self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 在补给区免费领取 {claim:.0f} 发允许发弹量!")
            _purchase_ammo_with_team_gold(float(sr["ammo_per_s"]))
        elif at_outpost_buff:
            # Official Sec 5.3.1: Outpost heal = 50% of current Supply heal rate + non-remote ammo purchase!
            outpost_heal_frac = supply_heal_frac * float(sr.get("outpost_heal_ratio_of_supply", 0.50))
            r.hp = min(r.max_hp, r.hp + r.max_hp * outpost_heal_frac * dt)
            _purchase_ammo_with_team_gold(float(sr["ammo_per_s"]) * 0.80)
        elif at_base_buff or at_vantage:
            # Official Sec 5.6.4.2 / 5.6.4.3: Base Buff & High Vantage Point allow non-remote ammo exchange!
            _purchase_ammo_with_team_gold(float(sr["ammo_per_s"]) * 0.80)

        # Official RMUC 2027 V1.0.0 Tech Core Assembly (Table 5-11 / 5-12 & Sec 5.6.4.7 45s invuln!)
        tc = self.rules["tech_core"]
        eff_max_level = min(int(tc["max_level"]), int(ts.tech_core_cap_level))
        unlock_ts = [float(x) for x in tc.get("unlock_times_s", [0.0, 60.0, 120.0, 180.0])]
        lvl_idx = ts.tech_core_level
        tier_unlocked = (lvl_idx < len(unlock_ts)) and (self.t >= unlock_ts[lvl_idx])
        can_try_next = (ts.tech_core_level < eff_max_level) and tier_unlocked
        if (
            tc["enabled"]
            and not r.weakened
            and r.robot_class == "heavy"
            and can_try_next
            and ts.tech_core_cooldown_s <= 0.0
            and r.current_node_idx == own_assembly_idx
            and not r.is_moving
        ):
            inv_cap = float(tc.get("assembly_invuln_cap_s", 45.0))
            if r.assembly_invuln_used_s < inv_cap:
                r.assembly_invuln_used_s += dt
            time_table = [float(x) for x in tc.get("exchange_times_by_level_s", [14.0, 22.0, 32.0, 42.0])]
            req_time = time_table[min(lvl_idx, len(time_table) - 1)] * max(0.5, ts.tech_core_speed_scale)
            r.tech_core_progress_s += dt
            if r.tech_core_progress_s >= req_time:
                r.tech_core_progress_s = 0.0
                r.tech_core_dmg_taken_window = 0.0
                fail_table = [float(x) for x in tc.get("level_fail_probs", [0.08, 0.16, 0.28, 0.42])]
                fail_p = fail_table[min(lvl_idx, len(fail_table) - 1)]
                if self.rng.random() < fail_p:
                    ts.tech_core_cooldown_s = float(tc.get("retry_cooldown_s", 10.0))
                    mech_dmg_p = float(tc.get("mech_damage_prob_on_fail", 0.22))
                    if (not self.scenario.disable_random_faults) and self.rng.random() < mech_dmg_p:
                        r.heavy_mech_damaged = True
                        ts.tech_core_cap_level = ts.tech_core_level
                        self.step_events.append(
                            f"[{self.t:.0f}s] {r.team.upper()} 重装装配科技核心 Lv.{lvl_idx+1} 碰撞损毁机构 (科技核心锁死于 Lv.{ts.tech_core_level})!"
                        )
                    else:
                        self.step_events.append(f"[{self.t:.0f}s] {r.team.upper()} 重装装配科技核心 Lv.{lvl_idx+1} 失误重试")
                else:
                    ts.tech_core_level += 1
                    r.assembly_invuln_used_s = 0.0  # Official Sec 5.6.4.7: resets to 0 on new highest tier!
                    ts.tech_core_cooldown_s = float(tc["cooldown_s"])
                    inc_table = [float(x) for x in tc.get("level_income_per_10s", [40.0, 20.0, 20.0, 40.0])]
                    add_inc = inc_table[min(lvl_idx, len(inc_table) - 1)]
                    ts.tech_core_income_per_10s += add_inc
                    # Official Table 5-16: Heavy HP upgrades (400 -> 450 -> 500 -> 600) & Lv.3 unlocks 42mm!
                    hp_by_lvl = [400.0, 450.0, 500.0, 600.0, 600.0]
                    new_max_hp = hp_by_lvl[min(ts.tech_core_level, 4)]
                    if new_max_hp > r.max_hp:
                        r.hp = min(new_max_hp, r.hp + (new_max_hp - r.max_hp))
                        r.max_hp = new_max_hp
                    if ts.tech_core_level >= 3 and not r.heavy_42mm_unlocked:
                        r.heavy_42mm_unlocked = True
                    def_note = " +全队25%永久防御!" if ts.tech_core_level == 3 else (" +全队50%永久防御!" if ts.tech_core_level == 4 else "")
                    self.step_events.append(
                        f"[{self.t:.0f}s] {r.team.upper()} 重装完成科技核心 Lv.{ts.tech_core_level} (+{add_inc:.0f}金币/10s{def_note})!"
                    )
        else:
            r.tech_core_progress_s = 0.0
            r.tech_core_dmg_taken_window = 0.0

        # Official RMUC 2027 Small / Large Energy Mechanism Activation (Sec 5.6.3, Table 5-22/23)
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
            rate = 1.15 if r.fire_intent == "interact" else 1.0
            prev_prog = r.rune_attempt_progress_s
            r.rune_attempt_progress_s += dt * rate
            if r.robot_id == f"{self.agent_team}_sentry" and r.rune_attempt_progress_s > max(0.0, prev_prog):
                self.step_stats["sentry_rune_progress_delta"] += r.rune_attempt_progress_s - max(0.0, prev_prog)
            r.ammo = max(0.0, r.ammo - 3.0 * dt)
            if r.rune_attempt_progress_s >= float(rcfg["activation_time_s"]):
                if self.rng.random() < ts.rune_skill:
                    r.rune_attempt_progress_s = 0.0
                    self._rune_claimed_windows.add((r.team, rtype, widx))
                    ts.rune_active_type = rtype
                    xp_cfg = self.rules.get("experience_system", {})
                    if rtype == "small":
                        ts.rune_buff_timer_s = float(rcfg.get("duration_s", 45.0))
                        ts.rune_atk_mult = float(rcfg.get("atk_mult", 1.0))
                        ts.rune_def_bonus = float(rcfg.get("def_bonus", 0.25))
                        ts.rune_cooling_mult = float(rcfg.get("cooling_mult", 1.0))
                        ts.small_rune_bonus_xp_remaining = float(xp_cfg.get("small_rune_bonus_xp_cap", 1200.0))
                    else:
                        if ts.rune_skill >= 0.85:
                            ts.rune_atk_mult, ts.rune_def_bonus, ts.rune_cooling_mult, ts.rune_buff_timer_s = 3.0, 0.50, 5.0, 55.0
                        elif ts.rune_skill >= 0.65:
                            ts.rune_atk_mult, ts.rune_def_bonus, ts.rune_cooling_mult, ts.rune_buff_timer_s = 2.0, 0.25, 3.0, 45.0
                        else:
                            ts.rune_atk_mult, ts.rune_def_bonus, ts.rune_cooling_mult, ts.rune_buff_timer_s = 1.5, 0.25, 2.0, 35.0
                        # Official Sec 5.6.3: Large Rune splits 750 XP equally among alive friendly Infantry!
                        alive_infs = [
                            inf for inf in self.robots.values()
                            if inf.team == r.team and inf.robot_class == "infantry" and inf.alive
                        ]
                        if alive_infs:
                            share = float(xp_cfg.get("large_rune_instant_xp", 750.0)) / len(alive_infs)
                            for inf in alive_infs:
                                self.grant_infantry_xp(inf, share)
                    ts.rune_def_mult = 1.0 / max(0.25, 1.0 - ts.rune_def_bonus)
                    r.runes_activated += 1
                    if r.robot_id == f"{self.agent_team}_sentry":
                        self.step_stats[f"sentry_rune_{rtype}"] += 1.0
                    label = "大能量机关" if rtype == "large" else "小能量机关"
                    self.step_events.append(
                        f"[{self.t:.0f}s] {r.robot_id} 成功激活{label}! ({ts.rune_buff_timer_s:.0f}s)"
                    )
                else:
                    r.rune_attempt_progress_s = -4.0
                    self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 能量机关击打失误 (冷却后可重试)")
        else:
            r.rune_attempt_progress_s = max(0.0, r.rune_attempt_progress_s - dt)

    def _defense_multiplier(self, r: RobotState) -> float:
        """Official RMUC 2027 V1.0.0 Sec 5.6.4.1 non-stacking max() defense & vulnerability calculation."""
        ts = self.teams[r.team]
        opp_ts = self.teams["blue" if r.team == "red" else "red"]
        tb = self.rules["terrain_buffs"]

        # Official Sec 5.6.4.7 / 5.6.4.8: Heavy robot invulnerable during Supply or Assembly (<= 45s cap)
        if r.robot_class == "heavy" and not r.weakened:
            own_sup = self.graph.nodes[self.graph.resolve_anchor(r.team, "OWN_SUPPLY")]
            if math.hypot(r.x - own_sup.x, r.y - own_sup.y) <= float(self.rules["supply_and_respawn"]["supply_radius_m"]):
                return 0.0
            if r.tech_core_progress_s > 0.0 and r.assembly_invuln_used_s < float(self.rules["tech_core"].get("assembly_invuln_cap_s", 45.0)):
                return 0.0

        # Non-stacking MAX across all defense sources (Sec 5.6.4.1)
        max_def = 0.0
        if r.crossing_buff_timer_s > 0.0:
            max_def = max(max_def, r.crossing_def_bonus)
        if self.is_at_central_highland_buff(r):
            max_def = max(max_def, float(tb.get("central_highland_def_bonus", 0.25)))
        if self.is_at_own_base_buff(r):
            max_def = max(max_def, float(tb.get("base_buff_def_bonus", 0.50)))
        if self.is_at_own_vantage(r):
            max_def = max(max_def, float(tb.get("vantage_def_bonus", 0.50)))
        if self.is_at_own_active_fortress(r):
            max_def = max(max_def, float(tb.get("fortress_def_bonus", 0.50)))
        if ts.rune_buff_timer_s > 0.0:
            max_def = max(max_def, ts.rune_def_bonus)
        max_def = max(max_def, self.team_tech_core_def_bonus(r.team))
        # Official Sec 5.7.1: Heavy has 50% defense in first 3min before unlocking 42mm
        if r.robot_class == "heavy" and not r.heavy_42mm_unlocked and self.t < 180.0:
            max_def = max(max_def, float(self.rules["robot_classes"]["heavy"].get("early_def_bonus", 0.50)))

        # Non-stacking MAX across all vulnerability sources (Sec 5.6.4.1 & Sec 5.7.4 Jam Wave suppression)
        max_vuln = 0.0
        if r.robot_class == "sentry":
            _, _, s_def, s_vuln, _ = self._sentry_stance_stats(r)
            max_def = max(max_def, s_def)
            max_vuln = max(max_vuln, s_vuln)
        opp_radar_can_vuln = self.is_radar_online(opp_ts.team) and (opp_ts.jam_wave_level <= ts.jam_wave_level)
        if opp_radar_can_vuln and opp_ts.radar_double_vuln_timer_s > 0.0:
            max_vuln = max(max_vuln, opp_ts.radar_double_vuln_bonus)
        # Official Sec 5.1.5.4: positioning module offline -> enemy radar marks ALWAYS accurate (+20% vuln!)
        if opp_radar_can_vuln and r.fault_type == "loc_offline" and r.fault_timer_s > 0.0:
            max_vuln = max(max_vuln, 0.20)
        if self.is_breaching_enemy_fortress(r):
            max_vuln = max(max_vuln, float(self.rules["structures"].get("fortress_breach_enemy_vuln", 1.00)))

        # Official formula: damage * (1 - max_def + max_vuln) * Sec 5.2 adaptive_armor_mult, floor 0.01 for Enh Def 99% DR!
        mult = max(0.01, 1.0 - max_def + max_vuln)
        if self.rules.get("auto_aim", {}).get("adaptive_armor_enabled", True):
            mult = max(0.01, mult * ts.adaptive_armor_mult)
        if r.edge_type == "tunnel":
            mult *= float(self.rules["combat"]["tunnel_cover_mult"])
        if r.is_moving:
            mult *= float(self.rules["combat"]["moving_evasion_mult"])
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
        opp_terr = self.territories.get(f"{opp_team}_outpost_territory")
        bnode = self.graph.nodes[self.graph.resolve_anchor(opp_team, "OWN_BASE")]
        d = math.hypot(bnode.x - r.x, bnode.y - r.y)
        # Official Sec 5.6.1: Base has 100% def while own Outpost Territory is in FULL control (unless armor forced open!)
        base_invuln = (
            self.rules["structures"]["base_outpost_invuln"]
            and opp_terr is not None
            and opp_terr.controller == opp_team
            and opp_terr.status == "full_control"
            and not opp_ts.base_armor_open
            and opp_ts.base_force_open_timer_s <= 0.0
        )
        if (not base_invuln) and d <= r.attack_range_m and self.graph.has_los(r.x, r.y, r.z, bnode.x, bnode.y, bnode.z):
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
            has_fortress_res = self.is_at_own_active_fortress(r) and self.fortress_reserve_remaining(r.team) > 0.5
            heavy_locked = (r.robot_class == "heavy") and (not r.heavy_42mm_unlocked or r.tech_core_progress_s > 0.0)
            fault_no_fire = (r.fault_timer_s > 0.0) and (r.fault_type in ("main_offline", "shooter_locked"))
            if not r.alive or r.weakened or heavy_locked or fault_no_fire or (r.ammo <= 0.5 and not has_fortress_res):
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
            st_cfg = self.rules["structures"]
            atk_mult = ts.rune_atk_mult
            # Official RMUC 2027 Table 5-28 & Sec 5.6.4.1 cooling interaction:
            # 1) External cooling buffs take max() (non-stacking): tunnel 1.5x, rune 2-5x, fortress +w.
            # 2) Sentry stances with cooling_is_penalty=True (defense/mobile & enhanced versions)
            #    MULTIPLY 1/3 cooling AFTER external cooling buffs!
            # 3) Sentry Attack / Enhanced Attack cooling bonus takes max() with external cooling buffs.
            zone_cooling = 1.0
            if r.tunnel_cooling_timer_s > 0.0:
                zone_cooling = max(zone_cooling, float(tb.get("tunnel_cooling_mult", 1.50)))
            if ts.rune_buff_timer_s > 0.0 and ts.rune_cooling_mult > 1.0:
                zone_cooling = max(zone_cooling, ts.rune_cooling_mult)
            if self.is_at_own_active_fortress(r):
                delta = max(0.0, ts.base_max_hp - ts.base_min_hp)
                w_cool = min(
                    float(st_cfg.get("fortress_cooling_max_w", 75.0)),
                    math.floor(delta / max(1.0, float(st_cfg.get("fortress_cooling_div", 80.0)))),
                )
                # Base cooling rate = 30/s for auto sentry -> +w increases cooling factor by (30+w)/30
                zone_cooling = max(zone_cooling, 1.0 + (w_cool / 30.0) * 0.45)

            if r.robot_class == "sentry":
                _, s_dps, _, _, cool_pen = self._sentry_stance_stats(r)
                if cool_pen:
                    cooling_mult = zone_cooling * s_dps
                else:
                    cooling_mult = max(zone_cooling, s_dps)
                # v8.0 Official Table 5-28 Explicit 17mm Barrel Heat Pool (260 limit, 10 heat/shot):
                # - enh_attack: ZERO heat/shot + 1.80x burst fire rate (true 15s infinite burst!)
                # - attack: high sustained fire scaled by cooling_mult (3x->2x cooling keeps barrel cool)
                # - mobile/defense: 1/3 cooling penalty; cold barrel allows brief +15% burst then throttles to 1/3!
                if r.stance == "enh_attack":
                    eff_fire_mult = max(cooling_mult, 1.80)
                    # Zero heat added in Enhanced Attack!
                else:
                    headroom = max(0.0, 1.0 - r.barrel_heat / max(1.0, r.barrel_heat_limit))
                    # Demand scales with stance cooling authority + brief cold-barrel burst margin
                    burst_demand = cooling_mult * (1.0 + 0.18 * headroom)
                    want_rds = r.ammo_per_s * burst_demand * dt
                    avail_heat = max(0.0, r.barrel_heat_limit - r.barrel_heat)
                    # Heat per shot reflects realistic burst heat load (18 heat/effective-rd under penalty stances)
                    heat_per_rd = 18.0 if cool_pen else 10.0
                    steady_rds = (30.0 * cooling_mult * dt) / heat_per_rd
                    allowed_rds = max(steady_rds, min(want_rds, avail_heat / heat_per_rd))
                    heat_throttle = min(1.0, allowed_rds / max(1e-4, want_rds))
                    r.barrel_heat = min(r.barrel_heat_limit, r.barrel_heat + allowed_rds * heat_per_rd)
                    eff_fire_mult = burst_demand * heat_throttle
                atk_mult *= eff_fire_mult
                ammo_cost = r.ammo_per_s * eff_fire_mult * dt
            else:
                cooling_mult = zone_cooling
                atk_mult *= cooling_mult
                ammo_cost = r.ammo_per_s * dt

            range_factor = 1.0 if dist <= 4.5 else max(0.55, 1.0 - 0.45 * (dist - 4.5) / max(1.0, r.attack_range_m - 4.5))
            # Official Sec 5.6.4.9: occupying own active fortress consumes reserve ammo pool N BEFORE own hopper!
            # 17mm = 1 reserve/rd; 42mm = 10 reserve/rd.
            if self.is_at_own_active_fortress(r):
                res_rem = self.fortress_reserve_remaining(r.team)
                if res_rem > 0.0:
                    res_per_rd = 10.0 if r.robot_class == "heavy" else 1.0
                    rds_from_res = min(ammo_cost, res_rem / res_per_rd)
                    ts.fortress_reserve_ammo_used += rds_from_res * res_per_rd
                    ts.fortress_reserve_ammo = self.fortress_reserve_remaining(r.team)
                    ammo_cost -= rds_from_res
            if ammo_cost > 0.0:
                r.ammo = max(0.0, r.ammo - ammo_cost)
            r.ammo_spent_ema_15s += (r.ammo_per_s * dt) / 15.0
            r.time_since_combat_s = 0.0

            xp_cfg = self.rules.get("experience_system", {})
            # Official Table 5-14: Infantry gains +1 XP per 17mm shot fired!
            if r.robot_class == "infantry":
                self.grant_infantry_xp(r, r.ammo_per_s * dt * float(xp_cfg.get("xp_per_shot", 1.0)))

            def _award_damage_xp(dmg_val: float, xp_per_dmg: float) -> None:
                if dmg_val <= 0.0:
                    return
                raw = dmg_val * xp_per_dmg
                if r.robot_class == "infantry":
                    self.grant_infantry_xp(r, raw)
                elif r.robot_class == "sentry":
                    # Official Table 5-14: 17mm damage from non-XP robot (Sentry) splits across alive friendly Infantry!
                    infs = [
                        inf for inf in self.robots.values()
                        if inf.team == r.team and inf.robot_class == "infantry" and inf.alive
                    ]
                    if infs:
                        share = raw / len(infs)
                        for inf in infs:
                            self.grant_infantry_xp(inf, share)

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
                # Multi-scale legal telemetry (dps_dealt_ema strictly gated by Info Wave in Actor obs!)
                dps_inst = dmg / max(1e-3, dt)
                r.dps_dealt_ema += dps_inst * (dt / 15.0)
                e.dps_taken_ema += dps_inst * (dt / 15.0)
                e.dps_taken_ema_5s += dps_inst * (dt / 5.0)
                e.dps_taken_ema_25s += dps_inst * (dt / 25.0)
                e.dps_taken_ema_90s += dps_inst * (dt / 90.0)
                ets_loss = self.teams[e.team]
                ets_loss.team_hp_loss_ema += dps_inst * (dt / 15.0)
                ets_loss.team_hp_loss_ema_15s += dps_inst * (dt / 15.0)
                ets_loss.team_hp_loss_ema_60s += dps_inst * (dt / 60.0)
                _award_damage_xp(dmg, float(xp_cfg.get("xp_per_robot_dmg", 4.0)))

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
                owner_ts = self.teams[site_ts.outpost_owner]
                # Official Sec 5.6.3 & Table 5-12: Outpost inherits owner's Rune & Tech Core Lv.3/4 defense!
                struct_def = max(
                    owner_ts.rune_def_bonus if owner_ts.rune_buff_timer_s > 0.0 else 0.0,
                    self.team_tech_core_def_bonus(site_ts.outpost_owner),
                )
                dmg = r.dps_structure * atk_mult * range_factor * max(0.25, 1.0 - struct_def) * dt
                site_ts.outpost_hp = max(0.0, site_ts.outpost_hp - dmg)
                r.damage_dealt_structures += dmg
                _award_damage_xp(dmg, float(xp_cfg.get("xp_per_outpost_dmg", 2.0)))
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
                    # Official Table 5-21: destroying an outpost flips full_control -> temp_control (or temp -> full!)
                    terr = self.territories.get(f"{site_team}_outpost_territory")
                    if terr is not None:
                        if terr.controller == site_ts.outpost_owner and terr.status == "full_control":
                            terr.status = "temp_control"
                        elif terr.controller == r.team and terr.status == "temp_control":
                            terr.status = "full_control"
                    r.outposts_destroyed += 1
                    if r.robot_id == f"{self.agent_team}_sentry":
                        self.step_stats["sentry_outpost_destroyed"] += 1.0
                    self.step_events.append(f"[{self.t:.0f}s] {r.robot_id} 击毁了 {site_ts.outpost_owner.upper()} 前哨站!")

            elif kind == "base":
                opp_team = target  # type: ignore[assignment]
                opp_ts = self.teams[opp_team]
                st = self.rules["structures"]
                # Official Sec 5.6.3 & Table 5-12: Base inherits Rune & Tech Core Lv.3/4 defense!
                base_def = max(
                    opp_ts.rune_def_bonus if opp_ts.rune_buff_timer_s > 0.0 else 0.0,
                    self.team_tech_core_def_bonus(opp_team),
                )
                base_mult = max(0.25, 1.0 - base_def)
                if opp_ts.base_armor_open or opp_ts.base_force_open_timer_s > 0.0:
                    base_mult *= float(st["base_armor_open_vuln_mult"])

                dmg = r.dps_structure * atk_mult * range_factor * base_mult * dt
                opp_ts.base_hp = max(0.0, opp_ts.base_hp - dmg)
                r.damage_dealt_structures += dmg
                _award_damage_xp(dmg, float(xp_cfg.get("xp_per_base_dmg", 0.5)))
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
        if victim.robot_class != "sentry":
            self.teams[victim.team].team_ally_deaths_60s_ema += 1.0
        victim.tech_core_progress_s = 0.0
        victim.rune_attempt_progress_s = 0.0
        victim.remote_heal_pending_s = 0.0
        # Official Table 5-26: Terrain-crossing temporary buffs are cleared upon death!
        victim.crossing_buff_timer_s = 0.0
        victim.crossing_def_bonus = 0.0
        victim.crossing_buff_source = "none"
        victim.tunnel_cooling_timer_s = 0.0
        # Official Sec 5.3.2 & Table 5-19: round((10 + elapsed / 10 + 20 * buybacks) / lambda)
        raw_respawn = (
            float(sr["respawn_base_s"])
            + self.t / float(sr.get("respawn_elapsed_div", 10.0))
            + float(sr.get("respawn_buyback_penalty_s", 20.0)) * victim.buyback_count
        )
        lam = self.base_logistics_lambda(victim.team)
        victim.respawn_timer_s = float(min(float(sr["respawn_max_s"]), round(raw_respawn / max(0.5, lam))))
        killer.kills += 1
        # Official Table 5-14: Kill XP = 50 * victim_lvl * (1 + 0.2 * max(0, victim_lvl - killer_lvl))
        xp_cfg = self.rules.get("experience_system", {})
        v_lvl = 1 if victim.robot_class == "sentry" else (victim.level if victim.robot_class == "infantry" else 5)
        if killer.robot_class == "infantry":
            diff = max(0, v_lvl - killer.level)
            kill_xp = float(xp_cfg.get("kill_xp_base", 50.0)) * v_lvl * (1.0 + float(xp_cfg.get("kill_xp_diff_bonus", 0.20)) * diff)
            self.grant_infantry_xp(killer, kill_xp)
        if killer.robot_id == f"{self.agent_team}_sentry":
            self.step_stats["sentry_kills"] += 1.0
        if victim.robot_id == f"{self.agent_team}_sentry":
            self.step_stats["sentry_died"] += 1.0
        self.step_events.append(f"[{self.t:.0f}s] {killer.robot_id} 击毁 {victim.robot_id}")

    def _tick_territories_and_outpost_rebuild(self, dt: float) -> None:
        """Official Sec 5.6.2 (Table 5-20 / 5-21): 2 Outpost Territories & 2 Base Territories.
        5s continuous capture, equal decay on leave, pause on contest;
        holding BOTH Outpost Territories = +1 ctrl/s; holding BOTH Base Territories = +3 ctrl/s."""
        tcfg = self.rules["territory"]
        st = self.rules["structures"]
        rad = float(tcfg["activation_radius_m"])
        cap_s = float(tcfg["capture_time_s"])
        reclaim_s = float(tcfg["reclaim_time_s"])
        decay_mult = float(tcfg.get("decay_rate_mult", 1.0))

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

                        # Official Sec 5.6.1 Outpost Rebuild: flipping a destroyed outpost territory rebuilds at 500 HP!
                        if "outpost" in terr.name:
                            site_ts = self.teams[terr.home_team]
                            if st.get("outpost_rebuild_enabled", True) and not site_ts.outpost_alive:
                                site_ts.outpost_alive = True
                                site_ts.outpost_owner = sole_team
                                site_ts.outpost_hp = float(st.get("outpost_rebuild_hp", 500.0))
                                self.step_events.append(
                                    f"[{self.t:.0f}s] {sole_team.upper()} 重建 {terr.home_team.upper()} 侧前哨站 ({site_ts.outpost_hp:.0f} HP)!"
                                )
                else:
                    terr.capture_progress_s = max(0.0, terr.capture_progress_s - decay_mult * dt)

        # Official Sec 5.6.2 Control Degree accrual:
        r_out = self.territories.get("red_outpost_territory")
        b_out = self.territories.get("blue_outpost_territory")
        if r_out is not None and b_out is not None and r_out.controller == b_out.controller:
            self.teams[r_out.controller].control_degree += float(tcfg.get("control_rate_both_outposts", 1.0)) * dt

        r_base = self.territories.get("red_base_territory")
        b_base = self.territories.get("blue_base_territory")
        if r_base is not None and b_base is not None and r_base.controller == b_base.controller:
            self.teams[r_base.controller].control_degree += float(tcfg.get("control_rate_both_bases", 3.0)) * dt

    def _apply_belief_update(
        self,
        team: str,
        b: EnemyBelief,
        nx: float,
        ny: float,
        is_direct_los: bool,
        is_radar: bool,
        is_info_wave: bool = False,
    ) -> None:
        """Update enemy belief position + compute estimated velocity and base closing speed for `team`."""
        own_base = self.graph.nodes[self.graph.resolve_anchor(team, "OWN_BASE")]
        dt_obs = self.t - b.last_sighting_t
        if 0.3 <= dt_obs <= 6.0 and b.age_s < 6.0:
            raw_vx = (nx - b.est_x) / dt_obs
            raw_vy = (ny - b.est_y) / dt_obs
            alpha = 0.65 if (is_direct_los or is_info_wave) else 0.45
            b.est_vx = float(np.clip(alpha * raw_vx + (1.0 - alpha) * b.est_vx, -4.5, 4.5))
            b.est_vy = float(np.clip(alpha * raw_vy + (1.0 - alpha) * b.est_vy, -4.5, 4.5))
        else:
            b.est_vx = 0.0
            b.est_vy = 0.0

        b.prev_est_x, b.prev_est_y = b.est_x, b.est_y
        b.est_x, b.est_y = nx, ny
        b.last_sighting_t = self.t
        b.age_s = 0.0
        if is_direct_los:
            b.visible_now = True
        if is_radar:
            b.seen_by_radar = True
        if is_info_wave:
            b.seen_by_info_wave = True

        dx = own_base.x - nx
        dy = own_base.y - ny
        dist = math.hypot(dx, dy)
        b.dist_to_own_base = dist
        if dist > 0.1:
            b.base_closing_speed = float(np.clip((b.est_vx * dx + b.est_vy * dy) / dist, -4.5, 4.5))
        else:
            b.base_closing_speed = 0.0

    def _update_sentry_beliefs(self, dt: float) -> None:
        """Strict RMUC 2027 V1.0.0 Perception for BOTH Teams (Self-Play Symmetric):
        - Unconditional: Sentry 9.5m onboard LOS (pos only, NO exact enemy HP!)
        - Conditional 1: Visual Radar upload (delayed, noisy, outlier jumps, ghost base-rush spoofs, dropout)
        - Conditional 2: Sec 5.7.4 Info Wave ('信息波') — ONLY source of enemy exact HP, ammo, buffs, levels, gold!
        """
        fow = self.rules["fog_of_war"]
        rf_cfg = self.rules.get("radar_faults", {})
        em_cfg = self.rules.get("radar_em_waves", {})
        timeout = float(fow["stale_memory_timeout_s"])
        iw_timeout = float(em_cfg.get("info_wave_fresh_timeout_s", 4.5))
        faults_on = rf_cfg.get("enabled", True) and (not self.scenario.disable_random_faults)
        outlier_probs = rf_cfg.get("outlier_prob_by_profile", {})
        ghost_probs = rf_cfg.get("ghost_base_prob_by_profile", {})
        j_lo, j_hi = rf_cfg.get("outlier_jump_range_m", [4.5, 10.0])

        for team in ("red", "blue"):
            opp = "blue" if team == "red" else "red"
            beliefs = self.enemy_beliefs_by_team[team]
            queue = self._delayed_sightings_by_team[team]
            sentry = self.robots[f"{team}_sentry"]
            ts = self.teams[team]
            radar_ok = self.is_radar_online(team)

            for b in beliefs.values():
                b.age_s += dt
                b.visible_now = False
                b.seen_by_radar = False
                b.seen_by_info_wave = False
                b.est_vx *= 0.85
                b.est_vy *= 0.85
                b.base_closing_speed *= 0.85

            # 1. Sentry direct onboard vision LOS (zero latency, zero noise, position + alive presence ONLY)
            for rid, e in self.robots.items():
                if e.team != opp:
                    continue
                b = beliefs[rid]
                if not fow["enabled"]:
                    self._apply_belief_update(team, b, e.x, e.y, is_direct_los=True, is_radar=False)
                    b.est_alive = e.alive
                    continue

                if sentry.alive and e.alive:
                    d = math.hypot(e.x - sentry.x, e.y - sentry.y)
                    if d <= sentry.vision_range_m and self.graph.has_los(sentry.x, sentry.y, sentry.z, e.x, e.y, e.z):
                        self._apply_belief_update(team, b, e.x, e.y, is_direct_los=True, is_radar=False)
                        b.est_alive = True
                        continue

                # 2. Visual Radar Station upload (delayed + Gaussian noise + optional large outlier jump)
                if e.alive and radar_ok and self.rng.random() < ts.radar_coverage:
                    ts.radar_last_packet_t = self.t
                    # Official Sec 5.1.5.4: enemy loc_offline -> our radar always sees exact coordinates!
                    if e.fault_type == "loc_offline" and e.fault_timer_s > 0.0:
                        nx, ny = e.x, e.y
                    elif faults_on and self.rng.random() < float(outlier_probs.get(ts.radar_profile, 0.0)):
                        ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                        jump = float(self.rng.uniform(float(j_lo), float(j_hi)))
                        nx = float(np.clip(e.x + jump * math.cos(ang), 0.5, self.graph.width_m - 0.5))
                        ny = float(np.clip(e.y + jump * math.sin(ang), 0.5, self.graph.height_m - 0.5))
                    else:
                        nx = float(np.clip(e.x + self.rng.normal(0.0, ts.radar_noise_std_m), 0.0, self.graph.width_m))
                        ny = float(np.clip(e.y + self.rng.normal(0.0, ts.radar_noise_std_m), 0.0, self.graph.height_m))
                    queue.append((self.t + ts.radar_delay_s, rid, nx, ny, True))

            # 2b. Phantom Base-Rush Ghost Spoof (faulty radar falsely reports an enemy near OWN_BASE / OWN_FORTRESS!)
            if fow["enabled"] and radar_ok and faults_on:
                g_prob = float(ghost_probs.get(ts.radar_profile, 0.0))
                if g_prob > 0.0 and self.rng.random() < g_prob:
                    non_los = [rid for rid, b in beliefs.items() if not b.visible_now]
                    if non_los:
                        ghost_rid = non_los[int(self.rng.integers(0, len(non_los)))]
                        own_base = self.graph.nodes[self.graph.resolve_anchor(team, "OWN_BASE")]
                        gx = float(np.clip(own_base.x + self.rng.uniform(-2.0, 4.5) * (1.0 if team == "red" else -1.0), 0.5, self.graph.width_m - 0.5))
                        gy = float(np.clip(own_base.y + self.rng.uniform(-3.0, 3.0), 0.5, self.graph.height_m - 0.5))
                        ts.radar_last_packet_t = self.t
                        ts.radar_ghost_active_timer_s = max(ts.radar_ghost_active_timer_s, 6.0)
                        queue.append((self.t + ts.radar_delay_s, ghost_rid, gx, gy, True))

            # Deliver ready delayed visual radar packets (unless radar dropped out mid-flight!)
            remaining = []
            for deliver_t, rid, nx, ny, is_radar in queue:
                if deliver_t <= self.t:
                    if radar_ok:
                        b = beliefs[rid]
                        if not b.visible_now:
                            self._apply_belief_update(team, b, nx, ny, is_direct_los=False, is_radar=is_radar)
                            b.est_alive = True
                else:
                    remaining.append((deliver_t, rid, nx, ny, is_radar))
            self._delayed_sightings_by_team[team] = remaining

            # 3. Official RMUC 2027 Sec 5.7.4 Info Wave ('信息波'):
            #    ONLY when radar is online and decodes Info Wave do we unlock enemy exact HP, pos, ammo, buffs, levels!
            decoded_info_now = (
                radar_ok
                and ts.info_wave_decode_prob > 0.0
                and (self.rng.random() < ts.info_wave_decode_prob)
            )
            if decoded_info_now:
                ts.info_wave_last_t = self.t
                ts.radar_last_packet_t = self.t
                for rid, b in beliefs.items():
                    real_e = self.robots[rid]
                    self._apply_belief_update(
                        team, b, real_e.x, real_e.y,
                        is_direct_los=b.visible_now,
                        is_radar=b.seen_by_radar,
                        is_info_wave=True,
                    )
                    b.has_hp_info = True
                    b.est_alive = real_e.alive
                    b.est_hp_frac = real_e.hp / max(1.0, real_e.max_hp)
                    b.est_weakened = real_e.weakened
                    b.est_ammo_frac = real_e.ammo / max(1.0, real_e.ammo_max)
                    b.est_level = real_e.level

            # 4. Enforce strict permission gating when Info Wave is absent or stale (> 4.5s)!
            info_fresh = radar_ok and ((self.t - ts.info_wave_last_t) <= iw_timeout)
            for rid, b in beliefs.items():
                b.confidence = max(0.0, 1.0 - b.age_s / timeout)
                if not info_fresh:
                    b.has_hp_info = False
                    b.est_hp_frac = 0.0
                    b.est_weakened = False
                    b.est_ammo_frac = 0.0
                    b.est_level = 0
                    # Without Info Wave, est_alive is only known if sighted recently (LOS or visual radar)
                    b.est_alive = b.age_s < 8.0
                elif not b.est_alive:
                    b.est_vx = 0.0
                    b.est_vy = 0.0
                    b.base_closing_speed = 0.0

        self.enemy_beliefs = self.enemy_beliefs_by_team[self.agent_team]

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
            # Official RMUC 2027 Sec 5.8 Win Priority:
            # 1) Base destroyed (handled above) -> 2) Control Degree -> 3) Total Attack Damage -> 4) Total Remaining HP
            rc = self.teams["red"].control_degree
            bc = self.teams["blue"].control_degree
            if abs(rc - bc) > 1e-3:
                self.winner = "red" if rc > bc else "blue"
                self.win_reason = "control_degree"
                return
            red_dmg = sum(r.damage_dealt_robots + r.damage_dealt_structures for r in self.robots.values() if r.team == "red")
            blue_dmg = sum(r.damage_dealt_robots + r.damage_dealt_structures for r in self.robots.values() if r.team == "blue")
            if abs(red_dmg - blue_dmg) > 1e-3:
                self.winner = "red" if red_dmg > blue_dmg else "blue"
                self.win_reason = "total_damage_tiebreak"
                return
            red_hp = sum(r.hp for r in self.robots.values() if r.team == "red" and r.alive) + self.teams["red"].base_hp
            blue_hp = sum(r.hp for r in self.robots.values() if r.team == "blue" and r.alive) + self.teams["blue"].base_hp
            if abs(red_hp - blue_hp) > 1e-3:
                self.winner = "red" if red_hp > blue_hp else "blue"
                self.win_reason = "total_hp_tiebreak"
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
