"""Simulation state dataclasses for RMUC 2027 tactical simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple


@dataclass
class RobotState:
    robot_id: str                # e.g. "red_sentry", "blue_infantry_1"
    team: str                    # "red" or "blue"
    slot: str                    # "heavy", "infantry_1", "infantry_2", "sentry"
    robot_class: str             # "heavy", "infantry", "sentry"
    chassis_config: str          # "standard", "tunnel", "leg", "hybrid"
    capabilities: FrozenSet[str]

    # Spatial state
    x: float
    y: float
    z: float
    current_node_idx: int
    target_node_idx: int
    edge_u_idx: Optional[int] = None
    edge_v_idx: Optional[int] = None
    edge_type: str = "idle"
    edge_progress: float = 0.0   # [0, 1] along active edge
    edge_travel_time_s: float = 0.0
    edge_grants_buff: bool = False
    edge_crossing_buff_type: str = "none"
    is_moving: bool = False

    # Combat & survival stats
    max_hp: float = 250.0
    hp: float = 250.0
    level: int = 1               # Official Sec 5.5: Infantry Lv.1..10 (Sentry=1)
    xp: float = 0.0
    chassis_priority: str = "hp_priority"     # "hp_priority" or "power_priority" (Table 5-17)
    shooter_priority: str = "cooling_priority"  # "cooling_priority" or "burst_priority" (Table 5-18)
    hit_rate: float = 0.40       # Team-correlated auto-aim hit rate (~0.24-0.72)
    base_speed_scale: float = 1.0
    base_dps_scale: float = 1.0
    chassis_hp_mult: float = 1.0
    chassis_spd_mult: float = 1.0
    ammo_max: float = 240.0
    ammo: float = 240.0
    speed_mps: float = 2.5
    dps_robot: float = 60.0
    dps_structure: float = 30.0
    ammo_per_s: float = 10.0
    attack_range_m: float = 7.5
    vision_range_m: float = 9.5

    # Official Sec 5.1.5 mid-match hardware/module faults & 100% legal multi-scale telemetry
    fault_type: str = "none"     # "none", "main_offline", "shooter_locked", "loc_offline"
    fault_timer_s: float = 0.0
    scheduled_fault_t: float = -1.0
    scheduled_fault_type: str = "none"
    scheduled_fault_dur_s: float = 0.0
    heavy_mech_damaged: bool = False  # Official p.89: Heavy collision with Tech Core permanently caps assembly!
    sentry_free_ammo_bank: float = 0.0  # Official Sec 5.4.2 (p.78): +100/min free ammo claimable at OWN_SUPPLY
    sentry_free_ammo_grants: int = 0
    dps_dealt_ema: float = 0.0          # STRICTLY Info-Wave gated in Actor obs (never leaked offline!)
    dps_taken_ema: float = 0.0          # 15s alias kept for compat
    dps_taken_ema_5s: float = 0.0       # Legal 0x0206/0x0201 short-term burst danger (5s)
    dps_taken_ema_25s: float = 0.0      # Legal 0x0206/0x0201 single-skirmish intensity (25s)
    dps_taken_ema_90s: float = 0.0      # Legal 0x0206/0x0201 multi-window match average (90s)
    ammo_spent_ema_15s: float = 0.0     # Legal 0x0208 own firing expenditure rate (rds/s)
    # v8.0 Official 0x0202 17mm Barrel Heat Pool + Sim-to-Real Navigation Execution Lag
    barrel_heat: float = 0.0            # Current 17mm heat (10 heat/shot; 0 heat/shot in enh_attack!)
    barrel_heat_limit: float = 260.0    # Official RMUC 2027 Sentry 17mm heat limit
    nav_replan_lag_s: float = 0.0       # Remaining nav replanning delay on target switch
    last_cmd_target_idx: int = -1       # Tracks target switches for realistic nav lag

    # Status timers
    alive: bool = True
    weakened: bool = False       # Official RMUC: in-place respawn enters Weakened state until reaching OWN_SUPPLY!
    finite_match_ammo: bool = False
    respawn_timer_s: float = 0.0
    invuln_timer_s: float = 0.0
    weakened_invuln_elapsed_s: float = 0.0
    buyback_speed_boost_timer_s: float = 0.0
    buyback_count: int = 0
    remote_heal_cooldown_s: float = 0.0
    remote_heal_pending_s: float = 0.0
    remote_heal_uses: int = 0
    time_since_combat_s: float = 10.0
    crossing_buff_timer_s: float = 0.0
    crossing_def_bonus: float = 0.0
    crossing_buff_source: str = "none"  # Last crossing buff type for Official 50% Combo detection
    tunnel_cooling_timer_s: float = 0.0
    highway_buff_cd_s: float = 0.0
    stance: str = "mobile"       # "mobile"/"attack"/"defense"/"enh_mobile"/"enh_attack"/"enh_defense"
    stance_switch_cd_s: float = 0.0
    stance_mobile_used_s: float = 0.0
    stance_attack_used_s: float = 0.0
    stance_defense_used_s: float = 0.0
    enh_mobile_used_s: float = 0.0
    enh_attack_used_s: float = 0.0
    enh_defense_used_s: float = 0.0
    fire_intent: str = "combat"  # "combat" (robots first) / "siege" (structures first) / "interact" (hold fire for rune/breach/stealth)

    # Heavy robot assembly & tech core exchange state
    assembly_remaining_s: float = 0.0
    assembly_invuln_used_s: float = 0.0
    heavy_42mm_unlocked: bool = False
    tech_core_progress_s: float = 0.0
    tech_core_dmg_taken_window: float = 0.0

    # Rune activation state
    rune_attempt_progress_s: float = 0.0

    # Individual randomized traits & personality archetype for non-RL bots
    archetype: str = "tactical"  # "berserker", "tactical", "opportunist", "camper", "chaotic"
    retreat_hp_frac: float = 0.30
    retreat_ammo_frac: float = 0.12
    aggression_bias: float = 0.50
    improv_timer_s: float = 0.0
    improv_node_idx: Optional[int] = None

    # Metrics
    damage_dealt_robots: float = 0.0
    damage_dealt_structures: float = 0.0
    kills: int = 0
    deaths: int = 0
    special_edges_used: int = 0
    runes_activated: int = 0
    fortress_breaches: int = 0
    outposts_destroyed: int = 0


@dataclass
class TerritoryState:
    name: str
    home_team: str               # "red" or "blue"
    controller: str              # "red" or "blue"
    status: str                  # "full_control" (by home_team) or "temp_control" (by opponent)
    capture_progress_s: float = 0.0
    capturing_team: Optional[str] = None
    contested: bool = False
    buff_node_indices: Tuple[int, int] = (0, 0)


@dataclass
class TeamState:
    team: str
    base_hp: float = 10000.0
    base_max_hp: float = 10000.0
    base_min_hp: float = 10000.0
    base_armor_open: bool = False
    base_force_open_timer_s: float = 0.0
    fortress_breach_progress_s: float = 0.0
    fortress_breach_retain_timer_s: float = 0.0
    fortress_reserve_ammo: float = 100.0
    fortress_reserve_ammo_used: float = 0.0
    outpost_hp: float = 1000.0
    outpost_max_hp: float = 1000.0
    outpost_alive: bool = True
    outpost_owner: str = "red"
    outpost_ever_destroyed: bool = False
    outpost_buff_disabled_timer_s: float = 0.0
    outpost_rebuild_credits: int = 0
    outpost_rebuild_progress_s: float = 0.0
    base_hp_loss_milestone: float = 10000.0

    control_degree: float = 0.0
    max_control_deficit: float = 0.0
    max_base_hp_deficit: float = 0.0

    # Tech Core (Heavy robot -> permanent natural gold/10s economy + Lv.3/4 permanent team def!)
    tech_core_level: int = 0
    tech_core_cap_level: int = 3
    tech_core_speed_scale: float = 1.0
    tech_core_cooldown_s: float = 0.0
    tech_core_income_per_10s: float = 0.0
    tech_core_income_timer_s: float = 0.0
    tech_core_lv4_failed: bool = False
    tech_core_lv4_penalty_timer_s: float = 0.0

    # Shared Team Gold Economy (0x0208 remaining_gold_coin)
    gold: float = 800.0
    gold_earned_total: float = 800.0
    gold_spent_ammo: float = 0.0
    gold_spent_buyback: float = 0.0
    gold_spent_remote_heal: float = 0.0
    next_gold_grant_idx: int = 0

    # Energy Mechanism (Small/Large Rune)
    rune_active_type: Optional[str] = None    # None, "small", "large"
    rune_buff_timer_s: float = 0.0
    rune_atk_mult: float = 1.0
    rune_def_mult: float = 1.0
    rune_def_bonus: float = 0.0
    rune_cooling_mult: float = 1.0
    small_rune_bonus_xp_remaining: float = 0.0
    rune_skill: float = 0.65

    # Dart System (max 4 darts total per match)
    dart_profile: str = "medium"
    dart_hit_prob: float = 0.50
    darts_remaining: int = 4
    dart_hits_landed: int = 0

    # Radar System (Parameterized info quality, EM Info/Jam Waves & Faults)
    radar_profile: str = "medium"
    radar_coverage: float = 0.75
    radar_delay_s: float = 1.0
    radar_noise_std_m: float = 0.75
    radar_double_vuln_charges: int = 2
    radar_double_vuln_timer_s: float = 0.0    # Active vulnerability placed ON enemy team
    radar_double_vuln_mult: float = 1.15
    radar_double_vuln_bonus: float = 0.15
    radar_next_trigger_s: float = 70.0
    radar_last_packet_t: float = -99.0
    radar_dropout_t: float = -1.0
    radar_dropout_dur_s: float = 0.0
    radar_dropout_timer_s: float = 0.0

    # Official RMUC 2027 Sec 5.7.4 Radar EM Waves (Info Wave + Jam Wave)
    info_wave_profile: str = "none"
    info_wave_decode_prob: float = 0.0
    info_wave_last_t: float = -99.0
    jam_wave_level: int = 1

    # Team-Correlated Auto-Aim Hit Rate & Sec 5.2 Adaptive Armor + Legal 0x0003 Multi-Scale Telemetry
    team_hit_rate: float = 0.40
    adaptive_armor_mult: float = 1.0
    adaptive_armor_next_t: float = 60.0
    team_hp_loss_ema: float = 0.0
    team_hp_loss_ema_15s: float = 0.0
    team_hp_loss_ema_60s: float = 0.0
    team_ally_deaths_60s_ema: float = 0.0
    team_inf_xp_rate_60s: float = 0.0
    radar_ghost_active_timer_s: float = 0.0  # Training-only ground-truth flag for Auxiliary Head!

    # Playbook tracking
    active_play: str = "dual_infantry_central_rush"
    play_elapsed_s: float = 0.0
    play_switches: int = 0
    ally_coop_rate: float = 0.60


@dataclass
class EnemyBelief:
    """Strict RMUC 2027 POMDP belief about one enemy robot (Self LOS + Radar + Conditional Info Wave)."""
    robot_id: str
    slot: str
    chassis_config: str
    visible_now: bool = False
    seen_by_radar: bool = False
    seen_by_info_wave: bool = False
    has_hp_info: bool = False        # True ONLY when Sec 5.7.4 Info Wave is fresh!
    est_x: float = 0.0
    est_y: float = 0.0
    prev_est_x: float = 0.0
    prev_est_y: float = 0.0
    est_vx: float = 0.0              # Estimated velocity from consecutive radar/LOS sightings (m/s)
    est_vy: float = 0.0
    dist_to_own_base: float = 24.0
    base_closing_speed: float = 0.0  # > 0 means enemy is actively moving toward our base!
    last_sighting_t: float = -10.0
    est_hp_frac: float = 0.0         # Masked to 0.0 when Info Wave is unavailable!
    est_alive: bool = False
    est_weakened: bool = False
    est_ammo_frac: float = 0.0
    est_level: int = 0               # 0 = unknown unless Info Wave is fresh!
    age_s: float = 99.0
    confidence: float = 0.0


@dataclass
class ActiveCombatLine:
    attacker_id: str
    target_id: str
    ax: float
    ay: float
    tx: float
    ty: float
    kind: str = "gunfire"        # "gunfire", "siege", "dart"


@dataclass
class MatchSnapshot:
    """Lightweight frame recorded for 2D visualization and post-match analytics."""
    t: float
    robots: List[dict]
    teams: Dict[str, dict]
    territories: Dict[str, dict]
    combat_lines: List[dict]
    events: List[str]
    rune_window: Optional[str]
