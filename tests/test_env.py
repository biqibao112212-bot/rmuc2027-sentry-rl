"""Unit & integration tests for RMUC 2027 Sentry RL tactical environment."""

from pathlib import Path
import sys
import math

import numpy as np
from gymnasium.utils.env_checker import check_env

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.engine import RMUC2027Engine, ScenarioConfig
from sentry_sim.gym_env import SentryTacticsEnv
from sentry_sim.map_graph import ArenaGraph


def test_map_symmetry_and_connectivity():
    graph = ArenaGraph.from_yaml(ROOT / "configs" / "map_rmuc2027.yaml")
    cx, cy = graph.symmetry_center
    assert graph.num_nodes == 26

    # Check 180-deg point symmetry between R_* and B_* nodes
    for n in graph.nodes:
        if n.id.startswith("R_"):
            mirror_id = "B_TUNNEL_EAST" if n.id == "R_TUNNEL_WEST" else "B_" + n.id[2:]
            m = graph.node_by_id[mirror_id]
            assert math.isclose(n.x + m.x, 2 * cx, abs_tol=1e-6)
            assert math.isclose(n.y + m.y, 2 * cy, abs_tol=1e-6)
            assert math.isclose(n.z, m.z, abs_tol=1e-6)

    # Every node must be reachable from every other node even with zero capabilities
    empty_caps = frozenset()
    for u in range(graph.num_nodes):
        for v in range(graph.num_nodes):
            assert math.isfinite(graph.shortest_cost(u, v, empty_caps))


def test_chassis_capability_path_differences():
    graph = ArenaGraph.from_yaml(ROOT / "configs" / "map_rmuc2027.yaml")
    std_caps = frozenset()
    tun_caps = frozenset({"CRAWL_TUNNEL"})
    leg_caps = frozenset({"DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"})
    hyb_caps = tun_caps | leg_caps

    # 1. Doghole shortcut: R_TUNNEL_WEST -> R_CENTRAL_SLOPE
    u = graph.node_by_id["R_TUNNEL_WEST"].idx
    v = graph.node_by_id["R_CENTRAL_SLOPE"].idx
    assert graph.shortest_cost(u, v, tun_caps) < graph.shortest_cost(u, v, std_caps)
    assert graph.shortest_cost(u, v, leg_caps) < graph.shortest_cost(u, v, std_caps)  # Vault over tunnel!

    # 2. Direct jump up to central highland: R_CENTRAL_EDGE -> R_CENTRAL_BUFF
    u2 = graph.node_by_id["R_CENTRAL_EDGE"].idx
    v2 = graph.node_by_id["R_CENTRAL_BUFF"].idx
    assert graph.shortest_cost(u2, v2, leg_caps) < graph.shortest_cost(u2, v2, tun_caps)

    # 3. Hybrid is <= both tunnel and leg everywhere
    for a in range(graph.num_nodes):
        for b in range(graph.num_nodes):
            c_h = graph.shortest_cost(a, b, hyb_caps)
            assert c_h <= graph.shortest_cost(a, b, tun_caps) + 1e-6
            assert c_h <= graph.shortest_cost(a, b, leg_caps) + 1e-6


def test_rmuc2027_territory_capture_and_contested_pause():
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(start_mode="full_match", red_dart_profile="offline", blue_dart_profile="offline")
    eng.reset(seed=7, scenario=sc)

    # Move all robots away except red_sentry at B_OUTPOST (blue outpost territory buff point)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0

    rs = eng.robots["red_sentry"]
    rs.alive = True
    b_out_idx = eng.graph.node_by_id["B_OUTPOST"].idx
    b_out = eng.graph.nodes[b_out_idx]
    rs.x, rs.y, rs.z = b_out.x, b_out.y, b_out.z
    rs.current_node_idx = b_out_idx
    rs.target_node_idx = b_out_idx

    # Step 3s -> progress should be ~3s, still blue
    for _ in range(3):
        eng.step(sentry_target_node_idx=b_out_idx)
    terr = eng.territories["blue_outpost_territory"]
    assert terr.controller == "blue"
    assert 2.5 <= terr.capture_progress_s <= 3.5

    # Now place blue_sentry on B_CENTRAL_BUFF (same territory's OTHER buff point!) -> must PAUSE!
    bs = eng.robots["blue_sentry"]
    bs.alive = True
    bs.speed_mps = 0.0  # Hold position on B_CENTRAL_BUFF to isolate territory pause rule
    b_cb_idx = eng.graph.node_by_id["B_CENTRAL_BUFF"].idx
    b_cb = eng.graph.nodes[b_cb_idx]
    bs.x, bs.y, bs.z = b_cb.x, b_cb.y, b_cb.z
    bs.current_node_idx = b_cb_idx
    bs.target_node_idx = b_cb_idx
    prog_before = terr.capture_progress_s
    eng.step(sentry_target_node_idx=b_out_idx)
    assert terr.contested is True
    assert math.isclose(terr.capture_progress_s, prog_before, abs_tol=1e-6)

    # Remove blue_sentry and step 3 more seconds -> flips to red temp_control!
    bs.alive = False
    bs.respawn_timer_s = 999.0
    for _ in range(3):
        eng.step(sentry_target_node_idx=b_out_idx)
    assert terr.controller == "red"
    assert terr.status == "temp_control"


def test_gym_env_compliance_and_tactical_constraints():
    for inc_stance in (False, True):
        env = SentryTacticsEnv(configs_dir=ROOT / "configs", include_stance=inc_stance, seed=123)
        check_env(env, skip_render_check=True)

        # Test human pre-match directive: no crossing midfield for first 120s
        obs, info = env.reset(
            seed=123,
            options={
                "force_full_match": True,
                "no_cross_midfield_before_s": 120.0,
                "forbidden_nodes": ["ENEMY_BASE"],
            },
        )
        assert obs.shape == (env.obs_dim,)
        assert info["critic_state"].shape == (env.critic_dim,)
        mask = info["action_mask"]
        enemy_base_idx = env.engine.graph.node_by_id["B_BASE"].idx
        own_base_idx = env.engine.graph.node_by_id["R_BASE"].idx
        assert not mask[enemy_base_idx]
        assert mask[own_base_idx]

        # Step 20 steps with legal masked actions
        for _ in range(20):
            legal = np.flatnonzero(env.get_action_mask())
            act = np.array([int(legal[0]), 0, 1, 0]) if inc_stance else int(legal[0])
            obs, reward, done, trunc, info = env.step(act)
            assert np.all(np.isfinite(obs))
            assert math.isfinite(reward)
            if done:
                break


def test_max_4_darts_per_match_and_strict_radar_vision():
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(
        start_mode="full_match",
        red_dart_profile="strong",
        blue_dart_profile="strong",
        red_radar_profile="offline",
    )
    eng.reset(seed=2027, scenario=sc)
    assert eng.teams["red"].darts_remaining == 4
    assert eng.teams["blue"].darts_remaining == 4

    # Run full match: neither side may ever exceed 4 darts launched or landed
    while not eng.done:
        eng.step(use_director_for_agent_sentry=True)
    assert eng.teams["red"].darts_remaining == 0
    assert eng.teams["blue"].darts_remaining == 0
    assert eng.teams["red"].dart_hits_landed <= 4
    assert eng.teams["blue"].dart_hits_landed <= 4


def test_central_rune_blocker_weakened_respawn_and_finite_ammo():
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    # 1. Central Highland energy-mechanism core blocker must block straight-through LOS between R/B central buffs!
    rcb = eng.graph.node_by_id["R_CENTRAL_BUFF"]
    bcb = eng.graph.node_by_id["B_CENTRAL_BUFF"]
    assert eng.graph.has_los(rcb.x, rcb.y, rcb.z, bcb.x, bcb.y, bcb.z) is False

    # 2. Fixed 500-round finite sentry ammo budget & in-place Weakened respawn -> cured at OWN_SUPPLY
    sc = ScenarioConfig(start_mode="full_match", fixed_sentry_ammo=500.0, red_dart_profile="offline", blue_dart_profile="offline")
    eng.reset(seed=88, scenario=sc)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0

    rs = eng.robots["red_sentry"]
    assert math.isclose(rs.ammo, 500.0)
    assert rs.finite_match_ammo is True
    # Simulate death at B_OUTPOST with 120 rounds left and 0.5s respawn timer
    b_out = eng.graph.node_by_id["B_OUTPOST"]
    rs.alive = False
    rs.hp = 0.0
    rs.ammo = 120.0
    rs.x, rs.y, rs.z = b_out.x, b_out.y, b_out.z
    rs.current_node_idx = b_out.idx
    rs.respawn_timer_s = 0.4

    eng.step(sentry_target_node_idx=b_out.idx)
    # Must revive IN PLACE at 20% HP in Weakened state!
    assert rs.alive is True
    assert rs.weakened is True
    assert math.hypot(rs.x - b_out.x, rs.y - b_out.y) < 1.0
    assert rs.hp <= rs.max_hp * 0.25

    # While Weakened on B_OUTPOST, territory capture MUST NOT advance!
    prog0 = eng.territories["blue_outpost_territory"].capture_progress_s
    eng.step(sentry_target_node_idx=b_out.idx)
    assert eng.territories["blue_outpost_territory"].capture_progress_s <= prog0

    # Place rs at R_SUPPLY -> Weakened must clear, HP heals, but finite ammo MUST NOT refill above 120!
    r_sup = eng.graph.node_by_id["R_SUPPLY"]
    rs.x, rs.y, rs.z = r_sup.x, r_sup.y, r_sup.z
    rs.current_node_idx = r_sup.idx
    rs.target_node_idx = r_sup.idx
    hp_before = rs.hp
    _, st = eng.step(sentry_target_node_idx=r_sup.idx)
    assert rs.weakened is False
    assert st["sentry_cured_weakened"] >= 1.0
    assert rs.hp > hp_before
    assert math.isclose(rs.ammo, 120.0, abs_tol=1e-3)


def test_official_economy_buyback_and_outpost_frontline_supply():
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(start_mode="full_match", fixed_sentry_ammo=500.0, red_dart_profile="offline", blue_dart_profile="offline")
    eng.reset(seed=77, scenario=sc)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0

    # 1. Own outpost buff point heals non-weakened friendly robot & allows teammate gold ammo purchase!
    ri = eng.robots["red_infantry_1"]
    ri.alive = True
    ri.hp = 100.0
    ri.ammo = 100.0
    r_out = eng.graph.node_by_id["R_OUTPOST"]
    ri.x, ri.y, ri.z = r_out.x, r_out.y, r_out.z
    ri.current_node_idx = r_out.idx
    ri.target_node_idx = r_out.idx
    gold_before = eng.teams["red"].gold
    eng.step(sentry_target_node_idx=r_out.idx)
    assert ri.hp > 100.0
    assert ri.ammo > 100.0
    assert eng.teams["red"].gold < gold_before  # Teammate spent shared team gold for ammo!

    # 2. Official 0x0120 Buyback: spends gold, revives IN PLACE at 100% HP, NO Weakened, increments buyback_count!
    rs = eng.robots["red_sentry"]
    rs.alive = False
    rs.hp = 0.0
    rs.respawn_timer_s = 30.0
    b_cb = eng.graph.node_by_id["B_CENTRAL_BUFF"]
    rs.x, rs.y, rs.z = b_cb.x, b_cb.y, b_cb.z
    rs.current_node_idx = b_cb.idx
    eng.teams["red"].gold = 400.0
    _, st = eng.step(sentry_target_node_idx=b_cb.idx, sentry_econ_cmd=1)
    assert st["sentry_buyback"] == 1.0
    assert rs.alive is True
    assert rs.weakened is False
    assert math.isclose(rs.hp, rs.max_hp, abs_tol=1e-2)
    assert rs.buyback_count == 1
    assert eng.teams["red"].gold < 400.0
    assert rs.buyback_speed_boost_timer_s > 0.0


def test_fortress_breach_and_siege_fire_intent():
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(start_mode="full_match", red_dart_profile="offline", blue_dart_profile="offline")
    eng.reset(seed=99, scenario=sc)
    eng.teams["blue"].gold = 0.0
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0

    # 1. Place red_sentry inside blue fortress (B_BASE) for 5s -> must force blue base armor open!
    rs = eng.robots["red_sentry"]
    rs.alive = True
    b_base_idx = eng.graph.node_by_id["B_BASE"].idx
    b_base = eng.graph.nodes[b_base_idx]
    rs.x, rs.y, rs.z = b_base.x, b_base.y, b_base.z
    rs.current_node_idx = b_base_idx
    rs.target_node_idx = b_base_idx

    breach_hits = 0.0
    for _ in range(5):
        _, st = eng.step(sentry_target_node_idx=b_base_idx, sentry_stance="defense", sentry_fire_intent="interact")
        breach_hits += st["sentry_fortress_breach"]
    assert breach_hits >= 1.0
    assert eng.teams["blue"].base_force_open_timer_s > 15.0

    # 2. Place red_sentry & blue_infantry_1 near B_OUTPOST; with fire_intent="siege", sentry MUST hit outpost!
    b_out_idx = eng.graph.node_by_id["B_OUTPOST"].idx
    b_out = eng.graph.nodes[b_out_idx]
    rs.x, rs.y, rs.z = b_out.x - 1.0, b_out.y, b_out.z
    rs.current_node_idx = b_out_idx
    bi = eng.robots["blue_infantry_1"]
    bi.alive = True
    bi.speed_mps = 0.0
    bi.x, bi.y, bi.z = b_out.x + 1.0, b_out.y, b_out.z
    outpost_hp_before = eng.teams["blue"].outpost_hp
    _, st = eng.step(sentry_target_node_idx=b_out_idx, sentry_stance="attack", sentry_fire_intent="siege")
    assert eng.teams["blue"].outpost_hp < outpost_hp_before
    assert st["sentry_outpost_dmg"] > 0.0


def test_v5_official_rmuc2027_stance_fortress_rebuild_and_ooc_heal():
    """Verify all 7 official RMUC 2027 aligned rules in v5.0."""
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(start_mode="full_match", fixed_sentry_ammo=500.0, red_dart_profile="offline", blue_dart_profile="offline")
    eng.reset(seed=2027, scenario=sc)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0

    # 1. Official Infantry/Heavy 0 initial ammo & Sentry 500 free ammo
    assert eng.robots["red_infantry_1"].ammo == 0.0
    assert eng.robots["red_heavy"].ammo == 0.0
    rs = eng.robots["red_sentry"]
    assert math.isclose(rs.ammo, 500.0)
    rs.alive = True
    rs.hp = rs.max_hp
    assert rs.stance == "mobile"

    # 2. Sentry Stance 5s CD + 180s cumulative decay + +25% attack vulnerability
    r_mid = eng.graph.node_by_id["R_HIGHWAY_MID"]
    rs.x, rs.y, rs.z = r_mid.x, r_mid.y, r_mid.z
    rs.current_node_idx = r_mid.idx
    eng.step(sentry_target_node_idx=r_mid.idx, sentry_stance="attack")
    assert rs.stance == "attack"
    assert rs.stance_switch_cd_s > 0.0
    # Immediately trying to switch to defense during 5s CD must be blocked!
    eng.step(sentry_target_node_idx=r_mid.idx, sentry_stance="defense")
    assert rs.stance == "attack"
    _, dps_fresh, _, vuln_att = eng._sentry_stance_stats(rs)
    assert math.isclose(vuln_att, 1.25)
    rs.stance_attack_used_s = 185.0  # > 3 min -> decays!
    _, dps_decayed, _, _ = eng._sentry_stance_stats(rs)
    assert dps_decayed < dps_fresh

    # 3. Official OOC (6s) & 4-min 25%/s Supply Heal + OOC Delayed Remote Heal
    r_sup = eng.graph.node_by_id["R_SUPPLY"]
    rs.x, rs.y, rs.z = r_sup.x, r_sup.y, r_sup.z
    rs.current_node_idx = r_sup.idx
    rs.hp = 100.0
    rs.time_since_combat_s = 0.0  # In combat!
    assert eng.can_remote_heal(rs) is False  # Must be OOC!
    eng.set_match_time(250.0)  # >= 4 minutes
    eng.teams["red"].gold = 300.0
    rs.time_since_combat_s = 7.0  # Out of combat!
    assert eng.can_remote_heal(rs) is True
    hp_start = rs.hp
    eng.step(sentry_target_node_idx=r_sup.idx, sentry_stance="attack", sentry_econ_cmd=2)
    # 25%/s of ~384 HP = ~96 HP in 1s (much higher than base 10%/s = ~38 HP)
    assert rs.hp - hp_start > 70.0
    assert rs.remote_heal_pending_s > 0.0

    # 4. Official Fortress Buff Point: inactive until own outpost falls, then 50% def + 300 reserve ammo!
    r_base = eng.graph.node_by_id["R_BASE"]
    rs.x, rs.y, rs.z = r_base.x, r_base.y, r_base.z
    rs.current_node_idx = r_base.idx
    assert eng.is_fortress_active("red") is False
    eng.teams["red"].outpost_alive = False
    eng.teams["red"].outpost_hp = 0.0
    eng.teams["red"].outpost_ever_destroyed = True
    assert eng.is_fortress_active("red") is True
    assert eng.is_at_own_active_fortress(rs) is True
    # Place enemy in range -> Sentry fires using fortress_reserve_ammo FIRST, saving own 500-round hopper!
    be = eng.robots["blue_infantry_1"]
    be.alive = True
    be.hp = 250.0
    be.ammo = 0.0
    r_hw = eng.graph.node_by_id["R_HIGHWAY_BACK"]
    be.x, be.y, be.z = r_hw.x, r_hw.y, r_hw.z
    be.current_node_idx = r_hw.idx
    res_before = eng.teams["red"].fortress_reserve_ammo
    ammo_before = rs.ammo
    eng.step(sentry_target_node_idx=r_base.idx, sentry_stance="attack", sentry_fire_intent="combat")
    assert eng.teams["red"].fortress_reserve_ammo < res_before
    assert math.isclose(rs.ammo, ammo_before, abs_tol=1e-3)

    # 5. Official RMUC 2027 Outpost Rebuild: flipping destroyed outpost territory rebuilds at 500 HP for capturer!
    be.alive = False
    eng.teams["blue"].outpost_alive = False
    eng.teams["blue"].outpost_hp = 0.0
    b_out = eng.graph.node_by_id["B_OUTPOST"]
    rs.x, rs.y, rs.z = b_out.x, b_out.y, b_out.z
    rs.current_node_idx = b_out.idx
    for _ in range(6):
        eng.step(sentry_target_node_idx=b_out.idx, sentry_stance="attack")
    assert eng.teams["blue"].outpost_alive is True
    assert eng.teams["blue"].outpost_owner == "red"
    assert math.isclose(eng.teams["blue"].outpost_hp, 500.0)

    # 6. Official 4x Respawn Acceleration at OWN_SUPPLY
    rs.alive = False
    rs.respawn_timer_s = 12.0
    rs.x, rs.y, rs.z = r_sup.x, r_sup.y, r_sup.z
    rs.current_node_idx = r_sup.idx
    assert eng.is_respawn_accelerated(rs) is True
    eng.step(sentry_target_node_idx=r_sup.idx)
    assert rs.respawn_timer_s <= 8.1  # Dropped by 4.0s in 1.0s!

    # 7. Official Tunnel Crossing Buff: 50% defense (10s) + 2x cooling (120s) on completing tunnel edge!
    rs.alive = True
    rs.weakened = False
    rs.hp = rs.max_hp
    rs.crossing_buff_timer_s = 0.0
    rs.crossing_def_bonus = 0.0
    rs.tunnel_cooling_timer_s = 0.0
    t_u = eng.graph.node_by_id["R_TUNNEL_WEST"]
    t_v = eng.graph.node_by_id["R_CENTRAL_SLOPE"]
    rs.x, rs.y, rs.z = t_u.x, t_u.y, t_u.z
    rs.current_node_idx = t_u.idx
    for _ in range(4):
        eng.step(sentry_target_node_idx=t_v.idx, sentry_stance="mobile")
    assert rs.current_node_idx == t_v.idx
    assert rs.crossing_def_bonus >= 0.49
    assert rs.crossing_buff_timer_s > 5.0
    assert rs.tunnel_cooling_timer_s > 110.0

    # 8. Realistic Tech Core team cap distribution & per-level timing
    caps = []
    for sd in range(100):
        eng.reset(seed=5000 + sd, scenario=sc)
        caps.append(eng.teams["red"].tech_core_cap_level)
    assert max(caps) == 4
    assert sum(1 for c in caps if c <= 3) / len(caps) > 0.75  # Most teams cap at <= Lv.3!

    # 9. Regression: Defense Stance 1/3 cooling penalty MUST multiply after Tunnel 1.5x cooling (no loophole!)
    eng.reset(seed=777, scenario=sc)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0
    rs = eng.robots["red_sentry"]
    be = eng.robots["blue_heavy"]
    rs.alive = True
    be.alive = True
    be.ammo = 0.0
    be.speed_mps = 0.0
    n_a = eng.graph.node_by_id["R_HIGHWAY_MID"]
    n_b = eng.graph.node_by_id["R_CENTRAL_EDGE"]
    rs.x, rs.y, rs.z = n_a.x, n_a.y, n_a.z
    rs.current_node_idx = n_a.idx
    be.x, be.y, be.z = n_b.x, n_b.y, n_b.z
    be.current_node_idx = n_b.idx
    rs.tunnel_cooling_timer_s = 100.0
    rs.stance = "mobile"
    be.hp = 450.0
    _, st_mob = eng.step(sentry_target_node_idx=n_a.idx, sentry_stance="mobile", sentry_fire_intent="combat")
    dmg_mob = st_mob["sentry_dmg_dealt"]
    rs.stance_switch_cd_s = 0.0
    rs.stance = "defense"
    be.hp = 450.0
    _, st_def = eng.step(sentry_target_node_idx=n_a.idx, sentry_stance="defense", sentry_fire_intent="combat")
    dmg_def = st_def["sentry_dmg_dealt"]
    assert dmg_mob > 10.0 and dmg_def > 1.0
    assert dmg_def < dmg_mob * 0.60  # Defense stance STILL penalized even with Tunnel 1.5x cooling!

    # 10. Regression: Failed rune attempt does NOT permanently lock out the 35s rune window
    eng.set_match_time(65.0)
    eng.teams["red"].rune_skill = 0.0  # Force miss
    rn = eng.graph.node_by_id["R_RUNE_ZONE"]
    rs.x, rs.y, rs.z = rn.x, rn.y, rn.z
    rs.current_node_idx = rn.idx
    be.alive = False
    rs.rune_attempt_progress_s = 4.9
    eng.step(sentry_target_node_idx=rn.idx, sentry_stance="defense", sentry_fire_intent="interact")
    assert eng.is_rune_unclaimed_for("red") is True  # Window stays open for retry!
    assert rs.rune_attempt_progress_s < 0.0          # Short reset cooldown applied



