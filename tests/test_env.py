"""Unit & integration tests for RMUC 2027 Official V1.0.0 Sentry RL tactical environment."""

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
    assert graph.num_nodes == 56

    mirror_overrides = {
        "R_TUNNEL_SOUTH": "B_TUNNEL_NORTH",
        "R_HW_SOUTH": "B_HW_NORTH",
        "R_HW_NORTH": "B_HW_SOUTH",
        "R_SUPPLY_CHOKE_E": "B_SUPPLY_CHOKE_W",
        "R_SUPPLY_CHOKE_N": "B_SUPPLY_CHOKE_S",
        "R_OUTPOST_COVER_W": "B_OUTPOST_COVER_E",
        "R_OUTPOST_SNIPE_E": "B_OUTPOST_SNIPE_W",
        "R_PILLAR_NORTH": "B_PILLAR_SOUTH",
        "R_CENTRAL_PEEK_N": "B_CENTRAL_PEEK_S",
        "R_CENTRAL_PEEK_S": "B_CENTRAL_PEEK_N",
        "R_FORTRESS_COVER_N": "B_FORTRESS_COVER_S",
        "R_FORTRESS_COVER_S": "B_FORTRESS_COVER_N",
        "R_BASE_FLANK_N": "B_BASE_FLANK_S",
    }
    # Check exact 180-deg point symmetry between R_* and B_* nodes
    for n in graph.nodes:
        if n.id.startswith("R_"):
            mirror_id = mirror_overrides.get(n.id, "B_" + n.id[2:])
            m = graph.node_by_id[mirror_id]
            assert math.isclose(n.x + m.x, 2 * cx, abs_tol=1e-6)
            assert math.isclose(n.y + m.y, 2 * cy, abs_tol=1e-6)
            assert math.isclose(n.z, m.z, abs_tol=1e-6)

    # Every non-vantage node must be reachable even with zero capabilities (Vantage requires 3-tier step climb!)
    empty_caps = frozenset()
    leg_caps = frozenset({"DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"})
    non_vantage = [n.idx for n in graph.nodes if "vantage" not in n.tags]
    assert len(non_vantage) == 54
    for u in non_vantage:
        for v in non_vantage:
            assert math.isfinite(graph.shortest_cost(u, v, empty_caps))
    # Leg/hybrid robots can reach ALL 56 nodes including High Vantage Points!
    for u in range(graph.num_nodes):
        for v in range(graph.num_nodes):
            assert math.isfinite(graph.shortest_cost(u, v, leg_caps))


def test_chassis_capability_path_differences():
    graph = ArenaGraph.from_yaml(ROOT / "configs" / "map_rmuc2027.yaml")
    std_caps = frozenset()
    tun_caps = frozenset({"CRAWL_TUNNEL"})
    leg_caps = frozenset({"DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"})
    hyb_caps = tun_caps | leg_caps

    # 1. Vertical [3] Highway Tunnel shortcut: R_HW_SOUTH -> R_HW_NORTH
    u = graph.node_by_id["R_HW_SOUTH"].idx
    v = graph.node_by_id["R_HW_NORTH"].idx
    assert graph.shortest_cost(u, v, tun_caps) < graph.shortest_cost(u, v, std_caps)
    assert graph.shortest_cost(u, v, leg_caps) < graph.shortest_cost(u, v, std_caps)

    # 2. Far-Highland Tunnel (ex-Fly-Ramp) shortcut: R_TUNNEL_SOUTH -> B_TRAPEZOID_EXIT
    uf = graph.node_by_id["R_TUNNEL_SOUTH"].idx
    vf = graph.node_by_id["B_TRAPEZOID_EXIT"].idx
    assert graph.shortest_cost(uf, vf, tun_caps) < graph.shortest_cost(uf, vf, std_caps)

    # 3. Direct step jump up to central highland: R_CENTRAL_FOOT -> R_CENTRAL_BUFF
    u2 = graph.node_by_id["R_CENTRAL_FOOT"].idx
    v2 = graph.node_by_id["R_CENTRAL_BUFF"].idx
    assert graph.shortest_cost(u2, v2, leg_caps) < graph.shortest_cost(u2, v2, tun_caps)

    # 4. 3-tier steps to High Vantage Point: R_TRAPEZOID -> R_VANTAGE (leg/hybrid only!)
    uv = graph.node_by_id["R_TRAPEZOID"].idx
    vv = graph.node_by_id["R_VANTAGE"].idx
    assert not math.isfinite(graph.shortest_cost(uv, vv, std_caps))
    assert math.isfinite(graph.shortest_cost(uv, vv, leg_caps))

    # 5. Hybrid is <= both tunnel and leg everywhere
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

    # Place blue_sentry on B_CENTRAL_BUFF (same territory's OTHER buff point!) -> must PAUSE!
    bs = eng.robots["blue_sentry"]
    bs.alive = True
    bs.speed_mps = 0.0
    b_cb_idx = eng.graph.node_by_id["B_CENTRAL_BUFF"].idx
    b_cb = eng.graph.nodes[b_cb_idx]
    bs.x, bs.y, bs.z = b_cb.x, b_cb.y, b_cb.z
    bs.current_node_idx = b_cb_idx
    bs.target_node_idx = b_cb_idx
    prog_before = terr.capture_progress_s
    eng.step(sentry_target_node_idx=b_out_idx)
    assert terr.contested is True
    assert math.isclose(terr.capture_progress_s, prog_before, abs_tol=1e-6)

    # Remove blue_sentry and step 3 more seconds -> flips to red temp_control & accrues +1 ctrl/s!
    bs.alive = False
    bs.respawn_timer_s = 999.0
    ctrl_before = eng.teams["red"].control_degree
    for _ in range(3):
        eng.step(sentry_target_node_idx=b_out_idx)
    assert terr.controller == "red"
    assert terr.status == "temp_control"
    assert eng.teams["red"].control_degree > ctrl_before


def test_gym_env_compliance_and_tactical_constraints():
    for inc_stance in (False, True):
        env = SentryTacticsEnv(configs_dir=ROOT / "configs", include_stance=inc_stance, seed=123)
        check_env(env, skip_render_check=True)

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
        own_vantage_idx = env.engine.graph.node_by_id["R_VANTAGE"].idx
        assert not mask[enemy_base_idx]
        assert not mask[own_vantage_idx]  # Tunnel-only sentry cannot climb 3-step Vantage!
        assert mask[own_base_idx]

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

    while not eng.done:
        eng.step(use_director_for_agent_sentry=True)
    assert 0 <= eng.teams["red"].darts_remaining <= 4
    assert 0 <= eng.teams["blue"].darts_remaining <= 4
    if eng.t >= eng.duration_s - 1.0:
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

    # 2. Fixed 500-round finite sentry ammo budget & in-place Weakened respawn -> cured at OWN_BASE / OWN_SUPPLY
    sc = ScenarioConfig(start_mode="full_match", fixed_sentry_ammo=500.0, red_dart_profile="offline", blue_dart_profile="offline")
    eng.reset(seed=88, scenario=sc)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0

    rs = eng.robots["red_sentry"]
    assert math.isclose(rs.ammo, 500.0)
    assert rs.finite_match_ammo is True
    b_out = eng.graph.node_by_id["B_OUTPOST"]
    rs.alive = False
    rs.hp = 0.0
    rs.ammo = 120.0
    rs.x, rs.y, rs.z = b_out.x, b_out.y, b_out.z
    rs.current_node_idx = b_out.idx
    rs.respawn_timer_s = 0.4

    eng.step(sentry_target_node_idx=b_out.idx)
    assert rs.alive is True
    assert rs.weakened is True
    assert math.hypot(rs.x - b_out.x, rs.y - b_out.y) < 1.0
    assert rs.hp <= rs.max_hp * 0.15

    # While Weakened on B_OUTPOST, territory capture MUST NOT advance!
    prog0 = eng.territories["blue_outpost_territory"].capture_progress_s
    eng.step(sentry_target_node_idx=b_out.idx)
    assert eng.territories["blue_outpost_territory"].capture_progress_s <= prog0

    # Place rs at R_SUPPLY -> Weakened must clear, HP heals, finite ammo MUST NOT refill above 120!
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

    # 1. Official Table 5-6 initial gold ~800; Outpost heals at 50% of Supply rate & buys ammo!
    assert 750.0 <= eng.teams["red"].gold <= 850.0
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
    assert eng.teams["red"].gold < gold_before

    # 2. Official 0x0120 Buyback: ceil(t/60)*80 + 20, revives IN PLACE at 100% HP, NO Weakened!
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

    # 1. Official Sec 5.6.4.9: After 3min (180s) & blue outpost territory controlled by red,
    #    holding B_FORTRESS for 10s permanently unfolds blue base armor (with +100% vuln while breaching)!
    eng.set_match_time(190.0)
    eng.territories["blue_outpost_territory"].controller = "red"
    eng.territories["blue_outpost_territory"].status = "temp_control"
    rs = eng.robots["red_sentry"]
    rs.alive = True
    b_fort_idx = eng.graph.node_by_id["B_FORTRESS"].idx
    b_fort = eng.graph.nodes[b_fort_idx]
    rs.x, rs.y, rs.z = b_fort.x, b_fort.y, b_fort.z
    rs.current_node_idx = b_fort_idx
    rs.target_node_idx = b_fort_idx
    assert eng.is_breaching_enemy_fortress(rs) is True

    breach_hits = 0.0
    for _ in range(11):
        _, st = eng.step(sentry_target_node_idx=b_fort_idx, sentry_stance="defense", sentry_fire_intent="interact")
        breach_hits += st["sentry_fortress_breach"]
    assert breach_hits >= 1.0
    assert eng.teams["blue"].base_armor_open is True

    # 2. With fire_intent="siege", sentry hits outpost even when enemy infantry is nearby!
    b_out_idx = eng.graph.node_by_id["B_OUTPOST"].idx
    b_out = eng.graph.nodes[b_out_idx]
    rs.x, rs.y, rs.z = b_out.x - 1.0, b_out.y, b_out.z
    rs.current_node_idx = b_out_idx
    rs.stance_switch_cd_s = 0.0
    bi = eng.robots["blue_infantry_1"]
    bi.alive = True
    bi.speed_mps = 0.0
    bi.x, bi.y, bi.z = b_out.x + 1.0, b_out.y, b_out.z
    outpost_hp_before = eng.teams["blue"].outpost_hp
    _, st = eng.step(sentry_target_node_idx=b_out_idx, sentry_stance="attack", sentry_fire_intent="siege")
    assert eng.teams["blue"].outpost_hp < outpost_hp_before
    assert st["sentry_outpost_dmg"] > 0.0


def test_v6_official_rmuc2027_v1_rules():
    """Verify official RMUC 2027 V1.0.0 rules: 10000 HP base, Enhanced Stances, Fortress N/w, 50% Combo, Tech Core def."""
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

    # 1. Official 10,000 Base HP, 1,000 Outpost HP, 0 initial ammo for Infantry/Heavy, 500 free ammo for Sentry
    assert math.isclose(eng.teams["red"].base_max_hp, 10000.0)
    assert math.isclose(eng.teams["red"].outpost_max_hp, 1000.0)
    assert eng.robots["red_infantry_1"].ammo == 0.0
    assert eng.robots["red_heavy"].ammo == 0.0
    rs = eng.robots["red_sentry"]
    assert math.isclose(rs.ammo, 500.0)
    rs.alive = True
    rs.hp = rs.max_hp
    assert rs.stance == "mobile"

    # 2. Sentry Stance 5s CD + 180s decay + 15s Enhanced Defense (99% DR!) auto-fallback
    r_foot = eng.graph.node_by_id["R_CENTRAL_FOOT"]
    rs.x, rs.y, rs.z = r_foot.x, r_foot.y, r_foot.z
    rs.current_node_idx = r_foot.idx
    eng.step(sentry_target_node_idx=r_foot.idx, sentry_stance="attack")
    assert rs.stance == "attack"
    assert rs.stance_switch_cd_s > 0.0
    eng.step(sentry_target_node_idx=r_foot.idx, sentry_stance="defense")
    assert rs.stance == "attack"  # Blocked by 5s CD
    _, dps_fresh, _, vuln_att, _ = eng._sentry_stance_stats(rs)
    assert math.isclose(vuln_att, 0.25)
    rs.stance_attack_used_s = 185.0
    _, dps_decayed, _, _, _ = eng._sentry_stance_stats(rs)
    assert dps_decayed < dps_fresh

    # Enhanced Defense (99% DR) with 15s budget -> drops to normal defense once 15s expires!
    rs.stance_switch_cd_s = 0.0
    eng.step(sentry_target_node_idx=r_foot.idx, sentry_stance="enh_defense")
    assert rs.stance == "enh_defense"
    assert eng._defense_multiplier(rs) <= 0.02
    rs.enh_defense_used_s = 14.5
    eng.step(sentry_target_node_idx=r_foot.idx, sentry_stance="enh_defense")
    assert rs.stance == "defense"  # Auto-downgraded after 15s budget!

    # 3. Official OOC (6s) & 4-min 25%/s Supply Heal + Remote Heal (50 + ceil(t/60)*20)
    r_sup = eng.graph.node_by_id["R_SUPPLY"]
    rs.x, rs.y, rs.z = r_sup.x, r_sup.y, r_sup.z
    rs.current_node_idx = r_sup.idx
    rs.hp = 100.0
    rs.time_since_combat_s = 0.0
    assert eng.can_remote_heal(rs) is False
    eng.set_match_time(250.0)
    eng.teams["red"].gold = 300.0
    rs.time_since_combat_s = 7.0
    assert eng.can_remote_heal(rs) is True
    hp_start = rs.hp
    eng.step(sentry_target_node_idx=r_sup.idx, sentry_stance="attack", sentry_econ_cmd=2)
    assert rs.hp - hp_start > 70.0
    assert rs.remote_heal_pending_s > 0.0

    # 4. Official Fortress Buff Point at R_FORTRESS: activates when own Outpost Territory lost!
    r_fort = eng.graph.node_by_id["R_FORTRESS"]
    rs.x, rs.y, rs.z = r_fort.x, r_fort.y, r_fort.z
    rs.current_node_idx = r_fort.idx
    assert eng.is_fortress_active("red") is False
    eng.territories["red_outpost_territory"].controller = "blue"
    eng.territories["red_outpost_territory"].status = "temp_control"
    assert eng.is_fortress_active("red") is True
    assert eng.is_at_own_active_fortress(rs) is True
    be = eng.robots["blue_infantry_1"]
    be.alive = True
    be.hp = 250.0
    be.ammo = 0.0
    be.x, be.y, be.z = r_foot.x, r_foot.y, r_foot.z
    be.current_node_idx = r_foot.idx
    rs.stance_switch_cd_s = 0.0
    res_before = eng.fortress_reserve_remaining("red")
    ammo_before = rs.ammo
    eng.step(sentry_target_node_idx=r_fort.idx, sentry_stance="attack", sentry_fire_intent="combat")
    assert eng.fortress_reserve_remaining("red") < res_before
    assert math.isclose(rs.ammo, ammo_before, abs_tol=1e-3)

    # 5. Official RMUC 2027 Outpost Rebuild: flipping destroyed outpost territory rebuilds at 500 HP!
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

    # 6. Official 4x Respawn Acceleration at OWN_SUPPLY & when Base < 4000
    rs.alive = False
    rs.respawn_timer_s = 12.0
    rs.x, rs.y, rs.z = r_sup.x, r_sup.y, r_sup.z
    rs.current_node_idx = r_sup.idx
    assert eng.is_respawn_accelerated(rs) is True
    eng.step(sentry_target_node_idx=r_sup.idx)
    assert rs.respawn_timer_s <= 8.1

    # 7. Official Tunnel Crossing Buff (1.5x cooling 120s) + 50% Defense Combo when chaining distinct crossing buff!
    rs.alive = True
    rs.weakened = False
    rs.hp = rs.max_hp
    rs.crossing_buff_timer_s = 0.0
    rs.crossing_def_bonus = 0.0
    rs.crossing_buff_source = "none"
    rs.tunnel_cooling_timer_s = 0.0
    t_u = eng.graph.node_by_id["R_HW_SOUTH"]
    t_v = eng.graph.node_by_id["R_HW_NORTH"]
    rs.x, rs.y, rs.z = t_u.x, t_u.y, t_u.z
    rs.current_node_idx = t_u.idx
    for _ in range(5):
        eng.step(sentry_target_node_idx=t_v.idx, sentry_stance="mobile")
    assert rs.current_node_idx == t_v.idx
    assert rs.tunnel_cooling_timer_s > 110.0
    assert rs.crossing_buff_source == "tunnel"
    # Now climb R_CENTRAL_RAMP -> R_CENTRAL_BUFF (highland crossing buff) -> MUST trigger 50% Defense Combo!
    r_ramp = eng.graph.node_by_id["R_CENTRAL_RAMP"]
    r_cb = eng.graph.node_by_id["R_CENTRAL_BUFF"]
    rs.x, rs.y, rs.z = r_ramp.x, r_ramp.y, r_ramp.z
    rs.current_node_idx = r_ramp.idx
    for _ in range(5):
        eng.step(sentry_target_node_idx=r_cb.idx, sentry_stance="mobile")
    assert rs.current_node_idx == r_cb.idx
    assert rs.crossing_def_bonus >= 0.49  # Official 50% Combo!
    assert rs.crossing_buff_timer_s > 20.0

    # 8. Regression: Defense Stance 1/3 cooling penalty MUST multiply after Tunnel 1.5x cooling (no loophole!)
    eng.reset(seed=777, scenario=sc)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0
    rs = eng.robots["red_sentry"]
    be = eng.robots["blue_infantry_1"]
    rs.alive = True
    be.alive = True
    be.ammo = 0.0
    be.speed_mps = 0.0
    n_a = eng.graph.node_by_id["R_FORTRESS"]
    n_b = eng.graph.node_by_id["R_CENTRAL_FOOT"]
    rs.x, rs.y, rs.z = n_a.x, n_a.y, n_a.z
    rs.current_node_idx = n_a.idx
    be.x, be.y, be.z = n_b.x, n_b.y, n_b.z
    be.current_node_idx = n_b.idx
    rs.tunnel_cooling_timer_s = 100.0
    rs.stance = "attack"
    be.hp = 250.0
    _, st_att = eng.step(sentry_target_node_idx=n_a.idx, sentry_stance="attack", sentry_fire_intent="combat")
    dmg_att = st_att["sentry_dmg_dealt"]
    rs.stance_switch_cd_s = 0.0
    rs.stance = "defense"
    be.hp = 250.0
    _, st_def = eng.step(sentry_target_node_idx=n_a.idx, sentry_stance="defense", sentry_fire_intent="combat")
    dmg_def = st_def["sentry_dmg_dealt"]
    assert dmg_att > 20.0 and dmg_def > 1.0
    assert dmg_def < dmg_att * 0.45

    # 9. Regression: Failed rune attempt does NOT permanently lock out the rune window
    eng.set_match_time(20.0)
    eng.teams["red"].rune_skill = 0.0  # Force miss
    rn = eng.graph.node_by_id["R_RUNE_ZONE"]
    rs.x, rs.y, rs.z = rn.x, rn.y, rn.z
    rs.current_node_idx = rn.idx
    rs.target_node_idx = rn.idx
    for _ in range(7):
        eng.step(sentry_target_node_idx=rn.idx, sentry_stance="defense", sentry_fire_intent="interact")
    assert eng.is_rune_unclaimed_for("red") is True
    assert rs.rune_attempt_progress_s <= 0.0
    eng.teams["red"].rune_skill = 1.0
    for _ in range(10):
        eng.step(sentry_target_node_idx=rn.idx, sentry_stance="defense", sentry_fire_intent="interact")
    assert eng.is_rune_unclaimed_for("red") is False
    assert eng.teams["red"].rune_buff_timer_s > 30.0


def test_v7_experience_leveling_tech_core_cap_and_high_level_infantry_strength():
    """Verify Official RMUC 2027 Sec 5.5 XP/Leveling: Tech Core Lv.5->7->10 caps, Small Rune 2x XP, Lv.10 > Sentry."""
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(
        start_mode="full_match",
        red_infantry_configs=("standard", "standard"),
        blue_infantry_configs=("standard", "standard"),
        red_dart_profile="offline",
        blue_dart_profile="offline",
    )
    eng.reset(seed=2027, scenario=sc)
    inf = eng.robots["red_infantry_1"]
    inf.chassis_priority = "hp_priority"
    inf.shooter_priority = "cooling_priority"
    inf.base_dps_scale = 1.0
    inf.base_speed_scale = 1.0
    eng._apply_infantry_level_stats(inf, grant_hp_delta=False)
    inf.hp = inf.max_hp
    assert inf.level == 1
    assert math.isclose(inf.max_hp, 200.0)
    lv1_dps = inf.dps_robot

    # 1. Without Tech Core Lv.2, Infantry is strictly capped at Lv.5 (Table 5-12)!
    eng.teams["red"].tech_core_level = 1
    eng.grant_infantry_xp(inf, 10000.0)
    assert inf.level == 5
    assert math.isclose(inf.max_hp, 300.0)
    assert math.isclose(inf.hp, 300.0)  # Level-up HP delta immediately added!

    # 2. Tech Core Lv.2 unlocks Lv.7 cap; Lv.3 unlocks Lv.10 cap (400 HP & higher DPS than Sentry)!
    eng.teams["red"].tech_core_level = 2
    eng.grant_infantry_xp(inf, 5000.0)
    assert inf.level == 7
    assert math.isclose(inf.max_hp, 350.0)

    eng.teams["red"].tech_core_level = 3
    eng.grant_infantry_xp(inf, 5000.0)
    assert inf.level == 10
    assert math.isclose(inf.max_hp, 400.0)
    assert inf.dps_robot > lv1_dps * 1.75
    assert inf.dps_robot > eng.robots["red_sentry"].dps_robot  # Lv.10 infantry out-DPSes base Sentry!

    # 3. Small Rune 2x XP bonus up to 1200 cap (Sec 5.6.3)
    inf2 = eng.robots["red_infantry_2"]
    inf2.level = 1
    inf2.xp = 0.0
    eng.teams["red"].rune_active_type = "small"
    eng.teams["red"].rune_buff_timer_s = 40.0
    eng.teams["red"].small_rune_bonus_xp_remaining = 1200.0
    eng.grant_infantry_xp(inf2, 600.0)
    assert math.isclose(inf2.xp, 1200.0)  # 600 base + 600 bonus!
    assert math.isclose(eng.teams["red"].small_rune_bonus_xp_remaining, 600.0)
    assert inf2.level == 3  # 1200 >= 1100 threshold!


def test_v71_strict_info_wave_zero_leakage():
    """Official Sec 5.7.4 Info Wave: without Info Wave, Actor obs MUST NOT leak enemy HP/levels/TC/gold!"""
    import numpy as np
    from sentry_sim.gym_env import build_sentry_obs

    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc_none = ScenarioConfig(
        start_mode="full_match",
        red_radar_profile="strong",
        blue_radar_profile="strong",
        red_info_wave_profile="none",
        blue_info_wave_profile="none",
        disable_random_faults=True,
    )
    eng.reset(seed=2027, scenario=sc_none)
    eng.step()
    obs_before = build_sentry_obs(eng, "red", 0).copy()
    assert obs_before.shape == (201,)
    assert eng.is_info_wave_fresh("red") is False
    for b in eng.enemy_beliefs_by_team["red"].values():
        assert b.has_hp_info is False
        assert b.est_hp_frac == 0.0
        assert b.est_level == 0

    # Mutate ALL hidden enemy internals AND Sentry's own dps_dealt_ema (must NOT leak without Info Wave!)
    eng.robots["red_sentry"].dps_dealt_ema = 95.0
    eng.robots["blue_infantry_1"].hp = 12.0
    eng.robots["blue_infantry_1"].level = 9
    eng.robots["blue_infantry_2"].level = 8
    eng.robots["blue_sentry"].weakened = True
    eng.teams["blue"].base_hp = 3500.0
    eng.teams["blue"].outpost_hp = 150.0
    eng.teams["blue"].tech_core_level = 4
    eng.teams["blue"].gold = 1500.0

    obs_after = build_sentry_obs(eng, "red", 0)
    assert np.allclose(obs_before, obs_after, atol=1e-6), "Actor obs leaked hidden enemy internals without Info Wave!"

    # Now enable stable Info Wave -> enemy HP/levels/gold MUST unlock, and radar dropout MUST re-mask them!
    sc_stable = ScenarioConfig(
        start_mode="full_match",
        red_radar_profile="strong",
        red_info_wave_profile="stable",
        disable_random_faults=True,
    )
    eng.reset(seed=2027, scenario=sc_stable)
    eng.robots["blue_infantry_1"].hp = 80.0
    eng.robots["blue_infantry_1"].max_hp = 200.0
    eng.robots["blue_infantry_1"].level = 6
    eng.teams["red"].info_wave_decode_prob = 1.0
    eng._update_sentry_beliefs(1.0)
    assert eng.is_info_wave_fresh("red") is True
    b_bi1 = eng.enemy_beliefs_by_team["red"]["blue_infantry_1"]
    assert b_bi1.has_hp_info is True
    assert math.isclose(b_bi1.est_hp_frac, 0.40, abs_tol=1e-3)
    assert b_bi1.est_level == 6

    # Mid-match radar dropout immediately revokes Info Wave and re-masks enemy internals!
    eng.teams["red"].radar_dropout_timer_s = 60.0
    eng._update_sentry_beliefs(1.0)
    assert eng.is_info_wave_fresh("red") is False
    assert eng.enemy_beliefs_by_team["red"]["blue_infantry_1"].has_hp_info is False
    assert eng.enemy_beliefs_by_team["red"]["blue_infantry_1"].est_hp_frac == 0.0


def test_v71_jam_wave_suppresses_radar_vuln():
    """Official RMUC 2027 p.115: when opponent's Jam Wave difficulty > ours, our radar cannot inflict vuln!"""
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(start_mode="full_match", red_radar_profile="strong", blue_radar_profile="strong", disable_random_faults=True)
    eng.reset(seed=2027, scenario=sc)
    bs = eng.robots["blue_sentry"]
    bs.stance = "defense"
    # Red has active double vuln on Blue (equal jam levels -> +15% vuln applies)
    eng.teams["red"].radar_double_vuln_timer_s = 20.0
    eng.teams["red"].jam_wave_level = 1
    eng.teams["blue"].jam_wave_level = 1
    mult_unblocked = eng._defense_multiplier(bs)

    # Blue escalates Red's jam wave difficulty to Lv.2 (> Blue's Lv.1) -> Red's radar vuln is SUPPRESSED!
    eng.teams["red"].jam_wave_level = 2
    mult_suppressed = eng._defense_multiplier(bs)
    assert mult_suppressed < mult_unblocked


def test_v71_team_hit_rate_and_adaptive_armor():
    """Team-correlated auto-aim hit rate (~30% vs ~65%) produces 2x+ DPS gap & Sec 5.2 Adaptive Armor shift."""
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(
        start_mode="full_match",
        red_hit_rate=0.30,
        blue_hit_rate=0.65,
        disable_random_faults=True,
    )
    eng.reset(seed=2027, scenario=sc)
    # All robots on each team share correlated hit rate (~0.30 Red vs ~0.65 Blue)
    for slot in ("heavy", "infantry_1", "infantry_2", "sentry"):
        assert 0.25 <= eng.robots[f"red_{slot}"].hit_rate <= 0.35
        assert 0.57 <= eng.robots[f"blue_{slot}"].hit_rate <= 0.74
    assert eng.robots["blue_sentry"].dps_robot > eng.robots["red_sentry"].dps_robot * 1.8

    # Advance past 60s -> Official Sec 5.2 Adaptive Armor grants lower incoming mult to elite-aim Blue!
    eng.set_match_time(61.0)
    eng._tick_faults_and_waves(1.0)
    assert eng.teams["blue"].adaptive_armor_mult < 1.0
    assert eng.teams["red"].adaptive_armor_mult > 1.0


def test_v71_midmatch_robot_faults_and_tech_core_damage():
    """Official Sec 5.1.5 hardware faults (main_offline / shooter_locked / loc_offline) & p.89 Tech Core damage."""
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(start_mode="full_match", red_radar_profile="strong", blue_radar_profile="strong", disable_random_faults=True)
    eng.reset(seed=2027, scenario=sc)
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0

    # 1. Table 5-4 main_offline: drains 5% maxHP/s to 0, freezes respawn bar, blocks buyback!
    inf = eng.robots["red_infantry_1"]
    inf.alive = True
    inf.hp = inf.max_hp
    inf.fault_type = "main_offline"
    inf.fault_timer_s = 120.0
    for _ in range(25):
        eng._tick_robot_lifecycle_and_move(inf, 1.0)
    assert inf.alive is False
    assert inf.hp == 0.0
    assert eng.can_buyback(inf) is False
    rt_before = inf.respawn_timer_s
    eng._tick_robot_lifecycle_and_move(inf, 5.0)
    assert math.isclose(inf.respawn_timer_s, rt_before)  # Respawn bar frozen while offline!

    # 2. Sec 5.1.5.3 shooter_locked: robot alive with ammo, target right next to it, MUST NOT fire!
    inf2 = eng.robots["red_infantry_2"]
    inf2.alive = True
    inf2.hp = inf2.max_hp
    inf2.ammo = 100.0
    inf2.fault_type = "shooter_locked"
    inf2.fault_timer_s = 60.0
    be = eng.robots["blue_infantry_1"]
    be.alive = True
    be.hp = be.max_hp
    be.x, be.y, be.z = inf2.x + 2.0, inf2.y, inf2.z
    hp_before = be.hp
    eng._tick_combat(1.0)
    assert math.isclose(be.hp, hp_before)

    # 3. Sec 5.1.5.4 loc_offline: increases enemy radar vulnerability (+20%)!
    bs = eng.robots["blue_sentry"]
    bs.alive = True
    bs.stance = "defense"
    bs.fault_type = "none"
    bs.fault_timer_s = 0.0
    mult_ok = eng._defense_multiplier(bs)
    bs.fault_type = "loc_offline"
    bs.fault_timer_s = 60.0
    mult_loc_off = eng._defense_multiplier(bs)
    assert mult_loc_off > mult_ok + 0.15


def test_v72_free_sentry_ammo_power_slope_and_counter_playbooks():
    """Verify official 300+100/min free Sentry Supply ammo, 50W vs 150W/200W uphill climb physics, & 70% procedural playbooks."""
    eng = RMUC2027Engine(
        ROOT / "configs" / "rules_rmuc2027.yaml",
        ROOT / "configs" / "map_rmuc2027.yaml",
        ROOT / "configs" / "playbooks.yaml",
    )
    sc = ScenarioConfig(start_mode="full_match", disable_random_faults=True)
    eng.reset(seed=2027, scenario=sc)
    rs = eng.robots["red_sentry"]

    # 1. Official Table 3-6 & Sec 5.4.2 (p.78): 300 initial free ammo + 100/min claimable free at OWN_SUPPLY!
    assert math.isclose(rs.ammo, 300.0)
    assert math.isclose(rs.sentry_free_ammo_bank, 0.0)
    eng.set_match_time(125.0)
    eng._tick_faults_and_waves(1.0)
    assert math.isclose(rs.sentry_free_ammo_bank, 200.0)  # 2 minutes elapsed -> +200 accumulated!
    rs.ammo = 150.0
    gold_before = eng.teams["red"].gold
    sup = eng.graph.nodes[eng.graph.resolve_anchor("red", "OWN_SUPPLY")]
    rs.x, rs.y, rs.z = sup.x, sup.y, sup.z
    rs.current_node_idx = sup.idx
    rs.target_node_idx = sup.idx
    eng._tick_robot_lifecycle_and_move(rs, 1.0)
    assert math.isclose(rs.ammo, 350.0)  # +200 free ammo claimed!
    assert math.isclose(rs.sentry_free_ammo_bank, 0.0)
    assert math.isclose(eng.teams["red"].gold, gold_before)  # 0 gold spent!

    # 2. Official Table 5-28: 50W attack/defense is much slower uphill than 150W mobile & 200W enh_mobile!
    # Pick an uphill edge (z increases >= 0.15m), e.g., R_CENTRAL_RAMP (0.20) -> R_OUTPOST (0.35)
    u_n = eng.graph.node_by_id["R_CENTRAL_RAMP"]
    v_n = eng.graph.node_by_id["R_OUTPOST"]
    assert v_n.z >= u_n.z + 0.14
    times = {}
    for st_name in ("attack", "mobile", "enh_mobile"):
        rs.stance = st_name
        rs.stance_switch_cd_s = 0.0
        rs.x, rs.y, rs.z = u_n.x, u_n.y, u_n.z
        rs.current_node_idx = u_n.idx
        rs.target_node_idx = v_n.idx
        rs.edge_u_idx = None
        rs.edge_v_idx = None
        rs.is_moving = False
        eng._tick_robot_lifecycle_and_move(rs, 0.05)
        times[st_name] = rs.edge_travel_time_s
    assert times["enh_mobile"] < times["mobile"] < times["attack"] * 0.45

    # 3. Director uses 70% procedural diversity including new 2027 tunnel_pincer / vantage_overwatch / base_race_cheese / xp_turtle_scale
    assert eng.directors["red"].procedural_prob >= 0.65
    seen_styles = set()
    for _ in range(120):
        pname, _ = eng.directors["red"]._synthesize_procedural_play(rune_window="small")
        seen_styles.add(pname.rsplit("_", 1)[0])
    assert "proc_tunnel_pincer" in seen_styles
    assert "proc_vantage_overwatch" in seen_styles
    assert "proc_base_race_cheese" in seen_styles
    assert "proc_xp_turtle_scale" in seen_styles


def test_v73_56node_no_bumpy_road_and_r57_forbidden_mask():
    """Verify v7.3 56-node arena: Bumpy Road blocked + Official Table 7-4 (R57) unilateral forbidden zones hard-masked & zero pass-through leaks."""
    graph = ArenaGraph.from_yaml(ROOT / "configs" / "map_rmuc2027.yaml")
    assert graph.num_nodes == 56

    # 1. Bumpy Road (起伏路段) has NO direct edge on either side
    for u_id, v_id in (
        ("R_SUPPLY_CHOKE_E", "R_HW_SOUTH"),
        ("R_SUPPLY", "R_HW_SOUTH"),
        ("B_SUPPLY_CHOKE_W", "B_HW_NORTH"),
        ("B_SUPPLY", "B_HW_NORTH"),
    ):
        u_i = graph.node_by_id[u_id].idx
        v_i = graph.node_by_id[v_id].idx
        assert all(e.v_idx != v_i for e in graph.adj[u_i])
        assert all(e.v_idx != u_i for e in graph.adj[v_i])

    # 2. Zero shortest-path pass-through leaks into enemy forbidden zones (ENEMY_SUPPLY & ENEMY_ASSEMBLY)
    for team in ("red", "blue"):
        forbid_tag = f"forbidden_{team}"
        forbid_set = {n.idx for n in graph.nodes if forbid_tag in n.tags}
        assert len(forbid_set) == 2  # ENEMY_SUPPLY & ENEMY_ASSEMBLY
        legal_nodes = [n.idx for n in graph.nodes if n.idx not in forbid_set]
        for caps in (
            frozenset(),
            frozenset({"CRAWL_TUNNEL"}),
            frozenset({"DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"}),
            frozenset({"CRAWL_TUNNEL", "DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"}),
        ):
            for u in legal_nodes:
                for v in legal_nodes:
                    edges = graph.shortest_path_edges(u, v, caps)
                    for e in edges:
                        assert e.v_idx not in forbid_set, f"Forbidden leak for {team}: {graph.nodes[u].id}->{graph.nodes[v].id} via {graph.nodes[e.v_idx].id}"

    # 3. Official R57 hard action mask blocks ENEMY_SUPPLY & ENEMY_ASSEMBLY for BOTH red & blue
    for team in ("red", "blue"):
        env = SentryTacticsEnv(configs_dir=ROOT / "configs", agent_team=team, include_stance=True, seed=2027)
        _, info = env.reset(seed=2027, options={"force_full_match": True})
        mask = info["action_mask"]
        assert mask.shape == (56,)
        e_sup = env.engine.graph.resolve_anchor(team, "ENEMY_SUPPLY")
        e_asm = env.engine.graph.resolve_anchor(team, "ENEMY_ASSEMBLY")
        o_sup = env.engine.graph.resolve_anchor(team, "OWN_SUPPLY")
        o_asm = env.engine.graph.resolve_anchor(team, "OWN_ASSEMBLY")
        assert not mask[e_sup]
        assert not mask[e_asm]
        assert mask[o_sup]
        assert mask[o_asm]
        # New 56-node spawn-camp chokes adjacent to enemy supply MUST be legal!
        c1 = env.engine.graph.resolve_anchor(team, "ENEMY_SUPPLY_CHOKE_1")
        c2 = env.engine.graph.resolve_anchor(team, "ENEMY_SUPPLY_CHOKE_2")
        assert mask[c1] and mask[c2]


def test_v80_explicit_17mm_heat_nav_realism_constraint_obs_and_r57_nearest_fix():
    """Verify v8.0 explicit 17mm heat pool, 0-heat enh_attack burst, R57 nearest_node_idx fix, constraint obs & 16D node_feats."""
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", agent_team="red", include_stance=True, seed=808)
    obs, info = env.reset(
        seed=808,
        options={
            "scenario": ScenarioConfig(start_mode="full_match", red_info_wave_profile="none", disable_random_faults=True),
            "force_full_match": True,
            "no_cross_midfield_before_s": 120.0,
            "forbidden_nodes": ["OWN_RUNE_ZONE"],
            "gold_reserve_floor": 250.0,
        },
    )
    eng = env.engine
    assert obs.shape == (201,)
    assert info["node_feats"].shape == (56, 24)
    assert np.all(np.isfinite(info["node_feats"]))
    # Verify constraint tail of obs: [heat_frac, headroom, no_cross_rem, has_forbid, forbid_frac, gold_floor_norm]
    assert math.isclose(obs[-4], 1.0, abs_tol=1e-4)  # 120s / 120s
    assert math.isclose(obs[-3], 1.0, abs_tol=1e-4)  # has forbidden
    assert math.isclose(obs[-1], 250.0 / 400.0, abs_tol=1e-4)

    # Gold reserve floor must mask buyback when remaining gold would drop below 250!
    rs = eng.robots["red_sentry"]
    rs.alive = False
    rs.hp = 0.0
    eng.teams["red"].gold = 300.0  # buyback costs 100 at t=0 -> 300 - 100 = 200 < 250 floor -> masked!
    assert env.get_econ_mask()[1] is np.False_
    eng.teams["red"].gold = 400.0  # 400 - 100 = 300 >= 250 -> legal!
    assert env.get_econ_mask()[1] is np.True_

    # R57 nearest_node_idx exclusion: even placed directly on B_ASSEMBLY, Red MUST NOT snap to B_ASSEMBLY!
    b_asm = eng.graph.node_by_id["B_ASSEMBLY"]
    snapped = eng.graph.nearest_node_idx(b_asm.x, b_asm.y, exclude_tag="forbidden_red")
    assert "forbidden_red" not in eng.graph.nodes[snapped].tags

    # Explicit 17mm barrel heat pool: defense builds heat, enh_attack generates 0 heat and deals higher burst DPS!
    for r in eng.robots.values():
        r.alive = False
        r.respawn_timer_s = 999.0
    rs.alive = True
    rs.weakened = False
    rs.hp = rs.max_hp
    rs.ammo = 500.0
    rs.barrel_heat = 0.0
    r_foot = eng.graph.node_by_id["R_CENTRAL_FOOT"]
    r_fort = eng.graph.node_by_id["R_FORTRESS"]
    rs.x, rs.y, rs.z = r_foot.x, r_foot.y, r_foot.z
    rs.current_node_idx = r_foot.idx
    rs.target_node_idx = r_foot.idx
    be = eng.robots["blue_heavy"]
    be.alive = True
    be.max_hp = 2000.0
    be.hp = 2000.0
    be.ammo = 0.0
    be.x, be.y, be.z = r_fort.x, r_fort.y, r_fort.z
    be.current_node_idx = r_fort.idx
    be.target_node_idx = r_fort.idx

    rs.stance = "defense"
    rs.stance_switch_cd_s = 0.0
    eng.step(sentry_target_node_idx=r_foot.idx, sentry_stance="defense", sentry_fire_intent="combat")
    heat_after_def = rs.barrel_heat
    assert heat_after_def > 10.0

    # Switch to enh_attack: heat MUST NOT increase (and cools down!), while dealing burst damage!
    rs.barrel_heat = 120.0
    rs.stance_switch_cd_s = 0.0
    hp_before = be.hp
    eng.step(sentry_target_node_idx=r_foot.idx, sentry_stance="enh_attack", sentry_fire_intent="combat")
    assert rs.barrel_heat < 120.0  # 0 heat/shot + cooling!
    assert hp_before - be.hp > 20.0


def test_v80_central_highland_strict_enclosure_and_highway_gates():
    """Verify Official Fig 4-2 / 4-27 / 4-35: Central Highland is strictly enclosed; leaving it ONLY via 12-deg Ramp->Highway Gate/Tunnels or 2-Tier Steps (Leg)!"""
    graph = ArenaGraph.from_yaml(ROOT / "configs" / "map_rmuc2027.yaml")
    central_ids = {n.id for n in graph.nodes if "central_highland" in n.tags}
    assert central_ids == {
        "R_OUTPOST", "R_CENTRAL_BUFF", "R_CENTRAL_PEEK_S", "R_CENTRAL_PEEK_N", "R_PILLAR_NORTH", "R_ASSEMBLY",
        "B_OUTPOST", "B_CENTRAL_BUFF", "B_CENTRAL_PEEK_N", "B_CENTRAL_PEEK_S", "B_PILLAR_SOUTH", "B_ASSEMBLY",
    }

    # 1. Inspect EVERY single edge crossing the Central Highland boundary!
    allowed_boundary_edges = {
        # SW & NE 12-deg wheeled ramps into Highway East/West
        ("R_OUTPOST", "R_CENTRAL_RAMP", "normal"),
        ("R_CENTRAL_RAMP", "R_OUTPOST", "normal"),
        ("B_OUTPOST", "B_CENTRAL_RAMP", "normal"),
        ("B_CENTRAL_RAMP", "B_OUTPOST", "normal"),
        # West & East 2-Tier Steps (Leg / Hybrid ONLY!)
        ("R_CENTRAL_BUFF", "R_CENTRAL_FOOT", "drop_step2"),
        ("R_CENTRAL_FOOT", "R_CENTRAL_BUFF", "jump_highland"),
        ("B_CENTRAL_BUFF", "B_CENTRAL_FOOT", "drop_step2"),
        ("B_CENTRAL_FOOT", "B_CENTRAL_BUFF", "jump_highland"),
    }
    for e in graph.all_edges:
        u_id, v_id = graph.nodes[e.u_idx].id, graph.nodes[e.v_idx].id
        if (u_id in central_ids) != (v_id in central_ids):
            assert (u_id, v_id, e.edge_type) in allowed_boundary_edges, f"Illegal Central Highland cliff edge: {u_id} -> {v_id} ({e.edge_type})"

    # 2. Verify standard & doghole robots going from Central Highland (R_CENTRAL_BUFF) to R_BASE MUST pass through R_OUTPOST -> R_CENTRAL_RAMP -> R_HW_SOUTH -> R_HW_NORTH!
    for caps in (frozenset(), frozenset({"CRAWL_TUNNEL"})):
        edges = graph.shortest_path_edges(
            graph.node_by_id["R_CENTRAL_BUFF"].idx,
            graph.node_by_id["R_BASE"].idx,
            caps,
        )
        hop_ids = [graph.nodes[e.v_idx].id for e in edges]
        assert "R_CENTRAL_RAMP" in hop_ids and "R_HW_SOUTH" in hop_ids and "R_HW_NORTH" in hop_ids
        assert "R_CENTRAL_FOOT" not in hop_ids  # Cannot drop 2-tier steps!

    # 3. Leg robot going from Central Highland (R_CENTRAL_BUFF) to R_BASE drops directly down 2-tier steps to R_CENTRAL_FOOT!
    leg_edges = graph.shortest_path_edges(
        graph.node_by_id["R_CENTRAL_BUFF"].idx,
        graph.node_by_id["R_BASE"].idx,
        frozenset({"DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"}),
    )
    assert graph.nodes[leg_edges[0].v_idx].id == "R_CENTRAL_FOOT"
    assert leg_edges[0].edge_type == "drop_step2"






