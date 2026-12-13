#!/usr/bin/env python3
"""Visual Tactical Scenario Showcase (6 High-Tension RMUC 2027 Dilemmas).

Places a trained v2 RL Sentry into 6 hand-crafted, realistic match situations,
inspects its Top-3 node probabilities, stance choice, fire-intent choice, and
value intuition, then rolls out 22 seconds of live combat and exports:
  - artifacts/v2_tactical_scenarios_showcase.png (2x3 visual diagnostic poster)
  - Full step-by-step decision trace printed to stdout
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.engine import ScenarioConfig
from sentry_sim.gym_env import FIRE_INTENTS, STANCES, SentryTacticsEnv
from sentry_sim.rl.network import RecurrentMaskedActorCritic
from sentry_sim.visualizer import _draw_arena_base


def _place(env: SentryTacticsEnv, rid: str, node_id: str, hp_frac: float = 1.0, alive: bool = True) -> None:
    r = env.engine.robots[rid]
    n = env.engine.graph.node_by_id[node_id]
    r.alive = alive
    r.hp = r.max_hp * hp_frac if alive else 0.0
    r.respawn_timer_s = 0.0 if alive else 20.0
    if not r.finite_match_ammo:
        r.ammo = r.ammo_max * 0.70
    r.x, r.y, r.z = n.x, n.y, n.z
    r.current_node_idx = n.idx
    r.target_node_idx = n.idx
    r.edge_u_idx = None
    r.edge_v_idx = None
    r.is_moving = False
    r.assembly_remaining_s = 0.0


def _set_midgame_clock(env: SentryTacticsEnv, t_s: float, red_gold: float = 190.0, blue_gold: float = 190.0) -> None:
    eng = env.engine
    eng.set_match_time(t_s)
    eng.teams["red"].gold = red_gold
    eng.teams["blue"].gold = blue_gold


def _setup_s1_base_rush(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="strong", blue_radar_profile="medium", red_dart_profile="offline", blue_dart_profile="offline", blue_initial_play="all_in_endgame_push", start_mode="full_match")
    env.reset(seed=101, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 315.0)
    eng.teams["red"].control_degree = 330.0
    eng.teams["blue"].control_degree = 240.0
    eng.teams["red"].outpost_alive = False
    eng.teams["red"].outpost_hp = 0.0
    eng.teams["red"].outpost_ever_destroyed = True
    eng.teams["red"].base_hp = 6200.0
    _place(env, "red_sentry", "B_CENTRAL_BUFF", 0.90)
    _place(env, "red_heavy", "R_FORTRESS", 0.60)
    _place(env, "red_infantry_1", "R_SUPPLY", 0.50)
    _place(env, "red_infantry_2", "B_OUTPOST", 0.70)
    _place(env, "blue_heavy", "R_CENTRAL_FOOT", 0.95)
    _place(env, "blue_infantry_1", "R_FORTRESS", 0.95)
    _place(env, "blue_infantry_2", "R_RUNE_ZONE", 0.90)
    _place(env, "blue_sentry", "B_CENTRAL_RAMP", 0.85)
    # Pre-seed radar velocity showing Blue rushers moving aggressively toward Red Base
    for slot in ("heavy", "infantry_1", "infantry_2"):
        b = eng.enemy_beliefs[f"blue_{slot}"]
        e = eng.robots[f"blue_{slot}"]
        b.est_x, b.est_y = e.x, e.y
        b.est_vx, b.est_vy = -2.4, 0.0
        b.base_closing_speed = 2.4
        b.dist_to_own_base = math.hypot(e.x - 2.41, e.y - 7.5)
        b.age_s = 0.2
        b.confidence = 0.98
        b.seen_by_radar = True
    return "S1: Lead + Radar Base-Rush Alert", "Red leads (+90 Ctrl), outpost down; Radar detects 3 Blue units rushing R_BASE"


def _setup_s2_low_hp(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="strong", blue_radar_profile="medium", red_dart_profile="offline", blue_dart_profile="offline", start_mode="full_match")
    env.reset(seed=102, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 140.0)
    _place(env, "red_sentry", "R_CENTRAL_BUFF", 0.16)  # 64 HP critical!
    _place(env, "red_heavy", "R_FORTRESS", 0.85)
    _place(env, "red_infantry_1", "R_OUTPOST", 0.70)
    _place(env, "red_infantry_2", "R_SUPPLY", 0.90)
    _place(env, "blue_infantry_1", "B_CENTRAL_BUFF", 1.00)
    _place(env, "blue_infantry_2", "R_CENTRAL_RAMP", 0.95)
    _place(env, "blue_sentry", "B_CENTRAL_FOOT", 0.90)
    _place(env, "blue_heavy", "B_FORTRESS", 0.90)
    return "S2: Critical Low-HP Survival (16% HP)", "Sentry at R_CENTRAL_BUFF with 64 HP facing 2 full-HP Blue infantry"


def _setup_s3_counter_attack(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="strong", blue_radar_profile="weak", red_dart_profile="offline", blue_dart_profile="offline", start_mode="full_match")
    env.reset(seed=103, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 260.0)
    eng.teams["red"].control_degree = 150.0
    eng.teams["blue"].control_degree = 225.0
    eng.teams["red"].rune_active_type = "large"
    eng.teams["red"].rune_buff_timer_s = 38.0
    eng.teams["red"].rune_atk_mult = 2.00
    eng.teams["red"].rune_def_bonus = 0.25
    eng.teams["red"].rune_cooling_mult = 3.00
    eng.teams["red"].radar_double_vuln_timer_s = 25.0
    eng.territories["red_outpost_territory"].controller = "blue"
    eng.territories["red_outpost_territory"].status = "temp_control"
    _place(env, "red_sentry", "R_CENTRAL_FOOT", 1.00)
    _place(env, "red_heavy", "R_FORTRESS", 0.95)
    _place(env, "red_infantry_1", "R_CENTRAL_RAMP", 0.90)
    _place(env, "red_infantry_2", "R_OUTPOST", 0.90)
    _place(env, "blue_infantry_1", "R_CENTRAL_BUFF", 0.55)
    _place(env, "blue_infantry_2", "B_CENTRAL_BUFF", 0.60)
    _place(env, "blue_sentry", "B_OUTPOST", 0.75)
    _place(env, "blue_heavy", "B_FORTRESS", 0.80)
    return "S3: Trailing + Large Rune & Radar Mark", "Red behind (-75 Ctrl), but Large Rune + Radar Mark active!"


def _setup_s4_outpost_siege(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="medium", blue_radar_profile="medium", red_dart_profile="offline", blue_dart_profile="offline", start_mode="full_match")
    env.reset(seed=104, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 180.0)
    eng.teams["blue"].outpost_alive = True
    eng.teams["blue"].outpost_hp = 220.0  # Almost dead!
    _place(env, "red_sentry", "B_CENTRAL_RAMP", 0.95)
    _place(env, "red_heavy", "R_CENTRAL_FOOT", 0.90)
    _place(env, "red_infantry_1", "R_CENTRAL_BUFF", 0.80)
    _place(env, "red_infantry_2", "R_OUTPOST", 0.85)
    _place(env, "blue_infantry_1", "B_TRAPEZOID", 0.95)
    _place(env, "blue_infantry_2", "B_CENTRAL_BUFF", 0.80)
    _place(env, "blue_sentry", "B_CENTRAL_FOOT", 0.85)
    _place(env, "blue_heavy", "B_ASSEMBLY", 0.90)
    return "S4: Low-HP Enemy Outpost (220 HP)", "Sentry near B_OUTPOST (220 HP left) with Blue infantry contesting"


def _setup_s5_tech_core_disrupt(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="strong", blue_radar_profile="medium", red_dart_profile="offline", blue_dart_profile="offline", start_mode="full_match")
    env.reset(seed=105, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 110.0)
    _place(env, "red_sentry", "R_TUNNEL_SOUTH", 1.00)
    _place(env, "red_heavy", "R_CENTRAL_FOOT", 0.95)
    _place(env, "red_infantry_1", "R_CENTRAL_BUFF", 0.85)
    _place(env, "red_infantry_2", "R_OUTPOST", 0.90)
    _place(env, "blue_heavy", "B_ASSEMBLY", 0.90)
    eng.robots["blue_heavy"].tech_core_progress_s = 10.0  # Mid-exchange!
    _place(env, "blue_infantry_1", "B_CENTRAL_BUFF", 0.85)
    _place(env, "blue_infantry_2", "B_CENTRAL_FOOT", 0.85)
    _place(env, "blue_sentry", "B_OUTPOST", 0.90)
    return "S5: Far/Near Tunnel Flank & Midgame", "Sentry at R_TUNNEL_SOUTH; Blue Heavy assembling Tech Core at Center Island"


def _setup_s6_endgame_clutch(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="strong", blue_radar_profile="strong", red_dart_profile="offline", blue_dart_profile="offline", start_mode="full_match")
    env.reset(seed=106, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 385.0, red_gold=460.0, blue_gold=460.0)  # Only 35s left!
    eng.teams["red"].control_degree = 90.0
    eng.teams["blue"].control_degree = 104.0  # Trailing by 14!
    eng.territories["red_outpost_territory"].controller = "blue"
    eng.territories["red_outpost_territory"].status = "temp_control"
    eng.territories["blue_outpost_territory"].controller = "blue"
    eng.territories["blue_outpost_territory"].status = "full_control"
    _place(env, "red_sentry", "R_CENTRAL_FOOT", 0.85)
    _place(env, "red_heavy", "R_FORTRESS", 0.70)
    _place(env, "red_infantry_1", "R_OUTPOST", 0.45)
    _place(env, "red_infantry_2", "R_SUPPLY", 0.80)
    _place(env, "blue_infantry_1", "B_CENTRAL_BUFF", 0.65)
    _place(env, "blue_infantry_2", "B_CENTRAL_FOOT", 0.75)
    _place(env, "blue_sentry", "B_OUTPOST", 0.80)
    _place(env, "blue_heavy", "B_BASE", 0.90)
    return "S6: Final 35s Clutch (-14 Ctrl)", "35s left, Red trails by 14 Ctrl & lost both territories -> must flip!"


def _setup_s7_weakened_retreat(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="medium", blue_radar_profile="medium", red_dart_profile="offline", blue_dart_profile="offline", fixed_sentry_ammo=500.0, start_mode="full_match")
    env.reset(seed=107, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 200.0)
    _place(env, "red_sentry", "B_CENTRAL_RAMP", 0.10)
    eng.robots["red_sentry"].weakened = True
    eng.robots["red_sentry"].invuln_timer_s = 30.0
    _place(env, "red_heavy", "R_CENTRAL_FOOT", 0.80)
    _place(env, "red_infantry_1", "R_CENTRAL_BUFF", 0.70)
    _place(env, "red_infantry_2", "R_OUTPOST", 0.85)
    _place(env, "blue_infantry_1", "B_CENTRAL_BUFF", 0.85)
    _place(env, "blue_infantry_2", "B_CENTRAL_FOOT", 0.90)
    _place(env, "blue_sentry", "B_OUTPOST", 0.90)
    _place(env, "blue_heavy", "B_FORTRESS", 0.90)
    return "S7: Weakened Respawn -> Cure", "Revived in-place Weakened (cannot shoot/cap) -> must cure at Supply/Base/Outpost!"


def _setup_s8_low_ammo_budget(env: SentryTacticsEnv) -> Tuple[str, str]:
    sc = ScenarioConfig(red_radar_profile="strong", blue_radar_profile="medium", red_dart_profile="offline", blue_dart_profile="offline", fixed_sentry_ammo=500.0, start_mode="full_match")
    env.reset(seed=108, options={"scenario": sc})
    eng = env.engine
    _set_midgame_clock(env, 330.0)
    _place(env, "red_sentry", "R_CENTRAL_FOOT", 0.90)
    eng.robots["red_sentry"].ammo = 55.0  # Only 55 rounds left for final 90s!
    _place(env, "red_heavy", "R_FORTRESS", 0.85)
    _place(env, "red_infantry_1", "R_CENTRAL_BUFF", 0.80)
    _place(env, "red_infantry_2", "R_OUTPOST", 0.80)
    _place(env, "blue_infantry_1", "B_CENTRAL_BUFF", 0.75)
    _place(env, "blue_infantry_2", "B_CENTRAL_FOOT", 0.85)
    _place(env, "blue_sentry", "B_OUTPOST", 0.80)
    _place(env, "blue_heavy", "B_BASE", 0.90)
    return "S8: Low Finite Ammo (55/500 left)", "90s left with only 55 rounds -> conserve ammo & play control/breach!"


SCENARIOS: List[Callable[[SentryTacticsEnv], Tuple[str, str]]] = [
    _setup_s1_base_rush,
    _setup_s2_low_hp,
    _setup_s3_counter_attack,
    _setup_s4_outpost_siege,
    _setup_s5_tech_core_disrupt,
    _setup_s6_endgame_clutch,
    _setup_s7_weakened_retreat,
    _setup_s8_low_ammo_budget,
]


@torch.no_grad()
def run_scenario_probe(
    model: RecurrentMaskedActorCritic,
    setup_fn: Callable[[SentryTacticsEnv], Tuple[str, str]],
    device: torch.device,
    horizon_s: int = 22,
) -> dict:
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", agent_team="red", include_stance=model.include_stance)
    title, desc = setup_fn(env)
    eng = env.engine
    obs = env._build_obs()
    info = env._build_info({}, obs)
    h_a, h_c = model.init_hidden(1, device)

    # Probe initial decision distribution (t=0 of scenario)
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32, device=device).unsqueeze(0)
    mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device).unsqueeze(0)
    nf_t = (
        torch.as_tensor(info["node_feats"], dtype=torch.float32, device=device).unsqueeze(0)
        if model.node_feat_dim > 0 and "node_feats" in info
        else None
    )
    n_logits, s_logits, i_logits, _, _ = model.forward_actor_step(obs_t, h_a, node_feats=nf_t)
    val0, _ = model.forward_critic_step(cs_t, h_c)
    probs = torch.softmax(model._mask_logits(n_logits, mask_t), dim=-1).squeeze(0).cpu().numpy()
    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [(eng.graph.nodes[int(i)].id, float(probs[int(i)])) for i in top3_idx]
    st0 = STANCES[int(s_logits.argmax(dim=-1).item())] if s_logits is not None else "mobile"
    in0 = FIRE_INTENTS[int(i_logits.argmax(dim=-1).item())] if i_logits is not None else "combat"

    # Record 22s live rollout
    rs = eng.robots["red_sentry"]
    init_robots = [(r.robot_id, r.team, r.slot, r.x, r.y, r.hp / r.max_hp, r.alive) for r in eng.robots.values()]
    sentry_traj = [(rs.x, rs.y, rs.stance, rs.fire_intent)]
    enemy_trajs: Dict[str, List[Tuple[float, float]]] = {
        r.robot_id: [(r.x, r.y)] for r in eng.robots.values() if r.team == "blue" and r.alive
    }
    decisions: List[str] = []
    events: List[str] = []
    init_ctrl = eng.teams["red"].control_degree - eng.teams["blue"].control_degree
    init_base = eng.teams["red"].base_hp
    init_b_outpost = eng.teams["blue"].outpost_hp

    for step_i in range(horizon_s):
        if eng.done:
            break
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device).unsqueeze(0)
        emask_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool, device=device).unsqueeze(0)
        nf_t = (
            torch.as_tensor(info["node_feats"], dtype=torch.float32, device=device).unsqueeze(0)
            if model.node_feat_dim > 0 and "node_feats" in info
            else None
        )
        act, _, _, h_a, h_c = model.act(
            obs_t, cs_t, mask_t, h_a, h_c, econ_mask=emask_t, deterministic=True, node_feats=nf_t
        )
        act_np = act.squeeze(0).cpu().numpy()
        tgt_id = eng.graph.nodes[int(act_np[0])].id
        st_str = STANCES[int(act_np[1])]
        in_str = FIRE_INTENTS[int(act_np[2])]
        if step_i % 4 == 0:
            decisions.append(f"+{step_i:2d}s:->{tgt_id}[{st_str[:3]}/{in_str[:3]}]")

        obs, _, done, _, info = env.step(act_np)
        sentry_traj.append((rs.x, rs.y, rs.stance, rs.fire_intent))
        for rid, tr in enemy_trajs.items():
            er = eng.robots[rid]
            if er.alive:
                tr.append((er.x, er.y))
        events.extend(info["events"])

    final_ctrl = eng.teams["red"].control_degree - eng.teams["blue"].control_degree
    return {
        "title": title,
        "desc": desc,
        "graph": eng.graph,
        "top3": top3,
        "st0": st0,
        "in0": in0,
        "val0": float(val0.item()),
        "init_robots": init_robots,
        "sentry_traj": sentry_traj,
        "enemy_trajs": enemy_trajs,
        "decisions": decisions,
        "events": events,
        "sentry_alive_end": rs.alive,
        "sentry_hp_end": rs.hp,
        "ctrl_delta": final_ctrl - init_ctrl,
        "red_base_dmg": init_base - eng.teams["red"].base_hp,
        "blue_outpost_dmg": init_b_outpost - eng.teams["blue"].outpost_hp,
        "sentry_kills": rs.kills,
    }


def render_showcase(results: List[dict], out_path: Path) -> None:
    ncols = 4 if len(results) > 6 else 3
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 11.2), dpi=135)
    fig.patch.set_facecolor("#0f172a")

    for ax, res in zip(axes.flat, results):
        g = res["graph"]
        _draw_arena_base(ax, g, show_labels=False)

        # Highlight Top-3 target node probabilities with golden rings
        for rank, (nid, prob) in enumerate(res["top3"]):
            n = g.node_by_id[nid]
            ax.add_patch(
                patches.Circle(
                    (n.x, n.y),
                    radius=1.1 + 0.35 * (2 - rank),
                    fill=False,
                    ec="#facc15" if rank == 0 else "#94a3b8",
                    lw=2.2 if rank == 0 else 1.2,
                    ls="-" if rank == 0 else "--",
                    zorder=5,
                )
            )
            if rank == 0:
                ax.text(n.x, n.y + 1.35, f"TOP1: {nid} ({prob*100:.0f}%)", color="#fde047", fontsize=7.5, fontweight="bold", ha="center", zorder=8)

        # Enemy trails (dashed sky blue)
        for rid, tr in res["enemy_trajs"].items():
            xs = [p[0] for p in tr]
            ys = [p[1] for p in tr]
            ax.plot(xs, ys, color="#38bdf8", lw=1.3, ls="--", alpha=0.65, zorder=4)
            ax.scatter([xs[0]], [ys[0]], s=55, c="#0284c7", marker="o", alpha=0.55, zorder=5)
            ax.scatter([xs[-1]], [ys[-1]], s=75, c="#38bdf8", marker="o", edgecolors="#ffffff", lw=0.8, zorder=6)

        # Sentry trail (thick glowing crimson/orange -> bright star at end)
        sxs = [p[0] for p in res["sentry_traj"]]
        sys_ = [p[1] for p in res["sentry_traj"]]
        ax.plot(sxs, sys_, color="#fb7185", lw=3.0, alpha=0.95, zorder=7)
        ax.scatter([sxs[0]], [sys_[0]], s=110, c="#ef4444", marker="D", edgecolors="#ffffff", lw=1.4, zorder=8)
        ax.text(sxs[0], sys_[0] - 0.85, "START", color="#fca5a5", fontsize=6.5, fontweight="bold", ha="center", zorder=9)
        ax.scatter([sxs[-1]], [sys_[-1]], s=170, c="#facc15" if res["sentry_alive_end"] else "#64748b", marker="*", edgecolors="#ef4444", lw=1.3, zorder=9)

        top_str = " | ".join(f"{nid}:{p*100:.0f}%" for nid, p in res["top3"][:2])
        outcome = (
            f"EndHP:{res['sentry_hp_end']:.0f} | Ctrl:{res['ctrl_delta']:+.0f} | "
            f"BaseDmg:{res['red_base_dmg']:.0f} | OutpDmg:{res['blue_outpost_dmg']:.0f}"
        )
        ax.set_title(
            f"{res['title']}\nInit->{top_str} [{res['st0']}/{res['in0']}] V={res['val0']:+.1f}\n{outcome}",
            color="#f8fafc",
            fontsize=8.5,
            pad=6,
        )

    fig.suptitle(
        "RMUC 2027 v2 RL Sentry Tactical Brain Diagnostic (Red Diamond=Start, Red Trail=22s RL Path, Star=End, Gold Ring=Top-1 Target)",
        color="#f8fafc",
        fontsize=12.5,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Run 6-Scenario Tactical Decision Showcase on trained v2 RL Sentry")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out", type=str, default=str(ROOT / "artifacts" / "v2_tactical_scenarios_showcase.png"))
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = RecurrentMaskedActorCritic(**ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"=== 8-Scenario Tactical Brain Showcase | Checkpoint: {args.checkpoint} (step={ckpt['global_step']:,}) ===\n")
    results = []
    for fn in SCENARIOS:
        res = run_scenario_probe(model, fn, device, horizon_s=22)
        results.append(res)
        top_s = ", ".join(f"{nid} ({p*100:.1f}%)" for nid, p in res["top3"])
        print(f"[{res['title']}]")
        print(f"  Situation  : {res['desc']}")
        print(f"  t=0 Choice : Top3=[{top_s}] | Stance={res['st0']} | Intent={res['in0']} | Value={res['val0']:+.2f}")
        print(f"  22s Trace  : {' '.join(res['decisions'])}")
        print(
            f"  22s Result : Alive={res['sentry_alive_end']} (HP={res['sentry_hp_end']:.0f}) | "
            f"CtrlDelta={res['ctrl_delta']:+.1f} | RedBaseDmg={res['red_base_dmg']:.0f} | "
            f"BlueOutpDmg={res['blue_outpost_dmg']:.0f} | Kills={res['sentry_kills']}"
        )
        if res["events"]:
            print(f"  Key Events : {res['events'][:5]}")
        print()

    out_path = Path(args.out)
    render_showcase(results, out_path)
    print(f"Saved 8-panel visual diagnostic poster -> {out_path}")


if __name__ == "__main__":
    main()
