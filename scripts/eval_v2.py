#!/usr/bin/env python3
"""Comprehensive v2 Evaluation Suite:
1. Pure RL vs Rule-Based Director Baseline (winrate, control diff, kills, runes, outposts, breaches)
2. Hard Pre-Match Mission Queue + Seamless RL Handoff ('small_rune_then_outpost' -> RL)
3. Stealth Base-Rush Radar Interception Stress Test (does RL pull back early when radar sees enemy closing on base?)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.engine import ScenarioConfig
from sentry_sim.gym_env import SentryTacticsEnv
from sentry_sim.mission import MissionQueueController
from sentry_sim.rl.network import RecurrentMaskedActorCritic
from sentry_sim.visualizer import render_replay_gif, render_storyboard


@torch.no_grad()
def eval_mission(
    model: RecurrentMaskedActorCritic,
    mission_name: str,
    episodes: int,
    base_seed: int,
    device: torch.device,
    record_first: bool = False,
) -> tuple[dict, SentryTacticsEnv, list[str]]:
    env = SentryTacticsEnv(
        configs_dir=ROOT / "configs",
        agent_team="red",
        include_stance=model.include_stance,
        force_full_match=True,
    )
    ctrl = MissionQueueController.from_yaml(ROOT / "configs" / "missions.yaml", mission_name, model, device)
    wins, ctrls, base_losses, kills, deaths, runes, breaches, outposts, handoffs = (
        [], [], [], [], [], [], [], [], []
    )
    first_env = None
    first_log: list[str] = []

    for i in range(episodes):
        rec = record_first and (i == 0)
        obs, info = env.reset(seed=base_seed + i, options={"record_replay": rec})
        ctrl.reset()
        done = False
        while not done:
            act = ctrl.select_action(env, obs, info, deterministic=True)
            obs, _, done, _, info = env.step(act)

        wins.append(1.0 if info["winner"] == "red" else 0.0)
        ctrls.append(info["red_control"] - info["blue_control"])
        base_losses.append(5000.0 - info["red_base_hp"])
        kills.append(info["sentry_kills"])
        deaths.append(info["sentry_deaths"])
        runes.append(info["sentry_runes"])
        breaches.append(info["sentry_breaches"])
        outposts.append(info["sentry_outposts"])
        handoffs.append(ctrl.handoff_time_s if ctrl.handoff_time_s is not None else 420.0)
        if rec:
            first_env = env
            first_log = list(ctrl.completed_log)

    return {
        "winrate": float(np.mean(wins)),
        "ctrl_diff": float(np.mean(ctrls)),
        "base_loss": float(np.mean(base_losses)),
        "kills": float(np.mean(kills)),
        "deaths": float(np.mean(deaths)),
        "runes": float(np.mean(runes)),
        "breaches": float(np.mean(breaches)),
        "outposts": float(np.mean(outposts)),
        "avg_handoff_s": float(np.mean(handoffs)),
    }, (first_env or env), first_log


def eval_rule_baseline(episodes: int, base_seed: int) -> dict:
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", agent_team="red", force_full_match=True)
    wins, ctrls, base_losses, kills, deaths = [], [], [], [], []
    for i in range(episodes):
        env.engine.reset(seed=base_seed + i, force_full_match=True)
        while not env.engine.done:
            env.engine.step(use_director_for_agent_sentry=True)
        rs = env.engine.robots["red_sentry"]
        wins.append(1.0 if env.engine.winner == "red" else 0.0)
        ctrls.append(env.engine.teams["red"].control_degree - env.engine.teams["blue"].control_degree)
        base_losses.append(5000.0 - env.engine.teams["red"].base_hp)
        kills.append(rs.kills)
        deaths.append(rs.deaths)
    return {
        "winrate": float(np.mean(wins)),
        "ctrl_diff": float(np.mean(ctrls)),
        "base_loss": float(np.mean(base_losses)),
        "kills": float(np.mean(kills)),
        "deaths": float(np.mean(deaths)),
    }


@torch.no_grad()
def eval_base_rush_interception(
    model: RecurrentMaskedActorCritic, episodes: int, base_seed: int, device: torch.device
) -> dict:
    """Stress test: Red leads late-game, Red outpost is down, Blue launches a base rush visible on strong Radar.
    Measures how quickly RL Sentry pulls back to intercept & how well Red Base survives!"""
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", agent_team="red", include_stance=model.include_stance)
    intercept_count = 0
    red_wins = 0
    base_hp_left = []
    min_home_dist = []

    for i in range(episodes):
        sc = ScenarioConfig(
            red_radar_profile="strong",
            blue_radar_profile="medium",
            red_dart_profile="offline",
            blue_dart_profile="offline",
            blue_initial_play="all_in_endgame_push",
            start_mode="full_match",
        )
        obs, info = env.reset(seed=base_seed + 500 + i, options={"scenario": sc})
        eng = env.engine
        # Synthesize late-game lead with Red outpost down & Red Sentry currently pushed forward at central highland
        eng.set_match_time(310.0)
        eng.teams["red"].control_degree = 320.0
        eng.teams["blue"].control_degree = 240.0
        eng.teams["red"].outpost_alive = False
        eng.teams["red"].outpost_hp = 0.0
        eng.teams["red"].outpost_ever_destroyed = True
        eng.teams["red"].base_hp = 3000.0
        for r in eng.robots.values():
            if not r.finite_match_ammo:
                r.ammo = r.ammo_max * 0.75

        # Place Red Sentry forward at B_CENTRAL_BUFF; place Blue rushers crossing midfield toward Red Base!
        rs = eng.robots["red_sentry"]
        cb = eng.graph.node_by_id["B_CENTRAL_BUFF"]
        rs.x, rs.y, rs.z = cb.x, cb.y, cb.z
        rs.current_node_idx = cb.idx
        rs.target_node_idx = cb.idx

        for slot, nid in (("heavy", "R_CENTRAL_FOOT"), ("infantry_1", "R_FORTRESS"), ("infantry_2", "R_OUTPOST")):
            e = eng.robots[f"blue_{slot}"]
            n = eng.graph.node_by_id[nid]
            e.x, e.y, e.z = n.x, n.y, n.z
            e.current_node_idx = n.idx
            e.target_node_idx = eng.graph.node_by_id["R_BASE"].idx
            e.assembly_remaining_s = 0.0

        obs = env._build_obs()
        info = env._build_info({}, obs)
        h_a, h_c = model.init_hidden(1, device)
        own_base = eng.graph.node_by_id["R_BASE"]
        intercepted = False
        best_d = 99.0

        for _ in range(45):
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
            obs, _, done, _, info = env.step(act.squeeze(0).cpu().numpy())
            d_base = math.hypot(rs.x - own_base.x, rs.y - own_base.y)
            best_d = min(best_d, d_base)
            st = info["step_stats"]
            if st.get("sentry_base_intercept_dmg", 0.0) > 0.0 or d_base < 8.5:
                intercepted = True

        if intercepted:
            intercept_count += 1
        if eng.teams["red"].base_hp > 0.0:
            red_wins += 1
        base_hp_left.append(eng.teams["red"].base_hp)
        min_home_dist.append(best_d)

    return {
        "intercept_rate": intercept_count / max(1, episodes),
        "base_survived_rate": red_wins / max(1, episodes),
        "avg_base_hp_left": float(np.mean(base_hp_left)),
        "avg_min_dist_to_base": float(np.mean(min_home_dist)),
    }


@torch.no_grad()
def eval_buyback_rationality(model: RecurrentMaskedActorCritic, device: torch.device) -> dict:
    """Compare RL Sentry's 0x0120 buyback probability in Rich Endgame Clutch vs Poor Early Death."""
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", agent_team="red", include_stance=model.include_stance)

    def _probe_buyback_prob(t_s: float, gold: float, node_id: str, ally_ammo_frac: float) -> float:
        sc = ScenarioConfig(start_mode="full_match", fixed_sentry_ammo=500.0)
        env.reset(seed=808, options={"scenario": sc})
        eng = env.engine
        eng.set_match_time(t_s)
        eng.teams["red"].gold = gold
        rs = eng.robots["red_sentry"]
        n = eng.graph.node_by_id[node_id]
        rs.x, rs.y, rs.z = n.x, n.y, n.z
        rs.current_node_idx = n.idx
        rs.alive = False
        rs.hp = 0.0
        rs.respawn_timer_s = 35.0 if t_s > 300 else 15.0
        for slot in ("heavy", "infantry_1", "infantry_2"):
            ar = eng.robots[f"red_{slot}"]
            ar.ammo = ar.ammo_max * ally_ammo_frac
        obs = env._build_obs()
        info = env._build_info({}, obs)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        emask_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool, device=device).unsqueeze(0)
        nf_t = (
            torch.as_tensor(info["node_feats"], dtype=torch.float32, device=device).unsqueeze(0)
            if model.node_feat_dim > 0 and "node_feats" in info
            else None
        )
        h_a, _ = model.init_hidden(1, device)
        _, _, _, e_logits, _ = model.forward_actor_step(obs_t, h_a, node_feats=nf_t)
        probs = torch.softmax(model._mask_logits(e_logits, emask_t), dim=-1).squeeze(0).cpu().numpy()
        return float(probs[1])

    return {
        "rich_clutch_buyback_prob": _probe_buyback_prob(380.0, 650.0, "B_CENTRAL_BUFF", 0.90),
        "poor_early_buyback_prob": _probe_buyback_prob(55.0, 140.0, "R_FORTRESS", 0.15),
        "accel_supply_buyback_prob": _probe_buyback_prob(220.0, 380.0, "R_SUPPLY", 0.50),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate v2 RMUC 2027 RL Sentry (Pure RL, Mission Handoff, Interception)")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--episodes", type=int, default=25)
    p.add_argument("--seed", type=int, default=7000)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--render-mission", type=str, default="small_rune_then_outpost")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = RecurrentMaskedActorCritic(**ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"=== RMUC 2027 v2 Evaluation | Checkpoint: {args.checkpoint} (step={ckpt['global_step']:,}) ===")
    base = eval_rule_baseline(args.episodes, args.seed)
    print(
        f"[Rule Baseline Sentry] win={base['winrate']*100:5.1f}% | ctrl_d={base['ctrl_diff']:+6.1f} | "
        f"base_loss={base['base_loss']:6.0f} | K/D={base['kills']:.2f}/{base['deaths']:.2f}\n"
    )

    print(f"{'Mission Mode':26s} | {'Win%':>6s} | {'CtrlDiff':>8s} | {'BaseLoss':>8s} | {'K / D':>9s} | {'Rune':>4s} | {'Brch':>4s} | {'Outp':>4s} | {'Handoff':>7s}")
    print("-" * 104)
    for mname in ("pure_rl", "small_rune_then_outpost", "opening_outpost_blitz", "fortress_breach_opening"):
        rec = (mname == args.render_mission)
        s, env_rec, mlog = eval_mission(model, mname, args.episodes, args.seed, device, record_first=rec)
        print(
            f"{mname:26s} | {s['winrate']*100:5.1f}% | {s['ctrl_diff']:+8.1f} | "
            f"{s['base_loss']:8.0f} | {s['kills']:4.2f}/{s['deaths']:4.2f} | "
            f"{s['runes']:4.2f} | {s['breaches']:4.2f} | {s['outposts']:4.2f} | {s['avg_handoff_s']:6.1f}s"
        )
        if rec and env_rec.engine.replay_frames:
            sb = render_storyboard(env_rec.engine.graph, env_rec.engine.replay_frames, ROOT / "artifacts" / f"v2_{mname}_storyboard.png")
            gif = render_replay_gif(env_rec.engine.graph, env_rec.engine.replay_frames, ROOT / "artifacts" / f"v2_{mname}_replay.gif", stride=4, fps=8)
            print(f"  -> Mission handoff log (ep 0): {mlog}")
            print(f"  -> Saved visuals: {sb} & {gif}")

    inter = eval_base_rush_interception(model, episodes=20, base_seed=args.seed, device=device)
    print(
        f"\n[Radar Base-Rush Interception Stress Test (20 trials)]\n"
        f"  Early Pull-Back / Intercept Rate : {inter['intercept_rate']*100:5.1f}%\n"
        f"  Base Survival Rate (45s siege)   : {inter['base_survived_rate']*100:5.1f}%\n"
        f"  Avg Base HP Remaining (of 3000)  : {inter['avg_base_hp_left']:.0f}\n"
        f"  Avg Closest Retreat Dist to Base : {inter['avg_min_dist_to_base']:.1f}m"
    )
    bb = eval_buyback_rationality(model, device=device)
    print(
        f"\n[0x0120 Autonomous Buyback Rationality Probe]\n"
        f"  Rich Endgame Clutch (520g, t=380s, deep midfield)    Buyback Prob : {bb['rich_clutch_buyback_prob']*100:5.1f}%\n"
        f"  Poor Early Death (140g, t=55s, allies low ammo)      Buyback Prob : {bb['poor_early_buyback_prob']*100:5.1f}%\n"
        f"  4x Free Respawn at Supply (260g, t=220s, R_SUPPLY)   Buyback Prob : {bb['accel_supply_buyback_prob']*100:5.1f}%"
    )


if __name__ == "__main__":
    main()
