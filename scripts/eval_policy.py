#!/usr/bin/env python3
"""Evaluate a trained RL Sentry checkpoint vs Rule-Based Director Baseline across all 5 tactical presets.

Measures both overall match performance (winrate, control degree diff, K/D) and
two-granularity tactical controllability (whether switching pre-match preference `w`
visibly shifts sentry forward depth, base defense, and doghole/flank activity).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.gym_env import SentryTacticsEnv
from sentry_sim.rl.network import RecurrentMaskedActorCritic
from sentry_sim.visualizer import render_replay_gif, render_storyboard


@torch.no_grad()
def eval_rl_preset(
    model: RecurrentMaskedActorCritic,
    device: torch.device,
    preset: str,
    episodes: int,
    base_seed: int,
    record_first: bool = False,
) -> tuple[dict, SentryTacticsEnv]:
    env = SentryTacticsEnv(
        configs_dir=ROOT / "configs",
        agent_team="red",
        include_stance=model.include_stance,
        force_full_match=True,
    )
    wins, ctrl_diffs, base_dmg_taken, fwd_depths, kills, deaths, sp_edges, runes, breaches, outposts = (
        [], [], [], [], [], [], [], [], [], []
    )
    first_env = None

    for i in range(episodes):
        rec = record_first and (i == 0)
        obs, info = env.reset(seed=base_seed + i, options={"preset": preset, "record_replay": rec})
        h_a, h_c = model.init_hidden(1, device)
        depths = []
        done = False
        while not done:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32, device=device).unsqueeze(0)
            mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device).unsqueeze(0)
            act, _, _, h_a, h_c = model.act(obs_t, cs_t, mask_t, h_a, h_c, deterministic=True)
            obs, _, done, _, info = env.step(act.squeeze(0).cpu().numpy())
            depths.append(info["sentry_forward_depth"])

        wins.append(1.0 if info["winner"] == "red" else 0.0)
        ctrl_diffs.append(info["red_control"] - info["blue_control"])
        base_dmg_taken.append(5000.0 - info["red_base_hp"])
        fwd_depths.append(float(np.mean(depths)))
        kills.append(info["sentry_kills"])
        deaths.append(info["sentry_deaths"])
        sp_edges.append(info["sentry_special_edges"])
        runes.append(info["sentry_runes"])
        breaches.append(info["sentry_breaches"])
        outposts.append(info["sentry_outposts"])
        if rec:
            first_env = env

    summary = {
        "winrate": float(np.mean(wins)),
        "ctrl_diff": float(np.mean(ctrl_diffs)),
        "own_base_loss": float(np.mean(base_dmg_taken)),
        "fwd_depth": float(np.mean(fwd_depths)),
        "kills": float(np.mean(kills)),
        "deaths": float(np.mean(deaths)),
        "doghole_uses": float(np.mean(sp_edges)),
        "runes": float(np.mean(runes)),
        "breaches": float(np.mean(breaches)),
        "outposts": float(np.mean(outposts)),
    }
    return summary, first_env or env


def eval_rule_baseline(episodes: int, base_seed: int) -> dict:
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", agent_team="red", force_full_match=True)
    wins, ctrl_diffs, base_loss, kills, deaths, sp_edges = [], [], [], [], [], []
    for i in range(episodes):
        env.engine.reset(seed=base_seed + i, force_full_match=True)
        while not env.engine.done:
            env.engine.step(use_director_for_agent_sentry=True)
        rs = env.engine.robots["red_sentry"]
        wins.append(1.0 if env.engine.winner == "red" else 0.0)
        ctrl_diffs.append(env.engine.teams["red"].control_degree - env.engine.teams["blue"].control_degree)
        base_loss.append(5000.0 - env.engine.teams["red"].base_hp)
        kills.append(rs.kills)
        deaths.append(rs.deaths)
        sp_edges.append(rs.special_edges_used)
    return {
        "winrate": float(np.mean(wins)),
        "ctrl_diff": float(np.mean(ctrl_diffs)),
        "own_base_loss": float(np.mean(base_loss)),
        "kills": float(np.mean(kills)),
        "deaths": float(np.mean(deaths)),
        "doghole_uses": float(np.mean(sp_edges)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained Sentry RL checkpoint & tactical presets")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--episodes", type=int, default=15, help="Episodes per tactical preset")
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--render-preset", type=str, default=None, help="Optionally export storyboard/GIF for a preset")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model = RecurrentMaskedActorCritic(**arch).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint: {args.checkpoint} (step={ckpt['global_step']:,})")
    base = eval_rule_baseline(args.episodes, args.seed)
    print(
        f"\n[Rule Baseline Director Sentry] win={base['winrate']*100:5.1f}% | "
        f"ctrl_d={base['ctrl_diff']:+6.1f} | base_loss={base['own_base_loss']:6.0f} | "
        f"K/D={base['kills']:.2f}/{base['deaths']:.2f} | doghole={base['doghole_uses']:.1f}\n"
    )

    probe = SentryTacticsEnv(configs_dir=ROOT / "configs")
    presets = list(probe.engine.playbooks_cfg["tactical_presets"].keys())
    print(f"{'Preset':20s} | {'Win%':>6s} | {'CtrlDiff':>8s} | {'BaseLoss':>8s} | {'FwdDep':>6s} | {'K / D':>9s} | {'DogH':>5s} | {'Rune':>4s} | {'Brch':>4s} | {'Outp':>4s}")
    print("-" * 102)
    for preset in presets:
        rec = (args.render_preset == preset)
        s, env_rec = eval_rl_preset(model, device, preset, args.episodes, args.seed, record_first=rec)
        print(
            f"{preset:20s} | {s['winrate']*100:5.1f}% | {s['ctrl_diff']:+8.1f} | "
            f"{s['own_base_loss']:8.0f} | {s['fwd_depth']:6.3f} | "
            f"{s['kills']:4.2f}/{s['deaths']:4.2f} | {s['doghole_uses']:5.1f} | "
            f"{s['runes']:4.2f} | {s['breaches']:4.2f} | {s['outposts']:4.2f}"
        )
        if rec and env_rec.engine.replay_frames:
            sb = render_storyboard(env_rec.engine.graph, env_rec.engine.replay_frames, ROOT / "artifacts" / f"rl_{preset}_storyboard.png")
            gif = render_replay_gif(env_rec.engine.graph, env_rec.engine.replay_frames, ROOT / "artifacts" / f"rl_{preset}_replay.gif", stride=4, fps=8)
            print(f"  -> Saved RL replay visuals: {sb} & {gif}")


if __name__ == "__main__":
    main()
