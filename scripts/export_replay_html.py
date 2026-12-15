#!/usr/bin/env python3
"""Export an interactive standalone HTML/Canvas 2D tactical match replay for RMUC 2027.

Zero external CDN dependencies — open the generated .html directly in any browser!
Supports:
  - Any RL checkpoint (56-node v7.3+, or 32-node v7.2 with --map configs/map_rmuc2027_32n_legacy.yaml)
  - Optional RL vs RL self-play (--enemy-checkpoint) or rule baseline
  - Scenario presets: normal, blind, ghost_radar, aim_disadv, aim_adv, fault_3v4
  - Displays true positions vs Red Sentry radar beliefs/ghosts, LOS obstacles, R57 forbidden zones,
    stance/level/HP/gold/control curves, top-3 RL target probabilities, GRU aux head predictions,
    and clickable event timeline!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.engine import ScenarioConfig
from sentry_sim.gym_env import ECON_CMDS, FIRE_INTENTS, STANCES, SentryTacticsEnv
from sentry_sim.infantry_env import (
    INFANTRY_SLOTS,
    build_infantry_node_feats,
    build_infantry_obs,
    classify_macro_directive,
    get_infantry_action_mask,
    get_infantry_econ_mask,
)
from sentry_sim.rl.network import RecurrentMaskedActorCritic
from sentry_sim.rl.self_play import HistoricalSentryOpponent


def _build_scenario(preset: str) -> ScenarioConfig:
    if preset == "blind":
        return ScenarioConfig(
            start_mode="full_match",
            red_radar_profile="offline",
            red_info_wave_profile="none",
            blue_radar_profile="strong",
            blue_info_wave_profile="stable",
            disable_random_faults=True,
        )
    if preset == "ghost_radar":
        return ScenarioConfig(
            start_mode="full_match",
            red_radar_profile="weak",
            red_info_wave_profile="none",
            blue_radar_profile="strong",
            blue_info_wave_profile="stable",
            disable_random_faults=False,
        )
    if preset == "aim_disadv":
        return ScenarioConfig(
            start_mode="full_match",
            red_info_wave_profile="none",
            blue_info_wave_profile="stable",
            red_hit_rate=0.30,
            blue_hit_rate=0.65,
            disable_random_faults=True,
        )
    if preset == "aim_adv":
        return ScenarioConfig(
            start_mode="full_match",
            red_info_wave_profile="none",
            blue_info_wave_profile="none",
            red_hit_rate=0.65,
            blue_hit_rate=0.30,
            disable_random_faults=True,
        )
    if preset == "fault_3v4":
        return ScenarioConfig(
            start_mode="full_match",
            red_info_wave_profile="none",
            disable_random_faults=False,
        )
    return ScenarioConfig(start_mode="full_match")


def record_match_data(
    checkpoint: Optional[Path],
    enemy_checkpoint: Optional[Path],
    scenario_preset: str,
    seed: int,
    device_str: str,
    deterministic: bool,
    infantry_checkpoint: Optional[Path] = None,
) -> Dict[str, Any]:
    device = torch.device(device_str)
    env = SentryTacticsEnv(
        configs_dir=ROOT / "configs",
        agent_team="red",
        include_stance=True,
        force_full_match=True,
        augment_human_directives=False,
        seed=seed,
    )

    model: Optional[RecurrentMaskedActorCritic] = None
    h_a = h_c = None
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model = RecurrentMaskedActorCritic(**ckpt["arch"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        h_a, h_c = model.init_hidden(1, device)

    inf_model: Optional[RecurrentMaskedActorCritic] = None
    inf_h = None
    inf_last_node = [-1, -1]
    inf_steps_since = [0, 0]
    if infantry_checkpoint is not None:
        ickpt = torch.load(infantry_checkpoint, map_location=device, weights_only=False)
        inf_model = RecurrentMaskedActorCritic(**ickpt["arch"]).to(device)
        inf_model.load_state_dict(ickpt["model_state_dict"])
        inf_model.eval()
        inf_h, _ = inf_model.init_hidden(2, device)

    if enemy_checkpoint is not None:
        opp = HistoricalSentryOpponent(enemy_checkpoint, enemy_team="blue", device=device_str)
        env.set_enemy_sentry_policy(opp)

    sc = _build_scenario(scenario_preset)
    if infantry_checkpoint is not None:
        sc.red_infantry_configs = ("tunnel", "leg")
        sc.blue_infantry_configs = ("tunnel", "leg")
    obs, info = env.reset(seed=seed, options={"scenario": sc, "force_full_match": True})
    eng = env.engine
    if scenario_preset == "fault_3v4":
        eng.robots["red_infantry_2"].fault_type = "main_offline"
        eng.robots["red_infantry_2"].fault_timer_s = 999.0
        eng.teams["red"].tech_core_cap_level = 0
    g = eng.graph

    # Static map metadata
    map_meta = {
        "width_m": g.width_m,
        "height_m": g.height_m,
        "nodes": [
            {
                "idx": n.idx,
                "id": n.id,
                "team": n.team,
                "x": round(n.x, 2),
                "y": round(n.y, 2),
                "z": round(n.z, 2),
                "tags": sorted(list(n.tags)),
            }
            for n in g.nodes
        ],
        "edges": [
            {
                "u": e.u_idx,
                "v": e.v_idx,
                "type": e.edge_type,
                "caps": sorted(list(e.required_caps)),
            }
            for e in g.all_edges
        ],
        "obstacles": [
            {
                "name": o.name,
                "x1": o.x1,
                "y1": o.y1,
                "x2": o.x2,
                "y2": o.y2,
                "h": o.height_m,
            }
            for o in g.obstacles
        ],
    }

    frames: List[Dict[str, Any]] = []
    all_events: List[Dict[str, Any]] = []

    def capture_frame(rl_debug: Dict[str, Any], step_events: List[str]) -> None:
        beliefs = eng.enemy_beliefs_by_team["red"]
        rs = eng.robots["red_sentry"]
        red_ts = eng.teams["red"]
        blue_ts = eng.teams["blue"]
        if step_events:
            for ev in step_events:
                all_events.append({"t": round(eng.t, 1), "frame": len(frames), "text": ev})

        frames.append(
            {
                "t": round(eng.t, 1),
                "rune_window": eng.current_rune_window(),
                "robots": [
                    {
                        "id": r.robot_id,
                        "team": r.team,
                        "slot": r.slot,
                        "cfg": r.chassis_config,
                        "x": round(r.x, 2),
                        "y": round(r.y, 2),
                        "z": round(r.z, 2),
                        "hp": round(r.hp, 1),
                        "max_hp": round(r.max_hp, 1),
                        "lv": int(r.level),
                        "ammo": round(r.ammo, 0),
                        "alive": r.alive,
                        "weak": r.weakened,
                        "stance": r.stance,
                        "intent": r.fire_intent,
                        "fault": r.fault_type if r.fault_timer_s > 0.0 else "none",
                        "tgt": r.target_node_idx,
                        "tgt_id": g.nodes[r.target_node_idx].id,
                        "kills": int(r.kills),
                        "deaths": int(r.deaths),
                    }
                    for r in eng.robots.values()
                ],
                "beliefs": [
                    {
                        "id": eid,
                        "x": round(b.est_x, 2),
                        "y": round(b.est_y, 2),
                        "age": round(b.age_s, 1),
                        "has_hp": b.has_hp_info,
                        "hp_frac": round(b.est_hp_frac, 2),
                        "seen": b.age_s < 25.0 and b.confidence > 0.05,
                    }
                    for eid, b in beliefs.items()
                ],
                "combat": [
                    {
                        "ax": round(c.ax, 2),
                        "ay": round(c.ay, 2),
                        "tx": round(c.tx, 2),
                        "ty": round(c.ty, 2),
                        "kind": c.kind,
                    }
                    for c in eng.active_combat_lines
                ],
                "teams": {
                    k: {
                        "base_hp": round(ts.base_hp, 0),
                        "base_max": round(ts.base_max_hp, 0),
                        "outpost_hp": round(ts.outpost_hp, 0),
                        "outpost_alive": ts.outpost_alive,
                        "ctrl": round(ts.control_degree, 1),
                        "gold": round(ts.gold, 0),
                        "tc": int(ts.tech_core_level),
                        "rune": ts.rune_active_type or "",
                        "rune_t": round(ts.rune_buff_timer_s, 1),
                        "radar": ts.radar_profile,
                        "info_wave": ts.info_wave_profile,
                        "hit_rate": round(ts.team_hit_rate, 3),
                        "darts_left": int(ts.darts_remaining),
                        "dart_hits": int(ts.dart_hits_landed),
                        "play": ts.active_play,
                    }
                    for k, ts in eng.teams.items()
                },
                "territories": {
                    k: {
                        "ctrl": tr.controller,
                        "status": tr.status,
                        "contested": tr.contested,
                        "prog": round(tr.capture_progress_s, 1),
                    }
                    for k, tr in eng.territories.items()
                },
                "sentry_budgets": {
                    "enh_m": round(max(0.0, 15.0 - rs.enh_mobile_used_s), 1),
                    "enh_a": round(max(0.0, 15.0 - rs.enh_attack_used_s), 1),
                    "enh_d": round(max(0.0, 15.0 - rs.enh_defense_used_s), 1),
                    "free_ammo": round(rs.sentry_free_ammo_bank, 0),
                    "bb": int(rs.buyback_count),
                    "true_aim_diff": round(red_ts.team_hit_rate - blue_ts.team_hit_rate, 3),
                },
                "rl": rl_debug,
            }
        )

    capture_frame({"mode": "init", "top3": [], "aux": None}, [])

    done = False
    while not done:
        inf_overrides: Dict[str, Any] = {}
        inf_advisories: List[Dict[str, Any]] = []
        if inf_model is not None:
            i_obs_l, i_nm_l, i_em_l, i_nf_l = [], [], [], []
            for idx, slot in enumerate(INFANTRY_SLOTS):
                o_i = build_infantry_obs(eng, "red", slot, inf_steps_since[idx])
                nm_i = get_infantry_action_mask(eng, "red", slot)
                em_i = get_infantry_econ_mask(eng, "red", slot)
                nf_i = build_infantry_node_feats(eng, "red", slot, nm_i)
                i_obs_l.append(o_i); i_nm_l.append(nm_i); i_em_l.append(em_i); i_nf_l.append(nf_i)
            with torch.no_grad():
                inl, _, iil, iel, inf_h = inf_model.forward_actor_step(
                    torch.as_tensor(np.stack(i_obs_l), dtype=torch.float32, device=device),
                    inf_h,
                    node_feats=torch.as_tensor(np.stack(i_nf_l), dtype=torch.float32, device=device),
                )
                imn = inf_model._mask_logits(inl, torch.as_tensor(np.stack(i_nm_l), dtype=torch.bool, device=device))
                ime = inf_model._mask_logits(iel, torch.as_tensor(np.stack(i_em_l), dtype=torch.bool, device=device))
                iprobs = torch.softmax(imn, dim=-1).cpu().numpy()
                for idx, slot in enumerate(INFANTRY_SLOTS):
                    na_i = int(np.argmax(iprobs[idx])) if deterministic else int(torch.distributions.Categorical(logits=imn[idx]).sample().item())
                    ia_i = int(torch.argmax(iil[idx]).item()) if deterministic else int(torch.distributions.Categorical(logits=iil[idx]).sample().item())
                    ea_i = int(torch.argmax(ime[idx]).item()) if deterministic else int(torch.distributions.Categorical(logits=ime[idx]).sample().item())
                    if na_i == inf_last_node[idx]:
                        inf_steps_since[idx] += 1
                    else:
                        inf_steps_since[idx] = 0
                        inf_last_node[idx] = na_i
                    inf_overrides[f"red_{slot}"] = (na_i, None, FIRE_INTENTS[ia_i], ea_i)
                    top2 = np.sort(iprobs[idx])[-2:]
                    inf_advisories.append(
                        classify_macro_directive(eng, "red", slot, na_i, FIRE_INTENTS[ia_i], ea_i, float(top2[-1]), float(top2[0]))
                    )

        rl_debug: Dict[str, Any] = {"mode": "rule", "top3": [], "aux": None, "inf_adv": inf_advisories}
        if model is not None:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32, device=device).unsqueeze(0)
            nmask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=device).unsqueeze(0)
            emask_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool, device=device).unsqueeze(0)
            nf_t = (
                torch.as_tensor(info["node_feats"], dtype=torch.float32, device=device).unsqueeze(0)
                if model.node_feat_dim > 0 and "node_feats" in info
                else None
            )
            with torch.no_grad():
                n_logits, s_logits, i_logits, e_logits, h_a = model.forward_actor_step(obs_t, h_a, node_feats=nf_t)
                val, h_c = model.forward_critic_step(cs_t, h_c)
                raw_aux = model.aux_head(h_a.squeeze(0)).squeeze(0)
                aux_vals = [
                    float(raw_aux[0].item()),
                    float(torch.sigmoid(raw_aux[1]).item()),
                    float(torch.sigmoid(raw_aux[2]).item()),
                    float(torch.sigmoid(raw_aux[3]).item()),
                ]
                masked_n = model._mask_logits(n_logits, nmask_t)
                masked_e = model._mask_logits(e_logits, emask_t)
                n_probs = torch.softmax(masked_n, dim=-1).squeeze(0).cpu().numpy()
                if deterministic:
                    n_act = int(np.argmax(n_probs))
                    s_act = int(torch.argmax(s_logits, dim=-1).item())
                    i_act = int(torch.argmax(i_logits, dim=-1).item())
                    e_act = int(torch.argmax(masked_e, dim=-1).item())
                else:
                    n_act = int(torch.distributions.Categorical(logits=masked_n).sample().item())
                    s_act = int(torch.distributions.Categorical(logits=s_logits).sample().item())
                    i_act = int(torch.distributions.Categorical(logits=i_logits).sample().item())
                    e_act = int(torch.distributions.Categorical(logits=masked_e).sample().item())
            top3_idx = np.argsort(n_probs)[::-1][:3]
            rl_debug = {
                "mode": "rl",
                "val": round(float(val.item()), 2),
                "node": g.nodes[n_act].id,
                "stance": STANCES[s_act],
                "intent": FIRE_INTENTS[i_act],
                "econ": ECON_CMDS[e_act],
                "top3": [[int(i), g.nodes[int(i)].id, round(float(n_probs[int(i)]), 3)] for i in top3_idx],
                "aux": [round(x, 3) for x in aux_vals],
                "inf_adv": inf_advisories,
            }
            if inf_overrides:
                enemy_s_act = env._enemy_sentry_override_fn(eng) if env._enemy_sentry_override_fn is not None else None
                enemy_s_tuple = (
                    (int(enemy_s_act[0]), STANCES[int(enemy_s_act[1])], FIRE_INTENTS[int(enemy_s_act[2])], int(enemy_s_act[3]))
                    if enemy_s_act is not None
                    else None
                )
                done, _ = eng.step(
                    sentry_target_node_idx=n_act,
                    sentry_stance=STANCES[s_act],
                    sentry_fire_intent=FIRE_INTENTS[i_act],
                    sentry_econ_cmd=e_act,
                    enemy_sentry_action=enemy_s_tuple,
                    robot_overrides=inf_overrides,
                )
                obs = env._build_obs()
                info = env._build_info({}, obs)
            else:
                action = np.array([n_act, s_act, i_act, e_act], dtype=np.int64)
                obs, _, done, _, info = env.step(action)
        else:
            done, _ = eng.step(use_director_for_agent_sentry=True, robot_overrides=inf_overrides or None)
            obs = env._build_obs()
            info = env._build_info({}, obs)
        capture_frame(rl_debug, list(eng.step_events))

    summary = {
        "winner": eng.winner,
        "win_reason": eng.win_reason,
        "duration_s": round(eng.t, 1),
        "red_ctrl": round(eng.teams["red"].control_degree, 1),
        "blue_ctrl": round(eng.teams["blue"].control_degree, 1),
        "red_base": round(eng.teams["red"].base_hp, 0),
        "blue_base": round(eng.teams["blue"].base_hp, 0),
        "scenario": scenario_preset,
        "seed": seed,
        "red_policy": checkpoint.name if checkpoint else "rule_baseline",
        "blue_policy": enemy_checkpoint.name if enemy_checkpoint else "rule_baseline",
    }
    return {"map": map_meta, "summary": summary, "frames": frames, "events": all_events}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>RMUC 2027 Tactical Replay Viewer</title>
<style>
  :root {
    --bg: #0b1120; --panel: #111827; --border: #1f2937; --text: #e5e7eb; --muted: #94a3b8;
    --red: #ef4444; --blue: #3b82f6; --gold: #f59e0b; --green: #10b981; --cyan: #06b6d4;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 14px; }
  .header { display: flex; justify-content: space-between; align-items: center; padding: 10px 16px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 12px; flex-wrap: wrap; gap: 10px; }
  .title { font-size: 16px; font-weight: 700; color: #f8fafc; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 12px; font-weight: 600; background: #1e293b; color: #cbd5e1; margin-left: 6px; }
  .badge.red { background: rgba(239,68,68,.2); color: #fca5a5; }
  .badge.blue { background: rgba(59,130,246,.2); color: #93c5fd; }
  .layout { display: grid; grid-template-columns: minmax(700px, 1.55fr) 390px; gap: 12px; align-items: start; }
  @media (max-width: 1180px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .scoreboard { display: grid; grid-template-columns: 1fr auto 1fr; gap: 10px; align-items: center; margin-bottom: 10px; }
  .team-box { padding: 8px 12px; border-radius: 8px; background: #0f172a; border: 1px solid var(--border); }
  .team-box.red { border-left: 4px solid var(--red); }
  .team-box.blue { border-right: 4px solid var(--blue); text-align: right; }
  .clock-box { text-align: center; padding: 6px 14px; background: #0f172a; border-radius: 8px; border: 1px solid #334155; }
  .clock { font-size: 24px; font-weight: 800; font-variant-numeric: tabular-nums; color: #f8fafc; }
  .sub { font-size: 11px; color: var(--muted); margin-top: 2px; }
  canvas { width: 100%; height: auto; display: block; border-radius: 8px; background: #090f1d; border: 1px solid #1e293b; }
  .controls { display: flex; align-items: center; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  button { background: #1e293b; color: #f1f5f9; border: 1px solid #334155; border-radius: 6px; padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer; }
  button:hover { background: #334155; }
  button.active { background: #2563eb; border-color: #3b82f6; }
  input[type=range] { flex: 1; min-width: 180px; accent-color: #3b82f6; }
  .toggles { display: flex; gap: 12px; font-size: 12px; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }
  .toggles label { cursor: pointer; display: flex; align-items: center; gap: 4px; }
  .side { display: flex; flex-direction: column; gap: 10px; }
  h3 { font-size: 13px; color: #93c5fd; margin-bottom: 8px; letter-spacing: .3px; text-transform: uppercase; }
  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px; }
  .kv { background: #0f172a; padding: 6px 8px; border-radius: 6px; border: 1px solid #1e293b; }
  .kv .k { color: var(--muted); font-size: 10.5px; }
  .kv .v { color: #f8fafc; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .robot-row { display: grid; grid-template-columns: 90px 1fr 56px 64px; gap: 6px; align-items: center; font-size: 11.5px; padding: 4px 6px; border-radius: 5px; background: #0f172a; margin-bottom: 4px; }
  .bar { height: 7px; background: #1e293b; border-radius: 4px; overflow: hidden; }
  .bar > div { height: 100%; transition: width .08s; }
  .events { max-height: 210px; overflow-y: auto; font-size: 11.5px; }
  .ev { padding: 4px 6px; border-bottom: 1px solid #1e293b; cursor: pointer; display: flex; gap: 8px; }
  .ev:hover { background: #1e293b; }
  .ev.cur { background: rgba(59,130,246,.2); }
  .ev .et { color: var(--gold); font-weight: 700; min-width: 38px; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<div class="header">
  <div>
    <span class="title">RMUC 2027 2D Tactical Replay</span>
    <span id="hdrBadges"></span>
  </div>
  <div id="hdrSummary" style="font-size:12px;color:#cbd5e1;"></div>
</div>

<div class="layout">
  <div class="card">
    <div class="scoreboard">
      <div class="team-box red" id="redScore"></div>
      <div class="clock-box">
        <div class="clock" id="clock">00:00</div>
        <div class="sub" id="runeBanner">No Rune Window</div>
      </div>
      <div class="team-box blue" id="blueScore"></div>
    </div>
    <canvas id="arena" width="1120" height="600"></canvas>
    <div class="controls">
      <button id="btnPlay">Play</button>
      <button id="btnPrev">-1s</button>
      <button id="btnNext">+1s</button>
      <input id="scrubber" type="range" min="0" max="1" value="0" />
      <span id="frameLabel" style="font-size:12px;color:#94a3b8;min-width:68px;text-align:right;">0 / 0</span>
      <button class="spd" data-spd="1">1x</button>
      <button class="spd active" data-spd="4">4x</button>
      <button class="spd" data-spd="8">8x</button>
      <button class="spd" data-spd="16">16x</button>
    </div>
    <div class="toggles">
      <label><input type="checkbox" id="chkNodes" checked /> 56 Nodes & Labels</label>
      <label><input type="checkbox" id="chkEdges" checked /> Edges & Tunnels</label>
      <label><input type="checkbox" id="chkBelief" checked /> Red Radar Beliefs</label>
      <label><input type="checkbox" id="chkTop3" checked /> RL Top-3 Target Probs</label>
      <label><input type="checkbox" id="chkPaths" checked /> Target Arrows</label>
    </div>
  </div>

  <div class="side">
    <div class="card">
      <h3>Red Sentry RL Brain & GRU Aux</h3>
      <div class="kv-grid" id="brainGrid"></div>
    </div>
    <div class="card">
      <h3>Robots Status (HP / Lv / Stance)</h3>
      <div id="robotList"></div>
    </div>
    <div class="card">
      <h3>Key Match Events (Click to Jump)</h3>
      <div class="events" id="eventList"></div>
    </div>
  </div>
</div>

<script>
const DATA = __REPLAY_JSON__;
const canvas = document.getElementById("arena");
const ctx = canvas.getContext("2d");
const W = canvas.width, H = canvas.height;
const PAD = 28;
const sx = (x) => PAD + (x / DATA.map.width_m) * (W - 2 * PAD);
const sy = (y) => H - PAD - (y / DATA.map.height_m) * (H - 2 * PAD);
const sw = (dx) => (dx / DATA.map.width_m) * (W - 2 * PAD);
const sh = (dy) => (dy / DATA.map.height_m) * (H - 2 * PAD);

const scrubber = document.getElementById("scrubber");
scrubber.max = DATA.frames.length - 1;

let cur = 0, playing = false, speed = 4, lastTs = 0, acc = 0;

// Header
const S = DATA.summary;
document.getElementById("hdrBadges").innerHTML =
  `<span class="badge">${DATA.map.nodes.length} Nodes</span>` +
  `<span class="badge">${S.scenario}</span>` +
  `<span class="badge ${S.winner === 'red' ? 'red' : 'blue'}">Winner: ${S.winner.toUpperCase()} (${S.win_reason})</span>`;
document.getElementById("hdrSummary").textContent =
  `Red: ${S.red_policy} vs Blue: ${S.blue_policy} | Final Ctrl ${S.red_ctrl} : ${S.blue_ctrl} | Seed ${S.seed}`;

// Events
const evEl = document.getElementById("eventList");
DATA.events.forEach((e, idx) => {
  const d = document.createElement("div");
  d.className = "ev";
  d.dataset.frame = e.frame;
  const mm = String(Math.floor(e.t / 60)).padStart(1, "0");
  const ss = String(Math.floor(e.t % 60)).padStart(2, "0");
  d.innerHTML = `<span class="et">${mm}:${ss}</span><span>${e.text}</span>`;
  d.onclick = () => { cur = e.frame; scrubber.value = cur; render(); };
  evEl.appendChild(d);
});

const STANCE_COLOR = {
  mobile: "#38bdf8", attack: "#f97316", defense: "#22c55e",
  enh_mobile: "#06b6d4", enh_attack: "#ef4444", enh_defense: "#a855f7"
};

function fmtClock(t) {
  const m = Math.floor(t / 60), s = Math.floor(t % 60);
  return `${String(m).padStart(2,"0")}:${String(s).padStart(2,"0")}`;
}

function drawArena(f) {
  ctx.clearRect(0, 0, W, H);
  // Field background & midfield
  ctx.fillStyle = "#0b1324";
  ctx.fillRect(PAD, PAD, W - 2 * PAD, H - 2 * PAD);
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 2;
  ctx.strokeRect(PAD, PAD, W - 2 * PAD, H - 2 * PAD);

  ctx.save();
  ctx.setLineDash([6, 6]);
  ctx.strokeStyle = "#334155";
  ctx.beginPath(); ctx.moveTo(sx(14), PAD); ctx.lineTo(sx(14), H - PAD); ctx.stroke();
  ctx.restore();

  // Obstacles
  DATA.map.obstacles.forEach(o => {
    const x1 = sx(o.x1), y2 = sy(o.y2);
    ctx.fillStyle = o.h >= 2.0 ? "rgba(180,83,9,0.55)" : "rgba(71,85,105,0.45)";
    ctx.strokeStyle = o.h >= 2.0 ? "#f59e0b" : "#64748b";
    ctx.lineWidth = 1.2;
    ctx.fillRect(x1, y2, sw(o.x2 - o.x1), sh(o.y2 - o.y1));
    ctx.strokeRect(x1, y2, sw(o.x2 - o.x1), sh(o.y2 - o.y1));
  });

  // Edges
  if (document.getElementById("chkEdges").checked) {
    DATA.map.edges.forEach(e => {
      const u = DATA.map.nodes[e.u], v = DATA.map.nodes[e.v];
      ctx.beginPath();
      ctx.moveTo(sx(u.x), sy(u.y));
      ctx.lineTo(sx(v.x), sy(v.y));
      if (e.type === "tunnel") { ctx.strokeStyle = "rgba(245,158,11,0.55)"; ctx.lineWidth = 2.0; ctx.setLineDash([5,4]); }
      else if (e.type === "vault_tunnel") { ctx.strokeStyle = "rgba(192,132,252,0.4)"; ctx.lineWidth = 1.4; ctx.setLineDash([2,3]); }
      else if (e.type === "jump_highland") { ctx.strokeStyle = "rgba(16,185,129,0.5)"; ctx.lineWidth = 1.6; ctx.setLineDash([]); }
      else if (e.type === "drop_step2") { ctx.strokeStyle = "rgba(6,182,212,0.45)"; ctx.lineWidth = 1.5; ctx.setLineDash([]); }
      else { ctx.strokeStyle = "rgba(148,163,184,0.18)"; ctx.lineWidth = 1.0; ctx.setLineDash([]); }
      ctx.stroke();
      ctx.setLineDash([]);
    });
  }

  // Nodes
  if (document.getElementById("chkNodes").checked) {
    DATA.map.nodes.forEach(n => {
      const x = sx(n.x), y = sy(n.y);
      const isForbid = n.tags.includes("forbidden_red") || n.tags.includes("forbidden_blue");
      const isKey = n.tags.some(t => ["base","outpost","fortress","supply","central_buff_red","central_buff_blue","rune_activation","assembly"].includes(t));
      ctx.beginPath();
      ctx.arc(x, y, isKey ? 5.2 : 3.2, 0, Math.PI * 2);
      ctx.fillStyle = isForbid ? "#7f1d1d" : (n.team === "red" ? "rgba(239,68,68,0.65)" : "rgba(59,130,246,0.65)");
      ctx.fill();
      if (isForbid) {
        ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 1.5; ctx.stroke();
      }
      if (isKey || n.tags.includes("spawn_camp") || n.tags.includes("pillar_peek")) {
        ctx.fillStyle = "rgba(203,213,225,0.65)";
        ctx.font = "9px monospace";
        ctx.fillText(n.id.replace(/^[RB]_/, ""), x + 6, y - 4);
      }
    });
  }

  // RL Top-3 Target probabilities
  if (document.getElementById("chkTop3").checked && f.rl && f.rl.top3) {
    f.rl.top3.forEach(([idx, id, p], rank) => {
      if (p < 0.03) return;
      const n = DATA.map.nodes[idx];
      const x = sx(n.x), y = sy(n.y);
      ctx.beginPath();
      ctx.arc(x, y, 10 + p * 16, 0, Math.PI * 2);
      ctx.strokeStyle = rank === 0 ? "rgba(250,204,21,0.9)" : "rgba(250,204,21,0.4)";
      ctx.lineWidth = rank === 0 ? 2.5 : 1.5;
      ctx.stroke();
      ctx.fillStyle = "#fde047";
      ctx.font = "bold 10px monospace";
      ctx.fillText(`${Math.round(p*100)}%`, x - 10, y + 18);
    });
  }

  // Red Radar Beliefs
  if (document.getElementById("chkBelief").checked) {
    f.beliefs.forEach(b => {
      if (!b.seen) return;
      const x = sx(b.x), y = sy(b.y);
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(x, y, 12, 0, Math.PI * 2);
      ctx.strokeStyle = b.has_hp ? "#22d3ee" : "#94a3b8";
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.restore();
    });
  }

  // Target Arrows
  if (document.getElementById("chkPaths").checked) {
    f.robots.forEach(r => {
      if (!r.alive) return;
      const tn = DATA.map.nodes[r.tgt];
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(sx(r.x), sy(r.y));
      ctx.lineTo(sx(tn.x), sy(tn.y));
      ctx.strokeStyle = r.slot === "sentry"
        ? (r.team === "red" ? "rgba(250,204,21,0.75)" : "rgba(147,197,253,0.6)")
        : (r.team === "red" ? "rgba(239,68,68,0.22)" : "rgba(59,130,246,0.22)");
      ctx.lineWidth = r.slot === "sentry" ? 2.0 : 1.0;
      ctx.stroke();
      ctx.restore();
    });
  }

  // Combat fire / siege / dart tracers
  if (f.combat) {
    f.combat.forEach(c => {
      ctx.beginPath();
      ctx.moveTo(sx(c.ax), sy(c.ay));
      ctx.lineTo(sx(c.tx), sy(c.ty));
      ctx.strokeStyle = c.kind === "dart" ? "#e879f9" : (c.kind === "siege" ? "#fb923c" : "rgba(253,224,71,0.55)");
      ctx.lineWidth = c.kind === "dart" ? 2.8 : 1.5;
      ctx.stroke();
    });
  }

  // Robots
  const SLOT_LABEL = { sentry: "S", heavy: "H", infantry_1: "I1", infantry_2: "I2" };
  f.robots.forEach(r => {
    const x = sx(r.x), y = sy(r.y);
    const rad = r.slot === "sentry" ? 11 : (r.slot === "heavy" ? 10 : 8.5);
    ctx.save();
    if (!r.alive) ctx.globalAlpha = 0.25;
    // Stance halo
    if (r.alive && r.slot === "sentry") {
      ctx.beginPath();
      ctx.arc(x, y, rad + 4, 0, Math.PI * 2);
      ctx.strokeStyle = STANCE_COLOR[r.stance] || "#fff";
      ctx.lineWidth = r.stance.startsWith("enh_") ? 3.2 : 2.0;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = r.team === "red" ? "#dc2626" : "#2563eb";
    ctx.fill();
    ctx.strokeStyle = r.weak ? "#facc15" : (r.fault !== "none" ? "#f43f5e" : "#f8fafc");
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.fillStyle = "#fff";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(SLOT_LABEL[r.slot] || "?", x, y);

    // HP bar above robot
    const bw = 26, bh = 4, frac = Math.max(0, Math.min(1, r.hp / Math.max(1, r.max_hp)));
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(x - bw / 2, y - rad - 9, bw, bh);
    ctx.fillStyle = frac > 0.5 ? "#22c55e" : (frac > 0.25 ? "#f59e0b" : "#ef4444");
    ctx.fillRect(x - bw / 2, y - rad - 9, bw * frac, bh);
    if (r.fault !== "none") {
      ctx.fillStyle = "#fda4af";
      ctx.font = "bold 9px monospace";
      ctx.fillText("FLT", x, y + rad + 9);
    }
    ctx.restore();
  });
}

function renderHUD(f) {
  const rt = f.teams.red, bt = f.teams.blue;
  document.getElementById("clock").textContent = fmtClock(f.t);
  document.getElementById("runeBanner").textContent =
    f.rune_window ? `RUNE WINDOW: ${f.rune_window.toUpperCase()}` : `T=${f.t.toFixed(0)}s / 420s`;
  document.getElementById("redScore").innerHTML =
    `<div style="font-weight:800;color:#fca5a5;">RED | Ctrl ${rt.ctrl} | Gold ${rt.gold} | TC Lv.${rt.tc}</div>` +
    `<div class="sub">Base ${rt.base_hp}/${rt.base_max} | Outpost ${rt.outpost_alive ? rt.outpost_hp : 'DEAD'} | Aim ${(rt.hit_rate*100).toFixed(0)}% | Radar ${rt.radar}/${rt.info_wave}</div>`;
  document.getElementById("blueScore").innerHTML =
    `<div style="font-weight:800;color:#93c5fd;">BLUE | Ctrl ${bt.ctrl} | Gold ${bt.gold} | TC Lv.${bt.tc}</div>` +
    `<div class="sub">Base ${bt.base_hp}/${bt.base_max} | Outpost ${bt.outpost_alive ? bt.outpost_hp : 'DEAD'} | Aim ${(bt.hit_rate*100).toFixed(0)}% | Radar ${bt.radar}/${bt.info_wave}</div>`;

  const rl = f.rl || {}, sb = f.sentry_budgets || {};
  const aux = rl.aux || [0, 0, 0, 0];
  document.getElementById("brainGrid").innerHTML = `
    <div class="kv"><div class="k">Target Node</div><div class="v">${rl.node || "-"}</div></div>
    <div class="kv"><div class="k">Stance / Intent / Econ</div><div class="v">${rl.stance || "-"} / ${rl.intent || "-"} / ${rl.econ || "-"}</div></div>
    <div class="kv"><div class="k">GRU Aux Aim Pred vs True</div><div class="v">${aux[0].toFixed(3)} vs ${sb.true_aim_diff.toFixed(3)}</div></div>
    <div class="kv"><div class="k">Aux Faults (Own/Opp/Rad)</div><div class="v">${aux[1].toFixed(2)} / ${aux[2].toFixed(2)} / ${aux[3].toFixed(2)}</div></div>
    <div class="kv"><div class="k">Enhanced Left (M/A/D)</div><div class="v">${sb.enh_m}s / ${sb.enh_a}s / ${sb.enh_d}s</div></div>
    <div class="kv"><div class="k">Free Ammo Bank / Buybacks</div><div class="v">${sb.free_ammo} / ${sb.bb}</div></div>
  `;

  document.getElementById("robotList").innerHTML = f.robots.map(r => {
    const pct = Math.round(100 * r.hp / Math.max(1, r.max_hp));
    const col = r.team === "red" ? "#ef4444" : "#3b82f6";
    const st = r.alive ? (r.weak ? "WEAK" : (r.slot === "sentry" ? r.stance : `Lv.${r.lv}`)) : "DEAD";
    return `<div class="robot-row">
      <span style="color:${col};font-weight:700;">${r.team[0].toUpperCase()}_${r.slot.replace("infantry_","inf")}</span>
      <div class="bar"><div style="width:${pct}%;background:${col};"></div></div>
      <span style="text-align:right;">${Math.round(r.hp)}</span>
      <span style="text-align:right;color:#94a3b8;">${st}</span>
    </div>`;
  }).join("");

  document.getElementById("frameLabel").textContent = `${cur} / ${DATA.frames.length - 1}`;
  document.querySelectorAll(".ev").forEach(el => {
    el.classList.toggle("cur", Number(el.dataset.frame) === cur);
  });
}

function render() {
  const f = DATA.frames[cur];
  drawArena(f);
  renderHUD(f);
}

function loop(ts) {
  if (playing) {
    if (!lastTs) lastTs = ts;
    acc += ((ts - lastTs) / 1000) * speed;
    lastTs = ts;
    while (acc >= 1) {
      acc -= 1;
      if (cur < DATA.frames.length - 1) cur++;
      else { playing = false; document.getElementById("btnPlay").textContent = "Play"; break; }
    }
    scrubber.value = cur;
    render();
  } else {
    lastTs = 0;
  }
  requestAnimationFrame(loop);
}

document.getElementById("btnPlay").onclick = () => {
  playing = !playing;
  document.getElementById("btnPlay").textContent = playing ? "Pause" : "Play";
};
document.getElementById("btnPrev").onclick = () => { cur = Math.max(0, cur - 1); scrubber.value = cur; render(); };
document.getElementById("btnNext").onclick = () => { cur = Math.min(DATA.frames.length - 1, cur + 1); scrubber.value = cur; render(); };
scrubber.oninput = (e) => { cur = Number(e.target.value); render(); };
document.querySelectorAll(".spd").forEach(b => {
  b.onclick = () => {
    speed = Number(b.dataset.spd);
    document.querySelectorAll(".spd").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
  };
});
["chkNodes","chkEdges","chkBelief","chkTop3","chkPaths"].forEach(id => {
  document.getElementById(id).onchange = render;
});
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); document.getElementById("btnPlay").click(); }
  else if (e.code === "ArrowLeft") document.getElementById("btnPrev").click();
  else if (e.code === "ArrowRight") document.getElementById("btnNext").click();
});

render();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Export interactive HTML/Canvas 2D tactical match replay.")
    p.add_argument("--checkpoint", type=str, default=None, help="Red Sentry RL checkpoint (.pt); omit for rule baseline.")
    p.add_argument("--infantry-checkpoint", type=str, default=None, help="Optional Red 2-Infantry Coop RL checkpoint (.pt).")
    p.add_argument("--enemy-checkpoint", type=str, default=None, help="Optional Blue Sentry RL checkpoint (.pt) for self-play.")
    p.add_argument(
        "--scenario",
        type=str,
        default="normal",
        choices=["normal", "blind", "ghost_radar", "aim_disadv", "aim_adv", "fault_3v4"],
    )
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--stochastic", action="store_true", help="Sample stochastically instead of greedy argmax.")
    p.add_argument("--out", type=str, default=str(ROOT / "artifacts" / "replay_match.html"))
    args = p.parse_args()

    ckpt = Path(args.checkpoint) if args.checkpoint else None
    ickpt = Path(args.infantry_checkpoint) if args.infantry_checkpoint else None
    eckpt = Path(args.enemy_checkpoint) if args.enemy_checkpoint else None
    data = record_match_data(
        checkpoint=ckpt,
        enemy_checkpoint=eckpt,
        scenario_preset=args.scenario,
        seed=args.seed,
        device_str=args.device,
        deterministic=not args.stochastic,
        infantry_checkpoint=ickpt,
    )
    html = HTML_TEMPLATE.replace("__REPLAY_JSON__", json.dumps(data, separators=(",", ":")))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    s = data["summary"]
    print(
        f"Exported interactive HTML replay -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB, "
        f"{len(data['frames'])} frames, winner={s['winner']} [{s['win_reason']}], ctrl={s['red_ctrl']}:{s['blue_ctrl']})"
    )


if __name__ == "__main__":
    main()
