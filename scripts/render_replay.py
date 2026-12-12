#!/usr/bin/env python3
"""Simulate a full 420s RMUC 2027 match and render storyboard PNG + animated GIF replay."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.engine import RMUC2027Engine, ScenarioConfig
from sentry_sim.visualizer import render_replay_gif, render_storyboard


def main() -> None:
    eng = RMUC2027Engine(
        rules_path=ROOT / "configs" / "rules_rmuc2027.yaml",
        map_path=ROOT / "configs" / "map_rmuc2027.yaml",
        playbooks_path=ROOT / "configs" / "playbooks.yaml",
        agent_team="red",
        seed=42,
    )
    scenario = ScenarioConfig(
        red_infantry_configs=("tunnel", "leg"),
        blue_infantry_configs=("leg", "hybrid"),
        red_radar_profile="strong",
        blue_radar_profile="medium",
        red_dart_profile="medium",
        blue_dart_profile="strong",
        red_skill_tier="medium",
        blue_skill_tier="medium",
        red_initial_play="dual_infantry_central_rush",
        blue_initial_play="split_flank_and_pin",
        start_mode="full_match",
    )
    eng.reset(seed=42, scenario=scenario, record_replay=True)

    all_events = []
    while not eng.done:
        eng.step(use_director_for_agent_sentry=True)
        all_events.extend(eng.step_events)

    print(f"Match finished at t={eng.t:.1f}s | Winner={eng.winner} ({eng.win_reason})")
    print(
        f"RED  Ctrl={eng.teams['red'].control_degree:.1f}, Base={eng.teams['red'].base_hp:.0f}, "
        f"Outpost={eng.teams['red'].outpost_hp:.0f}, TechCore=Lv.{eng.teams['red'].tech_core_level}, "
        f"DartHits={eng.teams['red'].dart_hits_landed}"
    )
    print(
        f"BLUE Ctrl={eng.teams['blue'].control_degree:.1f}, Base={eng.teams['blue'].base_hp:.0f}, "
        f"Outpost={eng.teams['blue'].outpost_hp:.0f}, TechCore=Lv.{eng.teams['blue'].tech_core_level}, "
        f"DartHits={eng.teams['blue'].dart_hits_landed}"
    )
    print(f"Sample match events ({len(all_events)} total):")
    for ev in all_events[:15]:
        print(f"  {ev}")

    sb_path = render_storyboard(eng.graph, eng.replay_frames, ROOT / "artifacts" / "match_storyboard.png")
    gif_path = render_replay_gif(eng.graph, eng.replay_frames, ROOT / "artifacts" / "match_replay.gif", stride=4, fps=8)
    print(f"Saved storyboard -> {sb_path}")
    print(f"Saved replay GIF -> {gif_path}")


if __name__ == "__main__":
    main()
