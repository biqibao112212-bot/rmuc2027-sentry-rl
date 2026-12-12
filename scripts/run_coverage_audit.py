#!/usr/bin/env python3
"""Run multi-scenario batch simulation to benchmark speed & verify RMUC 2027 coverage."""

from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.engine import RMUC2027Engine


def main(num_episodes: int = 120) -> None:
    eng = RMUC2027Engine(
        rules_path=ROOT / "configs" / "rules_rmuc2027.yaml",
        map_path=ROOT / "configs" / "map_rmuc2027.yaml",
        playbooks_path=ROOT / "configs" / "playbooks.yaml",
        agent_team="red",
        seed=2027,
    )

    winners = Counter()
    reasons = Counter()
    start_modes = Counter()
    inf_configs = Counter()
    radar_profiles = Counter()
    dart_profiles = Counter()
    plays_used = Counter()
    node_visits = Counter()

    total_steps = 0
    total_dart_hits = 0
    total_tech_cores = 0
    total_runes = 0
    total_flips = 0
    total_special_edges = 0
    total_disrupts = 0
    total_breaches = 0
    archetypes_seen = Counter()
    proc_play_count = 0
    curated_play_count = 0

    t0 = time.perf_counter()
    for ep in range(num_episodes):
        eng.reset(seed=1000 + ep)
        sc = eng.scenario
        start_modes[sc.start_mode] += 1
        for cfg in (*sc.red_infantry_configs, *sc.blue_infantry_configs):
            inf_configs[cfg] += 1
        radar_profiles[sc.red_radar_profile] += 1
        radar_profiles[sc.blue_radar_profile] += 1
        dart_profiles[sc.red_dart_profile] += 1
        dart_profiles[sc.blue_dart_profile] += 1
        for r in eng.robots.values():
            archetypes_seen[r.archetype] += 1

        while not eng.done:
            _, stats = eng.step(use_director_for_agent_sentry=True)
            total_steps += 1
            total_flips += int(stats["territory_flipped_for_us"] + stats["territory_flipped_against_us"])
            total_disrupts += int(stats["sentry_disrupt_event"])
            for r in eng.robots.values():
                if r.alive:
                    node_visits[eng.graph.nodes[r.current_node_idx].id] += 1
            for ev in eng.step_events:
                if "成功激活" in ev:
                    total_runes += 1

        winners[eng.winner] += 1
        reasons[eng.win_reason] += 1
        for team in ("red", "blue"):
            ap = eng.teams[team].active_play
            plays_used[ap] += 1
            if ap.startswith("proc_"):
                proc_play_count += 1
            else:
                curated_play_count += 1
            total_dart_hits += eng.teams[team].dart_hits_landed
            total_tech_cores += eng.teams[team].tech_core_level
        for r in eng.robots.values():
            total_special_edges += r.special_edges_used
            total_breaches += r.fortress_breaches

    elapsed = time.perf_counter() - t0
    sps = total_steps / max(1e-6, elapsed)

    print(f"=== RMUC 2027 Environment Coverage & Throughput Audit ({num_episodes} matches) ===")
    print(f"Total decision steps : {total_steps:,} in {elapsed:.2f}s ({sps:,.1f} steps/sec)")
    print(f"Winners              : {dict(winners)}")
    print(f"Win reasons          : {dict(reasons)}")
    print(f"Start modes          : {dict(start_modes)}")
    print(f"Infantry configs     : {dict(inf_configs)}")
    print(f"Bot archetypes       : {dict(archetypes_seen)}")
    print(f"End-play mix         : curated={curated_play_count}, procedural_random={proc_play_count} (unique={len(plays_used)})")
    print(f"Radar profiles       : {dict(radar_profiles)}")
    print(f"Dart profiles        : {dict(dart_profiles)}")
    print(f"Avg dart hits / match: {total_dart_hits / num_episodes:.2f}")
    print(f"Avg tech cores/match : {total_tech_cores / num_episodes:.2f}")
    print(f"Avg runes / match    : {total_runes / num_episodes:.2f}")
    print(f"Avg fortress breaches: {total_breaches / num_episodes:.2f}")
    print(f"Avg territory flips  : {total_flips / num_episodes:.2f}")
    print(f"Avg special edges/m  : {total_special_edges / num_episodes:.2f}")
    print(f"Visited nodes        : {len(node_visits)} / {eng.graph.num_nodes}")
    unvisited = [n.id for n in eng.graph.nodes if node_visits[n.id] == 0]
    if unvisited:
        print(f"  [!] Unvisited nodes: {unvisited}")
    print(f"Top 6 hottest nodes  : {node_visits.most_common(6)}")


if __name__ == "__main__":
    main()
