#!/usr/bin/env python3
"""Inspect RMUC 2027 arena topology, capability path advantages, and export map overview PNG."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.map_graph import ArenaGraph
from sentry_sim.visualizer import render_arena_overview

CAP_SETS = {
    "standard (重装/常规步兵)": frozenset(),
    "tunnel   (狗洞哨兵/狗洞步兵)": frozenset({"CRAWL_TUNNEL"}),
    "leg      (轮腿步兵)": frozenset({"DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"}),
    "hybrid   (狗洞+轮腿全能)": frozenset({"CRAWL_TUNNEL", "DROP_STEP2", "JUMP_HIGHLAND", "VAULT_TUNNEL"}),
}


def main() -> None:
    graph = ArenaGraph.from_yaml(ROOT / "configs" / "map_rmuc2027.yaml")
    out = render_arena_overview(graph, ROOT / "artifacts" / "rmuc2027_map_overview.png")
    print(f"Saved arena topology diagram -> {out}")
    print(f"Nodes: {graph.num_nodes}, Directed Edges: {len(graph.all_edges)}, LOS Obstacles: {len(graph.obstacles)}\n")

    test_routes = [
        ("R_SUPPLY", "R_OUTPOST", "红补给 -> 红前哨站 (公路隧道捷径)"),
        ("R_TUNNEL_SOUTH", "B_TRAPEZOID", "红南隧道口 -> 蓝梯形高地 (原飞坡改远高地隧道)"),
        ("R_CENTRAL_FOOT", "R_CENTRAL_BUFF", "红中央坡脚 -> 红中央高地增益点 (轮腿直跳 vs 12°坡)"),
        ("R_TRAPEZOID", "R_VANTAGE", "红梯形高地 -> 红制高点 (2027三级台阶)"),
    ]
    for src_id, dst_id, desc in test_routes:
        u = graph.node_by_id[src_id].idx
        v = graph.node_by_id[dst_id].idx
        print(f"Route: {desc} ({src_id} -> {dst_id})")
        for name, caps in CAP_SETS.items():
            cost = graph.shortest_cost(u, v, caps)
            edges = graph.shortest_path_edges(u, v, caps)
            hops = [graph.nodes[u].id] + [
                f"{graph.nodes[e.v_idx].id}({e.edge_type})" if e.edge_type != "normal" else graph.nodes[e.v_idx].id
                for e in edges
            ]
            print(f"  {name:26s} | cost={cost:5.2f}m | {' -> '.join(hops)}")
        print()


if __name__ == "__main__":
    main()
