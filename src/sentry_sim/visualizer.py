"""2D Arena Topology & Match Replay Visualizer (RMUC 2027 Official V1.0.0 Floorplan + Graph)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from sentry_sim.map_graph import ArenaGraph
from sentry_sim.state import MatchSnapshot

EDGE_STYLES = {
    "normal":        {"color": "#94a3b8", "lw": 1.35, "ls": "-",  "alpha": 0.50, "arrow": False},
    "tunnel":        {"color": "#f59e0b", "lw": 2.60, "ls": "--", "alpha": 0.92, "arrow": False},
    "vault_tunnel":  {"color": "#c084fc", "lw": 2.10, "ls": ":",  "alpha": 0.88, "arrow": False},
    "drop_step2":    {"color": "#06b6d4", "lw": 2.00, "ls": "-",  "alpha": 0.90, "arrow": True},
    "jump_highland": {"color": "#10b981", "lw": 2.30, "ls": "-",  "alpha": 0.95, "arrow": True},
}

CONFIG_BADGE = {"standard": "S", "tunnel": "T", "leg": "L", "hybrid": "H"}
SLOT_MARKER = {"heavy": "s", "infantry_1": "o", "infantry_2": "o", "sentry": "D"}


def _mirror_poly(pts: List[tuple[float, float]], w: float = 28.0, h: float = 15.0) -> List[tuple[float, float]]:
    return [(w - x, h - y) for x, y in pts]


def _draw_official_v1_terrain(ax: plt.Axes, w: float = 28.0, h: float = 15.0, detailed: bool = True) -> None:
    """Draw official RMUC 2027 V1.0.0 (Fig 4-4 / 4-5 / 5-23) architectural terrain footprints."""
    # 1. Supply / Resource / Workbench Zones (Red bottom-left, Blue top-right)
    red_supply = [(0.0, 0.0), (3.55, 0.0), (3.55, 2.65), (0.0, 2.65)]
    for poly, fc, ec in (
        (red_supply, "#14532d", "#22c55e"),
        (_mirror_poly(red_supply, w, h), "#14532d", "#22c55e"),
    ):
        ax.add_patch(patches.Polygon(poly, closed=True, fc=fc, ec=ec, lw=1.2, alpha=0.35, zorder=0))

    # 2. High Vantage Points ([10] 制高点, 2.4m x 2.4m, z=0.80m) + Dart Station corners
    red_vantage = [(0.30, 10.20), (2.70, 10.20), (2.70, 12.60), (0.30, 12.60)]
    for poly, ec in (
        (red_vantage, "#f87171"),
        (_mirror_poly(red_vantage, w, h), "#60a5fa"),
    ):
        ax.add_patch(patches.Polygon(poly, closed=True, fc="#475569", ec=ec, lw=1.6, alpha=0.55, zorder=0))

    # Dart Launch Stations (Red top-left, Blue bottom-right)
    for (dx, dy, col) in ((0.4, 13.4, "#ef4444"), (25.2, 0.4, "#3b82f6")):
        ax.add_patch(patches.Rectangle((dx, dy), 2.4, 1.2, fc="#1e293b", ec=col, lw=1.1, ls=":", alpha=0.7, zorder=0))
        if detailed:
            ax.text(dx + 1.2, dy + 0.6, "DART", color=col, fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=1)

    # 3. Trapezoid Highlands ([21] 梯形高地 + narrow bridge meeting enemy [5] Far-Highland Tunnel at x=12.5/15.5m)
    red_trap = [(2.95, 10.85), (7.55, 10.85), (9.30, 13.70), (12.80, 13.70), (12.80, 14.80), (2.95, 14.80)]
    for poly, ec in (
        (red_trap, "#ef4444"),
        (_mirror_poly(red_trap, w, h), "#3b82f6"),
    ):
        ax.add_patch(patches.Polygon(poly, closed=True, fc="#334155", ec=ec, lw=1.4, alpha=0.42, zorder=0))

    # 4. Elevated Highway Deck (z=0.20m — higher than Base floor z=0.0m, slightly below Central Highland z=0.35-0.40m!)
    red_hw_deck = [(7.80, 0.15), (14.40, 0.15), (14.40, 2.55), (7.80, 2.35)]
    for poly, ec in (
        (red_hw_deck, "#94a3b8"),
        (_mirror_poly(red_hw_deck, w, h), "#94a3b8"),
    ):
        ax.add_patch(patches.Polygon(poly, closed=True, fc="#334155", ec=ec, lw=1.0, alpha=0.45, zorder=0))

    # Bumpy Highway Sections + U-turn Platform (slow fallback for Heavy/Standard ONLY; Tunnel/Leg never use!)
    red_bump = [(4.10, 0.15), (7.80, 0.15), (7.80, 2.25), (4.10, 2.25)]
    for poly in (red_bump, _mirror_poly(red_bump, w, h)):
        ax.add_patch(patches.Polygon(poly, closed=True, fc="#1e293b", ec="#ef4444", lw=1.2, ls=":", hatch="///", alpha=0.45, zorder=0))
    # Highlight [2] 200mm Highway Step (west of [3] Tunnel, x=7.9..9.0m, y=2.35m)
    ax.plot([7.95, 9.00], [2.35, 2.35], color="#06b6d4", lw=3.2, solid_capstyle="butt", zorder=2)
    ax.plot([19.00, 20.05], [12.65, 12.65], color="#06b6d4", lw=3.2, solid_capstyle="butt", zorder=2)

    # 5. Centerline Bases & Fortresses (y = 7.5m) + [8] Lowland Highland-Crossing strips (x=8.7m / 19.3m)
    for (cx, cy, r_hex, col) in (
        (2.41, 7.50, 1.45, "#ef4444"),
        (6.57, 7.50, 1.15, "#f87171"),
        (25.59, 7.50, 1.45, "#3b82f6"),
        (21.43, 7.50, 1.15, "#60a5fa"),
    ):
        ax.add_patch(
            patches.RegularPolygon((cx, cy), numVertices=6, radius=r_hex, fc=col, ec=col, lw=1.4, alpha=0.22, zorder=0)
        )
    for x0 in (8.65, 18.60):
        ax.add_patch(patches.Rectangle((x0, 6.05), 0.75, 2.90, fc="#16a34a", ec="#4ade80", lw=1.0, alpha=0.25, zorder=0))

    # 6. STRICTLY ENCLOSED Hexagonal Central Highland ([16] 中央高地, 10.82m x 7.74m, z=0.35-0.40m, INCLUDES R_OUTPOST & B_OUTPOST!)
    central_outer = [
        (10.25, 5.70),
        (10.25, 9.30),
        (13.25, 12.15),
        (17.45, 12.15),
        (17.75, 9.30),
        (17.75, 5.70),
        (14.75, 2.85),
        (10.55, 2.85),
    ]
    ax.add_patch(
        patches.Polygon(central_outer, closed=True, fc="#42331b", ec="#f59e0b", lw=2.6, alpha=0.58, zorder=0)
    )
    # Highlight West & East 2988mm 2-Tier Steps (二级台阶: Leg/Hybrid ONLY!)
    for x_step in (10.25, 17.75):
        ax.plot([x_step, x_step], [6.00, 9.00], color="#06b6d4", lw=4.5, solid_capstyle="butt", zorder=2)

    # Central Highland E/W green buff strips (Fig 5-23 [12])
    for x0 in (11.05, 16.20):
        ax.add_patch(patches.Rectangle((x0, 5.80), 0.75, 3.40, fc="#16a34a", ec="#4ade80", lw=1.1, alpha=0.38, zorder=1))

    # 7. Central Island: Energy Mechanism ([18]) directly above Red/Blue Tech Core Assembly ([20]/[8])
    island = [(12.35, 8.15), (13.85, 9.55), (15.65, 6.85), (14.15, 5.45)]
    ax.add_patch(patches.Polygon(island, closed=True, fc="#451a03", ec="#f59e0b", lw=1.6, alpha=0.65, zorder=1))
    if detailed:
        ax.text(14.0, 7.50, "RUNE +\nTECH CORE", color="#fef08a", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=4)

    # 8. Clear architectural labels for Central Highland boundary, 2-Tier Steps, 12-deg Ramps, and all 6 official tunnels
    if detailed:
        ax.text(14.00, 11.45, "CENTRAL HIGHLAND PLATEAU (z=0.35-0.40m)", color="#fde68a", fontsize=6.0, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(11.10, 0.55, "Elevated Highway (z=0.20m)", color="#cbd5e1", fontsize=5.2, ha="center", va="center", zorder=2)
        ax.text(16.90, 14.45, "Elevated Highway (z=0.20m)", color="#cbd5e1", fontsize=5.2, ha="center", va="center", zorder=2)
        ax.text(10.05, 8.65, "2-Tier\nSteps", color="#22d3ee", fontsize=5.5, fontweight="bold", ha="right", va="center", zorder=4)
        ax.text(17.95, 6.35, "2-Tier\nSteps", color="#22d3ee", fontsize=5.5, fontweight="bold", ha="left", va="center", zorder=4)
        ax.text(11.75, 3.25, "12° Ramp", color="#4ade80", fontsize=5.5, fontweight="bold", ha="left", va="center", zorder=4)
        ax.text(16.25, 11.75, "12° Ramp", color="#4ade80", fontsize=5.5, fontweight="bold", ha="right", va="center", zorder=4)
        ax.text(1.45, 12.75, "Vantage (3-step)", color="#fca5a5", fontsize=6.0, ha="center", va="bottom", zorder=1)
        ax.text(26.55, 2.25, "Vantage (3-step)", color="#93c5fd", fontsize=6.0, ha="center", va="top", zorder=1)
        ax.text(5.80, 14.18, "Trapezoid Highland (z=0.20m)", color="#cbd5e1", fontsize=6.2, ha="center", va="center", zorder=1)
        ax.text(22.20, 0.82, "Trapezoid Highland (z=0.20m)", color="#cbd5e1", fontsize=6.2, ha="center", va="center", zorder=1)
        ax.text(5.95, 1.15, "Bumpy Road\n(Heavy Only)", color="#fca5a5", fontsize=5.6, fontweight="bold", ha="center", va="center", zorder=2)
        ax.text(22.05, 13.85, "Bumpy Road\n(Heavy Only)", color="#fca5a5", fontsize=5.6, fontweight="bold", ha="center", va="center", zorder=2)
        ax.text(8.45, 2.65, "[2] 200mm\nStep", color="#22d3ee", fontsize=5.2, fontweight="bold", ha="center", va="bottom", zorder=4)
        ax.text(19.55, 12.35, "[2] 200mm\nStep", color="#22d3ee", fontsize=5.2, fontweight="bold", ha="center", va="top", zorder=4)
        ax.text(10.05, 2.45, "[3] HW Tunnel\n(0.80×0.35m, 15°)", color="#fbbf24", fontsize=5.3, fontweight="bold", ha="left", va="center", zorder=4)
        ax.text(17.95, 12.55, "[3] HW Tunnel\n(0.80×0.35m, 15°)", color="#fbbf24", fontsize=5.3, fontweight="bold", ha="right", va="center", zorder=4)
        ax.text(14.10, 0.18, "[5] Far-HL Tunnel", color="#fbbf24", fontsize=5.6, fontweight="bold", ha="center", va="bottom", zorder=4)
        ax.text(13.90, 14.82, "[5] Far-HL Tunnel", color="#fbbf24", fontsize=5.6, fontweight="bold", ha="center", va="top", zorder=4)
        ax.text(14.70, 2.25, "[6] Near-HL", color="#fde68a", fontsize=5.4, fontweight="bold", ha="center", va="bottom", zorder=4)
        ax.text(13.30, 12.75, "[6] Near-HL", color="#fde68a", fontsize=5.4, fontweight="bold", ha="center", va="top", zorder=4)


def _draw_arena_base(ax: plt.Axes, graph: ArenaGraph, show_labels: bool = True) -> None:
    ax.set_xlim(-0.5, graph.width_m + 0.5)
    ax.set_ylim(-0.5, graph.height_m + 0.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#0f172a")

    # Official V1.0.0 terrain footprints
    _draw_official_v1_terrain(ax, graph.width_m, graph.height_m, detailed=show_labels)

    # Arena border & midfield line
    ax.add_patch(
        patches.Rectangle((0, 0), graph.width_m, graph.height_m, fill=False, ec="#64748b", lw=2.2, zorder=2)
    )
    ax.axvline(graph.symmetry_center[0], color="#475569", ls="--", lw=1.0, alpha=0.6, zorder=1)

    # LOS Obstacles
    for box in graph.obstacles:
        is_core = box.name == "central_rune_blocker"
        ax.add_patch(
            patches.Rectangle(
                (box.x1, box.y1),
                box.x2 - box.x1,
                box.y2 - box.y1,
                fc="#7c2d12" if is_core else "#334155",
                ec="#fb923c" if is_core else "#94a3b8",
                lw=1.3 if is_core else 1.0,
                alpha=0.85,
                zorder=2,
            )
        )

    # Edges (avoid drawing undirected duplicates twice)
    drawn_undir = set()
    for e in graph.all_edges:
        st = EDGE_STYLES.get(e.edge_type, EDGE_STYLES["normal"])
        u = graph.nodes[e.u_idx]
        v = graph.nodes[e.v_idx]
        if not st["arrow"]:
            key = (min(e.u_idx, e.v_idx), max(e.u_idx, e.v_idx), e.edge_type)
            if key in drawn_undir:
                continue
            drawn_undir.add(key)
            # Slight offset for vault_tunnel over tunnel so both are visible
            is_vert = abs(u.x - v.x) < 0.5
            dx = 0.16 if (e.edge_type == "vault_tunnel" and is_vert) else 0.0
            dy = 0.14 if (e.edge_type == "vault_tunnel" and not is_vert) else 0.0
            ax.plot([u.x + dx, v.x + dx], [u.y + dy, v.y + dy], color=st["color"], lw=st["lw"], ls=st["ls"], alpha=st["alpha"], zorder=2)
        else:
            ax.annotate(
                "",
                xy=(v.x, v.y),
                xytext=(u.x, u.y),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.5,head_width=0.3",
                    color=st["color"],
                    lw=st["lw"],
                    alpha=st["alpha"],
                    shrinkA=8,
                    shrinkB=8,
                    connectionstyle="arc3,rad=0.12" if e.edge_type == "jump_highland" else "arc3,rad=-0.12",
                ),
                zorder=3,
            )

    # Nodes
    for n in graph.nodes:
        fc = "#1e293b"
        ec = "#ef4444" if n.team == "red" else "#3b82f6"
        size = 62
        if "base" in n.tags:
            fc = "#991b1b" if n.team == "red" else "#1e40af"
            size = 155
        elif "fortress" in n.tags:
            fc = "#7f1d1d" if n.team == "red" else "#1d4ed8"
            size = 125
        elif "vantage" in n.tags:
            fc = "#be123c" if n.team == "red" else "#0369a1"
            size = 115
        elif "outpost" in n.tags or "central_buff_red" in n.tags or "central_buff_blue" in n.tags:
            fc = "#15803d"
            size = 120
        elif "supply" in n.tags:
            fc = "#14532d"
            size = 115
        elif "rune_activation" in n.tags:
            fc = "#6b21a8"
            size = 100
        elif "tech_core" in n.tags:
            fc = "#b45309"
            size = 105

        ax.scatter([n.x], [n.y], s=size, c=fc, edgecolors=ec, linewidths=1.6, zorder=4)
        if show_labels:
            short = (
                n.id.replace("CENTRAL_", "C_")
                .replace("TRAPEZOID_EXIT", "TRAP_EXIT")
                .replace("TRAPEZOID", "TRAP")
                .replace("TUNNEL_SOUTH", "TUN_S")
                .replace("TUNNEL_NORTH", "TUN_N")
                .replace("ASSEMBLY", "ASM")
            )
            dy_txt = -0.46
            va = "top"
            if n.id in ("R_HW_NORTH", "R_NEAR_EXIT", "B_SUPPLY", "R_ASSEMBLY", "B_HW_NORTH", "B_TUNNEL_NORTH"):
                dy_txt = 0.44
                va = "bottom"
            elif n.id in ("R_TRAPEZOID_EXIT", "B_TRAPEZOID_EXIT"):
                dy_txt = -0.44 if n.id == "R_TRAPEZOID_EXIT" else 0.44
                va = "top" if n.id == "R_TRAPEZOID_EXIT" else "bottom"
            ax.text(
                n.x,
                n.y + dy_txt,
                short,
                color="#f1f5f9",
                fontsize=6.5,
                fontweight="bold" if any(t in n.tags for t in ("base", "fortress", "outpost", "vantage", "supply", "tech_core")) else "normal",
                ha="center",
                va=va,
                bbox=dict(boxstyle="round,pad=0.12", fc="#0f172a", ec="none", alpha=0.65),
                zorder=5,
            )

    ax.tick_params(colors="#94a3b8", labelsize=7.5)


def render_arena_overview(graph: ArenaGraph, out_path: str | Path) -> Path:
    """Export a high-res official RMUC 2027 V1.0.0 28m x 15m arena diagram."""
    fig, ax = plt.subplots(figsize=(15.5, 8.6), dpi=170)
    fig.patch.set_facecolor("#0f172a")
    _draw_arena_base(ax, graph, show_labels=True)

    legend_handles = [
        plt.Line2D([0], [0], color="#94a3b8", lw=1.6, label="Normal Road / 12-23 deg Ramp (All)"),
        plt.Line2D([0], [0], color="#f59e0b", lw=2.6, ls="--", label="6 Official Tunnels: Crawl (1.5x Cool 120s + 50% Combo)"),
        plt.Line2D([0], [0], color="#c084fc", lw=2.2, ls=":", label="Vault Tunnel (VAULT_TUNNEL: 25% Def 30s + 50% Combo)"),
        plt.Line2D([0], [0], color="#06b6d4", lw=2.2, label="Drop Steps -> (DROP_STEP2, 1-way)"),
        plt.Line2D([0], [0], color="#10b981", lw=2.4, label="Climb 3-Step Vantage / Jump Highland -> (JUMP_HIGHLAND)"),
        patches.Patch(fc="#7c2d12", ec="#fb923c", label="Central Rune + Tech Core Blocker (h=2.2m)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=3,
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="#e2e8f0",
        fontsize=8.5,
    )
    ax.set_title(
        f"RMUC 2027 Official V1.0.0 2D Training Arena (28m x 15m | {graph.num_nodes} Nodes | 6 Tunnels | Bumpy Road Blocked | R57 Forbidden Zones)",
        color="#f8fafc",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("X (meters) — Red Left [0..14m]  |  Blue Right [14..28m]  (180-deg Point Symmetric around 14.0, 7.5)", color="#94a3b8", fontsize=8.5)
    ax.set_ylabel("Y (meters)", color="#94a3b8", fontsize=8.5)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _draw_snapshot_on_ax(ax: plt.Axes, graph: ArenaGraph, snap: MatchSnapshot, compact: bool = False) -> None:
    _draw_arena_base(ax, graph, show_labels=not compact)

    # Highlight territory controllers around buff nodes
    for tname, tinfo in snap.territories.items():
        ctrl_col = "#ef4444" if tinfo["controller"] == "red" else "#3b82f6"
        for nid in graph.territories[tname]["buff_nodes"]:
            n = graph.node_by_id[nid]
            ax.add_patch(
                patches.Circle(
                    (n.x, n.y),
                    radius=1.15,
                    fc=ctrl_col,
                    alpha=0.18 if not tinfo["contested"] else 0.32,
                    ec="#facc15" if tinfo["contested"] else ctrl_col,
                    lw=1.6,
                    ls="--" if tinfo["status"] == "temp_control" else "-",
                    zorder=2,
                )
            )

    # Combat lines (gunfire / siege / dart)
    for cl in snap.combat_lines:
        if cl["kind"] == "dart":
            ax.plot([cl["ax"], cl["tx"]], [cl["ay"], cl["ty"]], color="#f43f5e", lw=2.2, ls="-.", alpha=0.9, zorder=5)
        elif cl["kind"] == "siege":
            ax.plot([cl["ax"], cl["tx"]], [cl["ay"], cl["ty"]], color="#fb923c", lw=1.8, ls="-", alpha=0.85, zorder=5)
        else:
            ax.plot([cl["ax"], cl["tx"]], [cl["ay"], cl["ty"]], color="#fde047", lw=1.1, ls="-", alpha=0.75, zorder=5)

    # Robots
    for r in snap.robots:
        if not r["alive"]:
            continue
        col = "#ef4444" if r["team"] == "red" else "#38bdf8"
        edge_col = "#fef08a" if r["crossing_buff"] else "#ffffff"
        marker = SLOT_MARKER.get(r["slot"], "o")
        ms = 140 if r["slot"] in ("heavy", "sentry") else 105
        ax.scatter([r["x"]], [r["y"]], s=ms, c=col, marker=marker, edgecolors=edge_col, linewidths=1.5, zorder=6)

        badge = CONFIG_BADGE.get(r["config"], "?")
        lbl = f"{r['slot'][0].upper()}{r['slot'][-1] if r['slot'][-1].isdigit() else ''}:{badge}"
        ax.text(r["x"], r["y"] + 0.52, lbl, color="#ffffff", fontsize=6.5 if compact else 7.5, ha="center", va="bottom", zorder=7)

        # Mini HP bar below robot
        hp_frac = max(0.0, min(1.0, r["hp"] / max(1.0, r["max_hp"])))
        bw = 1.2
        ax.add_patch(patches.Rectangle((r["x"] - bw / 2, r["y"] - 0.58), bw, 0.20, fc="#1e293b", ec="none", zorder=6))
        ax.add_patch(patches.Rectangle((r["x"] - bw / 2, r["y"] - 0.58), bw * hp_frac, 0.20, fc="#22c55e" if hp_frac > 0.35 else "#f97316", ec="none", zorder=7))

    rt = snap.teams["red"]
    bt = snap.teams["blue"]
    title = (
        f"t={snap.t:5.1f}s | RED Ctrl:{rt['control_degree']:5.1f} Base:{rt['base_hp']:5.0f} TC:{rt['tech_core_level']} "
        f"| BLUE Ctrl:{bt['control_degree']:5.1f} Base:{bt['base_hp']:5.0f} TC:{bt['tech_core_level']}"
    )
    if not compact:
        title += (
            f"\nRED[{rt['active_play']} | Rdr:{rt['radar_profile']} Dart:{rt['dart_hits']}] "
            f"vs BLUE[{bt['active_play']} | Rdr:{bt['radar_profile']} Dart:{bt['dart_hits']}]"
        )
    ax.set_title(title, color="#f8fafc", fontsize=8 if compact else 9.5, pad=6)


def render_storyboard(
    graph: ArenaGraph,
    snapshots: Sequence[MatchSnapshot],
    out_path: str | Path,
    num_panels: int = 6,
) -> Path:
    """Export a 2x3 storyboard of key timestamps from a simulated match."""
    if not snapshots:
        raise ValueError("No snapshots recorded to render.")
    indices = [
        int(round(i * (len(snapshots) - 1) / max(1, num_panels - 1)))
        for i in range(num_panels)
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    for ax, idx in zip(axes.flat, indices):
        _draw_snapshot_on_ax(ax, graph, snapshots[idx], compact=True)
    fig.tight_layout(pad=1.2)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def render_replay_gif(
    graph: ArenaGraph,
    snapshots: Sequence[MatchSnapshot],
    out_path: str | Path,
    stride: int = 3,
    fps: int = 8,
) -> Path:
    """Export an animated 2D GIF of the match."""
    frames: List[MatchSnapshot] = list(snapshots[::max(1, stride)])
    if snapshots and frames[-1] is not snapshots[-1]:
        frames.append(snapshots[-1])

    fig, ax = plt.subplots(figsize=(11, 6.4), dpi=100)
    fig.patch.set_facecolor("#0f172a")

    def update(i: int) -> None:
        ax.clear()
        _draw_snapshot_on_ax(ax, graph, frames[i], compact=False)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=int(1000 / fps))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path
