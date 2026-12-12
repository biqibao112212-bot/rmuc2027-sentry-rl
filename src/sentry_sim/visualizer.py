"""2D Arena Topology & Match Replay Visualizer (Matplotlib PNG / Storyboard / GIF)."""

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
    "normal":        {"color": "#9aa4b2", "lw": 1.4, "ls": "-",  "alpha": 0.55, "arrow": False},
    "tunnel":        {"color": "#f59e0b", "lw": 2.4, "ls": "--", "alpha": 0.90, "arrow": False},
    "vault_tunnel":  {"color": "#a855f7", "lw": 2.2, "ls": ":",  "alpha": 0.90, "arrow": False},
    "drop_step2":    {"color": "#06b6d4", "lw": 2.0, "ls": "-",  "alpha": 0.90, "arrow": True},
    "jump_highland": {"color": "#10b981", "lw": 2.2, "ls": "-",  "alpha": 0.95, "arrow": True},
}

CONFIG_BADGE = {"standard": "S", "tunnel": "T", "leg": "L", "hybrid": "H"}
SLOT_MARKER = {"heavy": "s", "infantry_1": "o", "infantry_2": "o", "sentry": "D"}


def _draw_arena_base(ax: plt.Axes, graph: ArenaGraph, show_labels: bool = True) -> None:
    ax.set_xlim(-0.5, graph.width_m + 0.5)
    ax.set_ylim(-0.5, graph.height_m + 0.5)
    ax.set_aspect("equal")
    ax.set_facecolor("#0f172a")

    # Arena border & midfield line
    ax.add_patch(
        patches.Rectangle((0, 0), graph.width_m, graph.height_m, fill=False, ec="#475569", lw=2.0)
    )
    ax.axvline(graph.symmetry_center[0], color="#334155", ls="--", lw=1.0)

    # Obstacles
    for box in graph.obstacles:
        ax.add_patch(
            patches.Rectangle(
                (box.x1, box.y1),
                box.x2 - box.x1,
                box.y2 - box.y1,
                fc="#334155",
                ec="#64748b",
                lw=1.0,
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
            ax.plot([u.x, v.x], [u.y, v.y], color=st["color"], lw=st["lw"], ls=st["ls"], alpha=st["alpha"], zorder=1)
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
                    shrinkA=7,
                    shrinkB=7,
                ),
                zorder=2,
            )

    # Nodes
    for n in graph.nodes:
        fc = "#1e293b"
        ec = "#ef4444" if n.team == "red" else "#3b82f6"
        size = 55
        if "base" in n.tags:
            fc = "#7f1d1d" if n.team == "red" else "#1e3a8a"
            size = 140
        elif "outpost" in n.tags or "central_highland" in n.tags:
            fc = "#451a03" if n.team == "red" else "#172554"
            size = 110
        elif "supply" in n.tags:
            fc = "#14532d"
            size = 100
        elif "rune_activation" in n.tags:
            fc = "#581c87"
            size = 95
        elif "tech_core" in n.tags:
            fc = "#78350f"
            size = 95

        ax.scatter([n.x], [n.y], s=size, c=fc, edgecolors=ec, linewidths=1.5, zorder=3)
        if show_labels:
            short = n.id.replace("HIGHWAY_", "HW_").replace("CENTRAL_", "C_").replace("RING_HIGHLAND", "RING").replace("TRAPEZOID", "TRAP")
            ax.text(n.x, n.y - 0.55, short, color="#cbd5e1", fontsize=6.5, ha="center", va="top", zorder=4)

    ax.tick_params(colors="#94a3b8", labelsize=7)


def render_arena_overview(graph: ArenaGraph, out_path: str | Path) -> Path:
    """Export a clean static diagram of the RMUC 2027 28m x 15m capability-tagged arena."""
    fig, ax = plt.subplots(figsize=(14, 7.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    _draw_arena_base(ax, graph, show_labels=True)

    # Legend
    legend_handles = [
        plt.Line2D([0], [0], color="#9aa4b2", lw=1.6, label="Normal Road / Ramp (All)"),
        plt.Line2D([0], [0], color="#f59e0b", lw=2.4, ls="--", label="Doghole / Tunnel (CRAWL_TUNNEL)"),
        plt.Line2D([0], [0], color="#a855f7", lw=2.4, ls=":", label="Vault Tunnel (VAULT_TUNNEL)"),
        plt.Line2D([0], [0], color="#06b6d4", lw=2.2, label="Drop 2-Tier Step -> (DROP_STEP2, 1-way)"),
        plt.Line2D([0], [0], color="#10b981", lw=2.2, label="Jump Central Highland -> (JUMP_HIGHLAND, 1-way)"),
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
        "RMUC 2027 2D Tactical Arena Graph (28m x 15m | Capability-Tagged Edges & LOS Obstacles)",
        color="#f8fafc",
        fontsize=12,
        pad=10,
    )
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
        f"t={snap.t:5.1f}s | RED Ctrl:{rt['control_degree']:5.1f} Base:{rt['base_hp']:4.0f} TC:{rt['tech_core_level']} "
        f"| BLUE Ctrl:{bt['control_degree']:5.1f} Base:{bt['base_hp']:4.0f} TC:{bt['tech_core_level']}"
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
