#!/usr/bin/env python3
"""Plot PPO training curves (winrate, return, control diff, entropy, value loss) from JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Recurrent Masked PPO training curves")
    p.add_argument("--metrics", type=str, required=True, help="Path to train_metrics.jsonl")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    mpath = Path(args.metrics)
    rows = [json.loads(line) for line in mpath.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No rows found in {mpath}")

    steps = [r["step"] / 1000.0 for r in rows]
    win = [r["train_winrate"] * 100.0 for r in rows]
    ret = [r["train_return"] for r in rows]
    ctrl = [r["train_ctrl_diff"] for r in rows]
    ent = [r["entropy"] for r in rows]
    vf = [r["vf_loss"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    panels = [
        (axes[0, 0], win, "Rolling Train Winrate (%)", "#22c55e", 50.0),
        (axes[0, 1], ret, "Rolling Episode Return", "#38bdf8", 0.0),
        (axes[1, 0], ctrl, "Rolling Control Degree Diff (Red - Blue)", "#f59e0b", 0.0),
        (axes[1, 1], ent, "Policy Entropy (node + stance)", "#a855f7", None),
    ]
    for ax, vals, title, color, hline in panels:
        ax.set_facecolor("#1e293b")
        ax.plot(steps, vals, color=color, lw=2.0)
        if hline is not None:
            ax.axhline(hline, color="#64748b", ls="--", lw=1.0)
        ax.set_title(title, color="#f8fafc", fontsize=10)
        ax.set_xlabel("Env Steps (k)", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.grid(color="#334155", alpha=0.5, lw=0.6)

    fig.suptitle(f"RMUC 2027 Recurrent Masked PPO Training ({mpath.parent.name})", color="#f8fafc", fontsize=12)
    fig.tight_layout()
    out = Path(args.out) if args.out else mpath.parent / "training_curve.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved training curve -> {out} (final vf_loss={vf[-1]:.3f})")


if __name__ == "__main__":
    main()
