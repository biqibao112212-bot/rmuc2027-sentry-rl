#!/usr/bin/env python3
"""Train 2-Infantry Cooperative MAPPO Policy with Frozen v8.0 Sentry on Godot-Calibrated RMUC 2027 Map."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.rl.infantry_ppo import InfantryMAPPOConfig, InfantryMAPPOTrainer


def main() -> None:
    p = argparse.ArgumentParser(description="Train Cooperative 2-Infantry MAPPO with Frozen v8.0 Sentry")
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--num-envs", type=int, default=12)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument(
        "--frozen-sentry",
        type=str,
        default=str(ROOT / "pretrained" / "v8_0_rmuc2027_pointer_heat" / "best.pt"),
    )
    p.add_argument(
        "--save-dir",
        type=str,
        default=str(ROOT / "checkpoints" / "v8_1_infantry_coop"),
    )
    args = p.parse_args()

    cfg = InfantryMAPPOConfig(
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        eval_episodes=args.eval_episodes,
        device=args.device,
        seed=args.seed,
        frozen_sentry_ckpt=args.frozen_sentry,
        save_dir=args.save_dir,
    )
    print(f"=== Starting RMUC 2027 Frozen-Sentry 2-Infantry Cooperative MAPPO (v8.1) ===", flush=True)
    print(
        f"FrozenSentry={Path(cfg.frozen_sentry_ckpt).name} | Device={cfg.device} | Envs={cfg.num_envs} (x2 inf) | TotalSteps={cfg.total_steps:,}",
        flush=True,
    )
    trainer = InfantryMAPPOTrainer(cfg, configs_dir=ROOT / "configs")
    final_eval = trainer.train()
    print(f"\nTraining complete. Final Eval: {final_eval}", flush=True)
    print(f"Checkpoints saved under: {cfg.save_dir}", flush=True)


if __name__ == "__main__":
    main()
