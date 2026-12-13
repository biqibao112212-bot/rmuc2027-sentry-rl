#!/usr/bin/env python3
"""Train RMUC 2027 Recurrent Masked PPO Sentry Policy."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.rl.ppo import PPOConfig, RecurrentMaskedPPOTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train RMUC 2027 Sentry RL Policy (Recurrent Masked PPO)")
    p.add_argument(
        "--preset",
        type=str,
        default="v8_0_rmuc2027_pointer_heat",
        choices=[
            "smoke",
            "stage1_fast",
            "v3_selfplay",
            "v4_economy_selfplay",
            "v6_rmuc2027_v1",
            "v7_rmuc2027_xp_pfsp",
            "v7_1_rmuc2027_strict_info_faults",
            "v7_2_rmuc2027_legal_aux_counter",
            "v7_3_rmuc2027_56nodes",
            "v8_0_rmuc2027_pointer_heat",
            "stage2_full",
        ],
    )
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--save-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(ROOT / "configs" / "train_ppo.yaml", "r", encoding="utf-8") as f:
        all_presets = yaml.safe_load(f)["presets"]

    cfg_dict = dict(all_presets[args.preset])
    if args.total_steps is not None:
        cfg_dict["total_steps"] = args.total_steps
    if args.num_envs is not None:
        cfg_dict["num_envs"] = args.num_envs
    if args.save_dir is not None:
        cfg_dict["save_dir"] = args.save_dir
    else:
        cfg_dict["save_dir"] = str(ROOT / cfg_dict["save_dir"])
    cfg_dict["device"] = args.device
    cfg_dict["seed"] = args.seed

    cfg = PPOConfig(**cfg_dict)
    print(f"=== Starting RMUC 2027 Recurrent Masked PPO ({args.preset}) ===")
    print(f"Device={cfg.device} | Envs={cfg.num_envs} | TotalSteps={cfg.total_steps:,} | SaveDir={cfg.save_dir}")

    trainer = RecurrentMaskedPPOTrainer(cfg, configs_dir=ROOT / "configs")
    print(f"Resolved torch device: {trainer.device} | Params: {sum(p.numel() for p in trainer.model.parameters()):,}")
    final_eval = trainer.train()
    print(f"\nTraining complete. Final Eval: {final_eval}")
    print(f"Checkpoints saved under: {trainer.save_dir}")


if __name__ == "__main__":
    main()
