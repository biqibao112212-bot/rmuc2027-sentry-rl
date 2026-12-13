#!/usr/bin/env python3
"""Export Actor-only Recurrent Masked Sentry Policy to ONNX for onboard deployment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.rl.network import RecurrentMaskedActorCritic, SentryDeployActor


def main() -> None:
    p = argparse.ArgumentParser(description="Export Actor-only ONNX model from PPO checkpoint")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--out", type=str, default=str(ROOT / "artifacts" / "sentry_actor.onnx"))
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    ac = RecurrentMaskedActorCritic(**arch)
    ac.load_state_dict(ckpt["model_state_dict"])
    ac.eval()

    deploy_actor = SentryDeployActor(ac)
    deploy_actor.eval()

    obs_dummy = torch.zeros(1, arch["obs_dim"], dtype=torch.float32)
    mask_dummy = torch.ones(1, arch["num_nodes"], dtype=torch.float32)
    emask_dummy = torch.ones(1, arch.get("num_econ", 3), dtype=torch.float32)
    h_dummy = torch.zeros(1, 1, arch["hidden_dim"], dtype=torch.float32)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nf_dim = int(arch.get("node_feat_dim", 0))
    if nf_dim > 0:
        nf_dummy = torch.zeros(1, arch["num_nodes"], nf_dim, dtype=torch.float32)
        torch.onnx.export(
            deploy_actor,
            (obs_dummy, mask_dummy, emask_dummy, h_dummy, nf_dummy),
            str(out_path),
            input_names=["obs", "action_mask", "econ_mask", "h_in", "node_feats"],
            output_names=["node_logits", "stance_logits", "intent_logits", "econ_logits", "h_out"],
            opset_version=17,
            dynamo=False,
        )
    else:
        torch.onnx.export(
            deploy_actor,
            (obs_dummy, mask_dummy, emask_dummy, h_dummy),
            str(out_path),
            input_names=["obs", "action_mask", "econ_mask", "h_in"],
            output_names=["node_logits", "stance_logits", "intent_logits", "econ_logits", "h_out"],
            opset_version=17,
            dynamo=False,
        )
    print(f"Exported Actor-only ONNX model -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB, pointer={nf_dim > 0})")


if __name__ == "__main__":
    main()
