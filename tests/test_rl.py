"""Unit tests for Recurrent Masked PPO network, Asymmetric Critic, and trainer loop."""

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentry_sim.gym_env import SentryTacticsEnv
from sentry_sim.mission import MissionQueueController
from sentry_sim.rl.network import RecurrentMaskedActorCritic, SentryDeployActor
from sentry_sim.rl.ppo import PPOConfig, RecurrentMaskedPPOTrainer


def test_actor_critic_masking_and_deploy_parity():
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", include_stance=True, seed=11)
    obs, info = env.reset(
        seed=11,
        options={"no_cross_midfield_before_s": 120.0},
    )

    ac = RecurrentMaskedActorCritic(
        obs_dim=env.obs_dim,
        critic_dim=env.critic_dim,
        num_nodes=env.num_nodes,
        num_stances=env.num_stances,
        num_intents=env.num_intents,
        num_econ=env.num_econ,
        hidden_dim=64,
        include_stance=True,
    )
    ac.eval()

    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32).unsqueeze(0)
    mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool).unsqueeze(0)
    emask_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool).unsqueeze(0)
    h_a, h_c = ac.init_hidden(1, torch.device("cpu"))

    # Sample 50 times -> MUST NEVER select a masked-out node or illegal econ action!
    for _ in range(50):
        act, logp, val, _, _ = ac.act(obs_t, cs_t, mask_t, h_a, h_c, econ_mask=emask_t, deterministic=False)
        assert act.shape == (1, 4)
        node_idx = int(act[0, 0].item())
        econ_idx = int(act[0, 3].item())
        assert bool(info["action_mask"][node_idx]) is True
        assert bool(info["econ_mask"][econ_idx]) is True
        assert torch.isfinite(logp).all()
        assert torch.isfinite(val).all()

    # Verify deploy wrapper exact numerical parity with 4-head Actor branch
    deploy = SentryDeployActor(ac)
    deploy.eval()
    nl_d, sl_d, il_d, el_d, h_d = deploy(obs_t, mask_t.float(), emask_t.float(), h_a)
    nl_a, sl_a, il_a, el_a, h_a2 = ac.forward_actor_step(obs_t, h_a)
    assert torch.allclose(nl_d, ac._mask_logits(nl_a, mask_t), atol=1e-4)
    assert torch.allclose(sl_d, sl_a, atol=1e-5)
    assert torch.allclose(il_d, il_a, atol=1e-5)
    assert torch.allclose(el_d, ac._mask_logits(el_a, emask_t), atol=1e-4)
    assert torch.allclose(h_d, h_a2, atol=1e-5)


def test_ppo_trainer_tiny_smoke(tmp_path):
    cfg = PPOConfig(
        total_steps=512,
        num_envs=2,
        rollout_steps=64,
        seq_chunk_len=16,
        ppo_epochs=2,
        num_minibatches=2,
        hidden_dim=32,
        device="cpu",
        log_interval_updates=2,
        eval_interval_updates=4,
        eval_episodes=2,
        self_play_start_step=256,
        self_play_min_eval_winrate=-1.0,  # Allow immediate self-play smoke test regardless of untrained winrate
        self_play_prob=1.0,
        self_play_save_interval_steps=256,
        save_dir=str(tmp_path / "ckpt"),
    )
    trainer = RecurrentMaskedPPOTrainer(cfg, configs_dir=ROOT / "configs")
    res = trainer.train()
    assert "eval_winrate" in res
    assert (tmp_path / "ckpt" / "latest.pt").exists()
    assert (tmp_path / "ckpt" / "best.pt").exists()
    assert len(list((tmp_path / "ckpt" / "self_play_pool").glob("snap_*.pt"))) >= 1


def test_mission_queue_handoff_to_rl():
    env = SentryTacticsEnv(configs_dir=ROOT / "configs", include_stance=True, force_full_match=True)
    ac = RecurrentMaskedActorCritic(
        obs_dim=env.obs_dim,
        critic_dim=env.critic_dim,
        num_nodes=env.num_nodes,
        num_stances=env.num_stances,
        num_intents=env.num_intents,
        hidden_dim=32,
        include_stance=True,
    )
    ctrl = MissionQueueController.from_yaml(
        ROOT / "configs" / "missions.yaml", "small_rune_then_outpost", ac, torch.device("cpu")
    )
    obs, info = env.reset(seed=55)
    ctrl.reset()
    # Run 180s -> mission queue should cleanly execute opening tasks and hand off to RL_AUTONOMOUS
    for _ in range(180):
        act = ctrl.select_action(env, obs, info, deterministic=True)
        obs, _, done, _, info = env.step(act)
        if done:
            break
    assert ctrl.handoff_time_s is not None
    assert len(ctrl.completed_log) >= 1


def test_true_self_play_enemy_sentry_execution_and_ego_mirroring(tmp_path):
    """Regression: Enemy RL Sentry in Self-Play MUST NOT be overwritten by TeamDirector AND must mirror node indices!"""
    from sentry_sim.gym_env import FIRE_INTENTS, STANCES
    from sentry_sim.rl.self_play import HistoricalSentryOpponent

    env = SentryTacticsEnv(configs_dir=ROOT / "configs", include_stance=True, force_full_match=True)
    obs, info = env.reset(seed=42)

    # 1. Verify custom enemy override executes BEFORE _substep() and is NOT overwritten by Blue TeamDirector!
    b_out_idx = env.engine.graph.node_by_id["B_OUTPOST"].idx
    enh_def_idx = STANCES.index("enh_defense")
    siege_idx = FIRE_INTENTS.index("siege")
    env.set_enemy_sentry_policy(lambda eng: (b_out_idx, enh_def_idx, siege_idx, 0))
    legal = np.flatnonzero(info["action_mask"])
    env.step(np.array([int(legal[0]), 0, 0, 0], dtype=np.int64))
    bs = env.engine.robots["blue_sentry"]
    assert bs.target_node_idx == b_out_idx
    assert bs.stance == "enh_defense"
    assert bs.fire_intent == "siege"
    assert bs.enh_defense_used_s > 0.5  # Proves enh_defense ACTUALLY ran inside _substep()!

    # 2. Verify HistoricalSentryOpponent exact ego <-> world node mirroring for Blue team!
    ac = RecurrentMaskedActorCritic(
        obs_dim=env.obs_dim,
        critic_dim=env.critic_dim,
        num_nodes=env.num_nodes,
        num_stances=env.num_stances,
        num_intents=env.num_intents,
        num_econ=env.num_econ,
        hidden_dim=32,
        include_stance=True,
    )
    ckpt_p = tmp_path / "snap.pt"
    torch.save(
        {
            "arch": {
                "obs_dim": env.obs_dim,
                "critic_dim": env.critic_dim,
                "num_nodes": env.num_nodes,
                "num_stances": env.num_stances,
                "num_intents": env.num_intents,
                "num_econ": env.num_econ,
                "hidden_dim": 32,
                "include_stance": True,
            },
            "model_state_dict": ac.state_dict(),
        },
        ckpt_p,
    )
    opp = HistoricalSentryOpponent(ckpt_p, enemy_team="blue", device="cpu")
    assert opp._from_ego_node(env.engine, env.engine.graph.node_by_id["R_SUPPLY"].idx) == env.engine.graph.node_by_id["B_SUPPLY"].idx
    assert opp._from_ego_node(env.engine, env.engine.graph.node_by_id["R_BASE"].idx) == env.engine.graph.node_by_id["B_BASE"].idx
    assert opp._to_ego_node(env.engine, env.engine.graph.node_by_id["B_OUTPOST"].idx) == env.engine.graph.node_by_id["R_OUTPOST"].idx
    # Run 5 full mirror steps -> must produce valid Blue world node & stance without errors!
    env.set_enemy_sentry_policy(opp)
    for _ in range(5):
        obs, _, done, _, info = env.step(np.array([int(legal[0]), 0, 0, 0], dtype=np.int64))
        assert 0 <= env.engine.robots["blue_sentry"].target_node_idx < env.num_nodes
        if done:
            break


def test_v80_pointer_head_deploy_parity_onnx_and_mirrored_self_play(tmp_path):
    """Verify v8.0 Node-Aware Pointer Head parity, ONNX export validity, and dynamic steps_since_target_change in Self-Play."""
    import onnx
    from sentry_sim.rl.self_play import HistoricalSentryOpponent

    env = SentryTacticsEnv(configs_dir=ROOT / "configs", include_stance=True, force_full_match=True, seed=80)
    obs, info = env.reset(seed=80, options={"no_cross_midfield_before_s": 90.0})

    ac = RecurrentMaskedActorCritic(
        obs_dim=env.obs_dim,
        critic_dim=env.critic_dim,
        num_nodes=env.num_nodes,
        num_stances=env.num_stances,
        num_intents=env.num_intents,
        num_econ=env.num_econ,
        hidden_dim=64,
        include_stance=True,
        node_feat_dim=env.node_feat_dim,
    )
    ac.eval()

    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32).unsqueeze(0)
    mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool).unsqueeze(0)
    emask_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool).unsqueeze(0)
    nf_t = torch.as_tensor(info["node_feats"], dtype=torch.float32).unsqueeze(0)
    h_a, h_c = ac.init_hidden(1, torch.device("cpu"))

    for _ in range(25):
        act, logp, val, _, _ = ac.act(
            obs_t, cs_t, mask_t, h_a, h_c, econ_mask=emask_t, deterministic=False, node_feats=nf_t
        )
        assert bool(info["action_mask"][int(act[0, 0].item())]) is True
        assert torch.isfinite(logp).all() and torch.isfinite(val).all()

    # Exact parity between SentryDeployActor and RecurrentMaskedActorCritic (Pointer Head)
    deploy = SentryDeployActor(ac).eval()
    nl_d, sl_d, il_d, el_d, h_d = deploy(obs_t, mask_t.float(), emask_t.float(), h_a, nf_t)
    nl_a, sl_a, il_a, el_a, h_a2 = ac.forward_actor_step(obs_t, h_a, node_feats=nf_t)
    assert torch.allclose(nl_d, ac._mask_logits(nl_a, mask_t), atol=1e-4)
    assert torch.allclose(sl_d, sl_a, atol=1e-5)
    assert torch.allclose(il_d, il_a, atol=1e-5)
    assert torch.allclose(el_d, ac._mask_logits(el_a, emask_t), atol=1e-4)
    assert torch.allclose(h_d, h_a2, atol=1e-5)

    # ONNX export verification
    onnx_p = tmp_path / "pointer_actor.onnx"
    torch.onnx.export(
        deploy,
        (obs_t, mask_t.float(), emask_t.float(), h_a, nf_t),
        str(onnx_p),
        input_names=["obs", "action_mask", "econ_mask", "h_in", "node_feats"],
        output_names=["node_logits", "stance_logits", "intent_logits", "econ_logits", "h_out"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(onnx_p)))

    # Mirrored Self-Play with Pointer Head + dynamic steps_since_target_change tracking
    ckpt_p = tmp_path / "pointer_snap.pt"
    torch.save(
        {
            "arch": {
                "obs_dim": env.obs_dim,
                "critic_dim": env.critic_dim,
                "num_nodes": env.num_nodes,
                "num_stances": env.num_stances,
                "num_intents": env.num_intents,
                "num_econ": env.num_econ,
                "hidden_dim": 64,
                "include_stance": True,
                "node_feat_dim": env.node_feat_dim,
            },
            "model_state_dict": ac.state_dict(),
        },
        ckpt_p,
    )
    opp = HistoricalSentryOpponent(ckpt_p, enemy_team="blue", device="cpu")
    env.set_enemy_sentry_policy(opp)
    legal = np.flatnonzero(info["action_mask"])
    for _ in range(6):
        obs, _, done, _, info = env.step(np.array([int(legal[0]), 0, 0, 0], dtype=np.int64))
        bs_tgt = env.engine.robots["blue_sentry"].target_node_idx
        assert "forbidden_blue" not in env.engine.graph.nodes[bs_tgt].tags
        if done:
            break
    assert opp._last_ego_node >= 0


