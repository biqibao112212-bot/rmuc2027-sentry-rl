"""CleanRL-style Recurrent Masked PPO Trainer (v4: 4-Head Masked + Winrate-Gated Self-Play)."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from sentry_sim.gym_env import SentryTacticsEnv
from sentry_sim.rl.network import RecurrentMaskedActorCritic
from sentry_sim.rl.vec_env import SubprocSentryVecEnv


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000
    num_envs: int = 16
    rollout_steps: int = 128
    seq_chunk_len: int = 32
    ppo_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    vf_coef: float = 0.50
    ent_coef_start: float = 0.030
    ent_coef_end: float = 0.006
    lr_start: float = 3e-4
    lr_end: float = 3e-5
    max_grad_norm: float = 0.5
    hidden_dim: int = 128
    include_stance: bool = True
    use_pointer_head: bool = True
    augment_human_directives: bool = True
    seed: int = 2027
    device: str = "auto"
    log_interval_updates: int = 10
    eval_interval_updates: int = 50
    eval_episodes: int = 20
    # Winrate-Gated Live Historical Self-Play League
    self_play_start_step: int = 0
    self_play_min_eval_winrate: float = 0.60  # Only snapshot & enter Self-Play once policy is actually strong!
    self_play_prob: float = 0.60
    self_play_save_interval_steps: int = 200_000
    self_play_pool_max: int = 8
    use_pfsp: bool = False  # Prioritized Fictitious Self-Play: prioritize toughest historical opponents!
    save_dir: str = "checkpoints/v4_economy_selfplay"


def resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


class RecurrentMaskedPPOTrainer:
    """Trains 4-Head RecurrentMaskedActorCritic with Winrate-Gated Historical Self-Play."""

    def __init__(self, cfg: PPOConfig, configs_dir: str | Path) -> None:
        self.cfg = cfg
        self.configs_dir = Path(configs_dir)
        self.device = resolve_device(cfg.device)

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.save_dir = Path(cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.vec_env = SubprocSentryVecEnv(
            num_envs=cfg.num_envs,
            configs_dir=self.configs_dir,
            agent_team="red",
            include_stance=cfg.include_stance,
            augment_human_directives=cfg.augment_human_directives,
            base_seed=cfg.seed,
        )

        self.model = RecurrentMaskedActorCritic(
            obs_dim=self.vec_env.obs_dim,
            critic_dim=self.vec_env.critic_dim,
            num_nodes=self.vec_env.num_nodes,
            num_stances=self.vec_env.num_stances,
            num_intents=self.vec_env.num_intents,
            num_econ=self.vec_env.num_econ,
            hidden_dim=cfg.hidden_dim,
            include_stance=cfg.include_stance,
            node_feat_dim=self.vec_env.node_feat_dim if cfg.use_pointer_head else 0,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr_start, eps=1e-5)

        self.global_step = 0
        self.best_eval_winrate = -1.0
        self.recent_returns: deque[float] = deque(maxlen=100)
        self.recent_wins: deque[float] = deque(maxlen=100)
        self.recent_ctrl_diffs: deque[float] = deque(maxlen=100)
        self.metrics_path = self.save_dir / "train_metrics.jsonl"
        self._sp_pool: List[str] = []
        self._sp_opp_wins: Dict[str, deque[float]] = {}
        self._next_sp_save_step: int = cfg.self_play_start_step if cfg.self_play_start_step > 0 else 10**12

    def _compute_pfsp_weights(self) -> Optional[List[float]]:
        """Prioritized Fictitious Self-Play: p_i proportional to (1 - winrate_i)^2 + 0.08."""
        if not self.cfg.use_pfsp or not self._sp_pool:
            return None
        weights = []
        for idx, p in enumerate(self._sp_pool):
            hist = self._sp_opp_wins.get(p)
            wr = float(np.mean(hist)) if (hist and len(hist) >= 3) else 0.45
            # Slight recency boost for newest snapshot + quadratic focus on toughest opponents
            recency = 1.25 if idx == len(self._sp_pool) - 1 else 1.0
            weights.append(((1.0 - wr) ** 2 + 0.08) * recency)
        return weights

    def save_checkpoint(self, filename: str, extra: Optional[dict] = None) -> Path:
        path = self.save_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": asdict(self.cfg),
            "arch": {
                "obs_dim": self.model.obs_dim,
                "critic_dim": self.model.critic_dim,
                "num_nodes": self.model.num_nodes,
                "num_stances": self.model.num_stances,
                "num_intents": self.model.num_intents,
                "num_econ": self.model.num_econ,
                "hidden_dim": self.model.hidden_dim,
                "include_stance": self.model.include_stance,
                "node_feat_dim": self.model.node_feat_dim,
            },
            "extra": extra or {},
        }
        torch.save(payload, path)
        return path

    @torch.no_grad()
    def quick_eval(self, num_episodes: int = 16, seed_offset: int = 9000) -> Dict[str, float]:
        """Evaluate current policy deterministically on full matches vs smart bots."""
        self.model.eval()
        env = SentryTacticsEnv(
            configs_dir=self.configs_dir,
            agent_team="red",
            include_stance=self.cfg.include_stance,
            force_full_match=True,
        )
        wins, rets, ctrl_diffs, kills, deaths, buybacks = [], [], [], [], [], []

        for ep in range(num_episodes):
            obs, info = env.reset(seed=seed_offset + ep)
            h_a, h_c = self.model.init_hidden(1, self.device)
            ep_r = 0.0
            done = False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                cs_t = torch.as_tensor(info["critic_state"], dtype=torch.float32, device=self.device).unsqueeze(0)
                mask_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
                emask_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool, device=self.device).unsqueeze(0)
                nf_t = (
                    torch.as_tensor(info["node_feats"], dtype=torch.float32, device=self.device).unsqueeze(0)
                    if self.model.node_feat_dim > 0
                    else None
                )
                act, _, _, h_a, h_c = self.model.act(
                    obs_t,
                    cs_t,
                    mask_t,
                    h_a,
                    h_c,
                    econ_mask=emask_t,
                    deterministic=True,
                    node_feats=nf_t,
                )
                obs, r, done, _, info = env.step(act.squeeze(0).cpu().numpy())
                ep_r += float(r)
            wins.append(1.0 if info["winner"] == "red" else 0.0)
            rets.append(ep_r)
            ctrl_diffs.append(info["red_control"] - info["blue_control"])
            kills.append(info["sentry_kills"])
            deaths.append(info["sentry_deaths"])
            buybacks.append(info["sentry_buybacks"])

        self.model.train()
        return {
            "eval_winrate": float(np.mean(wins)),
            "eval_return": float(np.mean(rets)),
            "eval_ctrl_diff": float(np.mean(ctrl_diffs)),
            "eval_kills": float(np.mean(kills)),
            "eval_deaths": float(np.mean(deaths)),
            "eval_buybacks": float(np.mean(buybacks)),
        }

    def train(self) -> Dict[str, float]:
        cfg = self.cfg
        assert cfg.rollout_steps % cfg.seq_chunk_len == 0

        batch_steps = cfg.num_envs * cfg.rollout_steps
        num_updates = max(1, cfg.total_steps // batch_steps)
        num_chunks_per_env = cfg.rollout_steps // cfg.seq_chunk_len
        total_chunks = cfg.num_envs * num_chunks_per_env
        mb_chunks = max(1, total_chunks // cfg.num_minibatches)

        T, N = cfg.rollout_steps, cfg.num_envs
        obs_buf = torch.zeros((T, N, self.vec_env.obs_dim), dtype=torch.float32)
        critic_buf = torch.zeros((T, N, self.vec_env.critic_dim), dtype=torch.float32)
        mask_buf = torch.zeros((T, N, self.vec_env.num_nodes), dtype=torch.bool)
        emask_buf = torch.zeros((T, N, self.vec_env.num_econ), dtype=torch.bool)
        nf_buf = torch.zeros((T, N, self.vec_env.num_nodes, self.vec_env.node_feat_dim), dtype=torch.float32)
        act_shape = (T, N, 4) if cfg.include_stance else (T, N)
        act_buf = torch.zeros(act_shape, dtype=torch.long)
        logp_buf = torch.zeros((T, N), dtype=torch.float32)
        rew_buf = torch.zeros((T, N), dtype=torch.float32)
        done_buf = torch.zeros((T, N), dtype=torch.float32)
        val_buf = torch.zeros((T, N), dtype=torch.float32)

        ha_chunk_buf = torch.zeros((num_chunks_per_env, N, cfg.hidden_dim), dtype=torch.float32)
        hc_chunk_buf = torch.zeros((num_chunks_per_env, N, cfg.hidden_dim), dtype=torch.float32)

        obs_np, cs_np, mask_np, emask_np, nf_np = self.vec_env.reset(base_seed=cfg.seed)
        next_obs = torch.as_tensor(obs_np, dtype=torch.float32)
        next_cs = torch.as_tensor(cs_np, dtype=torch.float32)
        next_mask = torch.as_tensor(mask_np, dtype=torch.bool)
        next_emask = torch.as_tensor(emask_np, dtype=torch.bool)
        next_nf = torch.as_tensor(nf_np, dtype=torch.float32)
        next_done = torch.zeros(N, dtype=torch.float32)
        h_a, h_c = self.model.init_hidden(N, self.device)

        t_start = time.perf_counter()
        last_eval: Dict[str, float] = {}

        try:
            for update in range(1, num_updates + 1):
                frac = (update - 1) / max(1, num_updates)
                lr_now = cfg.lr_start + frac * (cfg.lr_end - cfg.lr_start)
                ent_now = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

                self.model.eval()
                for t in range(T):
                    if t % cfg.seq_chunk_len == 0:
                        c_idx = t // cfg.seq_chunk_len
                        ha_chunk_buf[c_idx] = h_a.squeeze(0).cpu()
                        hc_chunk_buf[c_idx] = h_c.squeeze(0).cpu()

                    obs_buf[t] = next_obs
                    critic_buf[t] = next_cs
                    mask_buf[t] = next_mask
                    emask_buf[t] = next_emask
                    nf_buf[t] = next_nf
                    done_buf[t] = next_done

                    act_t, logp_t, val_t, h_a, h_c = self.model.act(
                        next_obs.to(self.device),
                        next_cs.to(self.device),
                        next_mask.to(self.device),
                        h_a,
                        h_c,
                        econ_mask=next_emask.to(self.device),
                        done=next_done.to(self.device),
                        deterministic=False,
                        node_feats=next_nf.to(self.device) if self.model.node_feat_dim > 0 else None,
                    )
                    act_buf[t] = act_t.cpu()
                    logp_buf[t] = logp_t.cpu()
                    val_buf[t] = val_t.cpu()

                    o_np, c_np, m_np, em_np, nf_np, r_np, d_np, summaries = self.vec_env.step(act_buf[t].numpy())
                    rew_buf[t] = torch.as_tensor(r_np, dtype=torch.float32)
                    next_obs = torch.as_tensor(o_np, dtype=torch.float32)
                    next_cs = torch.as_tensor(c_np, dtype=torch.float32)
                    next_mask = torch.as_tensor(m_np, dtype=torch.bool)
                    next_emask = torch.as_tensor(em_np, dtype=torch.bool)
                    next_nf = torch.as_tensor(nf_np, dtype=torch.float32)
                    next_done = torch.as_tensor(d_np, dtype=torch.float32)

                    self.global_step += N
                    for s in summaries:
                        self.recent_returns.append(s["return"])
                        self.recent_wins.append(s["won"])
                        self.recent_ctrl_diffs.append(s["ctrl_diff"])
                        oid = s.get("opp_id")
                        if oid is not None:
                            if oid not in self._sp_opp_wins:
                                self._sp_opp_wins[oid] = deque(maxlen=40)
                            self._sp_opp_wins[oid].append(float(s["won"]))

                # --- GAE ---
                with torch.no_grad():
                    next_val, _ = self.model.forward_critic_step(
                        next_cs.to(self.device), h_c, done=next_done.to(self.device)
                    )
                    next_val = next_val.cpu()
                    adv_buf = torch.zeros_like(rew_buf)
                    last_gae = torch.zeros(N, dtype=torch.float32)
                    for t in reversed(range(T)):
                        non_term = (1.0 - next_done) if t == T - 1 else (1.0 - done_buf[t + 1])
                        nv = next_val if t == T - 1 else val_buf[t + 1]
                        delta = rew_buf[t] + cfg.gamma * nv * non_term - val_buf[t]
                        last_gae = delta + cfg.gamma * cfg.gae_lambda * non_term * last_gae
                        adv_buf[t] = last_gae
                    ret_buf = adv_buf + val_buf

                L = cfg.seq_chunk_len

                def to_chunks(x: torch.Tensor) -> torch.Tensor:
                    rest = x.shape[2:]
                    return (
                        x.view(num_chunks_per_env, L, N, *rest)
                        .permute(1, 0, 2, *range(3, 3 + len(rest)))
                        .reshape(L, total_chunks, *rest)
                    )

                c_obs = to_chunks(obs_buf).to(self.device)
                c_crit = to_chunks(critic_buf).to(self.device)
                c_mask = to_chunks(mask_buf).to(self.device)
                c_emask = to_chunks(emask_buf).to(self.device)
                c_nf = to_chunks(nf_buf).to(self.device) if self.model.node_feat_dim > 0 else None
                c_act = to_chunks(act_buf).to(self.device)
                c_logp = to_chunks(logp_buf).to(self.device)
                c_adv = to_chunks(adv_buf).to(self.device)
                c_ret = to_chunks(ret_buf).to(self.device)
                c_val = to_chunks(val_buf).to(self.device)
                c_done = to_chunks(done_buf).to(self.device)
                c_ha0 = ha_chunk_buf.reshape(total_chunks, cfg.hidden_dim).to(self.device)
                c_hc0 = hc_chunk_buf.reshape(total_chunks, cfg.hidden_dim).to(self.device)

                self.model.train()
                pg_losses, vf_losses, ent_losses, clip_fracs = [], [], [], []
                chunk_indices = np.arange(total_chunks)

                for _ in range(cfg.ppo_epochs):
                    np.random.shuffle(chunk_indices)
                    for start in range(0, total_chunks, mb_chunks):
                        mb_t = torch.as_tensor(chunk_indices[start : start + mb_chunks], dtype=torch.long, device=self.device)

                        new_logp, entropy, new_val, aux_preds = self.model.evaluate_sequences(
                            c_obs[:, mb_t],
                            c_crit[:, mb_t],
                            c_mask[:, mb_t],
                            c_emask[:, mb_t],
                            c_act[:, mb_t],
                            c_done[:, mb_t],
                            c_ha0[mb_t].unsqueeze(0),
                            c_hc0[mb_t].unsqueeze(0),
                            return_aux=True,
                            node_feats_seq=c_nf[:, mb_t] if c_nf is not None else None,
                        )

                        ratio = (new_logp - c_logp[:, mb_t]).exp()
                        mb_adv = c_adv[:, mb_t]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss = torch.max(
                            -mb_adv * ratio,
                            -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                        ).mean()

                        mb_ret = c_ret[:, mb_t]
                        mb_old_val = c_val[:, mb_t]
                        v_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -cfg.clip_coef, cfg.clip_coef)
                        v_loss = 0.5 * torch.max((new_val - mb_ret) ** 2, (v_clipped - mb_ret) ** 2).mean()

                        # Training-only Auxiliary GRU Supervision (0 ONNX deploy overhead!):
                        # Extract privileged ground-truth targets from c_crit: [aim_diff, own_fault, opp_fault, radar_anomaly]
                        p0 = self.vec_env.obs_dim + 40
                        mb_crit = c_crit[:, mb_t]
                        if mb_crit.shape[-1] >= p0 + 13:
                            t_aim_diff = mb_crit[..., p0] - mb_crit[..., p0 + 1]
                            t_own_fault = (mb_crit[..., p0 + 10] > 0.05).float()
                            t_opp_fault = (mb_crit[..., p0 + 11] > 0.05).float()
                            t_rad_anom = ((mb_crit[..., p0 + 8] > 0.5) | (mb_crit[..., p0 + 12] > 0.5)).float()
                            aux_mse = nn.functional.mse_loss(aux_preds[..., 0], t_aim_diff)
                            aux_bce = (
                                nn.functional.binary_cross_entropy_with_logits(aux_preds[..., 1], t_own_fault)
                                + nn.functional.binary_cross_entropy_with_logits(aux_preds[..., 2], t_opp_fault)
                                + nn.functional.binary_cross_entropy_with_logits(aux_preds[..., 3], t_rad_anom)
                            ) / 3.0
                            aux_loss = 0.25 * (aux_mse + 0.5 * aux_bce)
                        else:
                            aux_loss = 0.0

                        ent_loss = entropy.mean()
                        loss = pg_loss + cfg.vf_coef * v_loss - ent_now * ent_loss + aux_loss

                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                        self.optimizer.step()

                        pg_losses.append(float(pg_loss.item()))
                        vf_losses.append(float(v_loss.item()))
                        ent_losses.append(float(ent_loss.item()))
                        clip_fracs.append(float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()))

                if update % cfg.log_interval_updates == 0 or update == num_updates:
                    elapsed = time.perf_counter() - t_start
                    sps = self.global_step / max(1e-6, elapsed)
                    win_r = float(np.mean(self.recent_wins)) if self.recent_wins else 0.0
                    mean_r = float(np.mean(self.recent_returns)) if self.recent_returns else 0.0
                    mean_cd = float(np.mean(self.recent_ctrl_diffs)) if self.recent_ctrl_diffs else 0.0

                    rec = {
                        "update": update,
                        "step": self.global_step,
                        "sps": round(sps, 1),
                        "train_winrate": round(win_r, 3),
                        "train_return": round(mean_r, 3),
                        "train_ctrl_diff": round(mean_cd, 1),
                        "pg_loss": round(float(np.mean(pg_losses)), 4),
                        "vf_loss": round(float(np.mean(vf_losses)), 4),
                        "entropy": round(float(np.mean(ent_losses)), 3),
                        "clip_frac": round(float(np.mean(clip_fracs)), 3),
                        "lr": round(lr_now, 6),
                        "sp_pool": len(self._sp_pool),
                    }
                    print(
                        f"[Upd {update:4d}/{num_updates}] step={self.global_step:8d} | "
                        f"SPS={sps:7.1f} | win={win_r*100:5.1f}% | ret={mean_r:6.2f} | "
                        f"ctrl_d={mean_cd:+6.1f} | ent={rec['entropy']:.2f} | sp={len(self._sp_pool)}",
                        flush=True,
                    )
                    with open(self.metrics_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")

                if update % cfg.eval_interval_updates == 0 or update == num_updates:
                    last_eval = self.quick_eval(num_episodes=cfg.eval_episodes)
                    print(
                        f"  >>> EVAL @ step={self.global_step}: "
                        f"win={last_eval['eval_winrate']*100:5.1f}% | ret={last_eval['eval_return']:6.2f} | "
                        f"ctrl_d={last_eval['eval_ctrl_diff']:+6.1f} | K/D={last_eval['eval_kills']:.1f}/{last_eval['eval_deaths']:.1f} | "
                        f"BB={last_eval['eval_buybacks']:.2f}",
                        flush=True,
                    )
                    self.save_checkpoint("latest.pt", extra=last_eval)
                    if last_eval["eval_winrate"] >= self.best_eval_winrate:
                        self.best_eval_winrate = last_eval["eval_winrate"]
                        self.save_checkpoint("best.pt", extra=last_eval)

                # --- Winrate-Gated Historical Self-Play Pool Update (+ PFSP weight refresh) ---
                if (
                    cfg.self_play_start_step > 0
                    and self.global_step >= self._next_sp_save_step
                    and self.best_eval_winrate >= cfg.self_play_min_eval_winrate
                ):
                    snap_path = self.save_checkpoint(f"self_play_pool/snap_{self.global_step}.pt")
                    self._sp_pool.append(str(snap_path))
                    if len(self._sp_pool) > cfg.self_play_pool_max:
                        evicted = self._sp_pool.pop(0)
                        self._sp_opp_wins.pop(evicted, None)
                    pfsp_w = self._compute_pfsp_weights()
                    self.vec_env.set_opponent_pool(self._sp_pool, cfg.self_play_prob, pfsp_w)
                    self._next_sp_save_step = self.global_step + cfg.self_play_save_interval_steps
                    mode_lbl = "PFSP" if cfg.use_pfsp else "Uniform"
                    print(
                        f"  *** SELF-PLAY POOL UPDATED ({mode_lbl}) @ step={self.global_step:,} | "
                        f"pool_size={len(self._sp_pool)} | best_eval={self.best_eval_winrate*100:.0f}%",
                        flush=True,
                    )
                elif cfg.use_pfsp and self._sp_pool and update % cfg.eval_interval_updates == 0:
                    pfsp_w = self._compute_pfsp_weights()
                    self.vec_env.set_opponent_pool(self._sp_pool, cfg.self_play_prob, pfsp_w)

        finally:
            self.vec_env.close()

        return last_eval
