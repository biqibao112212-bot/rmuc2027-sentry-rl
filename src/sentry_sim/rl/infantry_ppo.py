"""Parameter-Sharing CTDE Recurrent Masked MAPPO Trainer for 2-Infantry + Frozen v8.0 Sentry.

Controls BOTH red_infantry_1 and red_infantry_2 with a single shared Hybrid Residual Pointer
Actor-Critic (obs=229D + node_feats=56x24D -> target_node(56), intent(3), econ(3)) while
keeping our pretrained v8.0 Sentry FROZEN on Red (and Blue for symmetric elite opposition!).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from sentry_sim.infantry_env import (
    INFANTRY_SLOTS,
    HistoricalInfantryTeamOpponent,
    InfantryCoopEnv,
)
from sentry_sim.rl.network import RecurrentMaskedActorCritic
from sentry_sim.rl.ppo import resolve_device


def _infantry_worker_loop(
    remote,
    parent_remote,
    configs_dir: str,
    frozen_sentry_ckpt: str,
    blue_sentry_rl_prob: float,
    human_noise_prob: float,
    seed: int,
) -> None:
    parent_remote.close()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    env = InfantryCoopEnv(
        configs_dir=configs_dir,
        frozen_sentry_ckpt=frozen_sentry_ckpt,
        blue_sentry_rl_prob=blue_sentry_rl_prob,
        human_noise_prob=human_noise_prob,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 4242)

    pool_paths: List[str] = []
    pool_weights: Optional[np.ndarray] = None
    self_play_prob: float = 0.0
    opp_cache: Dict[str, HistoricalInfantryTeamOpponent] = {}
    active_opp_id: Optional[str] = None

    def _assign_episode_opponent() -> None:
        nonlocal active_opp_id
        if pool_paths and rng.random() < self_play_prob:
            if pool_weights is not None and len(pool_weights) == len(pool_paths):
                chosen = pool_paths[int(rng.choice(len(pool_paths), p=pool_weights))]
            elif len(pool_paths) > 1 and rng.random() < 0.50:
                chosen = pool_paths[-1]
            else:
                chosen = pool_paths[int(rng.integers(0, len(pool_paths)))]
            if chosen not in opp_cache:
                if len(opp_cache) >= 5:
                    del opp_cache[next(iter(opp_cache))]
                opp_cache[chosen] = HistoricalInfantryTeamOpponent(chosen, team="blue", device="cpu")
            opp = opp_cache[chosen]
            opp.reset_hidden()
            active_opp_id = chosen
            env.set_enemy_infantry_policy(opp)
        else:
            active_opp_id = None
            env.set_enemy_infantry_policy(None)

    ep_ret = 0.0
    ep_len = 0

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "set_opponent_pool":
                pool_paths, self_play_prob, raw_w = data
                if raw_w is not None and len(raw_w) == len(pool_paths) and sum(raw_w) > 0:
                    w = np.asarray(raw_w, dtype=np.float64)
                    pool_weights = w / w.sum()
                else:
                    pool_weights = None
                valid = set(pool_paths)
                for k in list(opp_cache.keys()):
                    if k not in valid:
                        del opp_cache[k]
                remote.send(True)
            elif cmd == "reset":
                _assign_episode_opponent()
                obs, info = env.reset(seed=data)
                ep_ret = 0.0
                ep_len = 0
                remote.send(
                    (
                        obs,
                        info["critic_state"],
                        info["action_mask"],
                        info["econ_mask"],
                        info["node_feats"],
                    )
                )
            elif cmd == "step":
                obs, rewards, done, info = env.step(data)
                ep_ret += float(np.mean(rewards))
                ep_len += 1
                ep_summary = None
                if done:
                    ep_summary = {
                        "return": ep_ret,
                        "length": ep_len,
                        "won": 1.0 if info["winner"] == "red" else 0.0,
                        "ctrl_diff": float(info["red_control"] - info["blue_control"]),
                        "inf_kills": int(info["inf_kills"]),
                        "inf_deaths": int(info["inf_deaths"]),
                        "inf_runes": int(info["inf_runes"]),
                        "opp_id": active_opp_id,
                    }
                    _assign_episode_opponent()
                    obs, info = env.reset()
                    ep_ret = 0.0
                    ep_len = 0
                remote.send(
                    (
                        obs,
                        info["critic_state"],
                        info["action_mask"],
                        info["econ_mask"],
                        info["node_feats"],
                        info["aux_targets"],
                        rewards,
                        bool(done),
                        ep_summary,
                    )
                )
            elif cmd == "close":
                remote.close()
                break
    except EOFError:
        pass


class SubprocInfantryVecEnv:
    """Runs N parallel InfantryCoopEnv workers and flattens [N, 2, ...] -> [2*N, ...] streams."""

    def __init__(
        self,
        num_envs: int,
        configs_dir: str | Path,
        frozen_sentry_ckpt: str | Path,
        blue_sentry_rl_prob: float = 0.80,
        human_noise_prob: float = 0.08,
        base_seed: int = 2027,
    ) -> None:
        self.num_envs = num_envs
        self.num_streams = num_envs * 2
        self.configs_dir = str(configs_dir)
        self.frozen_sentry_ckpt = str(frozen_sentry_ckpt)

        # Probe dimensions without loading extra models
        probe = InfantryCoopEnv(
            configs_dir=self.configs_dir,
            frozen_sentry_ckpt=self.frozen_sentry_ckpt,
            seed=base_seed,
        )
        self.obs_dim = probe.obs_dim
        self.critic_dim = probe.critic_dim
        self.num_nodes = probe.num_nodes
        self.num_stances = probe.num_stances
        self.num_intents = probe.num_intents
        self.num_econ = probe.num_econ
        self.node_feat_dim = probe.node_feat_dim
        del probe

        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(num_envs)])
        self.processes: List[mp.Process] = []
        for i, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            p = ctx.Process(
                target=_infantry_worker_loop,
                args=(
                    work_remote,
                    remote,
                    self.configs_dir,
                    self.frozen_sentry_ckpt,
                    blue_sentry_rl_prob,
                    human_noise_prob,
                    base_seed + 1009 * i,
                ),
                daemon=True,
            )
            p.start()
            work_remote.close()
            self.processes.append(p)
        self.closed = False

    def set_opponent_pool(
        self,
        pool_paths: List[str],
        self_play_prob: float,
        pool_weights: Optional[List[float]] = None,
    ) -> None:
        for remote in self.remotes:
            remote.send(("set_opponent_pool", (list(pool_paths), float(self_play_prob), pool_weights)))
        for remote in self.remotes:
            remote.recv()

    def reset(self, base_seed: Optional[int] = None):
        for i, remote in enumerate(self.remotes):
            seed_i = None if base_seed is None else base_seed + 1009 * i
            remote.send(("reset", seed_i))
        results = [remote.recv() for remote in self.remotes]
        obs, cs, nm, em, nf = zip(*results)
        return (
            np.concatenate(obs, axis=0),
            np.concatenate(cs, axis=0),
            np.concatenate(nm, axis=0),
            np.concatenate(em, axis=0),
            np.concatenate(nf, axis=0),
        )

    def step(self, actions_2n: np.ndarray):
        """actions_2n: [2*N, 4] -> split to [N, 2, 4] and step all workers."""
        acts = actions_2n.reshape(self.num_envs, 2, 4)
        for remote, act in zip(self.remotes, acts):
            remote.send(("step", act))
        results = [remote.recv() for remote in self.remotes]
        obs_l, cs_l, nm_l, em_l, nf_l, aux_l, rew_l, done_l, sum_l = zip(*results)
        dones_2n = np.repeat(np.asarray(done_l, dtype=bool), 2)
        summaries = [s for s in sum_l if s is not None]
        return (
            np.concatenate(obs_l, axis=0),
            np.concatenate(cs_l, axis=0),
            np.concatenate(nm_l, axis=0),
            np.concatenate(em_l, axis=0),
            np.concatenate(nf_l, axis=0),
            np.concatenate(aux_l, axis=0),
            np.concatenate(rew_l, axis=0).astype(np.float32),
            dones_2n,
            summaries,
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for p in self.processes:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()


@dataclass
class InfantryMAPPOConfig:
    total_steps: int = 2_000_000  # Infantry agent-steps (= 1.0M env steps across 2 infantry)
    num_envs: int = 12            # 12 workers x 2 infantry = 24 parallel recurrent streams
    rollout_steps: int = 128
    seq_chunk_len: int = 32
    ppo_epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.992
    gae_lambda: float = 0.95
    clip_coef: float = 0.18
    vf_coef: float = 0.50
    ent_coef_start: float = 0.025
    ent_coef_end: float = 0.005
    lr_start: float = 2.5e-4
    lr_end: float = 2.5e-5
    max_grad_norm: float = 0.5
    hidden_dim: int = 192
    blue_sentry_rl_prob: float = 0.80
    human_noise_prob: float = 0.08
    seed: int = 2027
    device: str = "auto"
    log_interval_updates: int = 10
    eval_interval_updates: int = 40
    eval_episodes: int = 20
    # Winrate-Gated PFSP Infantry Self-Play (both teams still use frozen v8.0 Sentry!)
    self_play_start_step: int = 500_000
    self_play_min_eval_winrate: float = 0.60
    self_play_prob: float = 0.55
    self_play_save_interval_steps: int = 200_000
    self_play_pool_max: int = 8
    use_pfsp: bool = True
    frozen_sentry_ckpt: str = "pretrained/v8_0_rmuc2027_pointer_heat/best.pt"
    save_dir: str = "checkpoints/v8_1_infantry_coop"


class InfantryMAPPOTrainer:
    """Parameter-Sharing CTDE MAPPO trainer for Red Infantry 1 & 2 with Frozen v8.0 Sentry."""

    def __init__(self, cfg: InfantryMAPPOConfig, configs_dir: str | Path) -> None:
        self.cfg = cfg
        self.configs_dir = Path(configs_dir)
        self.device = resolve_device(cfg.device)

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.save_dir = Path(cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.vec_env = SubprocInfantryVecEnv(
            num_envs=cfg.num_envs,
            configs_dir=self.configs_dir,
            frozen_sentry_ckpt=cfg.frozen_sentry_ckpt,
            blue_sentry_rl_prob=cfg.blue_sentry_rl_prob,
            human_noise_prob=cfg.human_noise_prob,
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
            include_stance=True,  # uses 1-class zero-entropy stance + intent(3) + econ(3) + Pointer(56)
            node_feat_dim=self.vec_env.node_feat_dim,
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
        if not self.cfg.use_pfsp or not self._sp_pool:
            return None
        weights = []
        for idx, p in enumerate(self._sp_pool):
            hist = self._sp_opp_wins.get(p)
            wr = float(np.mean(hist)) if (hist and len(hist) >= 3) else 0.45
            recency = 1.25 if idx == len(self._sp_pool) - 1 else 1.0
            weights.append(((1.0 - wr) ** 2 + 0.08) * recency)
        return weights

    def save_checkpoint(self, path: Path) -> None:
        ckpt = {
            "global_step": self.global_step,
            "best_eval_winrate": self.best_eval_winrate,
            "agent_type": "infantry_coop",
            "frozen_sentry_ckpt": self.cfg.frozen_sentry_ckpt,
            "config": asdict(self.cfg),
            "arch": {
                "obs_dim": self.vec_env.obs_dim,
                "critic_dim": self.vec_env.critic_dim,
                "num_nodes": self.vec_env.num_nodes,
                "num_stances": self.vec_env.num_stances,
                "num_intents": self.vec_env.num_intents,
                "num_econ": self.vec_env.num_econ,
                "hidden_dim": self.cfg.hidden_dim,
                "include_stance": True,
                "node_feat_dim": self.vec_env.node_feat_dim,
            },
            "model_state_dict": self.model.state_dict(),
        }
        torch.save(ckpt, path)

    @torch.no_grad()
    def evaluate(self, num_episodes: int = 20, seed_base: int = 66000) -> Dict[str, float]:
        """Symmetric Eval: RL Infantry + Frozen v8.0 Sentry vs Rule Infantry + Frozen v8.0 Sentry."""
        self.model.eval()
        env = InfantryCoopEnv(
            configs_dir=self.configs_dir,
            frozen_sentry_ckpt=self.cfg.frozen_sentry_ckpt,
            blue_sentry_rl_prob=1.0,
            human_noise_prob=0.0,
            force_full_match=True,
            seed=seed_base,
        )
        wins = 0.0
        rets, ctrls, kills, deaths, runes = [], [], [], [], []
        for ep in range(num_episodes):
            obs, info = env.reset(seed=seed_base + ep, force_blue_rl_sentry=True)
            h_a, _ = self.model.init_hidden(2, self.device)
            done = False
            ep_ret = 0.0
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
                nm_t = torch.as_tensor(info["action_mask"], dtype=torch.bool, device=self.device)
                em_t = torch.as_tensor(info["econ_mask"], dtype=torch.bool, device=self.device)
                nf_t = torch.as_tensor(info["node_feats"], dtype=torch.float32, device=self.device)
                n_l, s_l, i_l, e_l, h_a = self.model.forward_actor_step(obs_t, h_a, node_feats=nf_t)
                n_act = torch.argmax(self.model._mask_logits(n_l, nm_t), dim=-1).cpu().numpy()
                s_act = np.zeros(2, dtype=np.int64)
                i_act = torch.argmax(i_l, dim=-1).cpu().numpy()
                e_act = torch.argmax(self.model._mask_logits(e_l, em_t), dim=-1).cpu().numpy()
                act = np.stack([n_act, s_act, i_act, e_act], axis=-1)
                obs, rews, done, info = env.step(act)
                ep_ret += float(np.mean(rews))
            wins += 1.0 if info["winner"] == "red" else 0.0
            rets.append(ep_ret)
            ctrls.append(float(info["red_control"] - info["blue_control"]))
            kills.append(float(info["inf_kills"]))
            deaths.append(float(info["inf_deaths"]))
            runes.append(float(info["inf_runes"]))
        self.model.train()
        return {
            "eval_winrate": wins / max(1, num_episodes),
            "eval_return": float(np.mean(rets)),
            "eval_ctrl_diff": float(np.mean(ctrls)),
            "eval_inf_kills": float(np.mean(kills)),
            "eval_inf_deaths": float(np.mean(deaths)),
            "eval_inf_runes": float(np.mean(runes)),
        }

    def train(self) -> Dict[str, float]:
        cfg = self.cfg
        S = self.vec_env.num_streams  # 2 * num_envs
        T = cfg.rollout_steps
        steps_per_update = S * T
        num_updates = max(1, cfg.total_steps // steps_per_update)

        obs_np, cs_np, nm_np, em_np, nf_np = self.vec_env.reset(base_seed=cfg.seed)
        h_a, h_c = self.model.init_hidden(S, self.device)
        done_t = torch.zeros(S, dtype=torch.float32, device=self.device)

        L = cfg.seq_chunk_len
        num_chunks_per_stream = T // L
        total_chunks = num_chunks_per_stream * S
        mb_chunks = max(1, total_chunks // cfg.num_minibatches)

        obs_buf = torch.zeros(T, S, self.vec_env.obs_dim, dtype=torch.float32, device=self.device)
        cs_buf = torch.zeros(T, S, self.vec_env.critic_dim, dtype=torch.float32, device=self.device)
        nm_buf = torch.zeros(T, S, self.vec_env.num_nodes, dtype=torch.bool, device=self.device)
        em_buf = torch.zeros(T, S, self.vec_env.num_econ, dtype=torch.bool, device=self.device)
        nf_buf = torch.zeros(T, S, self.vec_env.num_nodes, self.vec_env.node_feat_dim, dtype=torch.float32, device=self.device)
        aux_buf = torch.zeros(T, S, 4, dtype=torch.float32, device=self.device)
        act_buf = torch.zeros(T, S, 4, dtype=torch.long, device=self.device)
        logp_buf = torch.zeros(T, S, dtype=torch.float32, device=self.device)
        rew_buf = torch.zeros(T, S, dtype=torch.float32, device=self.device)
        done_buf = torch.zeros(T, S, dtype=torch.float32, device=self.device)
        val_buf = torch.zeros(T, S, dtype=torch.float32, device=self.device)
        ha_chunk_buf = torch.zeros(num_chunks_per_stream, S, cfg.hidden_dim, dtype=torch.float32, device=self.device)
        hc_chunk_buf = torch.zeros(num_chunks_per_stream, S, cfg.hidden_dim, dtype=torch.float32, device=self.device)

        t0 = time.time()
        print(
            f"Resolved torch device: {self.device} | Infantry MAPPO Params: {sum(p.numel() for p in self.model.parameters()):,} | Streams={S} ({cfg.num_envs} envs x 2 inf)",
            flush=True,
        )

        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            lr_now = cfg.lr_end + frac * (cfg.lr_start - cfg.lr_end)
            ent_now = cfg.ent_coef_end + frac * (cfg.ent_coef_start - cfg.ent_coef_end)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr_now

            self.model.eval()
            with torch.no_grad():
                for step in range(T):
                    if step % L == 0:
                        c_idx = step // L
                        ha_chunk_buf[c_idx] = h_a.squeeze(0)
                        hc_chunk_buf[c_idx] = h_c.squeeze(0)

                    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
                    cs_t = torch.as_tensor(cs_np, dtype=torch.float32, device=self.device)
                    nm_t = torch.as_tensor(nm_np, dtype=torch.bool, device=self.device)
                    em_t = torch.as_tensor(em_np, dtype=torch.bool, device=self.device)
                    nf_t = torch.as_tensor(nf_np, dtype=torch.float32, device=self.device)

                    obs_buf[step] = obs_t
                    cs_buf[step] = cs_t
                    nm_buf[step] = nm_t
                    em_buf[step] = em_t
                    nf_buf[step] = nf_t
                    done_buf[step] = done_t

                    action_t, logp_t, value_t, h_a, h_c = self.model.act(
                        obs_t,
                        cs_t,
                        nm_t,
                        h_a,
                        h_c,
                        econ_mask=em_t,
                        done=done_t,
                        deterministic=False,
                        node_feats=nf_t,
                    )
                    act_buf[step] = action_t
                    logp_buf[step] = logp_t
                    val_buf[step] = value_t

                    obs_np, cs_np, nm_np, em_np, nf_np, aux_np, rew_np, done_np, summaries = self.vec_env.step(
                        action_t.cpu().numpy()
                    )
                    aux_buf[step] = torch.as_tensor(aux_np, dtype=torch.float32, device=self.device)
                    rew_buf[step] = torch.as_tensor(rew_np, dtype=torch.float32, device=self.device)
                    done_t = torch.as_tensor(done_np, dtype=torch.float32, device=self.device)
                    self.global_step += S

                    for s_item in summaries:
                        self.recent_returns.append(s_item["return"])
                        self.recent_wins.append(s_item["won"])
                        self.recent_ctrl_diffs.append(s_item["ctrl_diff"])
                        opp_id = s_item.get("opp_id")
                        if opp_id is not None and opp_id in self._sp_opp_wins:
                            self._sp_opp_wins[opp_id].append(s_item["won"])

                next_cs_t = torch.as_tensor(cs_np, dtype=torch.float32, device=self.device)
                next_val, _ = self.model.forward_critic_step(next_cs_t, h_c, done=done_t)

            # GAE
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(S, dtype=torch.float32, device=self.device)
            for step in reversed(range(T)):
                if step == T - 1:
                    next_nonterm = 1.0 - done_t
                    next_v = next_val
                else:
                    next_nonterm = 1.0 - done_buf[step + 1]
                    next_v = val_buf[step + 1]
                delta = rew_buf[step] + cfg.gamma * next_v * next_nonterm - val_buf[step]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterm * last_gae
                adv_buf[step] = last_gae
            ret_buf = adv_buf + val_buf

            def to_chunks(x: torch.Tensor) -> torch.Tensor:
                rest = x.shape[2:]
                return (
                    x.view(num_chunks_per_stream, L, S, *rest)
                    .permute(1, 0, 2, *range(3, 3 + len(rest)))
                    .reshape(L, total_chunks, *rest)
                )

            c_obs = to_chunks(obs_buf)
            c_cs = to_chunks(cs_buf)
            c_nm = to_chunks(nm_buf)
            c_em = to_chunks(em_buf)
            c_nf = to_chunks(nf_buf)
            c_aux = to_chunks(aux_buf)
            c_act = to_chunks(act_buf)
            c_logp = to_chunks(logp_buf)
            c_adv = to_chunks(adv_buf)
            c_ret = to_chunks(ret_buf)
            c_done = to_chunks(done_buf)
            c_ha0 = ha_chunk_buf.reshape(total_chunks, cfg.hidden_dim)
            c_hc0 = hc_chunk_buf.reshape(total_chunks, cfg.hidden_dim)

            # PPO Update
            self.model.train()
            pg_losses, vf_losses, ent_vals = [], [], []
            chunk_indices = np.arange(total_chunks)
            for _ in range(cfg.ppo_epochs):
                np.random.shuffle(chunk_indices)
                for start in range(0, total_chunks, mb_chunks):
                    mb_idx = torch.as_tensor(chunk_indices[start : start + mb_chunks], dtype=torch.long, device=self.device)
                    mb_adv = c_adv[:, mb_idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    new_logp, entropy, new_val, aux_pred = self.model.evaluate_sequences(
                        c_obs[:, mb_idx],
                        c_cs[:, mb_idx],
                        c_nm[:, mb_idx],
                        c_em[:, mb_idx],
                        c_act[:, mb_idx],
                        c_done[:, mb_idx],
                        c_ha0[mb_idx].unsqueeze(0),
                        c_hc0[mb_idx].unsqueeze(0),
                        return_aux=True,
                        node_feats_seq=c_nf[:, mb_idx],
                    )
                    log_ratio = new_logp - c_logp[:, mb_idx]
                    ratio = log_ratio.exp()

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    vf_loss = 0.5 * ((new_val - c_ret[:, mb_idx]) ** 2).mean()
                    ent_loss = entropy.mean()

                    aux_aim_loss = nn.functional.smooth_l1_loss(aux_pred[..., 0], c_aux[:, mb_idx, 0])
                    aux_cls_loss = nn.functional.binary_cross_entropy_with_logits(aux_pred[..., 1:], c_aux[:, mb_idx, 1:])
                    aux_loss = aux_aim_loss + 0.5 * aux_cls_loss

                    loss = pg_loss + cfg.vf_coef * vf_loss - ent_now * ent_loss + 0.12 * aux_loss
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                    self.optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    ent_vals.append(float(ent_loss.item()))

            # Winrate-Gated PFSP Infantry Self-Play snapshot
            if self.global_step >= self._next_sp_save_step:
                if self.best_eval_winrate >= cfg.self_play_min_eval_winrate:
                    sp_dir = self.save_dir / "self_play_pool"
                    sp_dir.mkdir(parents=True, exist_ok=True)
                    snap = sp_dir / f"snap_{self.global_step}.pt"
                    self.save_checkpoint(snap)
                    snap_str = str(snap)
                    self._sp_pool.append(snap_str)
                    self._sp_opp_wins[snap_str] = deque(maxlen=40)
                    if len(self._sp_pool) > cfg.self_play_pool_max:
                        evicted = self._sp_pool.pop(0)
                        self._sp_opp_wins.pop(evicted, None)
                    self.vec_env.set_opponent_pool(
                        self._sp_pool, cfg.self_play_prob, self._compute_pfsp_weights()
                    )
                    print(
                        f"  *** INFANTRY SELF-PLAY POOL UPDATED (PFSP) @ step={self.global_step:,} | pool={len(self._sp_pool)} | best_eval={self.best_eval_winrate*100:.0f}%",
                        flush=True,
                    )
                    self._next_sp_save_step = self.global_step + cfg.self_play_save_interval_steps
                else:
                    self._next_sp_save_step = self.global_step + 100_000

            if self._sp_pool and cfg.use_pfsp and (update % 20 == 0):
                self.vec_env.set_opponent_pool(
                    self._sp_pool, cfg.self_play_prob, self._compute_pfsp_weights()
                )

            if update % cfg.log_interval_updates == 0 or update == num_updates:
                elapsed = max(1e-3, time.time() - t0)
                sps = self.global_step / elapsed
                w_rate = float(np.mean(self.recent_wins)) if self.recent_wins else 0.0
                avg_ret = float(np.mean(self.recent_returns)) if self.recent_returns else 0.0
                avg_ctrl = float(np.mean(self.recent_ctrl_diffs)) if self.recent_ctrl_diffs else 0.0
                row = {
                    "update": update,
                    "step": self.global_step,
                    "sps": round(sps, 1),
                    "train_winrate": round(w_rate, 4),
                    "train_return": round(avg_ret, 3),
                    "train_ctrl_diff": round(avg_ctrl, 2),
                    "pg_loss": round(float(np.mean(pg_losses)), 4),
                    "vf_loss": round(float(np.mean(vf_losses)), 4),
                    "entropy": round(float(np.mean(ent_vals)), 3),
                    "lr": round(lr_now, 6),
                    "sp_pool": len(self._sp_pool),
                }
                with open(self.metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row) + "\n")
                print(
                    f"[Upd {update:4d}/{num_updates}] step={self.global_step:8d} | SPS={sps:6.1f} | "
                    f"win={w_rate*100:5.1f}% | ret={avg_ret:6.2f} | ctrl_d={avg_ctrl:+6.1f} | "
                    f"ent={row['entropy']:.2f} | sp={len(self._sp_pool)}",
                    flush=True,
                )

            if update % cfg.eval_interval_updates == 0 or update == num_updates:
                ev = self.evaluate(num_episodes=cfg.eval_episodes, seed_base=66000 + update * 31)
                print(
                    f"  >>> EVAL (RL Inf + v8.0 Sentry vs Rule Inf + v8.0 Sentry) @ step={self.global_step}: "
                    f"win={ev['eval_winrate']*100:5.1f}% | ret={ev['eval_return']:6.2f} | "
                    f"ctrl_d={ev['eval_ctrl_diff']:+6.1f} | Inf K/D={ev['eval_inf_kills']:.1f}/{ev['eval_inf_deaths']:.1f} | Runes={ev['eval_inf_runes']:.2f}",
                    flush=True,
                )
                self.save_checkpoint(self.save_dir / "latest.pt")
                if ev["eval_winrate"] >= self.best_eval_winrate:
                    self.best_eval_winrate = ev["eval_winrate"]
                    self.save_checkpoint(self.save_dir / "best.pt")

        final_eval = self.evaluate(num_episodes=cfg.eval_episodes, seed_base=98000)
        self.save_checkpoint(self.save_dir / "latest.pt")
        self.vec_env.close()
        return final_eval
