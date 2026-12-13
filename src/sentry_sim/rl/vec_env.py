"""Fast multiprocessing Vectorized Environment with Thread-Safe Live Self-Play Pool."""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from sentry_sim.gym_env import SentryTacticsEnv


def _worker_loop(
    remote,
    parent_remote,
    configs_dir: str,
    agent_team: str,
    include_stance: bool,
    augment_human_directives: bool,
    seed: int,
) -> None:
    parent_remote.close()
    # CRITICAL: prevent 16 workers x 32 OpenMP threads CPU thrashing during Self-Play!
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    env = SentryTacticsEnv(
        configs_dir=configs_dir,
        agent_team=agent_team,
        include_stance=include_stance,
        augment_human_directives=augment_human_directives,
        seed=seed,
    )
    enemy_team = "blue" if agent_team == "red" else "red"
    rng = np.random.default_rng(seed + 1337)

    pool_paths: List[str] = []
    pool_weights: Optional[np.ndarray] = None
    self_play_prob: float = 0.0
    opp_cache: Dict[str, object] = {}
    active_opp_id: Optional[str] = None
    torch_threads_pinned = False

    def _assign_episode_opponent() -> None:
        nonlocal torch_threads_pinned, active_opp_id
        if pool_paths and rng.random() < self_play_prob:
            if pool_weights is not None and len(pool_weights) == len(pool_paths):
                chosen = pool_paths[int(rng.choice(len(pool_paths), p=pool_weights))]
            elif len(pool_paths) > 1 and rng.random() < 0.50:
                chosen = pool_paths[-1]
            else:
                chosen = pool_paths[int(rng.integers(0, len(pool_paths)))]
            if chosen not in opp_cache:
                import torch
                if not torch_threads_pinned:
                    torch.set_num_threads(1)
                    torch_threads_pinned = True
                from sentry_sim.rl.self_play import HistoricalSentryOpponent

                if len(opp_cache) >= 5:
                    oldest_key = next(iter(opp_cache))
                    del opp_cache[oldest_key]
                opp_cache[chosen] = HistoricalSentryOpponent(chosen, enemy_team=enemy_team, device="cpu")
            opp_fn = opp_cache[chosen]
            opp_fn.reset_hidden()
            active_opp_id = chosen
            env.set_enemy_sentry_policy(opp_fn)
        else:
            active_opp_id = None
            env.set_enemy_sentry_policy(None)

    ep_ret = 0.0
    ep_len = 0

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "set_opponent_pool":
                pool_paths, self_play_prob, raw_w = data
                if raw_w is not None and len(raw_w) == len(pool_paths) and sum(raw_w) > 0:
                    w_arr = np.asarray(raw_w, dtype=np.float64)
                    pool_weights = w_arr / w_arr.sum()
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
                remote.send((obs, info["critic_state"], info["action_mask"], info["econ_mask"], info["node_feats"]))
            elif cmd == "step":
                obs, reward, done, trunc, info = env.step(data)
                ep_ret += float(reward)
                ep_len += 1
                ep_summary = None
                if done or trunc:
                    own_ctrl = info["red_control"] if agent_team == "red" else info["blue_control"]
                    opp_ctrl = info["blue_control"] if agent_team == "red" else info["red_control"]
                    ep_summary = {
                        "return": ep_ret,
                        "length": ep_len,
                        "won": 1.0 if info["winner"] == agent_team else 0.0,
                        "ctrl_diff": own_ctrl - opp_ctrl,
                        "kills": info["sentry_kills"],
                        "deaths": info["sentry_deaths"],
                        "buybacks": info["sentry_buybacks"],
                        "special_edges": info["sentry_special_edges"],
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
                        float(reward),
                        bool(done or trunc),
                        ep_summary,
                    )
                )
            elif cmd == "close":
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class SubprocSentryVecEnv:
    """N-worker parallel wrapper returning (obs, critic_state, action_mask, econ_mask)."""

    def __init__(
        self,
        num_envs: int,
        configs_dir: str | Path,
        agent_team: str = "red",
        include_stance: bool = True,
        augment_human_directives: bool = True,
        base_seed: int = 2027,
    ) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(num_envs)])
        self.procs = []
        for i, (wr, r) in enumerate(zip(self.work_remotes, self.remotes)):
            p = ctx.Process(
                target=_worker_loop,
                args=(
                    wr,
                    r,
                    str(configs_dir),
                    agent_team,
                    include_stance,
                    augment_human_directives,
                    base_seed + i * 97,
                ),
                daemon=True,
            )
            p.start()
            wr.close()
            self.procs.append(p)

        probe = SentryTacticsEnv(configs_dir=configs_dir, include_stance=include_stance)
        self.obs_dim = probe.obs_dim
        self.critic_dim = probe.critic_dim
        self.num_nodes = probe.num_nodes
        self.node_feat_dim = probe.node_feat_dim
        self.num_stances = probe.num_stances
        self.num_intents = probe.num_intents
        self.num_econ = probe.num_econ
        self.include_stance = include_stance

    def set_opponent_pool(
        self,
        pool_paths: List[str],
        self_play_prob: float,
        pool_weights: Optional[List[float]] = None,
    ) -> None:
        w_send = list(pool_weights) if pool_weights is not None else None
        for r in self.remotes:
            r.send(("set_opponent_pool", (list(pool_paths), float(self_play_prob), w_send)))
        for r in self.remotes:
            r.recv()

    def reset(
        self, base_seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        for i, r in enumerate(self.remotes):
            s = None if base_seed is None else base_seed + i * 97
            r.send(("reset", s))
        results = [r.recv() for r in self.remotes]
        obs = np.stack([x[0] for x in results], axis=0)
        c_state = np.stack([x[1] for x in results], axis=0)
        mask = np.stack([x[2] for x in results], axis=0)
        emask = np.stack([x[3] for x in results], axis=0)
        nfeats = np.stack([x[4] for x in results], axis=0)
        return obs, c_state, mask, emask, nfeats

    def step(
        self, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        for r, act in zip(self.remotes, actions):
            r.send(("step", act))
        results = [r.recv() for r in self.remotes]
        obs = np.stack([x[0] for x in results], axis=0)
        c_state = np.stack([x[1] for x in results], axis=0)
        mask = np.stack([x[2] for x in results], axis=0)
        emask = np.stack([x[3] for x in results], axis=0)
        nfeats = np.stack([x[4] for x in results], axis=0)
        rew = np.asarray([x[5] for x in results], dtype=np.float32)
        done = np.asarray([x[6] for x in results], dtype=np.float32)
        summaries = [x[7] for x in results if x[7] is not None]
        return obs, c_state, mask, emask, nfeats, rew, done, summaries

    def close(self) -> None:
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
