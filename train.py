#!/usr/bin/env python3
# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""PPO / KAN-PPO training for Mininet load balancing (CleanRL-style single-env PPO).

Mininet needs root:  sudo -E env PYTHONPATH="$(python3 -c 'import site;print(site.getusersitepackages())')" \
                          python3 train.py --agent kan --reward loss
Smoke test without Mininet:  python3 train.py --env mock --total-timesteps 2000
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from agents import Agent
from env import LBConfig
from vec_env import make_vec_env


def add_env_args(ap):
    ap.add_argument("--env", choices=["mininet", "mock"], default="mininet")
    ap.add_argument("--reward", choices=["util", "loss"], default="util")
    ap.add_argument("--step-time", type=float, default=2.0)
    ap.add_argument("--episode-steps", type=int, default=50)
    ap.add_argument("--switch", choices=["ovsbr", "lxbr"], default="ovsbr")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--uid-base", type=int, default=0,
                    help="first network id (names e<id>h1...); use distinct ranges for concurrent runs")
    ap.add_argument("--loss-source", choices=["flows", "link"], default="flows",
                    help="loss in observation and reward: main-flow TCP loss (as mygym.cc) or path queue drop rate "
                         "(used by agents trained before 2026-10-13)")


def cfg_from_args(a):
    return LBConfig(reward=a.reward, step_time=a.step_time, episode_steps=a.episode_steps,
                    switch=a.switch, alpha=a.alpha, beta=a.beta, loss_source=a.loss_source)


def main():
    ap = argparse.ArgumentParser()
    add_env_args(ap)
    ap.add_argument("--agent", choices=["ppo", "kan"], default="kan")
    ap.add_argument("--total-timesteps", type=int, default=100000, help="paper: 100000")
    ap.add_argument("--lr", type=float, default=3e-3, help="paper/reference repo: 3e-3, linearly annealed")
    ap.add_argument("--num-envs", type=int, default=16, help="parallel Mininet networks (one process each)")
    ap.add_argument("--cores-per-env", type=int, default=None, help="default: (CPUs-2)//num-envs")
    ap.add_argument("--no-pin", action="store_true", help="disable CPU pinning")
    ap.add_argument("--num-steps", type=int, default=50, help="steps per env per rollout")
    ap.add_argument("--minibatches", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--no-clip-vloss", action="store_true")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--grid-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="run directory (default runs/<agent>-<reward>)")
    args = ap.parse_args()

    out = args.out or os.path.join("runs", f"{args.agent}-{args.reward}")
    os.makedirs(out, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # envs are forked *before* the agent/optimizer exist (no torch threads yet)
    env = make_vec_env(args.env, cfg_from_args(args), args.seed, args.num_envs, args.uid_base,
                       pin=not args.no_pin, cores_per_env=args.cores_per_env)
    torch.set_num_threads(1)   # tiny networks; avoids burning all cores that Mininet needs
    agent = Agent(env.obs_dim, env.act_dim, args.agent, grid_size=args.grid_size)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    T, N, D = args.num_steps, args.num_envs, env.obs_dim
    obs_b, act_b = torch.zeros(T, N, D), torch.zeros(T, N, env.act_dim)
    logp_b, rew_b, done_b, val_b = (torch.zeros(T, N) for _ in range(4))
    num_updates = args.total_timesteps // (T * N)
    logf = open(os.path.join(out, "episodes.csv"), "w", newline="")
    log = csv.writer(logf)
    log.writerow(["global_step", "env", "return", "satisfaction", "loss", "delay_m", "delay_i", "wall_s",
                  "loss_flow", "loss_link", "gen_load", "eff_load"])
    t_start, step = time.time(), 0

    try:
        obs, done = torch.tensor(env.reset()), torch.zeros(N)
        ep_ret, ep_info = np.zeros(N), [[] for _ in range(N)]
        for update in range(1, num_updates + 1):
            for g in opt.param_groups:
                g["lr"] = args.lr * (1.0 - (update - 1.0) / num_updates)
            for t in range(T):
                step += N
                obs_b[t], done_b[t] = obs, done
                with torch.no_grad():
                    action, logp, _, value = agent.act(obs)
                act_b[t], logp_b[t], val_b[t] = action, logp, value.flatten()
                o, r, d, infos = env.step(action.numpy())
                rew_b[t] = torch.as_tensor(r)
                ep_ret += r
                obs, done = torch.tensor(o), torch.as_tensor(d, dtype=torch.float32)
                for k in range(N):
                    ep_info[k].append(infos[k])
                fin = np.flatnonzero(d)
                if len(fin):
                    for k in fin:
                        mean = lambda key: float(np.nanmean([i[key] for i in ep_info[k]]))
                        log.writerow([step, k, ep_ret[k], mean("satisfaction"), mean("loss"), mean("delay_m"),
                                      mean("delay_i"), int(time.time() - t_start), mean("loss_flow"),
                                      mean("loss_link"), mean("gen_load"), mean("eff_load")])
                        print(f"step {step:7d}  env {k}  return {ep_ret[k]:8.3f}  sat {mean('satisfaction'):.3f}  "
                              f"loss {mean('loss'):.4f}", flush=True)
                        ep_ret[k], ep_info[k] = 0.0, []
                    logf.flush()
                    obs[torch.as_tensor(fin)] = torch.tensor(env.reset(fin))

            with torch.no_grad():
                next_v = agent.value(obs).flatten()
                adv, last = torch.zeros(T, N), torch.zeros(N)
                for t in reversed(range(T)):
                    nonterm, nv = (1.0 - done, next_v) if t == T - 1 else (1.0 - done_b[t + 1], val_b[t + 1])
                    delta = rew_b[t] + args.gamma * nv * nonterm - val_b[t]
                    adv[t] = last = delta + args.gamma * args.gae_lambda * nonterm * last
                ret = adv + val_b

            b_obs, b_act = obs_b.reshape(-1, D), act_b.reshape(-1, env.act_dim)
            b_logp, b_adv, b_ret, b_val = logp_b.flatten(), adv.flatten(), ret.flatten(), val_b.flatten()
            idx, mb = np.arange(T * N), (T * N) // args.minibatches
            for _ in range(args.epochs):
                np.random.shuffle(idx)
                for s in range(0, T * N, mb):
                    i = torch.as_tensor(idx[s:s + mb])
                    _, new_logp, ent, new_v = agent.act(b_obs[i], b_act[i])
                    ratio = (new_logp - b_logp[i]).exp()
                    a_ = b_adv[i]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8) if len(i) > 1 else a_
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    nv_ = new_v.flatten()
                    if args.no_clip_vloss:
                        vl = 0.5 * ((nv_ - b_ret[i]) ** 2).mean()
                    else:
                        v_clip = b_val[i] + (nv_ - b_val[i]).clamp(-args.clip, args.clip)
                        vl = 0.5 * torch.max((nv_ - b_ret[i]) ** 2, (v_clip - b_ret[i]) ** 2).mean()
                    loss = pg + args.vf_coef * vl - args.ent_coef * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    opt.step()
            torch.save({"args": vars(args), "state_dict": agent.state_dict()}, os.path.join(out, "agent.pt"))
        open(os.path.join(out, "done"), "w").close()        # completion marker (agent.pt is saved every update)
    finally:
        env.close()


if __name__ == "__main__":
    main()
