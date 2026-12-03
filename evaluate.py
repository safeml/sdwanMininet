#!/usr/bin/env python3
# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Evaluate a trained agent (or the EL baseline) over N episodes; writes per-step metrics for CCDF plots.

  python3 evaluate.py --policy el  --env mininet --reward util
  python3 evaluate.py --policy runs/kan-util/agent.pt --env mininet --reward util
"""
import argparse
import csv

import numpy as np
import torch

from agents import Agent
from env import make_env
from train import add_env_args, cfg_from_args


def main():
    ap = argparse.ArgumentParser()
    add_env_args(ap)
    ap.add_argument("--policy", default="el", help="'el' (a=0, capacity-proportional) or path to agent.pt")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    env = make_env(args.env, cfg_from_args(args), args.seed, args.uid_base)
    agent = None
    if args.policy != "el":
        ck = torch.load(args.policy, map_location="cpu")
        trained = ck["args"].get("loss_source", "link")             # agents saved before the option existed: link
        if trained != args.loss_source:
            print(f"WARNING: agent trained with --loss-source {trained}, evaluated with {args.loss_source}", flush=True)
        agent = Agent(env.obs_dim, env.act_dim, ck["args"]["agent"], grid_size=ck["args"].get("grid_size", 8))
        agent.load_state_dict(ck["state_dict"])
    rows, returns = [], []
    try:
        for ep in range(args.episodes):
            obs, done, ret = env.reset(), False, 0.0
            while not done:
                a = 0.0 if agent is None else agent.mean(torch.tensor(obs)[None]).detach().numpy()[0]
                o_in = [float(v) for v in obs]
                obs, r, done, info = env.step(a)
                ret += r
                rows.append([ep, float(np.ravel(a)[0]), r, info["satisfaction"], info["loss"],
                             info["delay_m"], info["delay_i"], *o_in, info["loss_flow"], info["loss_link"],
                             info["r_util"], info["r_loss"], info["gen_load"], info["eff_load"]])
            returns.append(ret)
            print(f"episode {ep}: return {ret:.3f}", flush=True)
    finally:
        env.close()
    print(f"reward over {len(returns)} episodes: {np.mean(returns):.3f} +- {np.std(returns):.3f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "action", "reward", "satisfaction", "loss", "delay_m", "delay_i"]
                       + [f"o{k}" for k in range(env.obs_dim)]
                       + ["loss_flow", "loss_link", "r_util", "r_loss", "gen_load", "eff_load"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
