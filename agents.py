# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""PPO actor-critic agents: MLP actor (PPO) or 1-layer KAN actor (KAN-PPO)."""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from kan import KANLayer


def _mlp(inp, out, hidden=64, out_std=1.0):
    def lin(i, o, std):
        l = nn.Linear(i, o)
        nn.init.orthogonal_(l.weight, std)
        nn.init.zeros_(l.bias)
        return l
    return nn.Sequential(lin(inp, hidden, np.sqrt(2)), nn.Tanh(),
                         lin(hidden, hidden, np.sqrt(2)), nn.Tanh(),
                         lin(hidden, out, out_std))


class Agent(nn.Module):
    """KAN actor mean is passed through clamp(-1, 1) as in the paper; the MLP-PPO baseline is the
    plain CleanRL agent of the reference repo (unbounded mean, the env clips the action)."""

    def __init__(self, obs_dim, act_dim=1, kind="kan", init_std=1.0, grid_size=8):
        super().__init__()
        self.kind = kind
        self.critic = _mlp(obs_dim, 1, out_std=1.0)
        if kind == "kan":
            self.actor = KANLayer(obs_dim, act_dim, grid_size=grid_size)
        elif kind == "ppo":
            self.actor = _mlp(obs_dim, act_dim, out_std=0.01)
        else:
            raise ValueError(kind)
        self.logstd = nn.Parameter(torch.full((1, act_dim), float(np.log(init_std))))

    def value(self, x):
        return self.critic(x)

    def mean(self, x):
        m = self.actor(x)
        return torch.clamp(m, -1.0, 1.0) if self.kind == "kan" else m

    def act(self, x, action=None):
        mean = self.mean(x)
        dist = Normal(mean, self.logstd.exp().expand_as(mean))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.critic(x)
