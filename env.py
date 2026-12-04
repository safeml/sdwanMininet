# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Gym-style environments for DRL load balancing (paper: KAN-PPO, Sec. III-IV).

State (10): [lam, dlam, lam_m, 10*d_m, 10*l_m, u_m, lam_i, 10*d_i, 10*l_i, u_i]
Action    : a in [-1, 1]; +1 -> more flows on MPLS, -1 -> more on Internet (a=0 is the capacity-
            proportional "EL" baseline).
Reward    : as in mygym.cc, coeff = gen_load**alpha / beta   (gen_load ~ U(0.2, 0.3): the episode's *nominal*
            main load as a fraction of the total capacity, see below)
              util: -(1 - mean_k min(1, b_k / b_rate)) / coeff
              loss: -10 * lost/rx of the main flows / coeff   (loss_source="flows"; "link" = old queue drop rate)
Traffic   : as in sdwan.cc (exponential inter-arrivals, sine-modulated mean, 30 s period, Exp(15 s)
            durations, 150 kbps / 500 B packets, stationary background on the Internet path).
            gen_load sets the mean inter-arrival time m0; the sine amplitude (0.8 s > m0) is clamped to 0.9*m0
            as in sdwan.cc, so the average arrival rate is 1/sqrt(m0^2 - amp^2) = 2.29/m0 and the effective
            mean load is eff_load = 2.29 * gen_load (0.46-0.69 of the total capacity).
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class LBConfig:
    cap_mpls: float = 6.0            # Mbps
    cap_inet: float = 15.0
    link_delay_ms: float = 2.0       # one-way delay of every link (MPLS path 4 hops, Internet path 5 hops)
    queue_pkts: int = 100
    step_time: float = 2.0           # s
    episode_steps: int = 50
    brate_kbps: float = 150.0        # per-flow desired rate
    flow_dur_mean: float = 15.0      # s, exponential
    hdr_factor: float = 552 / 500    # IP+TCP headers on 500 B payload
    load: tuple = (0.2, 0.3)         # nominal main load, fraction of total capacity (sampled per episode);
                                     # effective mean load is about 2.29x this (sine clamp, see module docstring)
    bg_load: tuple = (0.4, 0.6)      # background load, fraction of the Internet capacity
    sine_amp: float = 0.8            # s, amplitude of the mean inter-arrival time
    sine_period: float = 30.0        # s
    reward: str = "util"             # util | loss
    alpha: float = 1.0
    beta: float = 0.2
    switch: str = "ovsbr"            # ovsbr | lxbr
    drain: float = 2.0               # s idle between episodes
    warmup_steps: int = 0            # 0: episode starts from an empty network, first obs = zeros
    loss_source: str = "flows"       # flows: main-flow TCP loss as in mygym.cc | link: drop rate of the path queues

    @property
    def cap(self):
        return self.cap_mpls + self.cap_inet


class _Base:
    obs_dim, act_dim = 10, 1

    def _obs(self, m):
        c = self.cfg
        lam_m, lam_i = m["demand"]
        lam = (lam_m + lam_i) / c.cap
        dlam = (m["arrivals"] - m["departures"]) * c.brate_kbps / 1000 / c.cap
        return np.array([lam, dlam, lam_m / c.cap_mpls, 10 * m["delay"][0], 10 * m["loss"][0], m["util"][0],
                         lam_i / c.cap_inet, 10 * m["delay"][1], 10 * m["loss"][1], m["util"][1]], np.float32)

    def _reward(self, m):
        c = self.cfg
        S = c.beta / self.gen_load ** c.alpha            # = 1 / coeff  (nominal load, as in mygym.cc)
        r_util, r_loss = -S * (1 - m["satisfaction"]), -10 * S * m["loss_all"]
        r = r_util if c.reward == "util" else r_loss
        nan = float("nan")
        info = {"satisfaction": m["satisfaction"], "loss": m["loss_all"], "delay_m": m["delay"][0],
                "delay_i": m["delay"][1], "ratio": m.get("ratio", nan),
                "loss_flow": m.get("loss_all_flow", nan), "loss_link": m.get("loss_all_link", nan),
                "r_util": float(r_util), "r_loss": float(r_loss),
                "gen_load": self.gen_load, "eff_load": self.eff_load}
        return float(r), info

    def _profile(self):
        """Per-episode traffic parameters (sdwan.cc): mean inter-arrival = 1/request_rate."""
        c, r = self.cfg, self.rng
        b = c.brate_kbps / 1000                                            # Mbps per flow
        self.gen_load = r.uniform(*c.load)
        m0 = c.flow_dur_mean * b / (self.gen_load * c.cap)
        amp = 0.9 * m0 if c.sine_amp >= m0 else c.sine_amp                # same clamp as sdwan.cc / traffic.py
        self.eff_load = self.gen_load * m0 / math.sqrt(m0 ** 2 - amp ** 2)  # mean of 1/(m0 + amp sin) times m0
        bg_m0 = c.flow_dur_mean * b / (r.uniform(*c.bg_load) * c.cap_inet)
        return m0, c.sine_amp, c.sine_period, r.uniform(0, 2 * math.pi), bg_m0

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
        m = self._advance(a)
        if m["counts"][0] + m["counts"][1] > 0:
            xm, xi = m["counts"][0] / self.cfg.cap_mpls, m["counts"][1] / self.cfg.cap_inet
            m["ratio"] = 2 * xm / (xm + xi) - 1
        self.t += 1
        r, info = self._reward(m)
        return self._obs(m), r, self.t >= self.cfg.episode_steps, info


class MininetLBEnv(_Base):
    """Real network: packets/TCP flows in Mininet (requires root)."""

    def __init__(self, cfg=None, seed=0, uid=0):
        from topo import LBNetwork
        self.cfg, self.rng = cfg or LBConfig(), np.random.default_rng(seed)
        self.net = LBNetwork(self.cfg, uid)
        self.net.start()

    def reset(self):
        self.t = 0
        prof = self._profile()
        # flow-level randomness of the traffic generators (main, background), drawn per episode from the env's
        # seeded rng: independent across env seeds, identical across policies for the same seed and episode
        seeds = [int(s) for s in self.rng.integers(0, 2 ** 31, size=2)]
        self.net.reset_episode(*prof, seeds=seeds)
        obs = np.zeros(self.obs_dim, np.float32)
        for _ in range(self.cfg.warmup_steps):           # optional warm-up steps at a=0
            obs = self._obs(self.net.step(0.0))
        return obs

    def _advance(self, a):
        return self.net.step(a)

    def close(self):
        self.net.stop()


class MockLBEnv(_Base):
    """Cheap fluid approximation with the same interface; only for smoke-testing the DRL code."""

    def __init__(self, cfg=None, seed=0):
        self.cfg, self.rng = cfg or LBConfig(), np.random.default_rng(seed)

    def reset(self):
        self.t = 0
        self._profile()
        c = self.cfg
        self.mid = self.eff_load * c.cap                      # Mbps; rough fluid stand-in for the sine load
        self.phase = self.rng.uniform(0, 2 * math.pi)
        self.bg = self.rng.uniform(*c.bg_load) * c.cap_inet
        self.prev_D = self._demand(0)
        return np.zeros(self.obs_dim, np.float32)

    def _demand(self, k):
        t = k * self.cfg.step_time
        return self.mid * (1 + 0.6 * math.sin(2 * math.pi * t / self.cfg.sine_period + self.phase))

    def _advance(self, a):
        c, rng = self.cfg, self.rng
        D = self._demand(self.t + 1)
        r = (a + 1) / 2
        f = r * c.cap_mpls / max(r * c.cap_mpls + (1 - r) * c.cap_inet, 1e-9)   # flow fraction on MPLS
        dm, di = f * D, (1 - f) * D
        B = self.bg * (1 + 0.1 * rng.standard_normal())
        off = [dm / c.cap_mpls, (di + B) / c.cap_inet]
        loss = [max(0.0, 1 - 1 / max(o, 1e-9)) for o in off]
        util = [min(1.0, o) for o in off]
        delay = [2 * 0.01 + 0.2 * u ** 4 + 0.2 * (l > 0) for u, l in zip(util, loss)]
        sat = f * min(1, 1 / max(off[0], 1e-9)) + (1 - f) * min(1, 1 / max(off[1], 1e-9))
        n = c.brate_kbps / 1000
        m = {"demand": [dm, di], "arrivals": max(D - self.prev_D, 0) / n, "departures": max(self.prev_D - D, 0) / n,
             "counts": [dm / n, di / n], "delay": delay, "loss": loss, "util": util, "satisfaction": sat,
             "loss_all": (loss[0] * dm + loss[1] * (di + B)) / (D + B)}
        self.prev_D = D
        return m

    def close(self):
        pass


def make_env(kind, cfg, seed, uid=0):
    return MininetLBEnv(cfg, seed, uid) if kind == "mininet" else MockLBEnv(cfg, seed)
