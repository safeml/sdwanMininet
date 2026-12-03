# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Vectorised environments: N independent Mininet networks stepped in parallel (one process each)."""
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

from env import make_env


def split_cores(num_envs, reserve=2, cores_per_env=None):
    """Return (trainer_cores, [cores for env 0..N-1]) from the CPUs this process may use."""
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < num_envs + 1:
        return None, [None] * num_envs                 # not enough CPUs to pin sensibly
    reserve = min(reserve, len(cpus) - num_envs)
    rest = cpus[reserve:]
    k = cores_per_env or max(1, len(rest) // num_envs)
    if k * num_envs > len(rest):
        raise ValueError(f"{num_envs} envs x {k} cores > {len(rest)} free cores")
    return set(cpus[:reserve]), [set(rest[i * k:(i + 1) * k]) for i in range(num_envs)]


def _worker(conn, kind, cfg, seed, uid, delay, cores):
    env = None
    try:
        if cores:
            os.sched_setaffinity(0, cores)     # inherited by Mininet hosts and traffic/ping processes
        time.sleep(delay)                      # stagger Mininet start-up (ovs-vsctl / netns races)
        env = make_env(kind, cfg, seed, uid)
        conn.send(("ok", None))
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(("ok", env.reset()))
            elif cmd == "step":
                conn.send(("ok", env.step(data)))
            else:
                break
    except BaseException:                      # includes Ctrl-C / parent gone (EOFError)
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:                      # noqa: BLE001
            pass
    finally:
        if env is not None:
            env.close()


class SubprocVecEnv:
    def __init__(self, kind, cfg, seed, num, uid_base=0, stagger=1.5, pin=True, cores_per_env=None):
        ctx = mp.get_context("fork")           # create before torch spawns threads (see train.py)
        self.n, self.conns, self.procs = num, [], []
        trainer_cores, env_cores = split_cores(num, cores_per_env=cores_per_env) if pin else (None, [None] * num)
        for i in range(num):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker,
                            args=(child, kind, cfg, seed + i, uid_base + i, i * stagger, env_cores[i]))
            p.start()
            self.conns.append(parent)
            self.procs.append(p)
        if trainer_cores:
            os.sched_setaffinity(0, trainer_cores)   # keep the learner off the emulation cores
        for i, c in enumerate(self.conns):
            self._recv(c)
        if env_cores[0]:
            print(f"CPU pinning: trainer {sorted(trainer_cores)}; " +
                  "; ".join(f"env{i} {sorted(s)}" for i, s in enumerate(env_cores)), flush=True)
        self.obs_dim, self.act_dim = 10, 1

    @staticmethod
    def _recv(conn):
        status, val = conn.recv()
        if status == "err":
            raise RuntimeError("worker failed:\n" + val)
        return val

    def reset(self, idx=None):
        idx = list(range(self.n)) if idx is None else list(idx)
        for i in idx:
            self.conns[i].send(("reset", None))
        return np.stack([self._recv(self.conns[i]) for i in idx])

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        res = [self._recv(c) for c in self.conns]
        obs, r, d, info = zip(*res)
        return np.stack(obs), np.array(r, np.float32), np.array(d, bool), list(info)

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:                  # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=60)


class DummyVecEnv:
    """Single in-process env with the vector API (num_envs=1)."""

    def __init__(self, kind, cfg, seed, uid_base=0):
        self.n, self.env = 1, make_env(kind, cfg, seed, uid_base)
        self.obs_dim, self.act_dim = self.env.obs_dim, self.env.act_dim

    def reset(self, idx=None):
        return self.env.reset()[None]

    def step(self, actions):
        o, r, d, info = self.env.step(actions[0])
        return o[None], np.array([r], np.float32), np.array([d], bool), [info]

    def close(self):
        self.env.close()


def make_vec_env(kind, cfg, seed, num, uid_base=0, pin=True, cores_per_env=None):
    if num == 1:
        return DummyVecEnv(kind, cfg, seed, uid_base)
    return SubprocVecEnv(kind, cfg, seed, num, uid_base, pin=pin, cores_per_env=cores_per_env)
