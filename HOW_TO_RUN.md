# How to run the training on a large machine

Instructions for running the Mininet experiments (PPO and KAN-PPO, util and loss rewards) on a Linux machine
, using several training seeds. 

## 1. What the machine needs

- **Linux** with root access (`sudo`). Tested on Ubuntu 22.04 / Linux Mint 21.3 with kernel 5.15 and Python 3.10.
  Mininet needs root and network namespaces, so containers without `--privileged` won't work.
- **Passwordless sudo** for the user who starts the runs. The scripts call `sudo -n`, which fails instead of
  asking for a password, and a run lasts much longer than sudo remembers a password. Either add a sudoers rule
  (e.g. `user ALL=(ALL) NOPASSWD: ALL` in `/etc/sudoers.d/mininet`, via `sudo visudo -f /etc/sudoers.d/mininet`),
  or start the tmux session as root (`sudo tmux new -d -s seeds ...`). In that case give the files back
  afterwards with `sudo chown -R $USER: runs`.

## 2. Install (once)

All commands are run from the repo folder.

**System packages:**

```bash
sudo apt-get update
sudo apt-get install -y mininet openvswitch-switch python3-venv tmux
systemctl is-active openvswitch-switch        # should print: active
sudo mn --test pingall                        # should end with: Results: 0% dropped
sudo mn -c
```

**Python environment.** Use an isolated venv: don't install into the system Python or `~/.local`, and don't use
`--system-site-packages`. Mininet's Python module comes from apt, so link it into the venv:

```bash
python3 -m venv .venv
PYV=$(python3 -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')
ln -s /usr/lib/python3/dist-packages/mininet .venv/lib/$PYV/site-packages/mininet
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins the versions used so far, for Python 3.10, with the CPU-only build of torch. If pip
can't install them (another Python version), install the same packages unpinned instead:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy sympy matplotlib pandas
```

**Check:**

```bash
sudo .venv/bin/python -c "import torch, numpy, sympy, matplotlib, mininet.net; print('ok')"
```

## 3. Smoke tests (10 minutes)

1. **DRL code without Mininet** (no root, about a minute):

   ```bash
   .venv/bin/python train.py --env mock --agent kan --total-timesteps 2000 --num-envs 2 --num-steps 400 --no-pin --out /tmp/smoke-mock
   ```

   It should print lines like `step 1600  env 0  return ...` and write `/tmp/smoke-mock/agent.pt`.

2. **One real episode of the EL baseline** (about 105 s):

   ```bash
   sudo .venv/bin/python evaluate.py --policy el --episodes 1 --seed 1000 --uid-base 0 --csv /tmp/el_smoke.csv
   ```

   Expected: a return around −5 (between about −8 and −3), satisfaction around 0.87, and delays around 11 ms
   (MPLS) and 31 ms (Internet) in `/tmp/el_smoke.csv`. Very different numbers usually mean the machine is
   overloaded or a package is missing.

3. **Dry run of the multi-seed script** (prints the commands, runs nothing):

   ```bash
   DRY=1 ./run_seeds.sh | head -30
   ```

   With `PARALLEL=2` and fewer than about 28 cores it prints a warning that the machine would be overloaded.

After a crash or an interrupted run, always clean up before starting again:

```bash
sudo pkill -f traffic.py; sudo mn -c; sudo rm -rf /tmp/mnlb
```

## 4. The full run: `run_seeds.sh`

For every seed × agent × reward, `run_seeds.sh`:

1. trains for 100k steps with 16 networks (the paper's setup: 16 × 50 = 800 steps per PPO update, 125
   updates, lr 3e-3);
2. evaluates the trained agent on 100 episodes (10 shards × 10 episodes, seeds 1000–1009);
3. also evaluates the EL baseline (a = 0) on the same episodes under both rewards, so every agent can be
   compared with EL episode by episode on the same machine.

Start it inside tmux so it survives a disconnect:

```bash
tmux new -d -s seeds "./run_seeds.sh > runs/run_seeds.log 2>&1"
```

Default settings: seeds 1, 101 and 201; agents PPO and KAN; rewards util and loss. That makes 12 training runs,
one at a time, followed by 140 evaluation shards, 20 at a time. Settings are environment variables, for
example use this:

```bash
tmux new -d -s seeds "PARALLEL=2 SUFFIX=lab32 ./run_seeds.sh > runs/run_seeds.log 2>&1"
```

| variable | default | meaning |
|---|---|---|
| `SEEDS` | `1 101 201` | training seeds. Network i of a run uses env seed `SEED+i`, so keep seeds at least 16 apart and away from 1000–1009 (the evaluation seeds) |
| `AGENTS` | `ppo kan` | `ppo` (MLP actor) and/or `kan` (KAN actor) |
| `REWARDS` | `util loss` | reward functions |
| `SUFFIX` | `collab` | added to every output name, e.g. `runs/kan-util-s101-collab` |
| `PARALLEL` | `1` | training runs at the same time; the cores are split evenly between them |
| `NUM_ENVS` | `16` | networks per run. `--num-steps` is set to 800 / NUM_ENVS so updates stay at 800 steps |
| `EVAL_JOBS` | `20` | evaluation shards at the same time, one core each |
| `DRY` | unset | `DRY=1` only prints the commands |

**Duration.** One run with 16 networks took about 3.6 h on the original 32+ core machine.
- With `PARALLEL=1`: about 12 × 3.6 ≈ 43 h of training.
- With `PARALLEL=2`: about 22 h, but only if the machine has at least 32 physical cores (not hyperthreads)
  and isn't overloaded (see below).
- Evaluation: 140 shards of about 18 minutes each, 20 at a time, so about 2 h.

The script is restartable: it skips training runs that already have `runs/<name>/done` and evaluation
shards whose CSV already exists. After an interruption, clean up (§3) and start it again with the same settings.
Note that `agent.pt` is saved after every PPO update, so it is *not* a completion indicator; the `done` marker
is written only when all 100k steps are finished. A run interrupted halfway has no `done` marker yet and starts
over from scratch.

**Running single commands by hand.** One training run, all cores, 16 networks:

```bash
sudo .venv/bin/python -u train.py --agent kan --reward util --seed 1 --num-envs 16 --num-steps 50 \
  --uid-base 0 --out runs/kan-util-s1-collab > runs/kan-util-s1-collab.log 2>&1
```

One evaluation shard (repeat for s = 0..9 with `--seed 1000+s`):

```bash
sudo taskset -c 0 .venv/bin/python -u evaluate.py --policy runs/kan-util-s1-collab/agent.pt --reward util \
  --episodes 10 --seed 1000 --uid-base 200 --csv runs/eval/kan-util-s1-collab_0.csv
```

Use `--policy el` for the baseline. Two rules when running several Mininet jobs at once:
- every job needs its own `--uid-base` range: a training run uses `uid-base` to `uid-base + num-envs − 1`;
- every job needs its own cores (`taskset -c`).

Otherwise the networks clash (same interface names) or steal CPU from each other.

## 5. Watching the run

```bash
tail -n 5 runs/run_seeds.log                                    # which run is going on
tail -n 3 runs/kan-util-s1-collab.log                           # training progress: global step, returns
uptime                                                          # load average should stay below about 80 % of the cores
```

In the first hour, check that training advances at about 28k steps per hour (100k in 3.6 h) with 16 networks.
If it's much slower, or the load average is above the number of cores, the machine is overloaded. Stop
(`tmux kill-session -t seeds`, then clean up as in §3) and restart with `PARALLEL=1` or fewer `EVAL_JOBS`.
Results from an overloaded machine aren't valid.

## 6. What to send back for analysis

```bash
tar czf results-collab.tgz runs/*-collab runs/*-collab.log runs/eval/*-collab_* runs/run_seeds.log
```

`runs/<name>/` has the trained agent (`agent.pt`) and the training curve (`episodes.csv`).
`runs/eval/<name>_<s>.csv` has the per-step evaluation data.

Please also send a description of the machine:

```bash
{ uname -a; lscpu | head -20; free -h; .venv/bin/pip freeze; } > machine-collab.txt
```

The analysis (gains over EL with standard errors, CCDFs, training curves, symbolic formulas) is done on our
side with `plot_compare.py`, `plot_ccdf.py`, `plot_training.py` and `symbolic.py`.
