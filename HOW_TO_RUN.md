# How to reproduce the experiments

Step-by-step instructions to rerun the Mininet experiments of the README (PPO and KAN-PPO, util and loss rewards,
3 training seeds, paired evaluation against EL) on a Linux machine, and to rebuild the tables and figures.

If you only want to rebuild the tables and figures from the published data, skip to §6: the evaluation data,
trained agents and training logs are in `runs/`, and the analysis needs neither Mininet nor root.

## 1. What the machine needs

- **Linux** with root access (`sudo`). Tested on Ubuntu 22.04 (kernels 5.15 and 6.8) with Python 3.10.
  Mininet needs root and network namespaces, so containers without `--privileged` won't work.
- **Cores.** Each Mininet network needs about 0.7 of a core, plus about 2 cores for the trainer. The published
  results were made on a 32-core machine (Intel Xeon Gold 6430 virtual machine, 30 GB RAM) with 16 networks per
  training run and 2 runs at a time (`PARALLEL=2`). With fewer cores, use `PARALLEL=1`; below about 14 cores, also
  lower `NUM_ENVS` (§4). The emulation runs in real time, so absolute results depend on the machine: compare
  policies only with the EL baseline evaluated on the same machine.
- **Passwordless sudo** for the user who starts the runs. The scripts call `sudo -n`, which fails instead of
  asking for a password, and a run lasts much longer than sudo remembers a password. Either add a sudoers rule
  (e.g. `user ALL=(ALL) NOPASSWD: ALL` in `/etc/sudoers.d/mininet`, via `sudo visudo -f /etc/sudoers.d/mininet`),
  or start the tmux session as root (`sudo tmux new -d -s seeds ...`). In that case give the files back
  afterwards with `sudo chown -R $USER: runs plots`.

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

`requirements.txt` pins the versions used for the published results (Python 3.10, CPU-only build of torch). If
pip can't install them (another Python version), install the same packages unpinned instead:

```bash
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy sympy matplotlib pandas
```

**Check:**

```bash
sudo .venv/bin/python -c "import torch, numpy, sympy, matplotlib, pandas, mininet.net; print('ok')"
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

   This is the first evaluation episode of the published results. On the 32-core machine it gave a util return
   of about −4.1 to −4.4, a mean satisfaction of about 0.89 and mean delays of about 10 ms (MPLS) and 35 ms
   (Internet); the per-step values are in `/tmp/el_smoke.csv`. Expect some difference on another machine, but
   very different numbers (e.g. a return below −8 or satisfaction below 0.8) usually mean the machine is
   overloaded or a package is missing.

3. **Dry run of the multi-seed script** (prints the commands, runs nothing):

   ```bash
   DRY=1 SUFFIX=repro ./run_seeds.sh | head -30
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

**Use a new `SUFFIX`.** The published results are in the repo with the suffix `lab32`, and the script skips runs
that are already finished, so `SUFFIX=lab32` would do nothing. The published results were made with these
settings (start it inside tmux so it survives a disconnect):

```bash
mkdir -p runs
tmux new -d -s seeds "PARALLEL=2 SUFFIX=repro ./run_seeds.sh > runs/run_seeds_repro.log 2>&1"
```

Default settings: seeds 1, 101 and 201; agents PPO and KAN; rewards util and loss. That makes 12 training runs,
followed by 140 evaluation shards, 20 at a time. Settings are environment variables:

| variable | default | meaning |
|---|---|---|
| `SEEDS` | `1 101 201` | training seeds. Network i of a run uses env seed `SEED+i`, so keep seeds at least 16 apart and away from 1000–1009 (the evaluation seeds) |
| `AGENTS` | `ppo kan` | `ppo` (MLP actor) and/or `kan` (KAN actor) |
| `REWARDS` | `util loss` | reward functions |
| `SUFFIX` | `collab` | added to every output name, e.g. `runs/kan-util-s101-repro` |
| `PARALLEL` | `1` | training runs at the same time; the cores are split evenly between them |
| `NUM_ENVS` | `16` | networks per run. `--num-steps` is set to 800 / NUM_ENVS so updates stay at 800 steps |
| `EVAL_JOBS` | `20` | evaluation shards at the same time, one core each |
| `DRY` | unset | `DRY=1` only prints the commands |

**Duration.** On the 32-core machine, one training run with 16 networks took 3.55 h.
- With `PARALLEL=2` (needs at least 32 physical cores, not hyperthreads): 6 × 3.55 ≈ 21 h of training. The
  published run took 23.4 h in total, evaluation included.
- With `PARALLEL=1`: about 12 × 3.55 ≈ 43 h of training.
- Evaluation: 140 shards of about 18 minutes each, 20 at a time, so about 2 h.

The script is restartable: it skips training runs that already have `runs/<name>/done` and evaluation
shards whose CSV already exists. After an interruption, clean up (§3) and start it again with the same settings.
Note that `agent.pt` is saved after every PPO update, so it is *not* a completion indicator; the `done` marker
is written only when all 100k steps are finished. A run interrupted halfway has no `done` marker yet and starts
over from scratch.

### Smaller machines (fewer than 32 cores)

Use the same script with smaller settings. The PPO batch stays at 800 steps whatever the settings, since the
script sets `--num-steps` to 800 / `NUM_ENVS`.

- **CPU.** Each Mininet network needs about 0.7 of a core and the trainer about 2 more. The script warns when
  `cores / PARALLEL` is below `NUM_ENVS × 3/4 + 2`. Count physical cores, not hyperthreads.
- **Training time is set by the emulation, not by the CPU.** Every step lasts 2 s of real time, so 100k steps
  take about 55 h / `NUM_ENVS` per run (3.5 h with 16 networks; 28 h measured with 2 networks).
- **Evaluation.** One shard is one network on one core and lasts about 18 minutes, so the 140 shards take
  about 140 / `EVAL_JOBS` × 18 min. Keep `EVAL_JOBS` at or below the number of cores.
- `NUM_ENVS` must divide 800 (2, 4, 5, 8, 10, 16 or 20) and be at most 20 (each run gets a block of 20 network ids).

| physical cores | settings | training (12 runs) | evaluation | total |
|---|---|---|---|---|
| 32 or more (published results) | `PARALLEL=2 NUM_ENVS=16 EVAL_JOBS=20` | 6 × 3.5 h ≈ 21 h | ≈ 2 h | ≈ 1 day |
| 14 to 31 | `PARALLEL=1 NUM_ENVS=16 EVAL_JOBS=<cores − 2>` | 12 × 3.5 h ≈ 43 h | 2 to 4 h | ≈ 2 days |
| 8 to 13 | `PARALLEL=1 NUM_ENVS=8 EVAL_JOBS=<cores − 2>` | 12 × 7 h ≈ 84 h | 4 to 7 h | ≈ 4 days |
| 5 to 7 | `PARALLEL=1 NUM_ENVS=4 EVAL_JOBS=4` | 12 × 14 h ≈ 168 h | ≈ 10.5 h | ≈ 7.5 days |
| 4 | `PARALLEL=1 NUM_ENVS=2 EVAL_JOBS=4` | 12 × 28 h ≈ 336 h | ≈ 10.5 h | ≈ 14.5 days |

On 4 cores, 4 networks at once (`PARALLEL=2 NUM_ENVS=2`, about 7.5 days) also ran, but the script warns that the
cores are fully used, and the measurements may then suffer from CPU contention. Below 4 cores, a run is not
practical.

Procedure, e.g. on a 10-core machine:

1. Install and run the smoke tests (§2, §3).
2. Dry run with your settings; it must not print the overload warning:

   ```bash
   DRY=1 PARALLEL=1 NUM_ENVS=8 EVAL_JOBS=8 SUFFIX=repro8 ./run_seeds.sh | head -5
   ```

3. Start it:

   ```bash
   tmux new -d -s seeds "PARALLEL=1 NUM_ENVS=8 EVAL_JOBS=8 SUFFIX=repro8 ./run_seeds.sh > runs/run_seeds_repro8.log 2>&1"
   ```

4. In the first hour, check that training advances at about 1,800 × `NUM_ENVS` steps per hour (14,400 with 8
   networks) and that the load average stays below about 80 % of the cores (§5). If not, stop, clean up (§3)
   and lower `NUM_ENVS` or `EVAL_JOBS`.
5. Analyse with §6, with `S=repro8`.

What to expect: the comparison with EL stays valid, since EL is evaluated on the same machine and episodes. The
numbers will differ from the published ones, for two reasons. The machine: the same EL policy on the same traffic
scores differently on another machine. The training setup: with fewer networks, each 800-step batch comes from
fewer, longer rollouts (e.g. 4 × 200 steps instead of 16 × 50). Report `NUM_ENVS` and `PARALLEL` with the
results, together with the machine description of §5.

**Running single commands by hand.** One training run, all cores, 16 networks:

```bash
sudo .venv/bin/python -u train.py --agent kan --reward util --seed 1 --num-envs 16 --num-steps 50 \
  --uid-base 0 --out runs/kan-util-s1-repro > runs/kan-util-s1-repro.log 2>&1
```

One evaluation shard (repeat for s = 0..9 with `--seed 1000+s`):

```bash
sudo taskset -c 0 .venv/bin/python -u evaluate.py --policy runs/kan-util-s1-repro/agent.pt --reward util \
  --episodes 10 --seed 1000 --uid-base 200 --csv runs/eval/kan-util-s1-repro_0.csv
```

Use `--policy el` for the baseline. Two rules when running several Mininet jobs at once:
- every job needs its own `--uid-base` range: a training run uses `uid-base` to `uid-base + num-envs − 1`;
- every job needs its own cores (`taskset -c`).

Otherwise the networks clash (same interface names) or steal CPU from each other.

## 5. Watching the run

```bash
tail -n 5 runs/run_seeds_repro.log                              # which run is going on
tail -n 3 runs/kan-util-s1-repro.log                            # training progress: global step, returns
uptime                                                          # load average should stay below about 80 % of the cores
```

In the first hour, check that training advances at about 28k steps per hour (100k in about 3.5 h) with 16
networks. If it's much slower, or the load average is above the number of cores, the machine is overloaded. Stop
(`tmux kill-session -t seeds`, then clean up as in §3) and restart with `PARALLEL=1` or fewer `EVAL_JOBS`.
Results from an overloaded machine aren't valid.

Record a description of the machine with the results, since they depend on it:

```bash
{ uname -a; lscpu | head -20; free -h; .venv/bin/pip freeze; } > machine-repro.txt
```

## 6. Analysis: tables and figures

No root or Mininet needed. Set `S` to the suffix of the results to analyse: `S=lab32` rebuilds the published
tables and figures from the data in the repo, `S=repro` analyses your own run.

```bash
S=lab32
P=.venv/bin/python
mkdir -p plots

# gains over EL (per seed and pooled), metrics, PPO vs KAN-PPO: markdown tables on stdout and 4 figures
$P plot_seeds.py --suffix $S --prefix plots/seeds-$S

# per-step CCDFs (log and linear y axis) and their quantiles, for each reward against its own EL run
for r in util loss; do
  el=$([ $r = util ] && echo el-$S || echo el-loss-$S)
  for lin in "" "--linear"; do
    $P plot_ccdf.py --loss-col loss_flow $lin --quantiles --out plots/ccdf_$r-$S${lin:+-linear}.png \
      EL="runs/eval/${el}_*.csv" PPO="runs/eval/ppo-$r-s*-${S}_*.csv" KAN-PPO="runs/eval/kan-$r-s*-${S}_*.csv"
  done
done
$P plot_ccdf.py --loss-col loss_flow --out plots/ccdf-$S.png EL="runs/eval/el-${S}_*.csv" \
  "PPO util=runs/eval/ppo-util-s*-${S}_*.csv" "KAN-PPO util=runs/eval/kan-util-s*-${S}_*.csv" \
  "PPO loss=runs/eval/ppo-loss-s*-${S}_*.csv" "KAN-PPO loss=runs/eval/kan-loss-s*-${S}_*.csv"

# training curves, one line per seed
for a in ppo kan; do for r in util loss; do
  $P plot_training.py $([ $r = loss ] && echo --reward loss) --out plots/training-$a-$r-$S.png \
    s1=runs/$a-$r-s1-$S/episodes.csv s101=runs/$a-$r-s101-$S/episodes.csv s201=runs/$a-$r-s201-$S/episodes.csv
done; done

# symbolic extraction of the six KAN-PPO actors: plots/symbolic_<name>.{txt,png}
for r in util loss; do for s in 1 101 201; do
  $P symbolic.py runs/kan-$r-s$s-$S/agent.pt --obs "runs/eval/kan-$r-s$s-${S}_*.csv" --name kan-$r-s$s-$S
done; done
```

Rerunning with `S=lab32` gives the same tables and quantiles as the README, and overwrites the published files in
`plots/` (git then shows them as modified; `git checkout -- plots` restores them). The PNGs are not byte-identical,
and the symbolic fits can differ in the last digits from one machine to another (floating-point differences in the
Adam refinement); the fidelity R2 stays within about 0.003. Use another `--prefix` or `--out` to keep both.

What the outputs contain:
- `runs/<name>/`: the trained agent (`agent.pt`), the training curve (`episodes.csv`) and the `done` marker;
- `runs/eval/<name>_<s>.csv`: per-step evaluation data (action, reward, satisfaction, loss, delays and the 10
  observation values `o0..o9`); `<s>` is the shard, evaluated with seed 1000 + s;
- `plots/`: the figures, and the symbolic formulas in `plots/symbolic_<name>.txt`.
