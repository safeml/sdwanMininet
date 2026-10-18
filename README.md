# drl_lb

Load balancing with PPO / KAN-PPO on Mininet. It follows the paper "Interpretable Reinforcement Learning for Load Balancing using Kolmogorov-Arnold Networks" (arXiv 2505.14459), but the network is emulated in Mininet instead of NS-3. Traffic, reward and PPO settings were copied from repo (safeml/sdwan) as closely as possible.

## What it does

The topology is the one of `sdwan.cc`: five routers r0..r4 (S0..S4 in NS-3), a sender h1 on r0 and a receiver h2 on r1. The main flows have two paths: MPLS h1-r0-r3-r1-h2 (6 Mbps links, 8 ms one way) and Internet h1-r0-r2-r4-r1-h2 (15 Mbps links, 10 ms one way). The background hosts hb1 (on r2) and hb2 (on r4) only cross the r2-r4 link, so that is the only link the background flows share with the main Internet flows. A new main flow picks a path by choosing one of the two destination IPs of h2; r0 routes on it and r1 returns the replies over the same path. The routers are Linux namespaces with static routes.

The agent outputs a number a in [-1, 1], the target ratio of flows on MPLS vs Internet (scaled by capacity). a = 0 is the plain capacity-proportional split, which I call EL and use as the baseline.

An episode is 50 steps of 2 s. State is 10 numbers (load, change in load, then load/delay/loss/utilisation for each path). Reward is the "util" one from the paper, basically 1 minus the average share of the wanted rate that the flows get, scaled by the episode's load. The second reward the paper uses is the loss one (`--reward loss`), -10 * S * loss summed over the episode.

The loss in the observation and reward is by default the main flows' own TCP loss (`--loss-source flows`, the FlowMonitor measure of `mygym.cc`: retransmitted data segments over delivered ones, background flows not counted). `--loss-source link` restores the old measure, the drop ratio of the path queues, which includes the background flows' drops on the shared r2-r4 queue; agents trained before 2026-10-13 need it when re-evaluated.

Each episode draws its whole traffic profile from the env seed: main load `gen_load ~ U(0.2, 0.3)` of the total capacity, the sine phase, the background load, and the flow-level seeds of the main and background generators. Two policies evaluated with the same seed therefore see identical traffic, so the 100 evaluation episodes (seeds 1000-1009) are paired exactly. Because of the sine clamp in `sdwan.cc`, the mean load is about 2.29 times `gen_load` (0.46-0.69 of the total capacity).

## Files

- `kan.py`, `agents.py`: KAN layer and the actor-critic (KAN actor or MLP actor)
- `topo.py`: Mininet topology (routers + static routes), tc shaping, measurements
- `traffic.py`: flow generator and sink that run inside the hosts
- `env.py`: gym-like env (`MininetLBEnv`), plus a fluid `MockLBEnv` for quick tests without Mininet
- `vec_env.py`: runs several Mininet networks in parallel, one process each, pinned to their own CPUs
- `train.py`, `evaluate.py`: PPO training and evaluation
- `symbolic.py`: fits closed forms to the learned KAN functions
- `plot_ccdf.py`, `plot_training.py`: CCDF plots from evaluation CSVs, training curves from `episodes.csv`
- `plot_compare.py`: paired comparison of several policies against EL (hard-wired to the earlier `-ahmad`/`-old-reeval` run names)
- `post_loss.sh`: what I ran after the loss training (evaluations, symbolic extraction, plots)
- `requirements.txt`, `HOW_TO_RUN.md`, `run_seeds.sh`: venv pins; setup and the multi-seed experiment (3 seeds x ppo/kan x util/loss, 100k steps each, 16 networks, then 100 paired evaluation episodes per policy) on a large machine

## Running it

Set up an isolated venv once (Python 3.10; mininet comes from apt and is linked in, see `HOW_TO_RUN.md` for the full procedure including the large-machine `run_seeds.sh`):

```
python3 -m venv .venv
PYV=$(python3 -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')
ln -s /usr/lib/python3/dist-packages/mininet .venv/lib/$PYV/site-packages/mininet
.venv/bin/pip install -r requirements.txt
```

Mininet needs root:

```
sudo .venv/bin/python train.py --agent kan --reward util --num-envs 16 --uid-base 0 --out runs/kan-util
```

`--agent ppo` gives the MLP baseline. Defaults are the paper's: 100k steps, lr 3e-3, 16 envs, 2 minibatches, 16 epochs. If you run two jobs at once, give them different `--uid-base` values and split the cores with `taskset`. Training took about 3.6 hours for 100k steps with 16 envs (about 3.5 h on a 32-core Xeon Gold 6430).

Evaluation:

```
sudo .venv/bin/python evaluate.py --policy el --episodes 10 --seed 1000 --uid-base 200 --csv out.csv
sudo .venv/bin/python evaluate.py --policy runs/kan-util/agent.pt --episodes 10 --seed 1000 --uid-base 200 --csv out.csv
```

One evaluation episode takes about 105 s, so we ran 10 shards of 10 episodes in parallel with different `--seed` and `--uid-base`. Use the same seeds for every policy if you want a paired comparison (with the per-episode traffic seeding they are paired exactly).

Quick check without Mininet (no root needed): `python3 train.py --env mock --total-timesteps 5000 --no-pin`.

If a run crashes, leftovers can stay around: `sudo pkill -f traffic.py; sudo mn -c; sudo rm -rf /tmp/mnlb`.

## Results so far

Topology of `sdwan.cc`, flow loss (`--loss-source flows`). The lab32 run: three training seeds (1, 101, 201) per agent (100k steps each), evaluated together with the EL baseline on the same 100 episodes (seeds 1000-1009, identical traffic); the table averages the 3 seeds = 300 episodes per agent, and every policy is scored under both rewards.

Util return (the util reward of the paper):

| policy | util return | satisfaction | flow loss | delay MPLS / Internet |
|---|---|---|---|---|
| EL | -4.21 +- 1.14 | 0.896 | 0.084 | 11.5 / 32.6 ms |
| PPO (util) | -3.82 +- 1.32 | 0.904 | 0.074 | 33.6 / 29.1 ms |
| PPO (loss) | -4.56 +- 1.79 | 0.886 | 0.069 | 42.8 / 25.8 ms |
| KAN (util) | -3.95 +- 1.37 | 0.901 | 0.075 | 34.8 / 29.1 ms |
| KAN (loss) | -6.23 +- 1.83 | 0.844 | 0.072 | 56.5 / 21.0 ms |

Paired against EL on the 300 episodes: PPO-util gains +0.40 (se 0.05, +9%), KAN-util +0.26 (se 0.06, +6%); the loss-trained agents lose on the util return (-0.34, -2.02).

Loss return (-10 x S x main-flow loss):

| policy | loss return | satisfaction | flow loss | delay MPLS / Internet |
|---|---|---|---|---|
| EL | -34.60 +- 6.59 | 0.896 | 0.084 | 11.5 / 32.6 ms |
| PPO (util) | -29.78 +- 8.04 | 0.904 | 0.074 | 33.6 / 29.1 ms |
| PPO (loss) | -27.87 +- 7.62 | 0.886 | 0.069 | 42.8 / 25.8 ms |
| KAN (util) | -30.15 +- 7.98 | 0.901 | 0.075 | 34.8 / 29.1 ms |
| KAN (loss) | -28.83 +- 8.97 | 0.844 | 0.072 | 56.5 / 21.0 ms |

Paired against EL: PPO-loss gains +6.73 (se 0.35, +19%), PPO-util +4.82 (+14%), KAN-loss +5.77 (+17%), KAN-util +4.45 (+13%). All agents cut the main-flow loss by 12-18% (0.084 to 0.069-0.075) and PPO beats KAN in every cell. The paper reports about -13 for the trained agents under the loss reward; our absolute returns are larger, so they are not directly comparable, but the ordering against EL and the loss reduction are the paper's qualitative findings. Results of the earlier single-seed run (link loss) are in `runs/*` without a suffix, and of the wrong topology in `runs/old_v2`.

The cost of the loss reduction is delay: traffic-weighted delay goes up from 30 ms (EL) to 38-48 ms (PPO) and up to 48 ms (KAN-loss), because the agents hedge onto MPLS, whose 100-packet (~74 ms) buffer saturates at the load peaks and adds queueing delay, while Internet delay comes down. Delay is not part of either reward, so nothing discourages that.

## Symbolic policies

`symbolic.py` follows the usual pykan recipe on the single-layer KAN actor (a sum of one learned function per input):

1. Prune inputs with less than 3% importance (std of the learned function on the evaluation states), their mean goes into the constant.
2. `auto_symbolic`: fit each remaining function with `c * f(a * (x - s)) + d` for f in {x, x^2, x^3, sqrt, exp, log, abs, tanh}. A grid search over a and s gives c and d in closed form, then Adam refines all four. For x^2, x^3 and abs a is fixed to 1. The function with the best `R2 - 0.02 * complexity` is kept (complexity: x 1, x^2, x^3, sqrt, exp, log 2, abs, tanh 3). The fit points follow the distribution of the observed states.
3. `ex_round` rounds all constants of the assembled formula to 2 digits.
4. `nsimplify` (sympy, tolerance 0.01) turns the floats into simple rationals.

The fidelity R2 of the raw, rounded and simplified policy against the real actor on the evaluation states is printed for each stage (rounding and nsimplify hardly change it). The plots in `plots/symbolic_*.png` show learned versus fitted curves. Inputs are the 10 observation entries; `d10` and `l10` mean 10x delay and loss as in the paper. Options: `--digits`, `--tol`, `--w-simple`, `--prune`.

The lab32 KAN agents all extract cleanly (fidelity R2 of the rounded/simplified policy: 0.88-0.98; `plots/symbolic_kan-*-lab32.txt`). Loss-reward KAN, seed 1 (`plots/symbolic_kan-loss-s1-lab32.txt`, R2 0.977), after `ex_round` and `nsimplify`:

```
a = clamp( 0.41 d10_i - 0.51 d10_m + 1.7 dlam + 0.68 lam + 1.06 lam_i + 0.86 u_i
           + 0.48 (u_m - 0.7)^3 - 0.38 tanh(1.67 l10_m - 2.59) + 0.13 tanh(7.24 lam_m - 10.74)
           - 0.26 exp(-3.98 l10_i) - 0.54, -1, 1 )
```

Util-reward KAN, seed 1 (`plots/symbolic_kan-util-s1-lab32.txt`, R2 0.879), after `ex_round(2)`:

```
a = clamp( 0.65 d10_i + 1.09 dlam + 1.5 (lam_i - 0.08)^2 - 0.06 (lam_m - 2.76)^3
           + 0.88 (u_i - 0.05)^2 + 0.92 (u_m - 0.93)^2 + 0.46 log(19.97 l10_i + 6.76)
           - 0.34 tanh(9.34 l10_m - 14.64) + 0.32 |lam - 0.31| - 2.81, -1, 1 )
```

Reading them: *shift to MPLS when the Internet delay/loss is rising (`d10_i`, `l10_i`) or the Internet load is high, and back when MPLS itself is near saturation (`u_m` close to 1)*. The formulas are still longer than the ones in the paper (3 to 5 terms) because my actors depend on many inputs. Qualitatively the main inputs agree with the paper (loss, load and utilisation of both paths). I did not run the symbolic policies inside Mininet. The formulas of the earlier single-seed run are in `plots/symbolic_kan-{util,loss}.txt`.

## CCDFs

`plots/ccdf-lab32.png` shows CCDFs over the 300 evaluation episodes per lab32 agent (log y): MPLS delay, Internet delay, main-flow loss and unmet demand (1 - satisfaction), for EL, PPO and KAN under each reward; `plots/ccdf_{util,loss,all}.png` have the same for the earlier single-seed run. Training curves per seed are `plots/training-*-*-lab32.png`.

## Differences from the NS-3 setup

- Mininet runs in real time, so results are noisy and depend on how busy the machine is. (Two parallel evaluations of the *same* policy on the same seed differ by up to ~4% in per-episode satisfaction; the SEs above absorb that.)
- Delay comes from ping RTT (minus half the base RTT), not from per-packet one-way delays. Loss comes from the main flows' own TCP sockets (TCP_INFO: retransmitted over delivered data segments, like the FlowMonitor in `mygym.cc`), not from per-packet counters; `--loss-source link` instead compounds the drop probabilities of the tc queue counters of the path's forward queues, and that one *does* include the background flows' drops on the shared r2-r4 queue.
- In `controller.cc` the normalised ratio looks like it uses the Internet capacity in both places TODO. Currently used the formula from the paper instead.
