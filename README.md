# drl_lb

Load balancing with PPO / KAN-PPO on Mininet. It follows the paper "Interpretable Reinforcement Learning for Load Balancing using Kolmogorov-Arnold Networks" (arXiv 2505.14459), but the network is emulated in Mininet instead of NS-3. Traffic, reward and PPO settings were copied from repo (safeml/sdwan) as closely as possible.

## What it does

The topology is the one of `sdwan.cc`: five routers r0..r4 (S0..S4 in NS-3), a sender h1 on r0 and a receiver h2 on r1. The main flows have two paths: MPLS h1-r0-r3-r1-h2 (6 Mbps links, 8 ms one way) and Internet h1-r0-r2-r4-r1-h2 (15 Mbps links, 10 ms one way). The background hosts hb1 (on r2) and hb2 (on r4) only cross the r2-r4 link, so that is the only link the background flows share with the main Internet flows. A new main flow picks a path by choosing one of the two destination IPs of h2; r0 routes on it and r1 returns the replies over the same path. The routers are Linux namespaces with static routes.

The agent outputs a number a in [-1, 1], the target ratio of flows on MPLS vs Internet (scaled by capacity). a = 0 is the plain capacity-proportional split, which I call EL and use as the baseline.

An episode is 50 steps of 2 s. State is 10 numbers (load, change in load, then load/delay/loss/utilisation for each path). Reward is the "util" one from the paper, basically 1 minus the average share of the wanted rate that the flows get, scaled by the episode's load. The second reward the paper uses is the loss one (`--reward loss`), -10 * S * loss summed over the episode.

## Files

- `kan.py`, `agents.py`: KAN layer and the actor-critic (KAN actor or MLP actor)
- `topo.py`: Mininet topology (routers + static routes), tc shaping, measurements
- `traffic.py`: flow generator and sink that run inside the hosts
- `env.py`: gym-like env (`MininetLBEnv`), plus a fluid `MockLBEnv` for quick tests without Mininet
- `vec_env.py`: runs several Mininet networks in parallel, one process each, pinned to their own CPUs
- `train.py`, `evaluate.py`: PPO training and evaluation
- `symbolic.py`: fits closed forms to the learned KAN functions
- `plot_ccdf.py`: CCDF plots from evaluation CSVs
- `post_loss.sh`: what I ran after the loss training (evaluations, symbolic extraction, plots)

## Running it

Mininet needs root:

```
sudo -n env PYTHONPATH="$(python3 -c 'import site;print(site.getusersitepackages())')" \
    python3 train.py --agent kan --reward util --num-envs 16 --uid-base 0 --out runs/kan-util
```

`--agent ppo` gives the MLP baseline. Defaults are the paper's: 100k steps, lr 3e-3, 16 envs, 2 minibatches, 16 epochs. If you run two jobs at once, give them different `--uid-base` values and split the cores with `taskset`. Training took about 3.6 hours for 100k steps with 16 envs.

Evaluation:

```
sudo -n env PYTHONPATH=... python3 evaluate.py --policy el --episodes 10 --csv out.csv
sudo -n env PYTHONPATH=... python3 evaluate.py --policy runs/kan-util/agent.pt --episodes 10 --csv out.csv
```

One evaluation episode takes about 105 s, so we ran 10 shards of 10 episodes in parallel with different `--seed` and `--uid-base`. Use the same seeds for every policy if you want a paired comparison.

Quick check without Mininet (no root needed): `python3 train.py --env mock --total-timesteps 5000 --no-pin`.

If a run crashes, leftovers can stay around: `sudo pkill -f traffic.py; sudo mn -c; sudo rm -rf /tmp/mnlb`.

## Results so far

Util reward, topology of `sdwan.cc`. One training seed per agent (100k steps), 100 evaluation episodes each (seeds 1000-1009, same for all policies):

| policy | return | satisfaction | loss | delay MPLS / Internet |
|---|---|---|---|---|
| EL | -4.98 +- 1.52 | 0.878 | 0.109 | 10.9 / 31.8 ms |
| KAN-PPO | -3.72 +- 1.30 | 0.908 | 0.086 | 32.9 / 29.6 ms |
| PPO | -3.38 +- 1.25 | 0.916 | 0.084 | 29.0 / 29.5 ms |

Paired against EL, KAN-PPO gains 1.26 (se 0.07) and PPO 1.60 (se 0.08); PPO is ahead of KAN-PPO by 0.34 (se 0.04). The paper reports about -6.3 for the trained agents, our absolute numbers are higher (better) than that, probably because Mininet's real TCP flows and queues differ from NS-3. The earlier runs on a wrong topology (background hosts attached to the Internet bottleneck switches) are in `runs/old_v2`.

Loss reward (`--reward loss`, agents trained with it and evaluated with it, EL under the same reward and seeds), same setup:

| policy | return | satisfaction | loss | delay MPLS / Internet |
|---|---|---|---|---|
| EL | -44.9 +- 9.0 | 0.885 | 0.109 | 10.9 / 32.0 ms |
| KAN-PPO | -33.9 +- 10.9 | 0.906 | 0.084 | 40.1 / 27.3 ms |
| PPO | -34.2 +- 12.3 | 0.880 | 0.085 | 49.4 / 25.3 ms |

Paired against EL both agents gain about 11 points (KAN-PPO 11.07, se 0.70; PPO 10.72, se 0.86); KAN-PPO and PPO are equal within noise (difference 0.35, se 0.36). The paper reports about -13 for both agents, so our loss returns are about 2.5 times larger (the loss reward is -10 times the loss ratio, and Mininet's link loss includes the background flows' drops in the shared r2-r4 queue). The absolute loss-reward numbers are therefore not comparable with the paper, only the ordering against EL is. Results from the earlier wrong topology are in `runs/old_v2`.

With either reward the agents let MPLS delay go up a lot compared to EL (the MPLS queue fills more), while Internet delay stays the same or goes down a little. Delay is not part of either reward, so nothing discourages that.

## Symbolic policies

`symbolic.py` follows the usual pykan recipe on the single-layer KAN actor (a sum of one learned function per input):

1. Prune inputs with less than 3% importance (std of the learned function on the evaluation states), their mean goes into the constant.
2. `auto_symbolic`: fit each remaining function with `c * f(a * (x - s)) + d` for f in {x, x^2, x^3, sqrt, exp, log, abs, tanh}. A grid search over a and s gives c and d in closed form, then Adam refines all four. For x^2, x^3 and abs a is fixed to 1. The function with the best `R2 - 0.02 * complexity` is kept (complexity: x 1, x^2, x^3, sqrt, exp, log 2, abs, tanh 3). The fit points follow the distribution of the observed states.
3. `ex_round` rounds all constants of the assembled formula to 2 digits.
4. `nsimplify` (sympy, tolerance 0.01) turns the floats into simple rationals.

The fidelity R2 of the raw, rounded and simplified policy against the real actor on the evaluation states is printed for each stage (rounding and nsimplify hardly change it). The plots in `plots/symbolic_*.png` show learned versus fitted curves. Inputs are the 10 observation entries; `d10` and `l10` mean 10x delay and loss as in the paper. Options: `--digits`, `--tol`, `--w-simple`, `--prune`.

Loss-reward KAN (`plots/symbolic_kan-loss.txt`, fidelity R2 0.957), after `ex_round` and `nsimplify`:

```
a = clamp( -3 d10_m/10 + 47 u_i/50 - 61 (lam - 17/25)^2/100 - 37 (lam_i - 24/25)^2/50
           - 17 tanh(301 l10_m/100 - 181/50)/50 - 3 tanh(58 lam_m/25 - 53/25)/10
           - 17 |l10_i - 127/100|/100 + 1/25, -1, 1 )
```

Util-reward KAN (`plots/symbolic_kan-util.txt`, fidelity R2 0.874), after `ex_round(2)`:

```
a = clamp( -1.28 dlam + 0.56 sqrt(l10_i) - 0.34 l10_m - 0.26 u_m - 1.22 (d10_i - 0.5)^2 + 1.18 (d10_m - 0.51)^2
           + 0.42 (u_i + 0.45)^2 + 0.29 tanh(4.12 lam_i - 1.41) - 0.53 tanh(3.5 lam_m - 3.53)
           - 0.42 |lam - 0.54| - 0.8, -1, 1 )
```

The worst individual fits are the Internet loss input (`l10_i`, R2 0.80 to 0.85): its learned function is irregular where there are few samples, so it is the main source of the missing fidelity. The formulas are still longer than the ones in the paper (3 to 5 terms) because my actors depend on many inputs. Qualitatively the main inputs agree with the paper (loss, load and utilisation of both paths). I did not run the symbolic policies inside Mininet.

## CCDFs

`plots/ccdf_util.png` and `plots/ccdf_loss.png` show CCDFs over the 100 evaluation episodes (log y): MPLS delay, Internet delay, packet loss and unmet demand (1 - satisfaction), for EL, KAN-PPO and PPO under each reward; `plots/ccdf_all.png` has all five policies together.

## Differences from the NS-3 setup

- Mininet runs in real time, so results are noisy and depend on how busy the machine is.
- Delay comes from ping RTT (minus half the base RTT), not from per-packet one-way delays. Loss comes from the tc queue counters of the forward queues of each path (drop probabilities compounded over the path), not from per-flow counters.
- Background traffic goes through the r2-r4 queue, so its drops are in the Internet loss numbers.
- In `controller.cc` the normalised ratio looks like it uses the Internet capacity in both places TODO. Currently used the formula from the paper instead.
