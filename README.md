# sdwan-mininet

Load balancing with PPO / KAN-PPO on Mininet. It follows the paper "Interpretable Reinforcement Learning for Load Balancing using Kolmogorov-Arnold Networks" (arXiv 2505.14459), but the network is emulated in Mininet instead of NS-3. Traffic, reward and PPO settings follow the paper's code (safeml/sdwan: `sdwan.cc`, `mygym.cc`) as closely as possible.

This work is part of the ANR SAFE project (https://safeml.github.io/).

## What it does

**Network.** The topology is that of the paper's NS-3 scenario: five routers r0..r4 (S0..S4 in NS-3), a sender h1 on r0 and a receiver h2 on r1. The main flows have two paths:

- MPLS h1-r0-r3-r1-h2: 6 Mbps links, 8 ms one way;
- Internet h1-r0-r2-r4-r1-h2: 15 Mbps links, 10 ms one way.

The background hosts hb1 (on r2) and hb2 (on r4) only cross the r2-r4 link, so that is the only link the background flows share with the main Internet flows. Every link is shaped with netem (delay), HTB (rate) and a 100-packet queue. A new main flow picks a path by choosing one of the two destination IPs of h2; r0 routes on it and r1 returns the replies over the same path. The routers are Linux namespaces with static routes.

**Traffic.** Main flows are TCP connections at a fixed 150 kbps, arriving as a Poisson process whose rate follows a sine (30 s period) and lasting Exp(15 s). Each episode draws its whole traffic profile from the env seed: main load `gen_load ~ U(0.2, 0.3)` of the total capacity, the sine phase, the background load (U(0.4, 0.6) of the Internet capacity) and the flow-level seeds. Two policies evaluated with the same seed therefore see identical traffic, so evaluations are paired episode by episode. As in the reference code, the amplitude of the sine is clamped, so the mean load is about 2.29 times `gen_load` (0.46-0.69 of the total capacity), with peaks above the capacity.

**Agent.** An episode is 50 steps of 2 s. The state is 10 numbers: total load, change in load, then load, delay, loss and utilisation for each path. The agent outputs a number a in [-1, 1], the target ratio of flows on MPLS vs Internet (scaled by capacity); the sender places each *new* flow so as to move toward it. a = 0 is the plain capacity-proportional split, which is called EL and used as the baseline.

**Rewards** (both from the paper, scaled by S = 0.2 / gen_load):

- `util`: -S (1 - satisfaction), where satisfaction is the mean share of their wanted rate that the flows get;
- `loss`: -10 S loss, where loss is the main flows' own TCP loss (retransmitted over delivered data segments, the FlowMonitor measure; background flows are not counted).

**Agents.** PPO with the paper's settings, with either a single-layer KAN actor (KAN-PPO, a sum of one learned function per input, clamped to [-1, 1]) or an MLP actor (PPO). The KAN actor can then be turned into a closed-form formula.

## Files

- `kan.py`, `agents.py`: KAN layer and the actor-critic (KAN actor or MLP actor)
- `topo.py`: Mininet topology (routers + static routes), tc shaping, measurements
- `traffic.py`: flow generator and sink that run inside the hosts
- `env.py`: gym-like env (`MininetLBEnv`), plus a fluid `MockLBEnv` for quick tests without Mininet
- `vec_env.py`: runs several Mininet networks in parallel, one process each, pinned to their own CPUs
- `train.py`, `evaluate.py`: PPO training and evaluation
- `symbolic.py`: fits closed forms to the learned KAN functions
- `plot_seeds.py`: multi-seed comparison of the agents against EL (gains, metrics, trade-off, actions)
- `plot_ccdf.py`, `plot_training.py`: CCDF plots from evaluation CSVs, training curves from `episodes.csv`
- `run_seeds.sh`, `HOW_TO_RUN.md`: the multi-seed experiment and how to reproduce it step by step
- `requirements.txt`: pinned Python packages
- `runs/`, `plots/`: the trained agents, training logs and evaluation data of the results below, and their figures

## Running it

Set up an isolated venv once (Python 3.10; mininet comes from apt and is linked in, see `HOW_TO_RUN.md` for the full procedure):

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

`--agent ppo` gives the MLP baseline. Defaults are the paper's: 100k steps, lr 3e-3, 16 envs, 2 minibatches, 16 epochs. Training takes about 3.5 h with 16 envs on a 32-core machine. If you run two jobs at once, give them different `--uid-base` values and split the cores with `taskset`.

Evaluation:

```
sudo .venv/bin/python evaluate.py --policy el --episodes 10 --seed 1000 --uid-base 200 --csv out.csv
sudo .venv/bin/python evaluate.py --policy runs/kan-util/agent.pt --episodes 10 --seed 1000 --uid-base 200 --csv out.csv
```

One evaluation episode takes about 105 s, so we ran 10 shards of 10 episodes in parallel with different `--seed` and `--uid-base`. Use the same seeds for every policy to get a paired comparison.

The whole experiment below (3 seeds x PPO / KAN-PPO x util / loss, then the paired evaluations) is `run_seeds.sh`, about 24 h on 32 cores; the tables and figures come from `python3 plot_seeds.py --suffix lab32 --prefix plots/seeds-lab32`. `HOW_TO_RUN.md` gives every step, from the installation to the figures. The evaluation data are in `runs/eval/`, so the analysis can be rerun without Mininet.

Quick check without Mininet (no root needed): `python3 train.py --env mock --total-timesteps 5000 --no-pin`.

If a run crashes, leftovers can stay around: `sudo pkill -f traffic.py; sudo mn -c; sudo rm -rf /tmp/mnlb`.

## Results

Three training seeds (1, 101, 201) for each agent and reward, 100k steps each with 16 networks, on a 32-core Xeon Gold 6430. Every agent and EL were evaluated on the same 100 episodes (seeds 1000-1009, identical traffic), with the deterministic policy, so each agent type has 300 evaluation episodes (3 seeds x 100), each paired with the same episode under EL. Each agent is compared with the EL evaluation run alongside it.

The tables pool all 300 episodes of an agent type:

- **gain**: mean paired difference with EL (% of EL's return);
- **95 % CI, episodes**: over the 300 pooled episodes; it shows how precisely these 3 trained agents were measured;
- **seed sd**: spread of the gain between the 3 training seeds; it shows how much a new training run could differ;
- **better than EL**: share of the 300 episodes where the agent beats EL.

Agents trained on the **util** reward (util return):

| policy | return | gain | 95 % CI, episodes | seed sd | better than EL | satisfaction | main-flow loss | traffic-weighted delay |
|---|---|---|---|---|---|---|---|---|
| EL | -4.21 | - | - | - | - | 0.896 | 0.084 | 30.4 ms |
| PPO | -3.82 | +0.40 (+9 %) | +0.30 to +0.49 | 0.31 | 73 % | 0.904 | 0.074 | 37.8 ms |
| KAN-PPO | -3.95 | +0.26 (+6 %) | +0.16 to +0.37 | 0.61 | 67 % | 0.901 | 0.075 | 38.6 ms |

Agents trained on the **loss** reward (main-flow-loss return):

| policy | return | gain | 95 % CI, episodes | seed sd | better than EL | satisfaction | main-flow loss | traffic-weighted delay |
|---|---|---|---|---|---|---|---|---|
| EL | -33.92 | - | - | - | - | 0.901 | 0.083 | 30.6 ms |
| PPO | -27.87 | +6.05 (+18 %) | +5.35 to +6.75 | 0.69 | 84 % | 0.886 | 0.069 | 42.1 ms |
| KAN-PPO | -28.83 | +5.09 (+15 %) | +4.24 to +5.93 | 1.82 | 73 % | 0.844 | 0.072 | 48.2 ms |

Gain over EL on the training reward for each training seed (standard error over the 100 episodes in brackets):

| agent | return | seed 1 | seed 101 | seed 201 | mean +- sd over seeds |
|---|---|---|---|---|---|
| PPO util | util | +0.12 (0.10) | +0.73 (0.05) | +0.35 (0.08) | +0.40 +- 0.31 |
| KAN-PPO util | util | -0.33 (0.10) | +0.89 (0.07) | +0.23 (0.06) | +0.26 +- 0.61 |
| PPO loss | loss | +5.32 (0.73) | +6.14 (0.67) | +6.69 (0.43) | +6.05 +- 0.69 |
| KAN-PPO loss | loss | +7.13 (0.73) | +4.48 (0.74) | +3.66 (0.74) | +5.09 +- 1.82 |

The figure below shows all three returns (bars: all seeds, markers: one seed).

![gains over EL](plots/seeds-lab32_gains.png)

- **Both agents beat EL on the reward they were trained on.** The gains are modest, and the main-flow loss falls by 11-17 %. One util seed of each agent type is at or below EL; the other 10 agents are clearly better than EL on their training reward.
- **PPO and KAN-PPO perform the same within the seed spread.** PPO has the higher seed means, but which agent is ahead changes from seed to seed, and the seed-to-seed spread is several times the episode noise. A single training run says little about an agent type.
- **The util reward gives the more balanced agents.** Util-trained agents also improve the loss return (+4.8 for PPO, +4.5 for KAN-PPO, close to the loss-trained ones), while loss-trained agents give up satisfaction (KAN-PPO loss: -2.2 on the util return).
- **The cost is delay.** The agents send more of the demand to MPLS (39-48 % of it instead of 30 %), whose 100-packet (~74 ms) queue then fills at the load peaks: the MPLS delay goes from 11 ms to 34-57 ms on average, and the traffic-weighted delay from 30 ms to 38-48 ms, while the Internet delay comes down. Delay is not part of either reward, so nothing discourages that. The agents also lower loss on average while having more bad steps at the load peaks (CCDFs below).

![delay trade-off](plots/seeds-lab32_tradeoff.png)

The paper reports about -6.3 (util) and -13 (loss) for the trained agents. The absolute returns here differ. In a real-time emulation they also depend on the machine and even on the CPU cores used: the two EL evaluation runs (same policy, same traffic, different cores) differ by 0.20 on the util return and 0.68 on the loss return. Only the comparison with EL on the same machine, cores and episodes is meaningful. The ordering against EL and the loss reduction are the paper's qualitative findings.

Training curves per seed are in `plots/training-{ppo,kan}-{util,loss}-lab32.png`, the metrics per seed in `plots/seeds-lab32_metrics.png`, the action distributions in `plots/seeds-lab32_actions.png`.

## Symbolic policies

Of the paper's two extraction methods, regression of the KAN activations (KAN-symbolic) and symbolic distillation of a PPO policy (PPO-DS), only the first is reproduced here. `symbolic.py` follows the usual pykan recipe on the single-layer KAN actor (a sum of one learned function per input):

1. Prune inputs with less than 3% importance (std of the learned function on the evaluation states), their mean goes into the constant.
2. `auto_symbolic`: fit each remaining function with `c * f(a * (x - s)) + d` for f in {x, x^2, x^3, sqrt, exp, log, abs, tanh}. A grid search over a and s gives c and d in closed form, then Adam refines all four. For x^2, x^3 and abs a is fixed to 1. The function with the best `R2 - 0.02 * complexity` is kept (complexity: x 1, x^2, x^3, sqrt, exp, log 2, abs, tanh 3). The fit points follow the distribution of the observed states.
3. `ex_round` rounds all constants of the assembled formula to 2 digits.
4. `nsimplify` (sympy, tolerance 0.01) turns the floats into simple rationals.

The fidelity R2 of the raw, rounded and simplified policy against the real actor on the evaluation states is printed for each stage (rounding and nsimplify hardly change it). The plots in `plots/symbolic_kan-*-lab32.png` show learned versus fitted curves. Inputs are the 10 observation entries; `d10` and `l10` mean 10x delay and loss as in the paper. Options: `--digits`, `--tol`, `--w-simple`, `--prune`.

All six KAN agents extract cleanly: fidelity R2 0.88-0.92 for the util agents and 0.94-0.98 for the loss agents (`plots/symbolic_kan-*-lab32.txt`). Loss reward, seed 1 (R2 0.977), after `ex_round`:

```
a = clamp( 0.41 d10_i - 0.51 d10_m + 1.7 dlam + 0.68 lam + 1.06 lam_i + 0.86 u_i
           + 0.48 (u_m - 0.7)^3 - 0.38 tanh(1.67 l10_m - 2.59) + 0.13 tanh(7.24 lam_m - 10.74)
           - 0.26 exp(-3.98 l10_i) - 0.54, -1, 1 )
```

Util reward, seed 101 (R2 0.916), after `ex_round`:

```
a = clamp( 0.25 d10_m - 1.85 dlam + 0.44 u_i - 0.59 (lam_m + 0.22)^2 + 0.44 (u_m - 0.61)^2
           - 0.1 tanh(4.19 l10_m - 2.69) + 0.17 tanh(4.11 lam_i - 2.32) - 0.22 |l10_i - 1.24|
           + 0.43 |lam - 0.82| + 0.74, -1, 1 )
```

Reading the loss formula: *shift to MPLS when the Internet path is loaded or slow (`lam_i`, `u_i`, `d10_i`) and when demand is rising, and back when MPLS loses packets or gets slow (`l10_m`, `d10_m`)*. The util formula is driven by the MPLS demand (`lam_m`, its most important input) and backs off MPLS as that demand grows.

What is stable across the three seeds is the choice of the main inputs, not the formula. The loss agents are driven first by a loss input (MPLS or Internet loss is the top input in every seed), the util agents by the path demands, and the util agents hardly use delay (one or both delays are pruned in every seed). That fits the rewards: loss is in one of them, delay in neither. The functions, signs and constants change from seed to seed, so a formula describes one trained agent, not the method. The formulas keep 8-10 terms, longer than the 3-5 of the paper; the main inputs (loss, load and utilisation of both paths) agree with it. The symbolic policies were not run inside Mininet.

## CCDFs

Per-step CCDFs, P[X > x], of MPLS delay, Internet delay, main-flow loss and unmet demand (1 - satisfaction), all 3 seeds pooled (15,000 steps per agent type, 5,000 for EL), each reward against its own EL run. Linear scale:

![CCDFs, util reward](plots/ccdf_util-lab32-linear.png)

![CCDFs, loss reward](plots/ccdf_loss-lab32-linear.png)

Per-step median / 90th percentile / 99th percentile:

| reward | policy | MPLS delay (ms) | Internet delay (ms) | main-flow loss | unmet demand |
|---|---|---|---|---|---|
| util | EL | 8.1 / 8.2 / 80.3 | 39.2 / 39.8 / 68.8 | 0.110 / 0.144 / 0.171 | 0.094 / 0.221 / 0.305 |
| util | PPO | 8.1 / 81.3 / 82.2 | 38.9 / 39.6 / 65.8 | 0.083 / 0.162 / 0.205 | 0.065 / 0.238 / 0.349 |
| util | KAN-PPO | 8.1 / 81.3 / 82.3 | 38.9 / 39.6 / 65.5 | 0.084 / 0.163 / 0.204 | 0.069 / 0.243 / 0.363 |
| loss | EL | 8.1 / 8.2 / 80.3 | 39.2 / 39.7 / 68.9 | 0.109 / 0.140 / 0.163 | 0.090 / 0.208 / 0.285 |
| loss | PPO | 29.4 / 81.7 / 82.6 | 27.7 / 39.6 / 68.3 | 0.068 / 0.157 / 0.200 | 0.080 / 0.276 / 0.429 |
| loss | KAN-PPO | 80.3 / 82.2 / 82.8 | 11.3 / 39.4 / 39.8 | 0.059 / 0.170 / 0.212 | 0.129 / 0.352 / 0.503 |

- **Delay takes a few fixed levels.** A path is either nearly empty (MPLS about 8 ms, Internet about 10 ms) or has a full 100-packet queue: about 80 ms on MPLS, and about 39 ms on the Internet when the r2-r4 queue shared with the background is full (about 68 ms when a second Internet queue fills too). Intermediate values are rare, so the CCDFs are steps.
- **MPLS queue:** MPLS delay is above 10 ms (queue in use) in 7 % of the steps with EL, 42-43 % with the util agents, 54 % with PPO loss and 71 % with KAN-PPO loss, and above 75 ms (queue nearly full) in 3 %, 30-32 %, 43 % and 62 %; the median MPLS delay of KAN-PPO loss is 80 ms. In exchange the Internet queue is full less often (Internet delay above 35 ms): 70 % of the steps with EL, 61 % with the util agents, 48 % with PPO loss and 33 % with KAN-PPO loss, which never has a second Internet queue full.
- **Loss:** the util agents have more steps with no loss at all (33 % vs 26 % for EL) and all agents have a lower median, but their curves cross EL's at a loss of about 0.13-0.14: above that they have more bad steps (90th percentile 0.16-0.17 vs 0.14).
- **Unmet demand:** the util agents are better than EL for most steps (median 0.065-0.069 vs 0.094) and slightly worse in the worst 15-20 % of the steps. The loss agents are worse in the upper half: unmet demand above 0.2 in 21 % (PPO loss) and 36 % (KAN-PPO loss) of the steps, against 11 % for EL.

The same CCDFs on a log y axis, which show the extreme tails, are `plots/ccdf_util-lab32.png` and `plots/ccdf_loss-lab32.png`; `plots/ccdf-lab32.png` has all four agent types in one figure. Made with `python3 plot_ccdf.py --loss-col loss_flow [--linear] [--quantiles] --out plots/ccdf_util-lab32.png EL='runs/eval/el-lab32_*.csv' PPO='runs/eval/ppo-util-s*-lab32_*.csv' KAN-PPO='runs/eval/kan-util-s*-lab32_*.csv'` (and the same with `el-loss-lab32` and `*-loss-*` for the loss reward); `--quantiles` prints the table above.



## Differences from the NS-3 setup

- Mininet runs in real time, so results are noisy and depend on the machine and how busy it is (see the two EL runs above). Compare policies only on the same machine, with the same evaluation seeds.
- Delay comes from ping RTT probes (5 per second per path, through the same queues as the data, minus half the base RTT), not from per-packet one-way delays. Loss comes from the main flows' own TCP sockets (`TCP_INFO`: retransmitted over delivered data segments, like the FlowMonitor measure of the reference code), not from per-packet counters. `--loss-source link` uses the drop counters of the path queues instead, which include the background flows' drops on the shared r2-r4 queue.
- There is no OpenFlow switch or SDN controller (the NS-3 topology has a loop): the sender in h1 places each new flow on a path, and existing flows are not rerouted.
- The traffic generators are reseeded every episode from the env seed, so every policy sees the same flows for the same seed.

## Limitations

- **Seed variance.** The spread between training runs is several times the evaluation noise. Three seeds establish the gain over EL, but not a ranking of PPO against KAN-PPO.
- **Delay is not optimised.** Neither reward contains delay, and all agents trade delay for satisfaction or loss.
- **Single baseline.** Only the capacity-proportional split (EL) was evaluated; other static splits or heuristics were not.
- **Symbolic policies** were extracted and checked against the actor on recorded states, but not run inside Mininet.

## License

Copyright (c) 2026 the partners of the ANR SAFE project (https://safeml.github.io/).

This software, the trained agents and the result data in `runs/` and `plots/` are distributed under the CeCILL-B
license, version 1.0, a BSD-like free software license under French law: see the `LICENSE` file or
https://cecill.info. If you use or adapt them, please acknowledge the ANR SAFE project (https://safeml.github.io/) and cite this repository.
