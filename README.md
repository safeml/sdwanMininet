# drl_lb

Load balancing with PPO / KAN-PPO on Mininet. It follows the paper "Interpretable Reinforcement Learning for Load Balancing using Kolmogorov-Arnold Networks" (arXiv 2505.14459), but the network is emulated in Mininet instead of NS-3. Traffic, reward and PPO settings were copied from repo (safeml/sdwan) as closely as possible.

## What it does

One sender (h1) and one receiver (h2) are connected by two paths: an MPLS-like one (6 Mbps) and an Internet-like one (15 Mbps). Background hosts share the Internet bottleneck. A new flow picks a path by choosing one of the two destination IPs. The agent outputs a number a in [-1, 1], the target ratio of flows on MPLS vs Internet (scaled by capacity). a = 0 is the plain capacity-proportional split, which I call EL and use as the baseline.

An episode is 50 steps of 2 s. State is 10 numbers (load, change in load, then load/delay/loss/utilisation for each path). Reward is the "util" one from the paper, basically 1 minus the average share of the wanted rate that the flows get, scaled by the episode's load. The second reward the paper uses is the loss one (`--reward loss`), -10 * S * loss summed over the episode.

## Files

- `kan.py`, `agents.py`: KAN layer and the actor-critic (KAN actor or MLP actor)
- `topo.py`: Mininet topology, tc shaping, measurements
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

One training seed per agent, 100 evaluation episodes each:

| policy | return | satisfaction | loss |
|---|---|---|---|
| EL | -6.18 +- 1.75 | 0.848 | 0.095 |
| KAN-PPO | -4.79 +- 1.79 | 0.880 | 0.081 |
| PPO | -4.80 +- 1.88 | 0.880 | 0.081 |

Both agents beat EL by about 1.4, KAN-PPO and PPO are similar here. 

Same thing with the loss reward (agents trained with `--reward loss`, evaluated with it, EL re-run under the same reward and seeds):

| policy | return | satisfaction | loss | delay MPLS / Internet |
|---|---|---|---|---|
| EL | -38.3 +- 6.6 | 0.849 | 0.093 | 10.8 / 31.1 ms |
| KAN-PPO | -31.9 +- 9.8 | 0.868 | 0.079 | 34.0 / 26.9 ms |
| PPO | -30.6 +- 9.3 | 0.855 | 0.076 | 51.3 / 23.0 ms |

Paired against EL both agents gain 6 to 8 points (standard error about 0.6). Here PPO is ahead of KAN-PPO by 1.3 (se 0.4). The paper reports about -13 for both agents, so loss is roughly twice (the paper says loss runs from 0 to about 0.15 in a step). Packet loss in Mininet includes the background flows' drops in the shared queue, which probably explains part of the gap. The absolute loss-reward numbers are therefore not comparable with the paper, only the ordering against EL is.

With either reward the agents let MPLS delay go up a lot compared to EL (the MPLS queue fills more) while Internet delay goes down. Delay is not part of either reward, so nothing discourages that.

## Symbolic policies

`symbolic.py` takes the single-layer KAN actor, evaluates each learned function on the states seen during evaluation, prunes inputs with less than 3% importance and fits the simplest form from a small library (linear, quadratic, cubic, exp, tanh, sin) with R2 >= 0.98 on each. The plots in `plots/symbolic_*.png` show learned versus fitted curves. Inputs are the 10 observation entries; `d10` and `l10` mean 10x delay and loss as in the paper.

Loss-reward KAN (`plots/symbolic_kan-loss.txt`):

```
a = clamp( 0.233 sin(2 l10_i) - 0.161 cos(2 l10_i)
         + (-1.15 l10_m^3 + 3.22 l10_m^2 - 2.14 l10_m)
         - 0.376 d10_m + 0.721 u_i
         + 0.264 sin(3 lam_i) - 0.091 cos(3 lam_i)
         + 0.196 sin(3 lam) - 0.115 cos(3 lam)
         - 0.833 u_m^2 + 0.717 u_m + 0.718 dlam
         - 0.307 lam_m^3 + 0.481 lam_m^2 - 0.068 lam_m - 0.585, -1, 1 )
```

The util-reward KAN is in `plots/symbolic_kan-util.txt`. Fit quality is only moderate: the symbolic policy matches the real actor with R2 0.85 (loss) and 0.88 (util) on the visited states, with the worst fits on loss and MPLS load. The formulas are much longer than the ones in the paper (3 to 5 terms) because my actors depend on more inputs and I did not restrict the library to monotone functions or fine-tune the coefficients. Qualitatively the main inputs agree with the paper (loss, load and utilisation of both paths), but the signs differ for some, for example the paper has the load change pushing traffic away from MPLS and mine has the opposite for the loss agent. I did not run the symbolic policies inside Mininet.

## CCDFs

`plots/ccdf_util.png`, `plots/ccdf_loss.png` and `plots/ccdf_all.png` show CCDFs over the 100 evaluation episodes (log y): MPLS delay, Internet delay, packet loss and unmet demand (1 - satisfaction). Trained agents run MPLS delay up more often than EL but keep Internet delay lower and cut loss in the middle of the distribution. The tails of loss and unmet demand look alike for all policies.

## Differences from the NS-3 setup

- Mininet runs in real time, so results are noisy and depend on how busy the machine is.
- Delay comes from ping RTT (minus half the base RTT), not from per-packet one-way delays. Loss comes from the tc queue counters, weighted by the main flows' share, not from per-flow counters.
- Background traffic goes through the same queue, so its drops are in the link loss numbers.
- In `controller.cc` the normalised ratio looks like it uses the Internet capacity in both places TODO. Currently used the formula from the paper instead.
