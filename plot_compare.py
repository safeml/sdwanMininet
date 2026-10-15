#!/usr/bin/env python3
"""Compare the new agents (-ahmad) with the old agents re-evaluated by the fixed code (-old-reeval-ahmad), against EL.

All policies were evaluated on the same 100 episodes (runs/eval/<name>_<shard>.csv, shards 0-9, seeds 1000-1009),
so gains are paired by episode. Writes 4 figures with the given prefix and prints the comparison tables (markdown).

  python3 plot_compare.py --prefix plots/compare-ahmad
"""
import argparse
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"EL": "#888888", "PPO new": "#2a78d6", "PPO old": "#eb6834", "KAN old": "#1baf7a"}   # fixed per agent
RUNS = {"util": {"EL": "el-ahmad", "PPO new": "ppo-util-ahmad", "PPO old": "ppo-util-old-reeval-ahmad",
                 "KAN old": "kan-util-old-reeval-ahmad"},
        "loss": {"EL": "el-loss-ahmad", "PPO new": "ppo-loss-ahmad", "PPO old": "ppo-loss-old-reeval-ahmad",
                 "KAN old": "kan-loss-old-reeval-ahmad"}}
CAP_M, CAP_I = 6.0, 15.0     # Mbps, to turn the capacity-normalised demands o2, o6 into Mbps


def load(name, root):
    files = sorted(glob.glob(f"{root}/{name}_*.csv"))
    if len(files) != 10:
        raise SystemExit(f"{name}: expected 10 shards, found {len(files)}")
    d = pd.concat([pd.read_csv(f).assign(shard=int(f.rsplit("_", 1)[1][:-4])) for f in files])
    S = 0.2 / d.gen_load                                  # reward scale beta / gen_load
    d["r_util"] = -S * (1 - d.satisfaction)
    d["r_link"] = -10 * S * d.loss_link.fillna(0)
    d["r_flow"] = -10 * S * d.loss_flow.fillna(0)
    d["dem_m"], d["dem_i"] = CAP_M * d.o2, CAP_I * d.o6
    d["dem"] = d.dem_m + d.dem_i
    d["dem_delay"] = d.dem_m * d.delay_m + d.dem_i * d.delay_i    # summed per episode, divided by summed demand
    d["share"] = d.dem_m / (d.dem_m + d.dem_i)
    return d


def episodes(d):
    g = d.groupby(["shard", "episode"])
    return g.agg(
        r_util=("r_util", "sum"), r_link=("r_link", "sum"), r_flow=("r_flow", "sum"),
        sat=("satisfaction", "mean"), lf=("loss_flow", "mean"), ll=("loss_link", "mean"),
        dm=("delay_m", "mean"), di=("delay_i", "mean"), dem=("dem", "sum"), dem_delay=("dem_delay", "sum")).assign(
        wd=lambda e: e.dem_delay / e.dem)       # delay seen by the main traffic, weighted by per-path demand


def mse(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/eval")
    ap.add_argument("--prefix", default="plots/compare-ahmad")
    args = ap.parse_args()

    D = {r: {a: load(n, args.root) for a, n in RUNS[r].items()} for r in RUNS}
    E = {r: {a: episodes(d) for a, d in D[r].items()} for r in RUNS}
    agents = ["PPO new", "PPO old", "KAN old"]

    # ---- 1. paired gains over EL on three returns
    measures = [("r_util", "util return"), ("r_link", "loss return, link loss"), ("r_flow", "loss return, main-flow loss")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, title) in zip(axs, measures):
        x, ticks = 0, []
        for r in RUNS:
            el = E[r]["EL"][col]
            for a in agents:
                m, s = mse(E[r][a][col] - el)
                ax.bar(x, m, 0.8, yerr=1.96 * s, color=COLORS[a], capsize=3, edgecolor="white", linewidth=2)
                ax.annotate(f"{m:+.2f}\n({100 * m / -el.mean():+.0f}%)", (x, max(m, 0) + 1.96 * s), ha="center",
                            va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
                ticks.append((x, a))
                x += 1
            x += 0.6
        ax.set_xticks([t for t, _ in ticks])
        ax.set_xticklabels([l for _, l in ticks], fontsize=8, rotation=30)
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_title(f"gain over EL: {title}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(top=ymax * 1.18)
        for i, r in enumerate(RUNS):
            ax.text(1 + i * 3.6, ymax * 1.1, f"trained on {r}", ha="center", fontsize=8.5, color="#444")
    fig.suptitle("Gain over EL on the same 100 episodes (bars: mean of paired differences, whiskers: 95 % CI)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_gains.png", dpi=130)

    # ---- 2. per-metric means with 95 % CI
    metrics = [("sat", "satisfaction", 1), ("lf", "main-flow loss", 1), ("ll", "link loss", 1),
               ("dm", "MPLS delay (ms)", 1e3), ("di", "Internet delay (ms)", 1e3), ("wd", "traffic-weighted delay (ms)", 1e3)]
    fig, axs = plt.subplots(2, 6, figsize=(18, 6.4))
    for i, r in enumerate(RUNS):
        for ax, (col, title, sc) in zip(axs[i], metrics):
            names = list(RUNS[r])
            ms = [mse(E[r][a][col] * sc) for a in names]
            ax.bar(range(4), [m for m, _ in ms], 0.75, yerr=[1.96 * s for _, s in ms], capsize=3,
                   color=[COLORS[a] for a in names], edgecolor="white", linewidth=2)
            lo = min(m - 2 * s for m, s in ms)
            hi = max(m + 2 * s for m, s in ms)
            ax.set_ylim(max(0, lo - 0.35 * (hi - lo)) if col in ("sat", "di") else 0, hi + 0.12 * (hi - lo))
            ax.set_xticks(range(4))
            ax.set_xticklabels(names, fontsize=8, rotation=30)
            ax.set_title(title, fontsize=9.5)
            ax.grid(axis="y", alpha=0.3)
        axs[i][0].set_ylabel(f"{r} reward", fontsize=10)
    fig.suptitle("Episode means over 100 episodes (whiskers: 95 % CI). Top: util-trained agents, bottom: loss-trained",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_metrics.png", dpi=130)

    # ---- 3. trade-off: traffic-weighted delay vs unmet demand / link loss
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (col, ylabel) in zip(axs, [("sat", "unmet demand (1 - satisfaction)"), ("ll", "link loss")]):
        for r, marker in (("util", "o"), ("loss", "s")):
            for a in RUNS[r]:
                if a == "EL" and r == "loss":
                    continue
                e = E[r][a]
                (x, sx), (y, sy) = mse(e.wd * 1e3), mse(1 - e.sat if col == "sat" else e.ll)
                ax.errorbar(x, y, xerr=1.96 * sx, yerr=1.96 * sy, fmt=marker, ms=9, color=COLORS[a], mec="white",
                            mew=1.5, ecolor=COLORS[a], elinewidth=1, capsize=2)
                ax.annotate(a if a == "EL" else f"{a} ({r})", (x, y), xytext=(7, 4 if r == "loss" else -11),
                            textcoords="offset points",
                            fontsize=8)
        ax.set_xlabel("traffic-weighted delay of main flows (ms)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axs[0].set_title("lower-left is better (o: util-trained, s: loss-trained)", fontsize=10)
    axs[1].set_title("lower-left is better", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_tradeoff.png", dpi=130)

    # ---- 4. action distributions
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(-2, 2, 41)
    for ax, r in zip(axs, RUNS):
        for a in agents:
            act = D[r][a].action.clip(-2, 2)
            ax.hist(act, bins, histtype="step", lw=2, color=COLORS[a],
                    label=f"{a}: {100 * (D[r][a].action.abs() > 1).mean():.0f} % outside [-1, 1]")
        ax.axvspan(-2, -1, color="#ddd", alpha=0.5)
        ax.axvspan(1, 2, color="#ddd", alpha=0.5)
        ax.set_title(f"actions, {r}-trained agents (5,000 steps; |a| > 2 shown at +-2)", fontsize=10)
        ax.set_xlabel("action a (0 = EL; > 0 more flows on MPLS)")
        ax.set_ylabel("steps")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_actions.png", dpi=130)
    print("saved", ", ".join(f"{args.prefix}_{k}.png" for k in ("gains", "metrics", "tradeoff", "actions")))

    # ---- tables
    for r in RUNS:
        print(f"\n{r} reward\n| metric | " + " | ".join(RUNS[r]) + " |\n" + "|---" * 5 + "|")
        rows = [("util return", lambda e, d: e.r_util, "{:.2f}"), ("loss return, link loss", lambda e, d: e.r_link, "{:.2f}"),
                ("loss return, main-flow loss", lambda e, d: e.r_flow, "{:.2f}"), ("satisfaction", lambda e, d: e.sat, "{:.3f}"),
                ("main-flow loss", lambda e, d: e.lf, "{:.3f}"), ("link loss", lambda e, d: e.ll, "{:.3f}"),
                ("MPLS delay mean (ms)", lambda e, d: 1e3 * e.dm, "{:.1f}"),
                ("MPLS delay p90 (ms)", lambda e, d: [1e3 * d.delay_m.quantile(0.9)], "{:.1f}"),
                ("Internet delay mean (ms)", lambda e, d: 1e3 * e.di, "{:.1f}"),
                ("traffic-weighted delay (ms)", lambda e, d: 1e3 * e.wd, "{:.1f}"),
                ("steps with MPLS delay > 10 ms (%)", lambda e, d: [100 * (d.delay_m > 0.01).mean()], "{:.1f}"),
                ("steps with a path delay > 60 ms (%)", lambda e, d: [100 * (np.maximum(d.delay_m, d.delay_i) > 0.06).mean()], "{:.1f}"),
                ("steps with main-flow loss > 0.15 (%)", lambda e, d: [100 * (d.loss_flow > 0.15).mean()], "{:.1f}"),
                ("steps with unmet demand > 0.3 (%)", lambda e, d: [100 * (d.satisfaction < 0.7).mean()], "{:.1f}"),
                ("MPLS share of main demand", lambda e, d: [d.share.mean()], "{:.3f}"),
                ("mean action", lambda e, d: [d.action.mean()], "{:+.2f}"),
                ("actions outside [-1, 1] (%)", lambda e, d: [100 * (d.action.abs() > 1).mean()], "{:.0f}")]
        for lab, f, fmt in rows:
            print(f"| {lab} | " + " | ".join(fmt.format(np.nanmean(np.asarray(f(E[r][a], D[r][a]), float)))
                                             for a in RUNS[r]) + " |")
        print(f"\npaired differences (se), {r}-trained agents, 100 episodes")
        for col, lab in measures + [("sat", "satisfaction"), ("wd", "traffic-weighted delay")]:
            out = []
            for a, b in (("PPO new", "EL"), ("PPO old", "EL"), ("KAN old", "EL"), ("PPO new", "PPO old"),
                         ("PPO new", "KAN old"), ("PPO old", "KAN old")):
                dd = E[r][a][col] - E[r][b][col]
                sc = 1e3 if col == "wd" else 1
                m, s = mse(dd * sc)
                out.append(f"{a} - {b}: {m:+.3f} ({s:.3f}), {100 * (dd > 0).mean():.0f}% >0")
            print(f"  {lab}: " + "; ".join(out))


if __name__ == "__main__":
    main()
