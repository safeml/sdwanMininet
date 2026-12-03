#!/usr/bin/env python3
# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Multi-seed comparison of PPO and KAN-PPO against EL (the run_seeds.sh output).

Every policy was evaluated on the same 100 episodes (runs/eval/<name>_<shard>.csv, shards 0-9, seeds 1000-1009),
so gains over EL are paired by episode. Agents are <agent>-<reward>-s<seed>-<suffix>, the baselines el-<suffix>
(util reward) and el-loss-<suffix>. Writes 4 figures with the given prefix and prints markdown tables.
Optional, to compare with runs made elsewhere (e.g. on another machine):
--other SUFFIX adds a table with single-seed agents <agent>-<reward>-<SUFFIX> scored against their own EL, and the
paired difference between the two sets' EL runs (same traffic, different machine).
--compare SUFFIX puts a second multi-seed set (same seeds) next to this one: gains over each set's own EL, returns
paired by seed and episode (with the EL difference as the machine effect), metrics, figure <prefix>_vs-<SUFFIX>.png.

  python3 plot_seeds.py --suffix lab32 --prefix plots/seeds-lab32
"""
import argparse
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"EL": "#888888", "PPO": "#2a78d6", "KAN": "#eb6834"}     # fixed per agent
AGENTS = {"PPO": "ppo", "KAN": "kan"}
REWARDS = ("util", "loss")
MARKERS = ("o", "s", "D", "^", "v")                                 # one per seed
RETURNS = [("r_util", "util return"), ("r_flow", "loss return (main-flow loss)"),
           ("r_link", "loss return (link loss)")]
CAP_M, CAP_I = 6.0, 15.0     # Mbps, to turn the capacity-normalised demands o2, o6 into Mbps


def load(name, root):
    """Per-step frame of the 10 evaluation shards runs/eval/<name>_<shard>.csv, with the returns and demands."""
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
    """Episode sums of the returns and episode means of the metrics."""
    g = d.groupby(["shard", "episode"])
    return g.agg(
        r_util=("r_util", "sum"), r_link=("r_link", "sum"), r_flow=("r_flow", "sum"),
        sat=("satisfaction", "mean"), lf=("loss_flow", "mean"), ll=("loss_link", "mean"),
        dm=("delay_m", "mean"), di=("delay_i", "mean"), dem=("dem", "sum"), dem_delay=("dem_delay", "sum")).assign(
        wd=lambda e: e.dem_delay / e.dem)       # delay seen by the main traffic, weighted by per-path demand


def mse(x):
    """Mean and standard error, NaNs ignored."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def training_gain(path, col="return"):
    """Mean training return over the last 10k steps minus the first 10k (episodes.csv)."""
    t = pd.read_csv(path)
    return t[t.global_step > t.global_step.max() - 10000][col].mean() - t[t.global_step <= 10000][col].mean()


def load_set(root, sfx, S):
    """D[(agent, trained_on)][seed] = per-step frame (EL under ("EL", reward), seed 0), E = episode means, EL."""
    el_name = {"util": f"el-{sfx}", "loss": f"el-loss-{sfx}"}
    D = {("EL", r): {0: load(el_name[r], root)} for r in REWARDS}
    for a, k in AGENTS.items():
        for r in REWARDS:
            D[(a, r)] = {s: load(f"{k}-{r}-s{s}-{sfx}", root) for s in S}
    E = {key: {s: episodes(d) for s, d in v.items()} for key, v in D.items()}
    # EL was evaluated once per reward (same a = 0, same traffic, independent noise); agents are compared with the
    # EL run of the reward they were trained on
    return D, E, {r: E[("EL", r)][0] for r in REWARDS}


def compare_sets(args, E, EL, trained):
    """Two multi-seed sets (same seeds, same 100 evaluation episodes, e.g. two machines): gains, returns, figure."""
    S, sfx, c = args.seeds, args.suffix, args.compare
    _, Ec, ELc = load_set(args.root, c, S)
    t975 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}.get(len(S), 2.0)

    def gains(E_, EL_, a, r, col):
        return [(E_[(a, r)][s][col] - EL_[r][col]).mean() for s in S]

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, title) in zip(axs, RETURNS):
        ticks = []
        for x, (a, r) in enumerate(trained):
            x += 0.5 * (r == "loss")
            for dx, (E_, EL_, lab, alpha, hatch) in zip((-0.2, 0.2), ((E, EL, sfx, 0.55, None),
                                                                     (Ec, ELc, c, 0.18, "//"))):
                g = gains(E_, EL_, a, r, col)
                ax.bar(x + dx, np.mean(g), 0.38, color=COLORS[a], alpha=alpha, hatch=hatch,
                       edgecolor="white" if hatch is None else COLORS[a], linewidth=1)
                for j, v in enumerate(g):
                    ax.plot(x + dx, v, MARKERS[j], ms=6, color=COLORS[a], mec="white", mew=1)
                ax.annotate(f"{np.mean(g):+.2f}", (x + dx, max([0] + g)), ha="center", va="bottom", fontsize=7,
                            xytext=(0, 3), textcoords="offset points")
            ticks.append((x, f"{a}\n({r})"))
        ax.set_xticks([t for t, _ in ticks])
        ax.set_xticklabels([l for _, l in ticks], fontsize=8.5)
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_title(f"gain over own EL: {title}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))
    handles = [plt.Rectangle((0, 0), 1, 1, color="#888", alpha=0.55, label=f"-{sfx} (left bar)"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#888", alpha=0.3, hatch="//", label=f"-{c} (right bar)")]
    handles += [plt.Line2D([], [], marker=MARKERS[j], ls="", color="#444", label=f"seed {s}") for j, s in enumerate(S)]
    axs[0].legend(handles=handles, fontsize=8, loc="lower left")
    fig.suptitle(f"Gain over the EL run of the same set and reward, -{sfx} vs -{c} (bar: seed mean; markers: seeds)",
                 fontsize=10.5)
    fig.tight_layout()
    out = f"{args.prefix}_vs-{c}.png"
    fig.savefig(out, dpi=130)
    print("\nsaved", out)

    print(f"\n-{sfx} vs -{c}: gain over the EL run of the same set and training reward, seed mean (range), "
          "95 % CI over seeds (t)")
    print(f"| agent | return | EL-{sfx} | gain -{sfx} | CI -{sfx} | EL-{c} | gain -{c} | CI -{c} |\n"
          + "|---" * 8 + "|")
    for a, r in trained:
        for col, lab in RETURNS:
            cells = []
            for E_, EL_ in ((E, EL), (Ec, ELc)):
                g = gains(E_, EL_, a, r, col)
                hs = t975 * np.std(g, ddof=1) / np.sqrt(len(S))
                cells += [f"{EL_[r][col].mean():.2f}", f"{np.mean(g):+.2f} ({min(g):+.2f} to {max(g):+.2f})",
                          f"{np.mean(g) - hs:+.2f} to {np.mean(g) + hs:+.2f}"]
            print(f"| {a} ({r}) | {lab} | " + " | ".join(cells) + " |")

    print(f"\nreturn -{sfx} minus -{c}, same agent type, reward and seed, paired over the 100 episodes (se); "
          "the EL rows give the machine effect alone")
    print("| policy | return | " + " | ".join(f"seed {s}" for s in S) + " | mean |\n" + "|---" * (len(S) + 3) + "|")
    for r in REWARDS:
        for col, lab in RETURNS:
            m, se = mse(EL[r][col] - ELc[r][col])
            print(f"| EL ({r} run) | {lab} | " + " | ".join("" for _ in S) + f" | {m:+.2f} ({se:.2f}) |")
    for a, r in trained:
        for col, lab in RETURNS:
            out = [mse(E[(a, r)][s][col] - Ec[(a, r)][s][col]) for s in S]
            print(f"| {a} ({r}) | {lab} | " + " | ".join(f"{m:+.2f} ({se:.2f})" for m, se in out)
                  + f" | {np.mean([m for m, _ in out]):+.2f} |")

    print(f"\nmetrics, seed mean -{sfx} / -{c}")
    rows = [("satisfaction", "sat", 1, "{:.3f}"), ("main-flow loss", "lf", 1, "{:.3f}"), ("link loss", "ll", 1, "{:.3f}"),
            ("MPLS delay (ms)", "dm", 1e3, "{:.1f}"), ("Internet delay (ms)", "di", 1e3, "{:.1f}"),
            ("traffic-weighted delay (ms)", "wd", 1e3, "{:.1f}")]
    pols = [("EL", "util")] + trained[:2] + [("EL", "loss")] + trained[2:]
    print("| metric | " + " | ".join(f"{a} ({r})" for a, r in pols) + " |\n" + "|---" * (len(pols) + 1) + "|")
    for lab, col, sc, fmt in rows:
        cells = [" / ".join(fmt.format(np.mean([E_[(a, r)][s][col].mean() * sc for s in E_[(a, r)]]))
                            for E_ in (E, Ec)) for a, r in pols]
        print(f"| {lab} | " + " | ".join(cells) + " |")

    print(f"\ntraining return, last 10k steps minus first 10k, -{c}")
    for a, r in trained:
        g = [training_gain(f"runs/{AGENTS[a]}-{r}-s{s}-{c}/episodes.csv") for s in S]
        print(f"  {a} ({r}): " + ", ".join(f"s{s} {x:+.2f}" for s, x in zip(S, g)) + f"; mean {np.mean(g):+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/eval")
    ap.add_argument("--suffix", default="lab32")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 101, 201])
    ap.add_argument("--prefix", default="plots/seeds-lab32")
    ap.add_argument("--other", help="suffix of single-seed runs <agent>-<reward>-<SUFFIX> to put in the comparison table")
    ap.add_argument("--compare", help="suffix of another multi-seed set with the same seeds (e.g. lab32): "
                                      "figure <prefix>_vs-<suffix>.png and tables")
    args = ap.parse_args()
    S, sfx = args.seeds, args.suffix
    D, E, EL = load_set(args.root, sfx, S)
    trained = [(a, r) for r in REWARDS for a in AGENTS]

    # ---- 1. paired gains over EL, per seed (markers, 95 % CI over episodes) and seed mean (bar)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, title) in zip(axs, RETURNS):
        ticks = []
        for x, (a, r) in enumerate(trained):
            x += 0.5 * (r == "loss")
            el = EL[r]
            g = [mse(E[(a, r)][s][col] - el[col]) for s in S]
            m = np.mean([v for v, _ in g])
            ax.bar(x, m, 0.75, color=COLORS[a], alpha=0.35, edgecolor="white", linewidth=2)
            for j, (v, se) in enumerate(g):
                ax.errorbar(x + (j - (len(S) - 1) / 2) * 0.2, v, yerr=1.96 * se, fmt=MARKERS[j], ms=6,
                            color=COLORS[a], mec="white", mew=1, elinewidth=1, capsize=2)
            top = max([0] + [v + 1.96 * se for v, se in g])
            ax.annotate(f"{m:+.2f}\n({100 * m / -el[col].mean():+.0f}%)", (x, top), ha="center", va="bottom",
                        fontsize=7.5, xytext=(0, 3), textcoords="offset points")
            ticks.append((x, f"{a}\n({r})"))
        ax.set_xticks([t for t, _ in ticks])
        ax.set_xticklabels([l for _, l in ticks], fontsize=8.5)
        ax.axhline(0, color="#444", lw=0.8)
        ax.set_title(f"gain over EL: {title}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.15 * (hi - lo))
    handles = [plt.Line2D([], [], marker=MARKERS[j], ls="", color="#444", label=f"seed {s}") for j, s in enumerate(S)]
    axs[0].legend(handles=handles, fontsize=8, loc="lower left")
    fig.suptitle(f"Gain over EL on the same 100 episodes, {len(S)} training seeds (bar: seed mean; "
                 "markers: one seed, whiskers 95 % CI over episodes)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_gains.png", dpi=130)

    # ---- 2. per-metric episode means, per seed
    metrics = [("sat", "satisfaction", 1), ("lf", "main-flow loss", 1), ("ll", "link loss", 1),
               ("dm", "MPLS delay (ms)", 1e3), ("di", "Internet delay (ms)", 1e3), ("wd", "traffic-weighted delay (ms)", 1e3)]
    pols = [("EL", "util")] + trained[:2] + [("EL", "loss")] + trained[2:]
    fig, axs = plt.subplots(1, 6, figsize=(19, 3.9))
    for ax, (col, title, sc) in zip(axs, metrics):
        vals = []
        for x, (a, r) in enumerate(pols):
            seeds = list(E[(a, r)])
            ms = [mse(E[(a, r)][s][col] * sc) for s in seeds]
            ax.bar(x, np.mean([m for m, _ in ms]), 0.75, color=COLORS[a], alpha=0.35, edgecolor="white", linewidth=2)
            for j, (m, se) in enumerate(ms):
                ax.errorbar(x + (j - (len(seeds) - 1) / 2) * 0.2, m, yerr=1.96 * se, fmt=MARKERS[j], ms=5,
                            color=COLORS[a], mec="white", mew=1, elinewidth=1, capsize=2)
                vals += [m - 2 * se, m + 2 * se]
        lo, hi = min(vals), max(vals)
        ax.set_ylim(max(0, lo - 0.35 * (hi - lo)) if col in ("sat", "di") else 0, hi + 0.1 * (hi - lo))
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels([f"{a}\n({r})" for a, r in pols], fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Episode means over 100 episodes (bar: seed mean; markers: one seed, whiskers 95 % CI)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_metrics.png", dpi=130)

    # ---- 3. trade-off: traffic-weighted delay vs unmet demand / main-flow loss
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (col, ylabel) in zip(axs, [("sat", "unmet demand (1 - satisfaction)"), ("lf", "main-flow loss")]):
        for a, r in pols:
            if (a, r) == ("EL", "loss"):
                continue
            fill = r == "util"
            for j, s in enumerate(E[(a, r)]):
                e = E[(a, r)][s]
                (x, sx), (y, sy) = mse(e.wd * 1e3), mse(1 - e.sat if col == "sat" else e.lf)
                ax.errorbar(x, y, xerr=1.96 * sx, yerr=1.96 * sy, fmt=MARKERS[j], ms=8, color=COLORS[a],
                            mfc=COLORS[a] if fill else "white", mec=COLORS[a], mew=1.5, ecolor=COLORS[a],
                            elinewidth=0.8, capsize=2)
        ax.set_xlabel("traffic-weighted delay of main flows (ms)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.set_title("lower-left is better (marker = seed)", fontsize=9.5)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=COLORS[a], mec=COLORS[a], mew=1.5,
                          mfc=COLORS[a] if r == "util" else "white", label="EL" if a == "EL" else f"{a} ({r}-trained)")
               for a, r in pols if (a, r) != ("EL", "loss")]
    handles += [plt.Line2D([], [], marker=MARKERS[j], ls="", color="#444", label=f"seed {s}") for j, s in enumerate(S)]
    axs[0].legend(handles=handles, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_tradeoff.png", dpi=130)

    # ---- 4. action distributions (all seeds pooled)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(-2, 2, 41)
    for ax, r in zip(axs, REWARDS):
        for a in AGENTS:
            act = pd.concat(D[(a, r)].values()).action
            ax.hist(act.clip(-2, 2), bins, histtype="step", lw=2, color=COLORS[a],
                    label=f"{a}: {100 * (act.abs() > 1).mean():.0f} % outside [-1, 1]")
        ax.axvspan(-2, -1, color="#ddd", alpha=0.5)
        ax.axvspan(1, 2, color="#ddd", alpha=0.5)
        ax.set_title(f"actions, {r}-trained agents ({len(S)} seeds x 5,000 steps; |a| > 2 shown at +-2)", fontsize=10)
        ax.set_xlabel("action a (0 = EL; > 0 more flows on MPLS)")
        ax.set_ylabel("steps")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.prefix}_actions.png", dpi=130)
    print("saved", ", ".join(f"{args.prefix}_{k}.png" for k in ("gains", "metrics", "tradeoff", "actions")))

    # ---- tables
    print("\npaired gain over EL per seed (se over 100 episodes, % of episodes better), seed mean +- seed sd")
    print("| agent | return | " + " | ".join(f"seed {s}" for s in S) + " | seed mean +- sd | % of EL |\n"
          + "|---" * (len(S) + 4) + "|")
    for a, r in trained:
        el = EL[r]
        for col, lab in RETURNS:
            g = [E[(a, r)][s][col] - el[col] for s in S]
            ms = [mse(x) for x in g]
            m = np.mean([v for v, _ in ms])
            print(f"| {a} ({r}) | {lab} | " + " | ".join(f"{v:+.2f} ({se:.2f}, {100 * (x > 0).mean():.0f}%)"
                                                           for (v, se), x in zip(ms, g))
                  + f" | {m:+.2f} +- {np.std([v for v, _ in ms], ddof=1):.2f} | {100 * m / -el[col].mean():+.1f}% |")

    print(f"\nall seeds pooled ({len(S)} x 100 paired episodes): gain over EL, 95 % CI over the pooled episodes "
          "(ignores the seed spread) and over seeds (t, n - 1 df), % of episodes better")
    print("| agent | return | gain | 95 % CI, episodes | 95 % CI, seeds | episodes better |\n|---|---|---|---|---|---|")
    t975 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}.get(len(S), 2.0)
    for a, r in trained:
        for col, lab in RETURNS:
            g = pd.concat([E[(a, r)][s][col] - EL[r][col] for s in S])
            m, se = mse(g)
            ms = [(E[(a, r)][s][col] - EL[r][col]).mean() for s in S]
            hs = t975 * np.std(ms, ddof=1) / np.sqrt(len(S))
            print(f"| {a} ({r}) | {lab} | {m:+.2f} ({100 * m / -EL[r][col].mean():+.1f}%) | {m - 1.96 * se:+.2f} to "
                  f"{m + 1.96 * se:+.2f} | {m - hs:+.2f} to {m + hs:+.2f} | {100 * (g > 0).mean():.0f}% |")

    print("\nPPO - KAN, same reward and seed, paired over episodes (se)")
    for r in REWARDS:
        for col, lab in RETURNS:
            out = [mse(E[("PPO", r)][s][col] - E[("KAN", r)][s][col]) for s in S]
            print(f"  trained on {r}, {lab}: " + "; ".join(f"s{s} {m:+.2f} ({se:.2f})" for s, (m, se) in zip(S, out))
                  + f"; mean {np.mean([m for m, _ in out]):+.2f}")

    print("\nmetrics, seed mean (range over seeds)")
    rows = [("util return", lambda e, d: e.r_util, "{:.2f}"), ("loss return, main-flow loss", lambda e, d: e.r_flow, "{:.2f}"),
            ("loss return, link loss", lambda e, d: e.r_link, "{:.2f}"), ("satisfaction", lambda e, d: e.sat, "{:.3f}"),
            ("main-flow loss", lambda e, d: e.lf, "{:.3f}"), ("link loss", lambda e, d: e.ll, "{:.3f}"),
            ("MPLS delay mean (ms)", lambda e, d: 1e3 * e.dm, "{:.1f}"),
            ("Internet delay mean (ms)", lambda e, d: 1e3 * e.di, "{:.1f}"),
            ("traffic-weighted delay (ms)", lambda e, d: 1e3 * e.wd, "{:.1f}"),
            ("steps with MPLS delay > 75 ms (%)", lambda e, d: [100 * (d.delay_m > 0.075).mean()], "{:.1f}"),
            ("steps with main-flow loss > 0.15 (%)", lambda e, d: [100 * (d.loss_flow > 0.15).mean()], "{:.1f}"),
            ("steps with unmet demand > 0.3 (%)", lambda e, d: [100 * (d.satisfaction < 0.7).mean()], "{:.1f}"),
            ("MPLS share of main demand", lambda e, d: [d.share.mean()], "{:.3f}"),
            ("mean action", lambda e, d: [d.action.mean()], "{:+.2f}")]
    print("| metric | " + " | ".join(f"{a} ({r})" for a, r in pols) + " |\n" + "|---" * (len(pols) + 1) + "|")
    for lab, f, fmt in rows:
        cells = []
        for a, r in pols:
            v = [np.nanmean(np.asarray(f(E[(a, r)][s], D[(a, r)][s]), float)) for s in E[(a, r)]]
            cells.append(fmt.format(np.mean(v)) + ("" if len(v) == 1 else f" ({fmt.format(min(v))} to {fmt.format(max(v))})"))
        print(f"| {lab} | " + " | ".join(cells) + " |")

    print("\naction range (step 0 excluded), seed mean (range): % at +-1 after the env clip, raw |a| > 1, "
          "jumps |a_t - a_t-1| > 1.5 per episode")
    print("| agent | at +-1 | raw abs(a) > 1 | jumps / episode |\n|---|---|---|---|")
    for a, r in trained:
        vals = []
        for s in S:
            d = D[(a, r)][s]
            d = d[d.groupby(["shard", "episode"]).cumcount() > 0]
            jumps = d.groupby(["shard", "episode"]).action.apply(lambda x: (x.clip(-1, 1).diff().abs() > 1.5).sum())
            vals.append((100 * (d.action.clip(-1, 1).abs() >= 0.999).mean(), 100 * (d.action.abs() > 1).mean(),
                         jumps.mean()))
        v = np.array(vals)
        print(f"| {a} ({r}) | " + " | ".join(f"{v[:, k].mean():.1f} ({v[:, k].min():.1f} to {v[:, k].max():.1f})"
                                             for k in range(3)) + " |")

    print("\ntraining return, last 10k steps minus first 10k (episodes.csv, training reward)")
    for a, r in trained:
        g = [training_gain(f"runs/{AGENTS[a]}-{r}-s{s}-{sfx}/episodes.csv") for s in S]
        print(f"  {a} ({r}): " + ", ".join(f"s{s} {x:+.2f}" for s, x in zip(S, g)) + f"; mean {np.mean(g):+.2f}")

    if args.other:   # single-seed runs of another machine, each against its own EL
        o = args.other
        el_o = {r: episodes(load(f"el-{o}" if r == "util" else f"el-loss-{o}", args.root)) for r in REWARDS}
        print(f"\n-{o} single-seed agents against EL-{o} of their training reward (same 100 episodes), next to the "
              f"-{sfx} seed mean (each machine's agents against that machine's EL)")
        print(f"| agent | return | EL-{o} | gain -{o} (se) | EL-{sfx} | gain -{sfx}, seed mean (range) |\n"
              "|---|---|---|---|---|---|")
        for a, r in trained:
            files = glob.glob(f"{args.root}/{AGENTS[a]}-{r}-{o}_*.csv")
            if not files:
                continue
            e = episodes(load(f"{AGENTS[a]}-{r}-{o}", args.root))
            for col, lab in RETURNS:
                m, se = mse(e[col] - el_o[r][col])
                g = [(E[(a, r)][s][col] - EL[r][col]).mean() for s in S]
                print(f"| {a} ({r}) | {lab} | {el_o[r][col].mean():.2f} | {m:+.2f} ({se:.2f}) | {EL[r][col].mean():.2f}"
                      f" | {np.mean(g):+.2f} ({min(g):+.2f} to {max(g):+.2f}) |")
        print(f"\nEL-{sfx} minus EL-{o}, same traffic (paired over episodes, se), per EL run")
        for col, lab in RETURNS + [("sat", "satisfaction"), ("lf", "main-flow loss"), ("ll", "link loss"),
                                   ("dm", "MPLS delay"), ("di", "Internet delay")]:
            print(f"  {lab}: " + "; ".join("{} run {:+.4f} ({:.4f})".format(r, *mse(EL[r][col] - el_o[r][col]))
                                           for r in REWARDS))
        print("\nEL repeatability on one machine: EL (loss run) minus EL (util run), paired")
        for col, lab in RETURNS + [("sat", "satisfaction")]:
            print(f"  {lab}: " + "; ".join("-{} {:+.4f} ({:.4f})".format(n, *mse(x["loss"][col] - x["util"][col]))
                                           for n, x in ((sfx, EL), (o, el_o))))

    if args.compare:
        compare_sets(args, E, EL, trained)


if __name__ == "__main__":
    main()
