#!/usr/bin/env python3
# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Training curves (return, satisfaction, link loss per episode vs global step) from train.py episodes.csv files.

  python3 plot_training.py --out plots/training-ppo-util-lab32.png s1=runs/ppo-util-s1-lab32/episodes.csv s101=runs/ppo-util-s101-lab32/episodes.csv s201=runs/ppo-util-s201-lab32/episodes.csv
  --reward loss adds, for runs that log gen_load and loss_link, the return recomputed with link loss (old measure).
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]        # fixed categorical order
WINDOW = 100                                                # episodes in the moving average (= 5k steps)


def load(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        raise SystemExit(f"{path} is empty")
    rows.sort(key=lambda r: int(r["global_step"]))
    col = lambda k: np.array([float(r[k]) for r in rows]) if k in rows[0] else None
    d = {"step": col("global_step"), "return": col("return"), "satisfaction": col("satisfaction"),
         "loss_link": col("loss_link") if "loss_link" in rows[0] else col("loss"), "gen_load": col("gen_load")}
    if d["gen_load"] is not None:   # -10 * S * sum of per-step link loss, S = beta / gen_load, 50 steps
        d["return_link"] = -10 * 0.2 / d["gen_load"] * 50 * d["loss_link"]
    return d


def smooth(y):   # moving average that skips NaN (episodes without a loss value)
    k, ok = np.ones(WINDOW), ~np.isnan(y)
    return np.convolve(np.where(ok, y, 0), k, mode="valid") / np.convolve(ok, k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="+", help="LABEL=path to episodes.csv")
    ap.add_argument("--reward", choices=["util", "loss"], default="util")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default="training.png")
    args = ap.parse_args()

    panels = [("return", "episode return"), ("satisfaction", "satisfaction"), ("loss_link", "link loss (old measure)")]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
    for i, s in enumerate(args.series):
        label, path = s.split("=", 1)
        d, c = load(path), COLORS[i % len(COLORS)]
        for ax, (key, ylabel) in zip(axs, panels):
            x, y = d["step"] / 1000, d[key]
            ax.scatter(x, y, s=3, color=c, alpha=0.15, linewidths=0, rasterized=True)
            ax.plot(x[WINDOW - 1:], smooth(y), color=c, lw=2, label=label)
            ax.set_ylabel(ylabel)
        if args.reward == "loss" and "return_link" in d:
            axs[0].plot(d["step"][WINDOW - 1:] / 1000, smooth(d["return_link"]), color=c, lw=2, ls="--",
                        label=f"{label}, return with link loss")
    for ax in axs:
        ax.set_xlabel("training step (k)")
        ax.grid(alpha=0.3)
        ax.set_xlim(0, 100)
    lo, hi = np.percentile(np.concatenate([l.get_ydata() for l in axs[0].lines]), [0, 100])
    axs[0].set_ylim(lo - 0.6 * (hi - lo), hi + 0.3 * (hi - lo))        # dots are noisy: zoom on the averages
    axs[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(args.title or f"training, {args.reward} reward (dots: episodes; lines: mean of {WINDOW} episodes)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("saved", args.out)


if __name__ == "__main__":
    main()
