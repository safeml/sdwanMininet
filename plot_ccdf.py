#!/usr/bin/env python3
"""CCDFs (P[X > x]) of per-step delay, loss and satisfaction from evaluate.py CSVs.

  python3 plot_ccdf.py --out ccdf.png EL='runs/eval/el_*.csv' KAN-PPO='runs/eval/kan-util_*.csv' ...
"""
import argparse
import csv
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = [("delay_m", "MPLS delay (ms)", 1e3), ("delay_i", "Internet delay (ms)", 1e3),
          ("loss", "packet loss ratio", 1.0), ("unsat", "unmet demand (1 - satisfaction)", 1.0)]


def load(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += list(csv.DictReader(open(f)))
    if not rows:
        raise SystemExit(f"no files match {pattern}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="+", help="LABEL=glob pattern of evaluation CSVs")
    ap.add_argument("--out", default="ccdf.png")
    ap.add_argument("--loss-col", default="loss",
                    help="loss column: loss (the agent's loss source), loss_flow or loss_link")
    args = ap.parse_args()
    panels = [(args.loss_col if k == "loss" else k, lab if k != "loss" or args.loss_col == "loss"
               else f"packet loss ratio ({args.loss_col})", sc) for k, lab, sc in PANELS]

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for s in args.series:
        label, pat = s.split("=", 1)
        rows = load(pat)
        for ax, (key, xlabel, scale) in zip(axs, panels):
            x = np.sort(np.array([1 - float(r["satisfaction"]) if key == "unsat" else float(r[key])
                                  for r in rows]) * scale)
            ccdf = 1.0 - np.arange(1, len(x) + 1) / len(x)
            ax.step(x, np.maximum(ccdf, 0.5 / len(x)), where="post", label=f"{label} (n={len(rows)})")
            ax.set_xlabel(xlabel)
    for ax in axs:
        ax.set_yscale("log")
        ax.set_ylim(top=1.05)
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("CCDF  P[X > x]")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("saved", args.out)


if __name__ == "__main__":
    main()
