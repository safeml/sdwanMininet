#!/usr/bin/env python3
"""Symbolic extraction from a trained single-layer KAN actor.

The actor is  a = clamp( sum_p phi_p(x_p) + bias, -1, 1 )  with one learned univariate
function phi_p per input.  For every input we
  1. rank its importance (std of phi_p on the observed states),
  2. prune the unimportant ones (folded into the constant),
  3. fit the simplest closed form from a small library that reaches R^2 >= --r2,
and finally check how close the symbolic policy is to the real actor on the observed states.

  python3 symbolic.py runs/kan-util/agent.pt --obs 'runs/eval/kan-util_*.csv' --name kan-util
"""
import argparse
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from agents import Agent

NAMES = ["lam", "dlam", "lam_m", "d10_m", "l10_m", "u_m", "lam_i", "d10_i", "l10_i", "u_i"]  # d10/l10: 10 x delay / loss
# nominal ranges, used only if no observation file is given
NOMINAL = [(0, 1.2), (-0.3, 0.3), (0, 3), (0.05, 1), (0, 2), (0, 1.3), (0, 3), (0.05, 1), (0, 2), (0, 1.3)]


# ---------------------------------------------------------------- function library
def library(x, anchor=None):
    """Yield (complexity, label, design matrix columns, formatter(coefs) -> string).
    `anchor` is the fit grid; the tanh centres are taken from it, so the same entries can be
    re-evaluated on other points x."""
    anchor = x if anchor is None else anchor
    one = np.ones_like(x)
    yield 0, "const", [one], lambda c: f"{c[0]:.3g}"
    yield 1, "linear", [x, one], lambda c: f"{c[0]:.3g}*x {c[1]:+.3g}"
    yield 2, "poly2", [x ** 2, x, one], lambda c: f"{c[0]:.3g}*x^2 {c[1]:+.3g}*x {c[2]:+.3g}"
    for k in (-4, -2, -1, 1, 2, 4):
        yield 2, f"exp({k}x)", [np.exp(k * x), one], \
            (lambda k: lambda c: f"{c[0]:.3g}*exp({k}*x) {c[1]:+.3g}")(k)
    for k in (2, 4, 8, 16):
        for q in np.percentile(anchor, np.arange(10, 100, 10)):
            yield 3, f"tanh({k}(x-{q:.2f}))", [np.tanh(k * (x - q)), one], \
                (lambda k, q: lambda c: f"{c[0]:.3g}*tanh({k}*(x-{q:.3g})) {c[1]:+.3g}")(k, q)
    for k in (1, 2, 3, 5):
        yield 3, f"sin({k}x)", [np.sin(k * x), np.cos(k * x), one], \
            (lambda k: lambda c: f"{c[0]:.3g}*sin({k}*x) {c[1]:+.3g}*cos({k}*x) {c[2]:+.3g}")(k)
    yield 3, "poly3", [x ** 3, x ** 2, x, one], \
        lambda c: f"{c[0]:.3g}*x^3 {c[1]:+.3g}*x^2 {c[2]:+.3g}*x {c[3]:+.3g}"


def fit_edge(x, y, r2_min):
    best = None
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    for cx, label, cols, fmt in library(x):
        A = np.stack(cols, 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        r2 = 1 - np.sum((y - pred) ** 2) / ss_tot
        cand = (cx, -r2, label, coef, fmt, pred, r2)
        ok = r2 >= r2_min
        key = (0 if ok else 1, cx if ok else 0, -r2)       # simplest acceptable, else best fit
        if best is None or key < best[0]:
            best = (key, cand)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--obs", default=None, help="glob of evaluate.py CSVs (columns o0..o9) for ranges / importance")
    ap.add_argument("--name", default=None)
    ap.add_argument("--r2", type=float, default=0.98)
    ap.add_argument("--prune", type=float, default=0.03, help="drop inputs with importance share below this")
    ap.add_argument("--outdir", default="plots")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    assert ck["args"]["agent"] == "kan", "only KAN agents can be extracted"
    agent = Agent(10, 1, "kan", grid_size=ck["args"].get("grid_size", 8))
    agent.load_state_dict(ck["state_dict"])
    layer = agent.actor
    name = args.name or os.path.basename(os.path.dirname(args.ckpt))

    if args.obs:
        rows = [r for f in sorted(glob.glob(args.obs)) for r in csv.DictReader(open(f))]
        X = np.array([[float(r[f"o{k}"]) for k in range(10)] for r in rows], np.float32)
    else:
        rng = np.random.default_rng(0)
        X = np.stack([rng.uniform(lo, hi, 5000) for lo, hi in NOMINAL], 1).astype(np.float32)
    print(f"{name}: {len(X)} observation samples")

    Xt = torch.tensor(X)
    with torch.no_grad():
        true_a = agent.mean(Xt).numpy()[:, 0]
        # phi_p on the data: activations() takes a shared x, so evaluate input by input
        phi_data = np.zeros_like(X)
        for p in range(10):
            xs = Xt[:, p]
            full = layer.activations(xs)                  # (N, in, out) with every input set to xs
            phi_data[:, p] = full[:, p, 0].numpy()
    imp = phi_data.std(0)
    share = imp / imp.sum()

    bias = float(layer.bias[0].detach())
    lines = [f"KAN actor {args.ckpt}   (bias {bias:+.4f}, {len(X)} states)", "",
             "input        importance   term"]
    const, terms, fits = bias, [], {}
    for p in np.argsort(-share):
        lo, hi = np.percentile(X[:, p], [1, 99])
        if hi - lo < 1e-6:
            hi = lo + 1e-3
        xs = np.linspace(lo, hi, 300)
        with torch.no_grad():
            ys = layer.activations(torch.tensor(xs, dtype=torch.float32))[:, p, 0].numpy()
        if share[p] < args.prune:
            const += float(phi_data[:, p].mean())
            lines.append(f"{NAMES[p]:10s}   {100 * share[p]:5.1f}%      pruned (mean {phi_data[:, p].mean():+.3f} -> constant)")
            continue
        cx, _, label, coef, fmt, pred, r2 = fit_edge(xs, ys, args.r2)
        # separate the intercept (last coefficient of every library entry) into the global constant
        const += float(coef[-1])
        terms.append((p, label, coef, fmt, r2, xs, ys, pred))
        lines.append(f"{NAMES[p]:10s}   {100 * share[p]:5.1f}%      {label:18s} R2={r2:.3f}   range [{lo:.2f}, {hi:.2f}]")
        fits[p] = (coef, fmt)

    # assemble final formula, intercepts of each fit are collected in `const`
    parts = []
    for p, label, coef, fmt, r2, *_ in terms:
        c = np.array(coef, float)
        c[-1] = 0.0
        s = re.sub(r"\bx\b", NAMES[p], fmt(c))
        s = re.sub(r" \+0$", "", s)
        parts.append(f"({s})")
    formula = "a = clamp( " + " + ".join(parts) + f" {const:+.3f}, -1, 1 )"
    lines += ["", "symbolic policy:", "  " + formula.replace("+ -", "- ").replace("+0 ", "")]

    # fidelity of the symbolic policy on the observed states
    sym = np.full(len(X), const, float)
    for p, label, coef, fmt, r2, xs, ys, pred in terms:
        x = X[:, p].astype(float)
        for cx, lab, cols, f in library(x, xs):
            if lab == label:
                A = np.stack(cols, 1)
                break
        c = np.array(coef, float)
        c[-1] = 0.0
        sym += A @ c
    sym = np.clip(sym, -1, 1)
    r2 = 1 - np.sum((true_a - sym) ** 2) / (np.sum((true_a - true_a.mean()) ** 2) + 1e-12)
    lines += ["", f"fidelity on observed states: R2 = {r2:.3f}, mean |diff| = {np.abs(true_a - sym).mean():.4f}",
              f"true action mean {true_a.mean():+.3f} std {true_a.std():.3f}"]
    print("\n".join(lines))

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"symbolic_{name}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    n = max(len(terms), 1)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.2), squeeze=False)
    for ax, (p, label, coef, fmt, r2, xs, ys, pred) in zip(axs[0], terms):
        ax.plot(xs, ys, label="learned")
        ax.plot(xs, pred, "--", label=f"{label}  R2={r2:.2f}")
        ax.set_title(NAMES[p] + f"  ({100 * share[p]:.0f}%)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"symbolic_{name}.png"), dpi=130)


if __name__ == "__main__":
    main()
