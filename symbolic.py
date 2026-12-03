#!/usr/bin/env python3
# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Symbolic extraction from a trained single-layer KAN actor (pykan-style recipe).

The actor is  a = clamp( sum_p phi_p(x_p) + bias, -1, 1 )  with one learned univariate
function phi_p per input.  For every input we
  1. rank its importance (std of phi_p on the observed states) and prune the unimportant ones
     (folded into the constant),
  2. auto_symbolic: fit  phi_p(x) ~ c * f(a*(x - s)) + d  for every f in the library
     {x, x^2, x^3, sqrt, exp, log, abs, tanh} (grid search over a, s with closed-form c, d, then
     Adam refinement) and keep the best  R2 - w_simple * complexity,
  3. ex_round: round all numeric constants of the assembled formula to --digits digits,
  4. nsimplify: replace the floats by simple rationals (sympy.nsimplify, tolerance --tol).
Finally the fidelity of the raw, rounded and simplified policy to the real actor is reported on the
observed states.

  python3 symbolic.py runs/kan-util/agent.pt --obs 'runs/eval/kan-util_*.csv' --name kan-util
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
import torch

from agents import Agent

NAMES = ["lam", "dlam", "lam_m", "d10_m", "l10_m", "u_m", "lam_i", "d10_i", "l10_i", "u_i"]  # d10/l10: 10 x delay / loss
# nominal ranges, used only if no observation file is given
NOMINAL = [(0, 1.2), (-0.3, 0.3), (0, 3), (0.05, 1), (0, 2), (0, 1.3), (0, 3), (0.05, 1), (0, 2), (0, 1.3)]

# name: (numpy f, sympy f, complexity, domain check on the inner argument u)
LIB = {
    "x":    (lambda u: u,               lambda u: u,         1, lambda u: np.ones_like(u, bool)),
    "x^2":  (lambda u: u ** 2,          lambda u: u ** 2,    2, lambda u: np.ones_like(u, bool)),
    "x^3":  (lambda u: u ** 3,          lambda u: u ** 3,    2, lambda u: np.ones_like(u, bool)),
    "sqrt": (lambda u: np.sqrt(np.abs(u)), sp.sqrt,          2, lambda u: u >= 0),
    "exp":  (np.exp,                    sp.exp,              2, lambda u: np.abs(u) < 20),
    "log":  (lambda u: np.log(np.abs(u) + 1e-30), sp.log,    2, lambda u: u > 1e-3),
    "abs":  (np.abs,                    sp.Abs,              3, lambda u: np.ones_like(u, bool)),
    "tanh": (np.tanh,                   sp.tanh,             3, lambda u: np.ones_like(u, bool)),
}
TORCH = {"x": lambda u: u, "x^2": lambda u: u ** 2, "x^3": lambda u: u ** 3,
         "sqrt": lambda u: torch.sqrt(torch.abs(u) + 1e-12), "exp": torch.exp,
         "log": lambda u: torch.log(torch.abs(u) + 1e-12), "abs": torch.abs, "tanh": torch.tanh}
FIXED_A = {"x^2", "x^3", "abs"}      # inner scale is redundant with c: keep c*(x - s)^k + d


def _r2(y, pred):
    return 1 - np.sum((y - pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)


def fit_one(name, xs, ys, xv):
    """Fit ys ~ c*f(a*(xs - s)) + d.  xv: points where the function must stay in its domain.
    Returns (r2, (a, s, c, d)) or None."""
    f, _, _, dom = LIB[name]
    span = max(xs.max() - xs.min(), 1e-3)
    if name == "x":
        A = np.stack([xs, np.ones_like(xs)], 1)
        (c, d), *_ = np.linalg.lstsq(A, ys, rcond=None)
        return _r2(ys, A @ np.array([c, d])), (1.0, 0.0, float(c), float(d))
    a_grid = np.concatenate([-np.logspace(-1, 1.4, 25), np.logspace(-1, 1.4, 25)])
    if name in FIXED_A:
        a_grid = np.array([1.0])
    s_grid = np.linspace(xs.min() - span, xs.max() + span, 61)
    a, s = np.meshgrid(a_grid, s_grid, indexing="ij")
    a, s = a.ravel(), s.ravel()
    u = a[:, None] * (xs[None, :] - s[:, None])
    uv = a[:, None] * (xv[None, :] - s[:, None])
    ok = dom(uv).all(1) & dom(u).all(1)
    if not ok.any():
        return None
    a, s, u = a[ok], s[ok], u[ok]
    with np.errstate(all="ignore"):
        F = f(u)
    good = np.isfinite(F).all(1) & (F.std(1) > 1e-9)
    if not good.any():
        return None
    a, s, F = a[good], s[good], F[good]
    Fc = F - F.mean(1, keepdims=True)
    yc = ys - ys.mean()
    c = (Fc @ yc) / (Fc ** 2).sum(1)
    d = ys.mean() - c * F.mean(1)
    sse = ((yc[None, :] - c[:, None] * Fc) ** 2).sum(1)
    i = int(np.argmin(sse))
    p0 = np.array([a[i], s[i], c[i], d[i]])
    # Adam refinement of (a, s, c, d)
    t = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
    X, Y = torch.tensor(xs), torch.tensor(ys, dtype=torch.float64)
    opt = torch.optim.Adam([t], lr=0.02)
    for _ in range(400):
        opt.zero_grad()
        loss = ((t[2] * TORCH[name](t[0] * (X - t[1])) + t[3] - Y) ** 2).mean()
        loss.backward()
        if name in FIXED_A:
            t.grad[0] = 0.0
        opt.step()
    p1 = t.detach().numpy()
    if np.isfinite(p1).all() and np.all(dom(p1[0] * (xv - p1[1]))):
        pred1 = p1[2] * f(p1[0] * (xs - p1[1])) + p1[3]
        if _r2(ys, pred1) > _r2(ys, p0[2] * f(p0[0] * (xs - p0[1])) + p0[3]):
            p0 = p1
    pred = p0[2] * f(p0[0] * (xs - p0[1])) + p0[3]
    return _r2(ys, pred), tuple(float(v) for v in p0)


def auto_symbolic(xs, ys, xv, w_simple):
    """Best library entry by  R2 - w_simple * complexity  (like pykan's auto_symbolic)."""
    best = None
    for name in LIB:
        res = fit_one(name, xs, ys, xv)
        if res is None:
            continue
        r2, par = res
        score = r2 - w_simple * LIB[name][2]
        if best is None or score > best[0]:
            best = (score, name, r2, par)
    return best[1], best[2], best[3]


def ex_round(expr, n):
    """Round every float in a sympy expression to n digits (as pykan's ex_round)."""
    return expr.xreplace({a: sp.Float(round(float(a), n), 15) for a in expr.atoms(sp.Float)})


def eval_expr(expr, syms, X):
    f = sp.lambdify(syms, expr, "numpy")
    with np.errstate(all="ignore"):
        out = f(*[X[:, k].astype(float) for k in range(X.shape[1])])
    return np.clip(np.nan_to_num(np.asarray(out, float) * np.ones(len(X)), nan=0.0), -1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--obs", default=None, help="glob of evaluate.py CSVs (columns o0..o9) for ranges / importance")
    ap.add_argument("--name", default=None)
    ap.add_argument("--prune", type=float, default=0.03, help="drop inputs with importance share below this")
    ap.add_argument("--w-simple", type=float, default=0.02, help="R2 one unit of complexity is worth")
    ap.add_argument("--digits", type=int, default=2, help="ex_round digits")
    ap.add_argument("--tol", type=float, default=0.01, help="nsimplify tolerance")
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
        phi_data = np.zeros_like(X)
        for p in range(10):
            phi_data[:, p] = layer.activations(Xt[:, p])[:, p, 0].numpy()
    share = phi_data.std(0) / phi_data.std(0).sum()

    syms = sp.symbols(NAMES)
    bias = float(layer.bias[0].detach())
    lines = [f"KAN actor {args.ckpt}   (bias {bias:+.4f}, {len(X)} states)", "",
             "input        importance   term"]
    const, expr, terms = bias, 0, []
    for p in np.argsort(-share):
        lo, hi = np.percentile(X[:, p], [1, 99])
        if hi - lo < 1e-6:
            hi = lo + 1e-3
        xs = np.percentile(X[:, p], np.linspace(1, 99, 300)).astype(float)   # data-weighted fit points
        xs = xs + np.linspace(0, 1e-6, 300)                                    # keep the points distinct
        if xs.max() - xs.min() < 1e-3:
            xs = np.linspace(lo, lo + 1e-3, 300)
        xv = np.unique(np.concatenate([xs, np.linspace(X[:, p].min(), X[:, p].max(), 200)])).astype(float)
        with torch.no_grad():
            ys = layer.activations(torch.tensor(xs, dtype=torch.float32))[:, p, 0].numpy().astype(float)
        if share[p] < args.prune:
            const += float(phi_data[:, p].mean())
            lines.append(f"{NAMES[p]:6s}   {100 * share[p]:5.1f}%      pruned (mean {phi_data[:, p].mean():+.3f} -> constant)")
            continue
        fn, r2, (a, s, c, d) = auto_symbolic(xs, ys, xv, args.w_simple)
        const += d
        if fn in FIXED_A or fn == "x":
            a = 1
        s = 0.0 if abs(s) < 1e-9 else s
        expr += c * LIB[fn][1](a * (syms[p] - s))
        terms.append((p, fn, r2, (a, s, c, d), xs, ys))
        lines.append(f"{NAMES[p]:6s}   {100 * share[p]:5.1f}%      {fn:5s} R2={r2:.3f}   c={c:+.3g} a={a:+.3g} s={s:+.3g}"
                     f"   range [{lo:.2f}, {hi:.2f}]")
    expr = expr + const

    raw = sp.sympify(expr)
    rounded = ex_round(raw, args.digits)
    simple = sp.nsimplify(rounded, tolerance=args.tol, rational=True)

    lines.append("")
    for label, e in (("auto_symbolic", raw), (f"ex_round({args.digits})", rounded), (f"nsimplify(tol={args.tol:g})", simple)):
        a_sym = eval_expr(e, syms, X)
        r2 = _r2(true_a, a_sym)
        lines += [f"[{label}]  fidelity R2 = {r2:.3f}, mean |diff| = {np.abs(true_a - a_sym).mean():.4f}",
                  f"  a = clamp( {e}, -1, 1 )", ""]
    lines.append(f"true action mean {true_a.mean():+.3f} std {true_a.std():.3f}")
    print("\n".join(lines))

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f"symbolic_{name}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    n = max(len(terms), 1)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.2), squeeze=False)
    for ax, (p, fn, r2, (a, s, c, d), xs, ys) in zip(axs[0], terms):
        ax.plot(xs, ys, label="learned")
        ax.plot(xs, c * LIB[fn][0](a * (xs - s)) + d, "--", label=f"{fn}  R2={r2:.2f}")
        ax.set_title(NAMES[p] + f"  ({100 * share[p]:.0f}%)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, f"symbolic_{name}.png"), dpi=130)


if __name__ == "__main__":
    main()
