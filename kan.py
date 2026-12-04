# Copyright (c) 2026 the partners of the ANR SAFE project
# SPDX-License-Identifier: CECILL-B
"""Minimal Kolmogorov-Arnold layer (B-spline + SiLU base function per edge).

Each edge (input p -> output q) carries a learnable univariate function
    phi_qp(x) = w_base[q,p] * silu(x) + sum_j w_spline[q,p,j] * B_j(x)
and an output is  y_q = sum_p phi_qp(x_p) + bias_q.
With a single layer, y is a sum of univariate functions of each input, which is
what makes the actor readable / symbolically fit-able (see `activations`).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLayer(nn.Module):
    def __init__(self, in_features, out_features, grid_size=8, spline_order=3,
                 grid_range=(-1.0, 2.0), init_scale=0.01):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.grid_size, self.spline_order = grid_size, spline_order
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]
        self.register_buffer("grid", grid.expand(in_features, -1).contiguous())
        n_basis = grid_size + spline_order
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features).uniform_(-init_scale, init_scale))
        self.spline_weight = nn.Parameter(torch.randn(out_features, in_features, n_basis) * init_scale)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def b_splines(self, x):
        """x: (B, in) -> (B, in, grid_size + spline_order)."""
        g = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = ((x - g[:, : -(k + 1)]) / (g[:, k:-1] - g[:, : -(k + 1)]) * bases[:, :, :-1]
                     + (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * bases[:, :, 1:])
        return bases

    def forward(self, x):
        base = F.linear(F.silu(x), self.base_weight)
        spline = F.linear(self.b_splines(x).flatten(1), self.spline_weight.flatten(1))
        return base + spline + self.bias

    @torch.no_grad()
    def activations(self, xs):
        """Learned univariate functions phi_qp evaluated on xs (N,) -> (N, in, out)."""
        x = xs.reshape(-1, 1).expand(-1, self.in_features)
        base = F.silu(x).unsqueeze(-1) * self.base_weight.t()            # (N, in, out)
        spline = torch.einsum("nib,oib->nio", self.b_splines(x), self.spline_weight)
        return base + spline
