#!/usr/bin/env python
"""Reproduce publication-grade Figs. 1-3 of Wang, JNNFM 310 (2022) 104937.

    python scripts/reproduce_paper_figures.py [--outdir figures] [--dpi 240]

Fig. 1  viscosity and shear stress vs shear rate (with regime guides & Eq. 4 construction)
Fig. 2  (a) u_avg vs G (with Newtonian reference & accuracy inset),
        (b) u_max/u_avg vs G  -- lines: Eqs. (23),(31); points: quadrature Eqs. (17),(26)
Fig. 3  G = 0.6 MPa/m, R = 1 cm: (a) the terms of Eq. (22) vs s with visual s -> (r, u) callout,
        (b) analytical vs numerical velocity distribution + equal-Q Newtonian comparison
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
for _p in (_SCRIPT_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _style import (  # noqa: E402
    AMBER, BLUE, CRIMSON, INK, SLATE, TEAL, TINT_BLUE, TINT_NEUTRAL,
    add_panel_badge, add_slope_triangle, apply_journal_style, clean_axes,
)
from cy_pipeflow import (  # noqa: E402
    EXAMPLE_FLUID, flow_rate_curve, r_tilde, reduced_parameters,
    u_tilde, velocity_profile, w,
)
from cy_pipeflow.numerical import (  # noqa: E402
    u_avg_tilde_numerical, u_max_tilde_numerical, u_tilde_numerical,
)


def make_fig1(fluid, R, G_ref, fname, dpi):
    gamma = np.logspace(-2.5, 3.6, 500)
    eta = fluid.viscosity(gamma)
    tau = eta * gamma

    rp = reduced_parameters(G_ref, R, fluid)
    gw, ew = rp.gamma_wall, rp.eta_wall
    tw = 0.5 * G_ref * R
    g_knee = 1.0 / fluid.lam

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3))

    # --- Panel (a): Viscosity curve ---
    ax1.axvspan(gamma[0], g_knee, color=TINT_NEUTRAL, zorder=0)
    ax1.loglog(gamma, eta, color=INK, lw=2.3, zorder=3, label=r"Carreau–Yasuda, Eq. (1)")
    ax1.axhline(fluid.eta0, color=SLATE, ls="--", lw=1.0, zorder=2)
    ax1.axvline(g_knee, color=SLATE, ls=":", lw=1.1, zorder=2)
    ax1.scatter([gw], [ew], color=CRIMSON, s=48, zorder=5, edgecolor="white", linewidth=0.9)

    ax1.text(gamma[0] * 1.4, fluid.eta0 * 1.13,
             rf"$\eta_0 = {fluid.eta0:g}\ \mathrm{{Pa\cdot s}}$",
             fontsize=8.6, color=SLATE)
    ax1.text(g_knee * 1.18, 2.2, rf"$\dot\gamma = 1/\lambda = {g_knee:.3g}\ \mathrm{{s}}^{{-1}}$",
             fontsize=8.4, color=SLATE, rotation=90, va="bottom")
    ax1.text(gamma[0] * 1.6, 1.8, "zero-shear\nplateau", fontsize=8.3, color=SLATE, ha="left")
    ax1.text(45, 220, "power-law\nregime", fontsize=8.3, color=SLATE, ha="center")

    # Slope triangle on power-law segment (well clear of 1/lambda line)
    x0 = 28.0
    add_slope_triangle(ax1, x0, float(fluid.viscosity(x0)) * 2.1, 220.0,
                       fluid.n - 1.0, rf"slope $n-1 = {fluid.n - 1:g}$",
                       above=True, color=TEAL)

    ax1.annotate(
        rf"Fig. 3 wall state" "\n" rf"$\dot\gamma_{{\rm wall}} = {gw:.1f}\ \mathrm{{s}}^{{-1}}$",
        xy=(gw, ew), xytext=(14.0, 2.2),
        fontsize=8.4, color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0, connectionstyle="arc3,rad=0.16"),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CRIMSON, lw=0.7, alpha=0.94),
    )
    ax1.set_xlim(gamma[0], gamma[-1])
    ax1.set_ylim(1.0, 2.6e3)
    ax1.set_xlabel(r"Shear rate, $\dot\gamma\ [\mathrm{s}^{-1}]$")
    ax1.set_ylabel(r"Shear viscosity, $\eta(\dot\gamma)\ [\mathrm{Pa\cdot s}]$")
    clean_axes(ax1, grid=True, minor_grid=True)
    add_panel_badge(ax1, "(a)")

    # --- Panel (b): Shear stress & graphical solution of Eq. (4) ---
    ax2.axvspan(gamma[0], g_knee, color=TINT_NEUTRAL, zorder=0)
    ax2.loglog(gamma, tau, color=INK, lw=2.3, zorder=3)
    ax2.axvline(g_knee, color=SLATE, ls=":", lw=1.1, zorder=2)

    # Eq. (4) graphical lookup: tau_wall -> gamma_wall
    ax2.plot([gamma[0], gw], [tw, tw], color=CRIMSON, ls="--", lw=1.2, zorder=4)
    ax2.plot([gw, gw], [1.0, tw], color=CRIMSON, ls="--", lw=1.2, zorder=4)
    ax2.scatter([gw], [tw], color=CRIMSON, s=48, zorder=5, edgecolor="white", linewidth=0.9)

    ax2.annotate(
        rf"$\tau_{{\rm wall}} = \frac{{1}}{{2}}GR = {tw:.0f}\ \mathrm{{Pa}}$" "\n"
        rf"$\Rightarrow\ \dot\gamma_{{\rm wall}} = {gw:.1f}\ \mathrm{{s}}^{{-1}}$",
        xy=(gw, tw), xytext=(0.012, 3.6e3),
        fontsize=8.5, color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=CRIMSON, lw=0.7, alpha=0.95),
    )

    # Slope triangles: Newtonian (slope 1) and power-law (slope n, clear of red line)
    x_newt = 0.015
    add_slope_triangle(ax2, x_newt, float(fluid.shear_stress(x_newt)) * 0.45, 0.09,
                       1.0, "slope 1", above=True, color=BLUE)
    x_pl0, x_pl1 = 4.0, 55.0
    y_pl0 = float(fluid.shear_stress(x_pl0)) * 0.30
    y_pl1 = y_pl0 * (x_pl1 / x_pl0) ** fluid.n
    ax2.plot([x_pl0, x_pl1, x_pl1, x_pl0], [y_pl0, y_pl0, y_pl1, y_pl0], color=TEAL, lw=1.0, zorder=4)
    ax2.text(np.sqrt(x_pl0 * x_pl1), y_pl0 * 0.72, rf"slope $n = {fluid.n:g}$",
             color=TEAL, fontsize=8.4, ha="center", va="top")

    ax2.set_xlim(gamma[0], gamma[-1])
    ax2.set_ylim(2.0, 1.2e4)
    ax2.set_xlabel(r"Shear rate, $\dot\gamma\ [\mathrm{s}^{-1}]$")
    ax2.set_ylabel(r"Shear stress, $\tau = \eta(\dot\gamma)\,\dot\gamma\ [\mathrm{Pa}]$")
    clean_axes(ax2, grid=True, minor_grid=True)
    add_panel_badge(ax2, "(b)")

    fig.suptitle(
        rf"Fig. 1 — Carreau–Yasuda Rheology and Wall-Shear-Rate Construction (Eq. 4)"
        "\n"
        rf"$\eta_0 = {fluid.eta0:g}\ \mathrm{{Pa\cdot s}},\ \eta_\infty = {fluid.eta_inf:g},\ "
        rf"\lambda = {fluid.lam:g}\ \mathrm{{s}},\ a = {fluid.a:g},\ n = {fluid.n:g}$",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def make_fig2(R, fluid, fname, dpi):
    G_line = np.linspace(0.005e6, 1.0e6, 220)
    G_pts = np.linspace(0.05e6, 1.0e6, 20)

    line = flow_rate_curve(G_line, R, fluid)
    pts_an = flow_rate_curve(G_pts, R, fluid)

    ua_pts, um_pts = [], []
    for G in G_pts:
        rp = reduced_parameters(G, R, fluid)
        scale = R * rp.gamma_wall
        ua_pts.append(scale * u_avg_tilde_numerical(rp, fluid))
        um_pts.append(scale * u_max_tilde_numerical(rp, fluid))
    ua_pts, um_pts = np.array(ua_pts), np.array(um_pts)

    # Newtonian reference u_avg = G R^2 / (8 eta0)
    u_avg_newt = G_line * R**2 / (8.0 * fluid.eta0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))

    # --- Panel (a): Average velocity ---
    ax1.semilogy(G_line / 1e6, u_avg_newt, color=SLATE, ls="--", lw=1.3,
                 label=r"Newtonian ($\eta = \eta_0$)", zorder=2)
    ax1.semilogy(G_line / 1e6, line["u_avg"], color=CRIMSON, lw=2.4,
                 label="Analytical, Eq. (31)", zorder=3)
    ax1.semilogy(G_pts / 1e6, ua_pts, "o", mfc="white", mec=BLUE, mew=1.5, ms=5.5,
                 label="Quadrature, Eq. (26)", zorder=4)

    # Highlight shear-thinning enhancement at G = 1 MPa/m (in clean open whitespace)
    enh = line["u_avg"][-1] / u_avg_newt[-1]
    ax1.annotate(
        rf"${enh:.0f}\times$ faster" "\nthan Newtonian",
        xy=(0.985, line["u_avg"][-1] * 0.85), xytext=(0.66, 0.042),
        fontsize=8.3, color=INK, ha="center",
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0, ls="--", connectionstyle="arc3,rad=0.18"),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", lw=0.75, alpha=0.95),
    )
    ax1.set_xlim(0, 1.04)
    ax1.set_ylim(2e-5, 18.0)
    ax1.set_xlabel(r"Pressure gradient, $G\ [\mathrm{MPa/m}]$")
    ax1.set_ylabel(r"Average velocity, $u_{\mathrm{avg}}\ [\mathrm{m/s}]$")
    ax1.legend(loc="upper left")
    clean_axes(ax1, grid=True, minor_grid=True)
    add_panel_badge(ax1, "(a)")

    # --- Panel (b): Velocity ratio u_max / u_avg ---
    pl = fluid.power_law_ratio
    ax2.axhline(2.0, color=SLATE, ls=":", lw=1.1, zorder=1)
    ax2.axhline(pl, color=TEAL, ls=":", lw=1.1, zorder=1)
    ax2.plot(G_line / 1e6, line["ratio"], color=BLUE, lw=2.4, label="Analytical, Eqs. (23)/(31)", zorder=3)
    ax2.plot(G_pts / 1e6, um_pts / ua_pts, "o", mfc="white", mec=CRIMSON, mew=1.5, ms=5.5,
             label="Quadrature, Eqs. (17)/(26)", zorder=4)

    # Mark Fig. 3 operating point (in open space left of inset)
    ax2.axvline(0.6, color=AMBER, ls="--", lw=1.0, alpha=0.8, zorder=2)
    ax2.text(0.575, 1.80, "Fig. 3\n(0.6 MPa/m)", fontsize=8.1, color=AMBER, ha="right", va="center")

    ax2.text(0.99, 1.985, "Newtonian limit = 2", fontsize=8.3, color=SLATE, ha="right", va="top")
    ax2.text(0.99, pl - 0.018, rf"Power-law limit $(3n+1)/(n+1) = {pl:.3f}$",
             fontsize=8.3, color=TEAL, ha="right", va="top")

    ax2.set_xlim(0, 1.04)
    ax2.set_ylim(1.22, 2.04)
    ax2.set_xlabel(r"Pressure gradient, $G\ [\mathrm{MPa/m}]$")
    ax2.set_ylabel(r"Velocity ratio, $u_{\max} / u_{\mathrm{avg}}$")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90))
    clean_axes(ax2, grid=True)
    add_panel_badge(ax2, "(b)")

    # Compact agreement inset in clean open region of Panel (b)
    rel_err = np.maximum(np.abs(um_pts / ua_pts - pts_an["ratio"]) / pts_an["ratio"], 1e-16)
    ax_ins = ax2.inset_axes([0.66, 0.35, 0.31, 0.24])
    ax_ins.semilogy(G_pts / 1e6, rel_err, "o-", color=INK, ms=2.6, lw=0.9)
    ax_ins.set_ylim(1e-16, 1e-12)
    ax_ins.set_yticks([1e-16, 1e-14, 1e-12])
    ax_ins.set_xticks([0.0, 0.5, 1.0])
    ax_ins.set_title("Rel. diff. (an. vs num.)", fontsize=7.3, pad=2)
    ax_ins.tick_params(labelsize=6.9)
    clean_axes(ax_ins, grid=True)

    fig.suptitle(
        rf"Fig. 2 — Analytical vs. Numerical Flow Rate and Profile Shape ($R = {R*100:g}\ \mathrm{{cm}}$)",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return line["ratio"][0], line["ratio"][-1], float(np.max(np.abs(um_pts / ua_pts - pts_an["ratio"])))


def make_fig3(G, R, fluid, fname, dpi):
    rp = reduced_parameters(G, R, fluid)
    prof = velocity_profile(G, R, fluid, n_points=450)
    s = prof.s
    rt = prof.r_tilde
    ws = w(s, rp, fluid)
    one_minus_srt = 1.0 - s * rt
    ut_an = prof.u_tilde
    ut_num = u_tilde_numerical(s, rp, fluid)

    # Highlight an illustrative parameter value s_ex = 0.30
    s_ex = 0.30
    rt_ex = float(r_tilde(s_ex, rp, fluid))
    w_ex = float(w(s_ex, rp, fluid))
    top_ex = 1.0 - s_ex * rt_ex
    u_ex = top_ex - w_ex

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))

    # --- Panel (a): Parametric Eq. (22) construction ---
    ax1.fill_between(s, ws, one_minus_srt, color=TINT_BLUE, alpha=0.85, zorder=1,
                     label=r"Gap $\tilde u(s) = 1 - s\tilde r(s) - w(s)$")
    ax1.plot(s, one_minus_srt, color=INK, lw=2.1, label=r"$1 - s\,\tilde r(s)$", zorder=3)
    ax1.plot(s, ws, color=BLUE, lw=2.1, label=r"$w(s)$, Eq. (18)", zorder=3)
    ax1.plot(s, rt, color=CRIMSON, lw=2.1, label=r"$\tilde r(s) = s\,\tilde\eta(s)$", zorder=3)

    # Visual link at s_ex
    ax1.axvline(s_ex, color=AMBER, ls=":", lw=1.0, zorder=2)
    ax1.annotate("", xy=(s_ex, top_ex), xytext=(s_ex, w_ex),
                 arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.6), zorder=5)
    ax1.scatter([s_ex], [rt_ex], color=CRIMSON, s=44, edgecolor="white", lw=0.9, zorder=5)
    ax1.annotate(
        rf"At $s = {s_ex:.2f}$:" "\n"
        rf"$\tilde r = {rt_ex:.3f},\ \tilde u = {u_ex:.3f}$",
        xy=(s_ex, 0.5 * (top_ex + w_ex)), xytext=(0.48, 0.72),
        fontsize=8.3, color=INK,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=AMBER, lw=0.8),
    )
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.03)
    ax1.set_xlabel(r"Reduced shear rate, $s = \dot\gamma / \dot\gamma_{\rm wall}$")
    ax1.set_ylabel("Dimensionless functions")
    ax1.legend(loc="lower left", fontsize=8.3)
    clean_axes(ax1, grid=True)
    add_panel_badge(ax1, "(a)")

    # --- Panel (b): Resulting velocity distribution ---
    # Equal-Q Newtonian parabola in reduced coordinates: u_newt_t = 2 * u_avg_t * (1 - r_t^2)
    r_grid = np.linspace(0.0, 1.0, 200)
    u_newt_t = 2.0 * prof.result.u_avg_tilde * (1.0 - r_grid**2)
    ax2.plot(r_grid, u_newt_t, color=SLATE, ls=":", lw=1.4,
             label="Newtonian (same $Q$)", zorder=2)
    ax2.plot(rt, ut_an, color=CRIMSON, lw=2.5, label="Analytical, Eq. (22)", zorder=3)
    ax2.plot(rt, ut_num, color=BLUE, ls="--", lw=1.5, label="Numerical, Eq. (17)", zorder=4)

    ax2.scatter([rt_ex], [u_ex], color=AMBER, s=55, edgecolor="white", lw=1.0, zorder=5)
    ax2.annotate(
        rf"$s = {s_ex:.2f} \mapsto (\tilde r, \tilde u) = ({rt_ex:.3f}, {u_ex:.3f})$",
        xy=(rt_ex, u_ex), xytext=(0.14, 0.075),
        fontsize=8.3, color=INK,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=AMBER, lw=0.8),
    )
    ax2.annotate(
        rf"$\tilde u_{{\max}} = {ut_an[0]:.4f}$",
        xy=(0.0, ut_an[0]), xytext=(0.12, 0.193),
        fontsize=8.4, color=CRIMSON,
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.9),
    )

    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 0.27)
    ax2.set_xlabel(r"Reduced radial coordinate, $\tilde r = r / R$")
    ax2.set_ylabel(r"Reduced axial velocity, $\tilde u = u / (R\,\dot\gamma_{\rm wall})$")
    ax2.legend(loc="upper right", fontsize=8.3)
    clean_axes(ax2, grid=True)
    add_panel_badge(ax2, "(b)")

    fig.suptitle(
        rf"Fig. 3 — Parametric Velocity Solution ($G = {G/1e6:.1f}\ \mathrm{{MPa/m}},\ "
        rf"R = {R*100:.0f}\ \mathrm{{cm}},\ \dot\gamma_{{\rm wall}} = {rp.gamma_wall:.1f}\ \mathrm{{s}}^{{-1}}$)",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return rp.gamma_wall, float(ut_an[0]), float(np.max(np.abs(ut_an - ut_num)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default="figures")
    p.add_argument("--dpi", type=int, default=240)
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    apply_journal_style()

    fluid, R = EXAMPLE_FLUID, 0.01
    make_fig1(fluid, R, 0.6e6, os.path.join(args.outdir, "fig1.png"), args.dpi)
    lo, hi, dev2 = make_fig2(R, fluid, os.path.join(args.outdir, "fig2.png"), args.dpi)
    gw, umt, dev3 = make_fig3(0.6e6, R, fluid, os.path.join(args.outdir, "fig3.png"), args.dpi)

    print(f"Figures written to {args.outdir}/: fig1.png fig2.png fig3.png\n")
    print(f"u_max/u_avg at G = 0.005 MPa/m : {lo:.4f}   (Newtonian limit 2)")
    print(f"u_max/u_avg at G = 1.0   MPa/m : {hi:.4f}   (power-law limit {fluid.power_law_ratio:.4f})")
    print(f"max |analytical - numerical| in Fig. 2(b) : {dev2:.1e}")
    print(f"\nFig. 3: wall shear rate = {gw:.2f} 1/s, reduced u_max = {umt:.6f}")
    print(f"max |analytical - numerical| in Fig. 3(b) : {dev3:.1e}")


if __name__ == "__main__":
    main()
