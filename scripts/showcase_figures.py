#!/usr/bin/env python
"""Generate publication-grade showcase figures illustrating Carreau-Yasuda pipe flow.

    python scripts/showcase_figures.py [--outdir figures] [--dpi 240]

Produces four multi-panel visualisations beyond Figs. 1-3 of Wang (JNNFM 2022):
  1. showcase_profile_evolution.png  -- parabolic-to-plug evolution + split-disk 2-D cross sections
  2. showcase_parameter_study.png    -- systematic effects of n, a, and eta_inf / eta0
  3. showcase_universal_map.png      -- (lam_tilde, n) regime map, flow enhancement,
                                        and Weissenberg-Rabinowitsch correction
  4. showcase_3d_comparison.png      -- equal-Q 3-D velocity domes coloured by local viscosity
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, gridspec
from matplotlib.cm import ScalarMappable

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
for _p in (_SCRIPT_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _style import (  # noqa: E402
    AMBER, BLUE, CMAP_CREST, CMAP_FLARE_R, CRIMSON, INK, PURPLE, SLATE, TEAL,
    add_panel_badge, apply_journal_style, clean_axes, style_3d_panes,
)
from cy_pipeflow import (  # noqa: E402
    CarreauYasuda, EXAMPLE_FLUID, ReducedParameters, flow_rate_curve,
    pressure_gradient_from_flow_rate, reduced_parameters, solve_pipe_flow,
    u_avg_tilde, u_max_tilde, velocity_profile,
)


# ----------------------------------------------------------------------
# 1. Parabolic-to-plug evolution + 2-D split-disk pipe cross sections
# ----------------------------------------------------------------------

def make_profile_evolution(fname: str, dpi: int) -> None:
    fluid, R = EXAMPLE_FLUID, 0.01
    G_list = [0.005e6, 0.05e6, 0.12e6, 0.20e6, 0.28e6, 0.40e6, 0.60e6, 1.0e6, 2.0e6]

    fig = plt.figure(figsize=(11.2, 7.7))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.15, 1.05], hspace=0.40, wspace=0.22)

    # --- Top panel (a): normalized velocity family across diameter ---
    ax_top = fig.add_subplot(gs[0, :])
    norm_G = colors.LogNorm(vmin=G_list[0] / 1e6, vmax=G_list[-1] / 1e6)
    cmap_G = CMAP_CREST

    r_sym = np.linspace(-1.0, 1.0, 500)
    # Newtonian parabola and power-law asymptote
    ax_top.plot(r_sym, 1.0 - r_sym**2, color=SLATE, ls="--", lw=1.4, zorder=2,
                label=r"Newtonian limit: $1 - (r/R)^2$")
    ax_top.plot(r_sym, 1.0 - np.abs(r_sym) ** ((fluid.n + 1.0) / fluid.n),
                color=INK, ls=":", lw=1.5, zorder=2,
                label=rf"Power-law limit ($n={fluid.n:g}$): $1 - |r/R|^{{(n+1)/n}}$")

    for G in G_list:
        prof = velocity_profile(G, R, fluid, n_points=350)
        rt = prof.r_tilde
        un = prof.u / prof.result.u_max
        r_full = np.r_[-rt[::-1], rt[1:]]
        u_full = np.r_[un[::-1], un[1:]]
        lw = 2.6 if np.isclose(G, 0.6e6) else 1.75
        ax_top.plot(r_full, u_full, color=cmap_G(norm_G(G / 1e6)), lw=lw, zorder=3)

    # Directional arrow showing flattening as G increases
    ax_top.annotate(
        r"Increasing $G$" "\n(parabolic $\\rightarrow$ plug)",
        xy=(-0.62, 0.90), xytext=(-0.36, 0.56),
        fontsize=8.8, color=INK, ha="center",
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.3, connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cbd5e1", lw=0.8),
    )

    sm = ScalarMappable(norm=norm_G, cmap=cmap_G)
    cbar = fig.colorbar(sm, ax=ax_top, pad=0.018, aspect=22)
    cbar.set_label(r"Pressure gradient, $G\ [\mathrm{MPa/m}]$", fontsize=9.5)

    ax_top.set_xlim(-1.0, 1.0)
    ax_top.set_ylim(0.0, 1.06)
    ax_top.set_xlabel(r"Reduced radial position across diameter, $r / R$")
    ax_top.set_ylabel(r"Normalized velocity, $u(r) / u_{\max}$")
    ax_top.legend(loc="lower center", ncol=2, fontsize=8.8)
    clean_axes(ax_top, grid=True)
    add_panel_badge(ax_top, "(a)", x=-0.055, y=1.04)

    # --- Bottom panels (b-d): Split-disk 2-D circular pipe cross sections ---
    disk_cases = [
        ("b", 0.02e6, "Newtonian-like"),
        ("c", 0.25e6, "Transition"),
        ("d", 0.60e6, "Plug-like (Fig. 3)"),
    ]
    n_grid = 260
    lin = np.linspace(-1.0, 1.0, n_grid)
    XX, YY = np.meshgrid(lin, lin)
    RR = np.hypot(XX, YY)
    inside = RR <= 1.0

    cmap_u = CMAP_CREST
    cmap_eta = CMAP_FLARE_R
    norm_u = colors.Normalize(vmin=0.0, vmax=1.0)
    norm_eta = colors.Normalize(vmin=-2.5, vmax=0.0)
    theta_c = np.linspace(0.0, 2.0 * np.pi, 240)

    for col, (badge, G_val, regime_name) in enumerate(disk_cases):
        ax = fig.add_subplot(gs[1, col])
        prof = velocity_profile(G_val, R, fluid, n_points=450)
        res = prof.result

        u_norm_2d = np.interp(np.minimum(RR, 1.0), prof.r_tilde, prof.u / res.u_max)
        log_eta_2d = np.interp(
            np.minimum(RR, 1.0), prof.r_tilde, np.log10(prof.eta / fluid.eta0)
        )

        # Upper semicircle: velocity u/u_max; Lower semicircle: log10(eta/eta0)
        u_mask = np.ma.masked_where((~inside) | (YY < 0.0), u_norm_2d)
        eta_mask = np.ma.masked_where((~inside) | (YY > 0.0), log_eta_2d)

        ax.pcolormesh(XX, YY, u_mask, cmap=cmap_u, norm=norm_u, shading="auto", rasterized=True)
        ax.pcolormesh(XX, YY, eta_mask, cmap=cmap_eta, norm=norm_eta, shading="auto", rasterized=True)

        # Subtle iso-contours on each half
        ax.contour(XX, YY, u_mask, levels=[0.2, 0.4, 0.6, 0.8, 0.95],
                   colors="white", linewidths=0.65, alpha=0.65)
        ax.contour(XX, YY, eta_mask, levels=[-2.0, -1.5, -1.0, -0.5, -0.1],
                   colors="white", linewidths=0.65, alpha=0.55)

        # Crisp pipe wall and split equator
        ax.plot(np.cos(theta_c), np.sin(theta_c), color=INK, lw=1.6, zorder=5)
        ax.plot([-1.0, 1.0], [0.0, 0.0], color="white", lw=1.4, zorder=6)
        ax.plot([-1.0, 1.0], [0.0, 0.0], color=INK, lw=0.65, ls="--", zorder=7)

        if col == 0:
            ax.text(0.0, 0.52, r"$u / u_{\max}$", ha="center", va="center",
                    fontsize=8.2, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", fc=(0, 0, 0, 0.32), ec="none"))
            ax.text(0.0, -0.52, r"$\log_{10}(\eta/\eta_0)$", ha="center", va="center",
                    fontsize=8.0, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", fc=(0, 0, 0, 0.38), ec="none"))

        ax.set_aspect("equal")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

        ax.set_title(
            f"{regime_name}\n"
            rf"$G = {G_val/1e6:g}\ \mathrm{{MPa/m}},\ u_{{\max}}/u_{{\rm avg}} = {res.ratio:.2f}$",
            fontsize=9.4, pad=5,
        )
        ax.text(-0.08, 1.03, badge, transform=ax.transAxes, fontsize=11.5,
                fontweight="bold", color=INK)

    # Shared bottom colorbars for the two semicircle fields
    cax_u = fig.add_axes([0.14, 0.03, 0.32, 0.020])
    cb_u = fig.colorbar(ScalarMappable(norm=norm_u, cmap=cmap_u), cax=cax_u, orientation="horizontal")
    cb_u.set_label(r"Upper half: normalized velocity, $u / u_{\max}$", fontsize=9.0)

    cax_e = fig.add_axes([0.55, 0.03, 0.32, 0.020])
    cb_e = fig.colorbar(ScalarMappable(norm=norm_eta, cmap=cmap_eta), cax=cax_e, orientation="horizontal")
    cb_e.set_label(r"Lower half: relative viscosity, $\log_{10}(\eta / \eta_0)$", fontsize=9.0)

    fig.suptitle(
        "Carreau–Yasuda Pipe Flow: Transition from Parabolic Flow to a Viscous Plug Core",
        fontsize=12.2, fontweight="bold", y=0.98,
    )
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# ----------------------------------------------------------------------
# 2. Systematic parameter study: n, a, and eta_inf / eta0
# ----------------------------------------------------------------------

def make_parameter_study(fname: str, dpi: int) -> None:
    R = 0.01
    eta0, lam = 100.0, 1.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.5))

    # --- Panel (a): Effect of power-law exponent n ---
    n_vals = [0.2, 0.35, 0.5, 0.7, 1.0]
    cols_n = [CRIMSON, AMBER, TEAL, BLUE, SLATE]
    # Fixed dimensionless wall stress Wi_tau = lam * tau_wall / eta0 = 4.0 => G = 2 * Wi_tau * eta0 / (lam * R)
    Wi_fixed = 4.0
    G_fixed = 2.0 * Wi_fixed * eta0 / (lam * R)
    for n_val, col in zip(n_vals, cols_n):
        f = CarreauYasuda(eta0=eta0, eta_inf=0.0, lam=lam, n=n_val, a=1.25)
        prof = velocity_profile(G_fixed, R, f, n_points=350)
        ls = "--" if n_val == 1.0 else "-"
        lbl = rf"$n={n_val:g}$ ($u_{{\max}}/u_{{\rm avg}}={prof.result.ratio:.2f}$)"
        ax1.plot(prof.r_tilde, prof.u / prof.result.u_max, color=col, ls=ls, lw=2.2, label=lbl)

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel(r"Reduced radius, $\tilde r = r / R$")
    ax1.set_ylabel(r"Normalized velocity, $u(\tilde r) / u_{\max}$")
    ax1.set_title(r"Power-law index $n$ ($\lambda\tau_{\rm wall}/\eta_0 = 4$)", fontsize=10.2)
    ax1.legend(loc="lower left", fontsize=8.0)
    clean_axes(ax1, grid=True)
    add_panel_badge(ax1, "(a)")

    # --- Panel (b): Effect of Yasuda transition parameter a ---
    a_specs = [
        (0.5, "", PURPLE),
        (0.8, " (Cross)", BLUE),
        (1.25, " (paper)", CRIMSON),
        (2.0, " (Carreau)", TEAL),
        (4.0, "", AMBER),
    ]
    Wi_b = np.logspace(-2.0, 2.0, 180)
    G_b = 2.0 * Wi_b * eta0 / (lam * R)
    pl_02 = (3.0 * 0.2 + 1.0) / (0.2 + 1.0)

    ax2.axhline(2.0, color=SLATE, ls=":", lw=1.0)
    ax2.axhline(pl_02, color=SLATE, ls=":", lw=1.0)
    for a_val, note, col in a_specs:
        f = CarreauYasuda(eta0=eta0, eta_inf=0.0, lam=lam, n=0.2, a=a_val)
        c = flow_rate_curve(G_b, R, f)
        ax2.semilogx(Wi_b, c["ratio"], color=col, lw=2.1, label=rf"$a = {a_val:g}${note}")

    ax2.set_xlim(Wi_b[0], Wi_b[-1])
    ax2.set_ylim(1.26, 2.06)
    ax2.set_xlabel(r"Dimensionless wall stress, $\lambda\tau_{\rm wall} / \eta_0$")
    ax2.set_ylabel(r"Velocity ratio, $u_{\max} / u_{\mathrm{avg}}$")
    ax2.set_title(r"Yasuda transition $a$ ($n=0.2,\ \eta_\infty=0$)", fontsize=10.2)
    ax2.legend(loc="upper right", fontsize=7.9)
    clean_axes(ax2, grid=True, minor_grid=True)
    add_panel_badge(ax2, "(b)")

    # Inset showing viscosity knee shape eta/eta0 vs lam*gamma_dot (tucked cleanly in lower-left)
    ax_ins = ax2.inset_axes([0.12, 0.14, 0.34, 0.30])
    g_ins = np.logspace(-1.5, 2.5, 160)
    for a_val, _, col in a_specs:
        f = CarreauYasuda(eta0=eta0, eta_inf=0.0, lam=lam, n=0.2, a=a_val)
        ax_ins.loglog(g_ins, f.viscosity(g_ins) / eta0, color=col, lw=1.35)
    ax_ins.set_xlabel(r"$\lambda\dot\gamma$", fontsize=7.5, labelpad=1)
    ax_ins.set_ylabel(r"$\eta/\eta_0$", fontsize=7.5, labelpad=1)
    ax_ins.tick_params(labelsize=6.6)
    clean_axes(ax_ins, grid=True)

    # --- Panel (c): Non-monotonic effect of eta_inf / eta0 ---
    ei_specs = [
        (0.0, r"$0$ (power-law limit)", INK, "--"),
        (1e-4, r"$10^{-4}$", CRIMSON, "-"),
        (1e-3, r"$10^{-3}$", AMBER, "-"),
        (1e-2, r"$10^{-2}$", TEAL, "-"),
        (1e-1, r"$10^{-1}$", BLUE, "-"),
    ]
    Wi_c = np.logspace(-2.0, 4.0, 220)
    G_c = 2.0 * Wi_c * eta0 / (lam * R)

    ax3.axhline(2.0, color=SLATE, ls=":", lw=1.0)
    ax3.axhline(pl_02, color=SLATE, ls=":", lw=1.0)
    for ratio_ei, label, col, ls in ei_specs:
        f = CarreauYasuda(eta0=eta0, eta_inf=eta0 * ratio_ei, lam=lam, n=0.2, a=1.25)
        c = flow_rate_curve(G_c, R, f)
        ax3.semilogx(Wi_c, c["ratio"], color=col, ls=ls, lw=2.1,
                     label=rf"$\eta_\infty/\eta_0 =$ {label}")

    ax3.annotate(
        r"Returns to $2$ at" "\n" r"high-shear plateau $\eta_\infty$",
        xy=(1.4e3, 1.94), xytext=(6.5e2, 1.56),
        fontsize=8.1, color=INK, ha="center",
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.95, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cbd5e1", lw=0.8),
    )

    ax3.set_xlim(Wi_c[0], Wi_c[-1])
    ax3.set_ylim(1.26, 2.06)
    ax3.set_xlabel(r"Dimensionless wall stress, $\lambda\tau_{\rm wall} / \eta_0$")
    ax3.set_ylabel(r"Velocity ratio, $u_{\max} / u_{\mathrm{avg}}$")
    ax3.set_title(r"Infinite-shear plateau $\eta_\infty/\eta_0$ ($n=0.2,\ a=1.25$)", fontsize=10.2)
    ax3.legend(loc="lower left", fontsize=7.8, frameon=True,
               facecolor="white", edgecolor="none", framealpha=0.90)
    clean_axes(ax3, grid=True, minor_grid=True)
    add_panel_badge(ax3, "(c)")

    fig.suptitle(
        "Parametric Anatomy of Carreau–Yasuda Pipe Flow",
        fontsize=12.2, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# ----------------------------------------------------------------------
# 3. Universal regime map, flow enhancement, and Rabinowitsch correction
# ----------------------------------------------------------------------

def make_universal_map(fname: str, dpi: int) -> None:
    R, eta0, lam, a = 0.01, 100.0, 1.0, 1.25
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.5))

    # --- Panel (a): 2-D contour map of u_max/u_avg on (lam_t, n) ---
    lt_grid = np.logspace(-2.0, 4.0, 90)
    n_grid = np.linspace(0.10, 1.00, 65)
    LT, NN = np.meshgrid(lt_grid, n_grid)
    RATIO = np.empty_like(LT)

    for i, n_val in enumerate(n_grid):
        f = CarreauYasuda(eta0=eta0, eta_inf=0.0, lam=lam, n=float(n_val), a=a)
        for j, lt in enumerate(lt_grid):
            ew = float(f.viscosity(lt / lam))
            rp = ReducedParameters(lt / lam, ew, eta0 / ew, 0.0, float(lt))
            RATIO[i, j] = u_max_tilde(rp, f) / u_avg_tilde(rp, f)

    levels_fill = np.linspace(1.15, 2.00, 35)
    cf = ax1.contourf(LT, NN, RATIO, levels=levels_fill, cmap="YlGnBu_r", extend="min")
    # White contours on dark region, navy contours on light pale-yellow region for crisp readability
    cs_lo = ax1.contour(LT, NN, RATIO, levels=[1.25, 1.35, 1.45, 1.55, 1.65, 1.75],
                        colors="white", linewidths=0.9, alpha=0.92)
    ax1.clabel(cs_lo, fmt="%.2f", fontsize=7.6, inline=True, inline_spacing=3)
    cs_hi = ax1.contour(LT, NN, RATIO, levels=[1.85, 1.95],
                        colors=INK, linewidths=0.85, alpha=0.65)
    ax1.clabel(cs_hi, fmt="%.2f", fontsize=7.6, inline=True, inline_spacing=3)

    # Overlay paper fluid trajectory (n = 0.2) and Fig. 3 point
    rp_fig3 = reduced_parameters(0.6e6, 0.01, EXAMPLE_FLUID)
    ax1.axhline(0.2, color=CRIMSON, ls="--", lw=1.4, zorder=4)
    ax1.scatter([rp_fig3.lam_t], [0.2], marker="*", s=130, color=CRIMSON,
                edgecolor="white", lw=0.9, zorder=5)
    ax1.annotate(
        rf"Fig. 3 ($\tilde\lambda={rp_fig3.lam_t:.0f}$)",
        xy=(rp_fig3.lam_t, 0.2), xytext=(12.0, 0.29),
        fontsize=8.1, color=CRIMSON, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=CRIMSON, lw=0.7, alpha=0.94),
    )

    cbar = fig.colorbar(cf, ax=ax1, pad=0.025, ticks=[1.2, 1.4, 1.6, 1.8, 2.0])
    cbar.set_label(r"$u_{\max} / u_{\mathrm{avg}}$", fontsize=9.2)
    ax1.set_xscale("log")
    ax1.set_xlim(lt_grid[0], lt_grid[-1])
    ax1.set_ylim(0.10, 1.00)
    ax1.set_xlabel(r"Wall Weissenberg number, $\tilde\lambda = \lambda\dot\gamma_{\rm wall}$")
    ax1.set_ylabel(r"Power-law index, $n$")
    ax1.set_title(r"Profile-shape map ($a=1.25,\ \eta_\infty=0$)", fontsize=10.2)
    clean_axes(ax1, grid=False, box=True)
    add_panel_badge(ax1, "(a)")

    # --- Panel (b): Flow enhancement Q / Q_Newtonian(eta0) ---
    n_list = [0.2, 0.4, 0.6, 0.8, 1.0]
    cols = [CRIMSON, AMBER, TEAL, BLUE, SLATE]
    Wi_tau = np.logspace(-1.2, 1.15, 160)
    G_arr = 2.0 * Wi_tau * eta0 / (lam * R)
    Q_newt = np.pi * R**4 * G_arr / (8.0 * eta0)

    for n_val, col in zip(n_list, cols):
        f = CarreauYasuda(eta0=eta0, eta_inf=0.0, lam=lam, n=n_val, a=a)
        c = flow_rate_curve(G_arr, R, f)
        ls = "--" if n_val == 1.0 else "-"
        ax2.loglog(Wi_tau, c["Q"] / Q_newt, color=col, ls=ls, lw=2.2,
                   label=rf"$n = {n_val:g}$" + (" (Newtonian)" if n_val == 1.0 else ""))

    ax2.set_xlim(Wi_tau[0], Wi_tau[-1])
    ax2.set_ylim(0.7, 3e5)
    ax2.set_xlabel(r"Dimensionless wall stress, $\lambda\tau_{\rm wall} / \eta_0$")
    ax2.set_ylabel(r"Flow enhancement, $Q / Q_{\rm Newt}(\eta_0)$")
    ax2.set_title("Shear-thinning throughput gain", fontsize=10.2)
    ax2.legend(loc="upper left", fontsize=8.1)
    clean_axes(ax2, grid=True, minor_grid=True)
    add_panel_badge(ax2, "(b)")

    # --- Panel (c): Weissenberg-Rabinowitsch wall-shear-rate correction ---
    # gamma_app = 4 Q / (pi R^3) = 4 gamma_wall u_avg_tilde => gamma_wall / gamma_app = 1 / (4 u_avg_tilde)
    lt_wr = np.logspace(-2.0, 4.5, 220)
    for n_val, col in zip(n_list, cols):
        f = CarreauYasuda(eta0=eta0, eta_inf=0.0, lam=lam, n=n_val, a=a)
        lam_gapp = np.empty_like(lt_wr)
        wr_factor = np.empty_like(lt_wr)
        for j, lt in enumerate(lt_wr):
            ew = float(f.viscosity(lt / lam))
            rp = ReducedParameters(lt / lam, ew, eta0 / ew, 0.0, float(lt))
            uat = u_avg_tilde(rp, f)
            lam_gapp[j] = 4.0 * lt * uat
            wr_factor[j] = 1.0 / (4.0 * uat)
        ls = "--" if n_val == 1.0 else "-"
        pl_wr = (3.0 * n_val + 1.0) / (4.0 * n_val)
        ax3.semilogx(lam_gapp, wr_factor, color=col, ls=ls, lw=2.2,
                     label=rf"$n={n_val:g}\ (\rightarrow {pl_wr:.2f})$")
        if n_val < 1.0:
            ax3.axhline(pl_wr, color=col, ls=":", lw=0.8, alpha=0.55)

    ax3.set_xlim(1e-2, 1e4)
    ax3.set_ylim(0.95, 2.12)
    ax3.set_xlabel(r"Dimensionless apparent shear rate, $\lambda\dot\gamma_{\rm app}$")
    ax3.set_ylabel(r"Rabinowitsch factor, $\dot\gamma_{\rm wall} / \dot\gamma_{\rm app}$")
    ax3.set_title(r"Capillary rheometry correction ($\dot\gamma_{\rm app} = 4Q/\pi R^3$)", fontsize=10.2)
    ax3.legend(loc="upper left", fontsize=8.0)
    clean_axes(ax3, grid=True, minor_grid=True)
    add_panel_badge(ax3, "(c)")

    fig.suptitle(
        "Universal Dimensionless Design & Capillary-Rheometry Charts (Carreau–Yasuda Pipe Flow)",
        fontsize=12.2, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# ----------------------------------------------------------------------
# 4. Equal-Q 3-D velocity domes coloured by local viscosity contrast
# ----------------------------------------------------------------------

def make_3d_comparison(fname: str, dpi: int) -> None:
    R = 0.01
    # Target Q from paper's Fig. 3 (G = 0.6 MPa/m, EXAMPLE_FLUID)
    Q_target = solve_pipe_flow(0.6e6, R, EXAMPLE_FLUID).Q

    cases = [
        ("a   Newtonian", CarreauYasuda(1400.0, 0.0, 1.6, 1.0, 1.25)),
        ("b   Moderate shear-thinning", CarreauYasuda(1400.0, 0.0, 1.6, 0.5, 1.25)),
        ("c   Strong shear-thinning (Fig. 3)", EXAMPLE_FLUID),
    ]

    r_unif = np.linspace(0.0, 1.0, 42)
    theta = np.linspace(0.0, 2.0 * np.pi, 72)
    T, Rm = np.meshgrid(theta, r_unif)
    X = Rm * np.cos(T)
    Y = Rm * np.sin(T)

    # Seaborn crest colormap: pale seafoam at thin wall / Newtonian -> deep ocean navy at viscous core
    norm_visc = colors.Normalize(vmin=0.0, vmax=2.2)
    cmap_visc = CMAP_CREST

    fig = plt.figure(figsize=(13.6, 5.1), facecolor="white")
    z_floor, zmax = -0.18, 0.80

    for idx, (title, fluid) in enumerate(cases, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        G = pressure_gradient_from_flow_rate(Q_target, R, fluid)
        prof = velocity_profile(G, R, fluid, n_points=450)
        res = prof.result

        u_unif = np.interp(r_unif, prof.r_tilde, prof.u)
        log_visc = np.interp(
            r_unif, prof.r_tilde, np.log10(np.maximum(prof.eta / res.eta_wall, 1.0))
        )
        _, Z = np.meshgrid(theta, u_unif)
        _, C = np.meshgrid(theta, log_visc)

        ax.plot_surface(
            X, Y, Z,
            facecolors=cmap_visc(norm_visc(C)),
            rstride=1, cstride=2,
            linewidth=0.22, edgecolor=(0.15, 0.22, 0.30, 0.16),
            antialiased=True, shade=False,
        )
        # Projected velocity iso-contours on the base plane (after publication-figures fig150)
        ax.contour(
            X, Y, Z,
            levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            zdir="z", offset=z_floor,
            cmap=CMAP_CREST, vmin=0.0, vmax=zmax, linewidths=0.75,
        )
        style_3d_panes(ax)

        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_zlim(z_floor, zmax)
        ax.set_zticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_box_aspect((1.0, 1.0, 0.78))
        ax.view_init(elev=25, azim=-125)
        ax.set_xlabel(r"$x/R$", labelpad=3, fontsize=9.0)
        ax.set_ylabel(r"$y/R$", labelpad=3, fontsize=9.0)
        if idx == 1:
            ax.zaxis.set_rotate_label(False)
            ax.set_zlabel(r"$u\ [\mathrm{m/s}]$", labelpad=5, rotation=90, fontsize=9.0)
        else:
            ax.set_zlabel("")
        ax.set_facecolor("none")
        ax.tick_params(labelsize=8.2)
        ax.set_title(
            f"{title}\n"
            rf"$n={fluid.n:g},\ G={G/1e6:.2f}\ \mathrm{{MPa/m}}$" "\n"
            rf"$u_{{\max}}={res.u_max:.3f}\ \mathrm{{m/s}},\ \eta_0/\eta_{{\rm wall}}={fluid.eta0/res.eta_wall:.1f}\times$",
            fontsize=9.3, pad=4, color=INK,
        )

    fig.subplots_adjust(left=0.04, right=0.88, top=0.80, bottom=0.05, wspace=0.08)
    cax = fig.add_axes([0.905, 0.17, 0.015, 0.56])
    cb = fig.colorbar(ScalarMappable(norm=norm_visc, cmap=cmap_visc), cax=cax)
    cb.outline.set_linewidth(0.6)
    cb.set_label(r"Local viscosity contrast, $\log_{10}(\eta(r) / \eta_{\rm wall})$", fontsize=9.5)

    fig.suptitle(
        rf"3-D Velocity Domes at Equal Volumetric Flow Rate ($Q = {Q_target*1e6:.1f}\ \mathrm{{mL/s}},\ R = 10\ \mathrm{{mm}},\ \eta_0 = 1400\ \mathrm{{Pa\cdot s}}$)"
        "\n"
        "Surface colour reveals the high-viscosity core plug riding on a low-viscosity wall lubrication layer",
        fontsize=11.4, fontweight="bold", y=0.98,
    )
    fig.savefig(fname, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", default="figures")
    p.add_argument("--dpi", type=int, default=240)
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    apply_journal_style()

    jobs = [
        ("showcase_profile_evolution.png", make_profile_evolution),
        ("showcase_parameter_study.png", make_parameter_study),
        ("showcase_universal_map.png", make_universal_map),
        ("showcase_3d_comparison.png", make_3d_comparison),
    ]
    for name, fn in jobs:
        path = os.path.join(args.outdir, name)
        fn(path, args.dpi)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
