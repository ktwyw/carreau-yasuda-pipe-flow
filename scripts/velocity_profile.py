#!/usr/bin/env python
"""Velocity profile of a Carreau-Yasuda fluid in a circular tube at a given pressure gradient.

Examples
--------
Paper fluid at G = 0.6 MPa/m in a 1 cm tube (the conditions of Fig. 3):

    python scripts/velocity_profile.py --G 6e5

Your own fluid, plus the Fig. 3(a)-style plot of the terms of Eq. (22):

    python scripts/velocity_profile.py --eta0 50 --eta-inf 0.1 --lam 0.5 --n 0.4 --a 2 \
        --radius 0.002 --G 2e6 --terms --csv profile.csv

The figure shows u(r) across the full diameter (with the Newtonian profile
of equal flow rate for comparison), the local shear rate and the local
viscosity.  Integral quantities are printed to the terminal.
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

from _cli import add_fluid_arguments, fluid_from_args, fluid_label, validate_positive  # noqa: E402
from _style import (  # noqa: E402
    BLUE, CRIMSON, INK, SLATE, TEAL, TINT_BLUE, TINT_RED,
    add_panel_badge, apply_journal_style, clean_axes,
)
from cy_pipeflow import ReducedParameters, velocity_profile, w  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_fluid_arguments(p)
    p.add_argument("--G", type=float, required=True, help="pressure drop per unit length [Pa/m]")
    p.add_argument("--points", type=int, default=400, help="number of points in s (>= 2)")
    p.add_argument("--terms", action="store_true",
                   help="add a panel with 1 - s r(s), w(s), r(s) vs s (Fig. 3(a) style)")
    p.add_argument("--out", default="velocity_profile.png", help="output figure")
    p.add_argument("--csv", default=None, help="optional CSV output of the profile")
    p.add_argument("--dpi", type=int, default=240)
    args = p.parse_args()

    validate_positive(p, args.radius, "--radius")
    validate_positive(p, args.G, "--G")
    if args.points < 2:
        p.error(f"--points must be at least 2 (got {args.points})")

    fluid = fluid_from_args(args)
    R, G = args.radius, args.G
    prof = velocity_profile(G, R, fluid, n_points=args.points)
    res = prof.result

    print(f"G = {G:g} Pa/m, R = {R:g} m, fluid = {fluid}")
    print(f"  wall shear stress   tau_wall   = {res.tau_wall:.6g} Pa")
    print(f"  wall shear rate     gamma_wall = {res.gamma_wall:.6g} 1/s")
    print(f"  wall viscosity      eta_wall   = {res.eta_wall:.6g} Pa s")
    print(f"  centreline velocity u_max      = {res.u_max:.6g} m/s")
    print(f"  average velocity    u_avg      = {res.u_avg:.6g} m/s")
    print(f"  volume flow rate    Q          = {res.Q:.6g} m^3/s  ({res.Q*1e6:.6g} mL/s)")
    print(f"  u_max/u_avg = {res.ratio:.5f}   (2 Newtonian, {fluid.power_law_ratio:.4f} power-law)")
    print(f"  reduced: u_max_tilde = {res.u_max_tilde:.6f}, u_avg_tilde = {res.u_avg_tilde:.6f}")

    if args.csv:
        np.savetxt(args.csv,
                   np.column_stack([prof.s, prof.r, prof.u, prof.gamma, prof.eta, prof.tau,
                                    prof.r_tilde, prof.u_tilde]),
                   delimiter=",", comments="", fmt="%.10g",
                   header="s,r[m],u[m/s],gamma_dot[1/s],eta[Pa s],tau[Pa],r_tilde,u_tilde")
        print(f"Wrote {args.csv}")

    apply_journal_style()
    ncol = 4 if args.terms else 3
    fig, axes = plt.subplots(1, ncol, figsize=(4.0 * ncol, 4.1))
    ax_u, ax_g, ax_e = axes[:3]
    rmm = prof.r * 1e3

    # Full-diameter velocity profile (without duplicating r = 0)
    r_full = np.r_[-rmm[::-1], rmm[1:]]
    u_full = np.r_[prof.u[::-1], prof.u[1:]]
    rr = np.linspace(-R, R, 301)
    u_newt = 2.0 * res.u_avg * (1.0 - (rr / R) ** 2)

    ax_u.fill_between(r_full, 0.0, u_full, color=TINT_RED, alpha=0.55, zorder=1)
    ax_u.plot(rr * 1e3, u_newt, "--", color=SLATE, lw=1.4, label="Newtonian, same $Q$", zorder=2)
    ax_u.plot(r_full, u_full, "-", color=CRIMSON, lw=2.4, label="Carreau–Yasuda, Eq. (22)", zorder=3)
    ax_u.set_xlim(-R * 1e3, R * 1e3)
    ax_u.set_ylim(bottom=0, top=max(float(np.max(u_newt)), float(res.u_max)) * 1.12)
    ax_u.set_xlabel(r"Radial position, $r\ [\mathrm{mm}]$")
    ax_u.set_ylabel(r"Axial velocity, $u(r)\ [\mathrm{m/s}]$")
    ax_u.legend(loc="lower center", fontsize=8.1)
    add_panel_badge(ax_u, "(a)")

    ax_g.fill_between(rmm, 0.0, prof.gamma, color=TINT_BLUE, alpha=0.55, zorder=1)
    ax_g.plot(rmm, prof.gamma, color=BLUE, lw=2.3, zorder=3)
    ax_g.set_xlim(0, R * 1e3)
    ax_g.set_ylim(bottom=0)
    ax_g.set_xlabel(r"Radial position, $r\ [\mathrm{mm}]$")
    ax_g.set_ylabel(r"Local shear rate, $\dot\gamma(r)\ [\mathrm{s}^{-1}]$")
    add_panel_badge(ax_g, "(b)")

    ax_e.semilogy(rmm, prof.eta, color=TEAL, lw=2.3, zorder=3)
    ax_e.axhline(fluid.eta0, color=SLATE, ls=":", lw=1.0, zorder=2)
    ax_e.set_xlim(0, R * 1e3)
    ax_e.set_xlabel(r"Radial position, $r\ [\mathrm{mm}]$")
    ax_e.set_ylabel(r"Local viscosity, $\eta(r)\ [\mathrm{Pa\cdot s}]$")
    add_panel_badge(ax_e, "(c)")

    if args.terms:
        rp = ReducedParameters(
            gamma_wall=res.gamma_wall,
            eta_wall=res.eta_wall,
            eta0_t=fluid.eta0 / res.eta_wall,
            etainf_t=fluid.eta_inf / res.eta_wall,
            lam_t=fluid.lam * res.gamma_wall,
        )
        s = prof.s
        rt = prof.r_tilde
        ws = w(s, rp, fluid)
        ax_t = axes[3]
        ax_t.fill_between(s, ws, 1.0 - s * rt, color=TINT_BLUE, alpha=0.8, zorder=1)
        ax_t.plot(s, 1.0 - s * rt, color=INK, lw=1.9, label=r"$1 - s\,\tilde r(s)$", zorder=3)
        ax_t.plot(s, ws, color=BLUE, lw=1.9, label=r"$w(s)$", zorder=3)
        ax_t.plot(s, rt, color=CRIMSON, lw=1.9, label=r"$\tilde r(s)$", zorder=3)
        ax_t.set_xlim(0, 1.0)
        ax_t.set_ylim(0, 1.03)
        ax_t.set_xlabel(r"Reduced shear rate, $s = \dot\gamma/\dot\gamma_{\rm wall}$")
        ax_t.set_ylabel("Terms of Eq. (22)")
        ax_t.legend(loc="lower left", fontsize=8.0)
        add_panel_badge(ax_t, "(d)")

    for i, ax in enumerate(axes):
        clean_axes(ax, grid=True, minor_grid=(i == 2))

    fig.suptitle(
        rf"$G = {G/1e6:g}\ \mathrm{{MPa/m}},\ R = {R*1e3:g}\ \mathrm{{mm}},\ "
        rf"\dot\gamma_{{\rm wall}} = {res.gamma_wall:.4g}\ \mathrm{{s}}^{{-1}},\ "
        rf"Q = {res.Q*1e6:.4g}\ \mathrm{{mL/s}},\ u_{{\max}}/u_{{\rm avg}} = {res.ratio:.3f}$"
        f"\n{fluid_label(fluid)}",
        fontsize=10.5, y=1.03,
    )
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
