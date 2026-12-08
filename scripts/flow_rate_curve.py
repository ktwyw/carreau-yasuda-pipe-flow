#!/usr/bin/env python
"""Volume flow rate vs pressure gradient for a Carreau-Yasuda fluid.

Examples
--------
Paper fluid, R = 1 cm, G from 0.005 to 1 MPa/m (log-spaced), plot + CSV:

    python scripts/flow_rate_curve.py --gmin 5e3 --gmax 1e6 --log \
        --out Q_vs_G.png --csv Q_vs_G.csv

Your own fluid:

    python scripts/flow_rate_curve.py --eta0 50 --eta-inf 0.1 --lam 0.5 --n 0.4 --a 2 \
        --radius 0.002 --gmin 1e4 --gmax 1e7 --num 80 --log

The figure shows Q, u_avg, the wall shear rate and u_max/u_avg against G.
The CSV contains every column of the flow_rate_curve() dict.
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

from _cli import (  # noqa: E402
    add_fluid_arguments, fluid_from_args, fluid_label, validate_positive, validate_range,
)
from _style import (  # noqa: E402
    AMBER, BLUE, CRIMSON, SLATE, TEAL, add_panel_badge, apply_journal_style, clean_axes,
)
from cy_pipeflow import flow_rate_curve  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_fluid_arguments(p)
    p.add_argument("--gmin", type=float, default=5e3, help="smallest pressure gradient [Pa/m]")
    p.add_argument("--gmax", type=float, default=1e6, help="largest pressure gradient [Pa/m]")
    p.add_argument("--num", type=int, default=80, help="number of G values (>= 2)")
    p.add_argument("--log", action="store_true", help="log-spaced G values and log-log axes")
    p.add_argument("--out", default="flow_rate_curve.png", help="output figure")
    p.add_argument("--csv", default=None, help="optional CSV output")
    p.add_argument("--dpi", type=int, default=240)
    args = p.parse_args()

    validate_positive(p, args.radius, "--radius")
    validate_range(p, args.gmin, args.gmax, "--gmin", "--gmax")
    if args.num < 2:
        p.error(f"--num must be at least 2 (got {args.num})")

    fluid = fluid_from_args(args)
    R = args.radius
    if args.log:
        G = np.logspace(np.log10(args.gmin), np.log10(args.gmax), args.num)
    else:
        G = np.linspace(args.gmin, args.gmax, args.num)

    c = flow_rate_curve(G, R, fluid)

    if args.csv:
        cols = ["G", "Q", "u_avg", "u_max", "gamma_wall", "eta_wall", "tau_wall", "ratio",
                "u_max_tilde", "u_avg_tilde"]
        header = ("G[Pa/m],Q[m^3/s],u_avg[m/s],u_max[m/s],gamma_wall[1/s],eta_wall[Pa s],"
                  "tau_wall[Pa],u_max/u_avg,u_max_tilde,u_avg_tilde")
        np.savetxt(args.csv, np.column_stack([c[k] for k in cols]), delimiter=",",
                   header=header, comments="", fmt="%.10g")
        print(f"Wrote {args.csv}")

    apply_journal_style()
    plot = (lambda ax, x, y, **kw: ax.loglog(x, y, **kw)) if args.log \
        else (lambda ax, x, y, **kw: ax.plot(x, y, **kw))

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6))
    (ax1, ax2), (ax3, ax4) = axes
    Gm = c["G"] / 1e6
    Q_newt_mL = (np.pi * R**4 * c["G"] / (8.0 * fluid.eta0)) * 1e6
    u_newt = c["G"] * R**2 / (8.0 * fluid.eta0)
    gw_newt = 0.5 * c["G"] * R / fluid.eta0

    # Panel (a): Q
    if fluid.n < 1.0:
        plot(ax1, Gm, Q_newt_mL, color=SLATE, ls="--", lw=1.2, label=r"Newtonian ($\eta_0$)")
    plot(ax1, Gm, c["Q"] * 1e6, color=CRIMSON, lw=2.3, label="Carreau–Yasuda")
    ax1.set_ylabel(r"Volume flow rate, $Q\ [\mathrm{mL/s}]$")
    if fluid.n < 1.0:
        ax1.legend(loc="upper left")
    add_panel_badge(ax1, "(a)")

    # Panel (b): u_avg
    if fluid.n < 1.0:
        plot(ax2, Gm, u_newt, color=SLATE, ls="--", lw=1.2, label=r"Newtonian ($\eta_0$)")
    plot(ax2, Gm, c["u_avg"], color=BLUE, lw=2.3, label="Carreau–Yasuda")
    ax2.set_ylabel(r"Average velocity, $u_{\mathrm{avg}}\ [\mathrm{m/s}]$")
    if fluid.n < 1.0:
        ax2.legend(loc="upper left")
    add_panel_badge(ax2, "(b)")

    # Panel (c): gamma_wall
    if fluid.n < 1.0:
        plot(ax3, Gm, gw_newt, color=SLATE, ls="--", lw=1.2, label=r"Newtonian ($\eta_0$)")
    plot(ax3, Gm, c["gamma_wall"], color=TEAL, lw=2.3, label="Carreau–Yasuda")
    ax3.set_ylabel(r"Wall shear rate, $\dot\gamma_{\mathrm{wall}}\ [\mathrm{s}^{-1}]$")
    if fluid.n < 1.0:
        ax3.legend(loc="upper left")
    add_panel_badge(ax3, "(c)")

    # Panel (d): u_max / u_avg with non-colliding asymptote labels
    if args.log:
        ax4.semilogx(Gm, c["ratio"], color=AMBER, lw=2.4, zorder=3)
    else:
        ax4.plot(Gm, c["ratio"], color=AMBER, lw=2.4, zorder=3)
    ax4.axhline(2.0, color=SLATE, ls=":", lw=1.1, zorder=1)
    if fluid.n < 1.0:
        pl = fluid.power_law_ratio
        ax4.axhline(pl, color=TEAL, ls=":", lw=1.1, zorder=1)
        ymin = min(pl, float(np.min(c["ratio"]))) - 0.06
        ax4.set_ylim(ymin, 2.08)
        # Place labels cleanly at the opposite ends from the curve
        ax4.text(0.98, 2.015, "Newtonian = 2", transform=ax4.get_yaxis_transform(),
                 fontsize=8.4, color=SLATE, ha="right", va="bottom")
        pl_txt = (rf"power-law $(3n+1)/(n+1) = {pl:.3f}$"
                  + (r" (returns to 2 for $\eta_\infty>0$)" if fluid.eta_inf > 0 else ""))
        ax4.text(0.02, pl - 0.015, pl_txt, transform=ax4.get_yaxis_transform(),
                 fontsize=8.3, color=TEAL, ha="left", va="top")
    else:
        ax4.set_ylim(1.85, 2.15)
        ax4.text(0.98, 2.02, "Newtonian = 2", transform=ax4.get_yaxis_transform(),
                 fontsize=8.4, color=SLATE, ha="right", va="bottom")
    ax4.set_ylabel(r"Velocity ratio, $u_{\max} / u_{\mathrm{avg}}$")
    add_panel_badge(ax4, "(d)")

    for ax in axes.flat:
        ax.set_xlabel(r"Pressure gradient, $G\ [\mathrm{MPa/m}]$")
        clean_axes(ax, grid=True, minor_grid=args.log)

    fig.suptitle(
        rf"Carreau–Yasuda Pipe Flow Curve ($R = {R*1e3:g}\ \mathrm{{mm}}$)"
        f"\n{fluid_label(fluid)}",
        fontsize=11, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Wrote {args.out}")
    print(f"Q ranges from {c['Q'][0]:.4e} to {c['Q'][-1]:.4e} m^3/s "
          f"over G = {args.gmin:g} .. {args.gmax:g} Pa/m")


if __name__ == "__main__":
    main()
