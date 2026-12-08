#!/usr/bin/env python
"""Animated 3-D 'dome' of the velocity profile as the pressure gradient sweeps up.

    python scripts/dome_animation.py                 # u/(R gamma_wall), fixed z-scale 0..0.5
    python scripts/dome_animation.py --normalized    # u/u_max: peak pinned at 1, shape only

The un-normalised version shows both the flattening and the drop of the
reduced centreline velocity u_max/(R gamma_wall) from 0.5 (Newtonian) to
n/(n+1) in the power-law (eta_inf = 0) limit; the normalised version isolates
the change of SHAPE (u_avg/u_max rising from 0.5 toward (n+1)/(3n+1)).
The GIF loops cleanly and drops straight into a slide deck.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
for _p in (_SCRIPT_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _cli import (  # noqa: E402
    add_fluid_arguments, fluid_from_args, validate_positive, validate_range,
)
from _style import CMAP_CREST, GREY_LIGHT, INK, apply_journal_style, style_3d_panes  # noqa: E402
from cy_pipeflow import velocity_profile  # noqa: E402


def revolve(r_t: np.ndarray, u_t: np.ndarray, n_theta: int = 72):
    """Surface of revolution (X, Y, Z) of a profile about the tube axis."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta)
    T, Rm = np.meshgrid(theta, r_t)
    _, Um = np.meshgrid(theta, u_t)
    return Rm * np.cos(T), Rm * np.sin(T), Um


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_fluid_arguments(p)
    p.add_argument("--gmin", type=float, default=0.02e6, help="first G [Pa/m]")
    p.add_argument("--gmax", type=float, default=1.0e6, help="last G [Pa/m]")
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--normalized", action="store_true", help="plot u/u_max instead of u/(R gamma_wall)")
    p.add_argument("--out", default=None, help="output GIF (default depends on --normalized)")
    args = p.parse_args()

    validate_positive(p, args.radius, "--radius")
    validate_range(p, args.gmin, args.gmax, "--gmin", "--gmax")
    if args.frames < 2:
        p.error(f"--frames must be at least 2 (got {args.frames})")
    if args.fps < 1:
        p.error(f"--fps must be at least 1 (got {args.fps})")

    apply_journal_style()
    fluid, R = fluid_from_args(args), args.radius
    fname = args.out or ("dome_animation_normalized.gif" if args.normalized else "dome_animation.gif")
    G_values = np.logspace(np.log10(args.gmin), np.log10(args.gmax), args.frames)
    n_lim = (fluid.n + 1.0) / (3.0 * fluid.n + 1.0)   # u_avg/u_max, power-law limit
    umax_lim = fluid.n / (fluid.n + 1.0)              # u_max_tilde, power-law limit
    zmax = 1.0 if args.normalized else 0.5

    # Uniform radial evaluation grid produces smooth concentric rings even on flat plug caps
    r_uniform = np.linspace(0.0, 1.0, 36)
    cmap = CMAP_CREST

    fig = plt.figure(figsize=(6.6, 5.4), facecolor="white")
    ax = fig.add_subplot(projection="3d")

    def draw(i):
        ax.clear()
        G = G_values[i]
        prof = velocity_profile(G, R, fluid, n_points=300)
        res = prof.result
        z_raw = prof.u_tilde / prof.u_tilde[0] if args.normalized else prof.u_tilde
        z_unif = np.interp(r_uniform, prof.r_tilde, z_raw)
        X, Y, Z = revolve(r_uniform, z_unif, n_theta=64)

        ax.plot_surface(
            X, Y, Z,
            facecolors=cmap(np.clip(Z / zmax, 0.0, 1.0)),
            rstride=1, cstride=2,
            linewidth=0.22, edgecolor=(0.15, 0.2, 0.28, 0.18),
            antialiased=True, shade=False,
        )
        # Subtle projected iso-velocity rings on the base plane
        ax.contour(X, Y, Z, levels=np.linspace(0.15 * zmax, 0.9 * zmax, 5),
                   zdir="z", offset=0.0, cmap=cmap, linewidths=0.65, alpha=0.85)
        style_3d_panes(ax)

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(0, zmax)
        ax.set_box_aspect((1, 1, 0.55))
        ax.view_init(elev=23, azim=-58)
        ax.set_xlabel(r"$x/R$", labelpad=4)
        ax.set_ylabel(r"$y/R$", labelpad=4)
        head = (rf"$G = {G/1e6:.3f}\ \mathrm{{MPa/m}}$    "
                rf"$\dot\gamma_{{\rm wall}} = {res.gamma_wall:.3g}\ \mathrm{{s}}^{{-1}}$")
        if args.normalized:
            ax.set_zlabel(r"$u / u_{\max}$", labelpad=5)
            ax.set_title(
                head + "\n"
                + rf"$u_{{\rm avg}}/u_{{\max}} = {res.u_avg/res.u_max:.3f}$"
                + rf"   ($0.50\ \mathrm{{Newtonian}} \rightarrow {n_lim:.2f}\ \mathrm{{power\text{{-}}law}}$)",
                fontsize=10, color=INK, pad=6,
            )
        else:
            ax.set_zlabel(r"$\tilde u$", labelpad=5)
            ax.set_title(
                head + "\n"
                + rf"$\tilde u_{{\max}} = {res.u_max_tilde:.3f}$"
                + rf"   ($0.50\ \mathrm{{Newtonian}} \rightarrow {umax_lim:.2f}\ \mathrm{{power\text{{-}}law}}$)",
                fontsize=10, color=INK, pad=6,
            )

    anim = FuncAnimation(fig, draw, frames=args.frames)
    anim.save(fname, writer=PillowWriter(fps=args.fps), dpi=115)
    plt.close(fig)
    print(f"Wrote {fname}")


if __name__ == "__main__":
    main()
