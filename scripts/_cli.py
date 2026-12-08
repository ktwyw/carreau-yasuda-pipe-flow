"""Shared command-line options and validation helpers for the scripts."""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cy_pipeflow import CarreauYasuda, EXAMPLE_FLUID  # noqa: E402


def add_fluid_arguments(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group(
        "Carreau-Yasuda parameters (defaults: the example fluid of the paper)")
    g.add_argument("--eta0", type=float, default=EXAMPLE_FLUID.eta0,
                   help="zero-shear-rate viscosity [Pa s]")
    g.add_argument("--eta-inf", type=float, default=EXAMPLE_FLUID.eta_inf,
                   help="infinite-shear-rate viscosity [Pa s]")
    g.add_argument("--lam", type=float, default=EXAMPLE_FLUID.lam,
                   help="time constant lambda [s]")
    g.add_argument("--n", type=float, default=EXAMPLE_FLUID.n,
                   help="power-law exponent (0 < n <= 1) [-]")
    g.add_argument("--a", type=float, default=EXAMPLE_FLUID.a,
                   help="Yasuda transition parameter [-]")
    parser.add_argument("--radius", "-R", type=float, default=0.01,
                        help="tube radius [m] (default 0.01)")


def fluid_from_args(args) -> CarreauYasuda:
    return CarreauYasuda(eta0=args.eta0, eta_inf=args.eta_inf,
                         lam=args.lam, n=args.n, a=args.a)


def validate_positive(parser: argparse.ArgumentParser, value: float, name: str) -> None:
    if not (value > 0):
        parser.error(f"{name} must be positive (got {value})")


def validate_range(parser: argparse.ArgumentParser, lo: float, hi: float,
                   lo_name: str, hi_name: str) -> None:
    if not (lo > 0 and hi > lo):
        parser.error(f"require 0 < {lo_name} < {hi_name} (got {lo}, {hi})")


def fluid_label(f: CarreauYasuda) -> str:
    return (rf"$\eta_0={f.eta0:g}\ \mathrm{{Pa\cdot s}},\ "
            rf"\eta_\infty={f.eta_inf:g}\ \mathrm{{Pa\cdot s}},\ "
            rf"\lambda={f.lam:g}\ \mathrm{{s}},\ n={f.n:g},\ a={f.a:g}$")
