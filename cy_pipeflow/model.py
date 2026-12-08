"""The Carreau-Yasuda fluid and the wall-shear-rate equation.

Equation numbers refer to

    Y. Wang, "Steady isothermal flow of a Carreau-Yasuda model fluid in a
    straight circular tube", J. Non-Newtonian Fluid Mech. 310 (2022) 104937.
    https://doi.org/10.1016/j.jnnfm.2022.104937

Everything in this module is in physical (dimensional) units.  The
dimensionless solution lives in ``solution.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


def _cy_factor(x, n: float, a: float):
    """Evaluate (1 + x**a)**((n - 1)/a) stably for x >= 0 without overflow.

    Uses log-space ``exp(((n - 1)/a) * logaddexp(0, a * log(x)))`` for positive
    arguments so arbitrarily large ``(lam * gamma_dot)**a`` never overflows
    IEEE-754 float64.
    """
    arr = np.asarray(x, dtype=float)
    if np.any(arr < 0.0):
        raise ValueError("shear rate must be non-negative")
    if n == 1.0:
        return np.ones_like(arr, dtype=float)
    out = np.ones_like(arr, dtype=float)
    pos = arr > 0.0
    if np.any(pos):
        log_xa = a * np.log(arr[pos])
        out[pos] = np.exp(((n - 1.0) / a) * np.logaddexp(0.0, log_xa))
    return out


@dataclass(frozen=True)
class CarreauYasuda:
    """Five-parameter Carreau-Yasuda viscosity model for shear-thinning fluids, Eq. (1).

    Attributes
    ----------
    eta0    : zero-shear-rate viscosity [Pa s]  (finite, > 0)
    eta_inf : infinite-shear-rate viscosity [Pa s]  (0 <= eta_inf < eta0)
    lam     : time constant lambda [s]  (finite, > 0)
    n       : power-law exponent [-]  (0 < n <= 1; n < 1 shear-thinning, n = 1 Newtonian)
    a       : Yasuda transition parameter [-]  (finite, > 0; a = 2 gives the Carreau model)
    """

    eta0: float
    eta_inf: float
    lam: float
    n: float
    a: float

    def __post_init__(self):
        if not (math.isfinite(self.eta0) and self.eta0 > 0.0):
            raise ValueError("eta0 must be finite and positive")
        if not (math.isfinite(self.eta_inf) and 0.0 <= self.eta_inf < self.eta0):
            raise ValueError("eta_inf must be finite and satisfy 0 <= eta_inf < eta0")
        if not (math.isfinite(self.lam) and self.lam > 0.0):
            raise ValueError("lam must be finite and positive")
        if not (math.isfinite(self.n) and 0.0 < self.n <= 1.0):
            raise ValueError("n must be finite and satisfy 0 < n <= 1 (shear-thinning or Newtonian)")
        if not (math.isfinite(self.a) and self.a > 0.0):
            raise ValueError("a must be finite and positive")

    # -- Eq. (1) -------------------------------------------------------
    def viscosity(self, gamma_dot):
        """Shear viscosity eta(gamma_dot) [Pa s]; gamma_dot >= 0 in [1/s]."""
        gamma_dot = np.asarray(gamma_dot, dtype=float)
        return self.eta_inf + (self.eta0 - self.eta_inf) * _cy_factor(
            self.lam * gamma_dot, self.n, self.a
        )

    def shear_stress(self, gamma_dot):
        """Shear stress eta(gamma_dot) * gamma_dot [Pa], right side of Eq. (3)."""
        g = np.asarray(gamma_dot, dtype=float)
        return self.viscosity(g) * g

    @property
    def power_law_ratio(self) -> float:
        """Power-law asymptote of u_max/u_avg: (3n+1)/(n+1).

        This is the exact high-G limit when eta_inf = 0.  When eta_inf > 0,
        u_max/u_avg dips toward this value at intermediate G (if eta_inf << eta0)
        and returns to the Newtonian value 2 as G -> infinity.
        """
        return (3.0 * self.n + 1.0) / (self.n + 1.0)


#: The example fluid of the paper (Section 3, taken from Bird et al.).
EXAMPLE_FLUID = CarreauYasuda(eta0=1400.0, eta_inf=0.0, lam=1.60, n=0.2, a=1.25)


def wall_shear_stress(G: float, R: float) -> float:
    """tau_wall = G R / 2 [Pa], Eq. (4).  G in [Pa/m], R in [m]."""
    if not (math.isfinite(G) and G > 0.0 and math.isfinite(R) and R > 0.0):
        raise ValueError("G and R must be finite and positive")
    return 0.5 * G * R


def wall_shear_rate(G: float, R: float, fluid: CarreauYasuda) -> float:
    """Solve the nonlinear Eq. (4), eta(gamma_w) gamma_w = G R / 2, for gamma_w [1/s].

    This is the single numerical step of the 'almost analytical' solution.
    Solving in log(gamma_w) space makes the bracket and tolerance scale-invariant
    across arbitrarily small or large shear rates and avoids power overflow.
    """
    tau_w = wall_shear_stress(G, R)
    if fluid.n == 1.0:
        return tau_w / fluid.eta0

    log_tau_w = math.log(tau_w)
    log_lam = math.log(fluid.lam)
    log_eta0 = math.log(fluid.eta0)
    n, a = fluid.n, fluid.a
    exp_fac = (n - 1.0) / a

    if fluid.eta_inf > 0.0:
        log_etainf = math.log(fluid.eta_inf)
        log_diff = math.log(fluid.eta0 - fluid.eta_inf)

        def log_residual(log_g: float) -> float:
            log_eta_thin = log_diff + exp_fac * float(np.logaddexp(0.0, a * (log_lam + log_g)))
            log_eta = float(np.logaddexp(log_etainf, log_eta_thin))
            return log_eta + log_g - log_tau_w

        log_lo = math.log(tau_w / fluid.eta0) - 1e-12
        log_hi = math.log(tau_w / fluid.eta_inf) + 1e-12
    else:
        def log_residual(log_g: float) -> float:
            log_eta = log_eta0 + exp_fac * float(np.logaddexp(0.0, a * (log_lam + log_g)))
            return log_eta + log_g - log_tau_w

        log_lo = math.log(tau_w / fluid.eta0) - 1e-12
        # Asymptotic power-law estimate for high shear: eta0 * lam^(n-1) * g^n = tau_w
        log_pl = (log_tau_w - log_eta0 - (n - 1.0) * log_lam) / n
        log_hi = max(log_lo + 1.0, log_pl + 1.0)
        while log_residual(log_hi) < 0.0:
            log_hi += max(1.0, 0.5 * abs(log_hi))
            if log_hi > 709.0:
                raise OverflowError("wall shear rate exceeds float64 range")

    log_gw = brentq(log_residual, log_lo, log_hi, xtol=1e-14, rtol=1e-14, maxiter=500)
    if log_gw > 709.78:
        raise OverflowError("wall shear rate exceeds float64 range")
    return math.exp(log_gw)


@dataclass(frozen=True)
class ReducedParameters:
    """Wall quantities and the reduced (dimensionless) fluid parameters of Table 1.

    gamma_wall : wall shear rate [1/s]
    eta_wall   : viscosity at the wall shear rate [Pa s], Eq. (6)
    eta0_t     : eta0 / eta_wall
    etainf_t   : eta_inf / eta_wall
    lam_t      : lambda * gamma_wall
    """

    gamma_wall: float
    eta_wall: float
    eta0_t: float
    etainf_t: float
    lam_t: float


def reduced_parameters(G: float, R: float, fluid: CarreauYasuda) -> ReducedParameters:
    """Nondimensionalise a given (G, R, fluid) problem, Table 1 and Eq. (6)."""
    gamma_w = wall_shear_rate(G, R, fluid)
    eta_w = float(fluid.viscosity(gamma_w))
    return ReducedParameters(
        gamma_wall=gamma_w,
        eta_wall=eta_w,
        eta0_t=fluid.eta0 / eta_w,
        etainf_t=fluid.eta_inf / eta_w,
        lam_t=fluid.lam * gamma_w,
    )
