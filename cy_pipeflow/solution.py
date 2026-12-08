"""Analytical solution of the Carreau-Yasuda Hagen-Poiseuille problem.

Dimensionless part: Eqs. (8)-(31) of Wang, JNNFM 310 (2022) 104937,
expressed with the Gauss hypergeometric function 2F1 (evaluated stably via
Pfaff's linear transformation and guarded against SciPy's integer-difference
singularities).

Dimensional part: thin wrappers that convert back to SI units with the
scales of Table 1 (velocity scale R*gamma_wall, flow rate pi R^3 gamma_wall).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import hyp2f1

from .model import (
    CarreauYasuda,
    ReducedParameters,
    _cy_factor,
    reduced_parameters,
    wall_shear_stress,
)


# ----------------------------------------------------------------------
# Stable evaluation of (1 + u)^q * 2F1(p, q; p + 1; -u) = 2F1(1, q; p+1; u/(1+u))
# ----------------------------------------------------------------------

def _hyp2f1_scaled_scalar(p: float, q: float, log_u: float) -> float:
    """Evaluate H(p, q; log_u) = (1 + u)^q * 2F1(p, q; p + 1; -u) where u = exp(log_u).

    Requires p > 0, q >= 0, p - q > 0.  By Pfaff's transformation,
    H(p, q; log_u) = 2F1(1, q; p + 1; u/(1+u)) lies strictly in [1, p/(p - q)].

    Uses scipy.special.hyp2f1 where it is well-conditioned, and falls back to
    the exact smooth Euler integral in v = -log(t) near integer (p - q) or
    large log_u / large p where Cephes/SciPy loses precision or returns inf.
    """
    if q == 0.0:
        return 1.0
    pmq = p - q
    # Small-u asymptote: H = 1 + q/(p + 1) * u + ...
    if log_u + math.log(q / (p + 1.0)) < -40.0:
        return 1.0
    # Large-u asymptote: H = p/(p - q) * [1 - O(q/u) - O(u^{-(p - q)})]
    if log_u > 0.0 and pmq * log_u > 45.0 and (log_u - math.log(max(q, 1.0))) > 45.0:
        return p / pmq

    upper_bound = (p / pmq) * (1.0 + 1e-12)
    if log_u <= 0.0:
        u = math.exp(log_u)
        x = u / (1.0 + u)
        val = float(hyp2f1(1.0, q, p + 1.0, x))
        if math.isfinite(val) and 1.0 - 1e-12 <= val <= upper_bound:
            return val
    else:
        near_int = abs(pmq - round(pmq)) < 0.05
        # Keep 1 - x well resolved (log_u <= 10) and stay away from integer (p - q)
        if not near_int and p <= 15.0 and log_u <= 10.0:
            x = 1.0 / (1.0 + math.exp(-log_u))
            val = float(hyp2f1(1.0, q, p + 1.0, x))
            if math.isfinite(val) and 1.0 - 1e-12 <= val <= upper_bound:
                return val

    # Exact smooth integral: H = p * int_0^inf exp(-p*v + q*(log1p(u) - log1p(u*e^-v))) dv
    L = float(np.logaddexp(0.0, log_u))
    v0 = max(log_u, 0.0)

    def integrand(v: float) -> float:
        return p * math.exp(-p * v + q * (L - float(np.logaddexp(0.0, log_u - v))))

    r1 = quad(integrand, 0.0, v0, epsabs=1e-14, epsrel=1e-13, limit=200)[0] if v0 > 0.0 else 0.0
    r2 = quad(integrand, v0, np.inf, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    return r1 + r2


def _hyp2f1_scaled(p: float, q: float, log_u):
    """Vectorised wrapper around :func:`_hyp2f1_scaled_scalar`."""
    arr = np.asarray(log_u, dtype=float)
    if arr.ndim == 0:
        return np.asarray(_hyp2f1_scaled_scalar(p, q, float(arr)), dtype=float)
    out = np.empty_like(arr, dtype=float)
    flat_in = arr.ravel()
    flat_out = out.ravel()
    for i in range(flat_in.size):
        flat_out[i] = _hyp2f1_scaled_scalar(p, q, float(flat_in[i]))
    return out


# ----------------------------------------------------------------------
# Dimensionless solution (s = gamma_dot / gamma_wall in [0, 1])
# ----------------------------------------------------------------------

def eta_tilde(s, rp: ReducedParameters, fluid: CarreauYasuda):
    """Reduced viscosity eta/eta_wall as a function of s, Eq. (9)."""
    s = np.asarray(s, dtype=float)
    return rp.etainf_t + (rp.eta0_t - rp.etainf_t) * _cy_factor(
        rp.lam_t * s, fluid.n, fluid.a
    )


def r_tilde(s, rp: ReducedParameters, fluid: CarreauYasuda):
    """Reduced radial position r/R as a function of s, Eq. (8):  r_t = s*eta_t(s)."""
    return np.asarray(s, dtype=float) * eta_tilde(s, rp, fluid)


def Phi(s, rp: ReducedParameters, fluid: CarreauYasuda):
    """Phi(s) = s^2 2F1[2/a, (1-n)/a; (a+2)/a; -(lam_t s)^a], Eq. (19)."""
    s_arr = np.asarray(s, dtype=float)
    if np.any(s_arr < 0.0):
        raise ValueError("s must be non-negative")
    a, n = fluid.a, fluid.n
    p = 2.0 / a
    q = (1.0 - n) / a
    out = np.zeros_like(s_arr, dtype=float)
    pos = s_arr > 0.0
    if np.any(pos):
        sp = s_arr[pos]
        log_u = a * np.log(rp.lam_t * sp)
        fac = _cy_factor(rp.lam_t * sp, n, a)
        out[pos] = (sp ** 2) * fac * _hyp2f1_scaled(p, q, log_u)
    return out


def _scaled_phi_term(s, rp: ReducedParameters, fluid: CarreauYasuda):
    """Overflow-free (eta0_t - etainf_t) * Phi(s) = s^2 * (eta_t(s) - etainf_t) * H(2/a, (1-n)/a; u)."""
    s_arr = np.asarray(s, dtype=float)
    if np.any(s_arr < 0.0):
        raise ValueError("s must be non-negative")
    a, n = fluid.a, fluid.n
    p = 2.0 / a
    q = (1.0 - n) / a
    out = np.zeros_like(s_arr, dtype=float)
    pos = s_arr > 0.0
    if np.any(pos):
        sp = s_arr[pos]
        log_u = a * np.log(rp.lam_t * sp)
        # (eta0_t - etainf_t) * (1 + (lam_t s)^a)^((n-1)/a) = eta_t(s) - etainf_t
        eta_diff = (rp.eta0_t - rp.etainf_t) * _cy_factor(rp.lam_t * sp, n, a)
        out[pos] = (sp ** 2) * eta_diff * _hyp2f1_scaled(p, q, log_u)
    return out


def w(s, rp: ReducedParameters, fluid: CarreauYasuda):
    """w(s) = 1/2 (eta0_t - etainf_t)[Phi(1) - Phi(s)] + 1/2 etainf_t (1 - s^2), Eq. (18)."""
    s_arr = np.asarray(s, dtype=float)
    a, n = fluid.a, fluid.n
    # At s = 1: (eta0_t - etainf_t) * (1 + lam_t^a)^((n-1)/a) == 1 - etainf_t identically
    phi1_scaled = (1.0 - rp.etainf_t) * _hyp2f1_scaled_scalar(
        2.0 / a, (1.0 - n) / a, a * math.log(rp.lam_t)
    )
    phis_scaled = _scaled_phi_term(s_arr, rp, fluid)
    return 0.5 * (phi1_scaled - phis_scaled) + 0.5 * rp.etainf_t * (1.0 - s_arr ** 2)


def u_tilde(s, rp: ReducedParameters, fluid: CarreauYasuda):
    """Reduced velocity u/(R gamma_wall) from the parametric solution, Eq. (22)."""
    s_arr = np.asarray(s, dtype=float)
    return 1.0 - s_arr * r_tilde(s_arr, rp, fluid) - w(s_arr, rp, fluid)


def u_max_tilde(rp: ReducedParameters, fluid: CarreauYasuda) -> float:
    """Reduced maximum (centreline) velocity, Eq. (23)."""
    a, n = fluid.a, fluid.n
    phi1_scaled = (1.0 - rp.etainf_t) * _hyp2f1_scaled_scalar(
        2.0 / a, (1.0 - n) / a, a * math.log(rp.lam_t)
    )
    return float(1.0 - 0.5 * phi1_scaled - 0.5 * rp.etainf_t)


def u_avg_tilde(rp: ReducedParameters, fluid: CarreauYasuda) -> float:
    """Reduced average velocity, Eq. (31), with I1, I2, I3 of Eqs. (28)-(30)."""
    a, n = fluid.a, fluid.n
    p = 4.0 / a
    log_u = a * math.log(rp.lam_t)
    ei = rp.etainf_t
    one_m_ei = 1.0 - ei

    # By Pfaff's transformation and eta_t(1) = 1:
    #   I1 = (1 - ei)^3 * H(4/a, 3(1-n)/a; log_u)
    #   I2 = (1 - ei)^2 * ei * H(4/a, 2(1-n)/a; log_u)
    #   I3 = (1 - ei) * ei^2 * H(4/a, 1(1-n)/a; log_u)
    I1 = (one_m_ei ** 3) * _hyp2f1_scaled_scalar(p, 3.0 * (1.0 - n) / a, log_u)
    total = I1
    if ei > 0.0:
        I2 = (one_m_ei ** 2) * ei * _hyp2f1_scaled_scalar(p, 2.0 * (1.0 - n) / a, log_u)
        I3 = one_m_ei * (ei ** 2) * _hyp2f1_scaled_scalar(p, (1.0 - n) / a, log_u)
        total += 3.0 * I2 + 3.0 * I3 + ei ** 3
    return float((1.0 / 3.0) * (1.0 - 0.25 * total))


# ----------------------------------------------------------------------
# Dimensional results
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class PipeFlowResult:
    """Integral quantities of the flow for one (G, R, fluid)."""

    G: float            # pressure drop per unit length [Pa/m]
    R: float            # tube radius [m]
    gamma_wall: float   # wall shear rate [1/s]
    eta_wall: float     # viscosity at the wall [Pa s]
    tau_wall: float     # wall shear stress [Pa]
    u_max: float        # centreline velocity [m/s]
    u_avg: float        # average velocity [m/s]
    Q: float            # volume flow rate [m^3/s]
    u_max_tilde: float  # reduced centreline velocity (0.5 in the Newtonian limit)
    u_avg_tilde: float  # reduced average velocity (0.25 in the Newtonian limit)

    @property
    def ratio(self) -> float:
        """u_max / u_avg: 2 for Newtonian, (3n+1)/(n+1) in the power-law (eta_inf=0) limit."""
        return self.u_max / self.u_avg


def solve_pipe_flow(G: float, R: float, fluid: CarreauYasuda) -> PipeFlowResult:
    """Wall quantities, u_max, u_avg and Q for a given pressure gradient.

    Steps: solve Eq. (4) -> Table 1 scalings -> Eqs. (23) and (31).
    """
    return _result_from_reduced(G, R, fluid, reduced_parameters(G, R, fluid))


def _result_from_reduced(G: float, R: float, fluid: CarreauYasuda,
                         rp: ReducedParameters) -> PipeFlowResult:
    """Dimensional integral quantities from an already-solved set of reduced parameters."""
    umt = u_max_tilde(rp, fluid)
    uat = u_avg_tilde(rp, fluid)
    scale = R * rp.gamma_wall                      # velocity scale [m/s]
    return PipeFlowResult(
        G=G, R=R,
        gamma_wall=rp.gamma_wall, eta_wall=rp.eta_wall,
        tau_wall=wall_shear_stress(G, R),
        u_max=scale * umt, u_avg=scale * uat,
        Q=np.pi * R**3 * rp.gamma_wall * uat,      # Eq. (24)
        u_max_tilde=umt, u_avg_tilde=uat,
    )


@dataclass(frozen=True)
class VelocityProfile:
    """Radial distributions for one (G, R, fluid), all arrays over s in [0, 1].

    s        : reduced shear rate (the parameter of Eq. (22))
    r        : radial position [m]
    u        : axial velocity [m/s]
    gamma    : local shear rate [1/s]
    eta      : local viscosity [Pa s]
    tau      : local shear stress [Pa]
    r_tilde  : r / R
    u_tilde  : u / (R gamma_wall)
    """

    s: np.ndarray
    r: np.ndarray
    u: np.ndarray
    gamma: np.ndarray
    eta: np.ndarray
    tau: np.ndarray
    r_tilde: np.ndarray
    u_tilde: np.ndarray
    result: PipeFlowResult


def _make_s_grid(n_points: int, lam_t: float) -> np.ndarray:
    """Graded s-grid on [0, 1] resolving the zero-shear core, knee s~1/lam_t, and wall."""
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    if n_points == 2:
        return np.array([0.0, 1.0])
    if lam_t <= 50.0 or n_points < 20:
        return np.linspace(0.0, 1.0, n_points) ** 3
    n_log = max(4, n_points // 3)
    n_lin = n_points - n_log
    s_start = min(max(1e-3 / lam_t, 1e-100), 1e-4)
    s_mid = 0.05
    s_log = np.geomspace(s_start, s_mid, n_log, endpoint=False)
    s_log[0] = 0.0
    s_lin = np.linspace(s_mid, 1.0, n_lin)
    return np.concatenate([s_log, s_lin])


def velocity_profile(G: float, R: float, fluid: CarreauYasuda,
                     n_points: int = 400) -> VelocityProfile:
    """Parametric velocity distribution, Eq. (22), in dimensional form.

    The parameter grid ``s`` is graded toward ``s = 0`` (resolving the zero-shear
    core around ``s ~ 1/lam_t``) while remaining dense near the wall ``s = 1``.
    Use ``numpy.interp(r_query, profile.r, profile.u)`` for a uniform radial grid.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    rp = reduced_parameters(G, R, fluid)
    res = _result_from_reduced(G, R, fluid, rp)
    s = _make_s_grid(n_points, rp.lam_t)
    rt = r_tilde(s, rp, fluid)
    ut = u_tilde(s, rp, fluid)
    # Clamp numerical roundoff at the wall endpoint s = 1
    rt[-1] = 1.0
    ut[-1] = 0.0
    gamma = s * rp.gamma_wall
    return VelocityProfile(
        s=s, r=R * rt, u=R * rp.gamma_wall * ut,
        gamma=gamma, eta=fluid.viscosity(gamma), tau=res.tau_wall * rt,
        r_tilde=rt, u_tilde=ut, result=res,
    )


def flow_rate_curve(G_values, R: float, fluid: CarreauYasuda) -> dict:
    """Q, u_avg, u_max, gamma_wall, ... over an array (or scalar) of pressure gradients.

    Returns a dict of equal-length numpy arrays keyed by the field names of
    ``PipeFlowResult`` plus ``ratio``.
    """
    G_arr = np.atleast_1d(np.asarray(G_values, dtype=float))
    results = [solve_pipe_flow(float(G), R, fluid) for G in G_arr]
    fields = ["G", "R", "gamma_wall", "eta_wall", "tau_wall",
              "u_max", "u_avg", "Q", "u_max_tilde", "u_avg_tilde"]
    out = {f: np.array([getattr(r, f) for r in results], dtype=float) for f in fields}
    out["ratio"] = out["u_max"] / out["u_avg"] if len(results) else np.array([], dtype=float)
    return out


def pressure_gradient_from_flow_rate(Q: float, R: float, fluid: CarreauYasuda) -> float:
    """Inverse problem: the pressure gradient G [Pa/m] that delivers a flow rate Q [m^3/s].

    Useful for capillary rheometry.  Solves in log(G) space so relative accuracy
    is preserved even when strong shear-thinning makes G << G_Newtonian(eta0).
    """
    if not (math.isfinite(Q) and Q > 0.0):
        raise ValueError("Q must be finite and positive")
    if not (math.isfinite(R) and R > 0.0):
        raise ValueError("R must be finite and positive")

    G_hi = 8.0 * fluid.eta0 * Q / (np.pi * R**4)          # Newtonian with eta0
    if fluid.n == 1.0:
        return float(G_hi)

    log_Q = math.log(Q)

    def log_residual(log_G: float) -> float:
        return math.log(solve_pipe_flow(math.exp(log_G), R, fluid).Q) - log_Q

    log_hi = math.log(G_hi) + 1e-12
    if fluid.eta_inf > 0.0:
        G_lo = 8.0 * fluid.eta_inf * Q / (np.pi * R**4)   # Newtonian with eta_inf
        log_lo = math.log(G_lo) - 1e-12
    else:
        log_lo = log_hi - 2.0
        step = 2.0
        while log_residual(log_lo) > 0.0:
            log_lo -= step
            step *= 1.5
            if log_lo < -700.0:
                raise OverflowError("pressure gradient underflows float64 range")

    log_G = brentq(log_residual, log_lo, log_hi, xtol=1e-13, rtol=1e-13, maxiter=500)
    return math.exp(log_G)
