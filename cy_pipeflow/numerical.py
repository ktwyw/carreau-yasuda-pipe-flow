"""Independent numerical solutions, used only to validate the hypergeometric formulas.

These integrate Eqs. (17) and (26) directly with adaptive quadrature and
never touch ``hyp2f1``.  They are what the *points* in Fig. 2 and the dashed
line in Fig. 3(b) of the paper stand for.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from .model import CarreauYasuda, ReducedParameters
from .solution import eta_tilde, r_tilde


def _quad_breakpoints(a: float, b: float, lam_t: float) -> list[float]:
    """Return breakpoints near s = 1/lam_t inside (a, b) so quad never misses a narrow plateau."""
    if lam_t <= 1.0:
        return []
    pts = []
    for mult in (0.1, 1.0, 10.0):
        p = mult / lam_t
        if a < p < b:
            pts.append(p)
    return pts


def w_numerical(s: float, rp: ReducedParameters, fluid: CarreauYasuda) -> float:
    """w(s) = integral_s^1 xi eta_t(xi) dxi, Eq. (17), by quadrature."""
    s_val = float(s)
    if s_val >= 1.0:
        return 0.0
    pts = _quad_breakpoints(s_val, 1.0, rp.lam_t)
    val, _ = quad(lambda xi: xi * float(eta_tilde(xi, rp, fluid)), s_val, 1.0,
                  points=pts, epsabs=1e-13, epsrel=1e-13, limit=200)
    return val


def u_tilde_numerical(s, rp: ReducedParameters, fluid: CarreauYasuda):
    """Reduced velocity using the numerical w(s); vectorised over s."""
    s_arr = np.asarray(s, dtype=float)
    if s_arr.ndim == 0:
        wn = w_numerical(float(s_arr), rp, fluid)
        return np.asarray(1.0 - float(s_arr) * float(r_tilde(s_arr, rp, fluid)) - wn, dtype=float)
    wn = np.array([w_numerical(float(si), rp, fluid) for si in s_arr.ravel()], dtype=float).reshape(s_arr.shape)
    return 1.0 - s_arr * r_tilde(s_arr, rp, fluid) - wn


def u_max_tilde_numerical(rp: ReducedParameters, fluid: CarreauYasuda) -> float:
    """u_max_t = 1 - w(0) by quadrature."""
    return 1.0 - w_numerical(0.0, rp, fluid)


def u_avg_tilde_numerical(rp: ReducedParameters, fluid: CarreauYasuda) -> float:
    """u_avg_t = (1/3)[1 - integral_0^1 r_t(s)^3 ds], Eq. (26), by quadrature."""
    pts = _quad_breakpoints(0.0, 1.0, rp.lam_t)
    val, _ = quad(lambda s: float(r_tilde(s, rp, fluid)) ** 3, 0.0, 1.0,
                  points=pts, epsabs=1e-13, epsrel=1e-13, limit=200)
    return (1.0 / 3.0) * (1.0 - val)
