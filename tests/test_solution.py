"""Comprehensive checks on the analytical solution, edge cases, and web JS parity."""

import doctest
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cy_pipeflow  # noqa: E402
from cy_pipeflow import (  # noqa: E402
    CarreauYasuda,
    EXAMPLE_FLUID,
    flow_rate_curve,
    pressure_gradient_from_flow_rate,
    reduced_parameters,
    solve_pipe_flow,
    u_tilde,
    velocity_profile,
    wall_shear_rate,
)
from cy_pipeflow.numerical import (  # noqa: E402
    u_avg_tilde_numerical,
    u_max_tilde_numerical,
    u_tilde_numerical,
)

R = 0.01
FLUIDS = [
    EXAMPLE_FLUID,
    CarreauYasuda(eta0=1400.0, eta_inf=5.0, lam=1.6, n=0.2, a=1.25),   # eta_inf > 0
    CarreauYasuda(eta0=50.0, eta_inf=0.1, lam=0.5, n=0.4, a=2.0),      # Carreau (a = 2)
    CarreauYasuda(eta0=10.0, eta_inf=0.0, lam=0.3, n=0.6, a=0.4),      # Cross-like (a = 1-n)
]


def test_wall_shear_rate_satisfies_eq4():
    for f in FLUIDS:
        for G in [1e3, 1e5, 1e7]:
            gw = wall_shear_rate(G, R, f)
            assert np.isclose(float(f.shear_stress(gw)), 0.5 * G * R, rtol=1e-11)


@pytest.mark.parametrize("fluid", FLUIDS)
@pytest.mark.parametrize("G", [1e3, 3e5, 3e6])
def test_hypergeometric_matches_quadrature(fluid, G):
    rp = reduced_parameters(G, R, fluid)
    res = solve_pipe_flow(G, R, fluid)
    assert np.isclose(res.u_max_tilde, u_max_tilde_numerical(rp, fluid), rtol=1e-9)
    assert np.isclose(res.u_avg_tilde, u_avg_tilde_numerical(rp, fluid), rtol=1e-9)
    s = np.linspace(0, 1, 25)
    assert np.allclose(u_tilde(s, rp, fluid), u_tilde_numerical(s, rp, fluid), atol=1e-10)


def test_newtonian_limit_at_small_G():
    res = solve_pipe_flow(1.0, R, EXAMPLE_FLUID)          # lambda*gamma_w << 1
    assert np.isclose(res.u_max_tilde, 0.5, rtol=1e-5)
    assert np.isclose(res.u_avg_tilde, 0.25, rtol=1e-5)
    assert np.isclose(res.ratio, 2.0, rtol=1e-5)
    assert np.isclose(res.Q, np.pi * R**4 * 1.0 / (8 * EXAMPLE_FLUID.eta0), rtol=1e-4)


def test_exact_newtonian_n_equals_1_never_fails():
    rng = np.random.default_rng(123)
    for i in range(100):
        eta0 = 10.0 ** rng.uniform(-3, 4)
        eta_inf = 0.0 if i % 2 == 0 else eta0 * rng.uniform(0.0, 0.99)
        f = CarreauYasuda(eta0=eta0, eta_inf=eta_inf, lam=10.0 ** rng.uniform(-3, 3),
                          n=1.0, a=10.0 ** rng.uniform(-0.7, 1.0))
        r_tube = 10.0 ** rng.uniform(-4, 0)
        G = 10.0 ** rng.uniform(-2, 8)
        res = solve_pipe_flow(G, r_tube, f)
        assert np.isclose(res.gamma_wall, 0.5 * G * r_tube / eta0, rtol=1e-13)
        assert np.isclose(res.u_max_tilde, 0.5, rtol=1e-13)
        assert np.isclose(res.u_avg_tilde, 0.25, rtol=1e-13)
        assert np.isclose(res.ratio, 2.0, rtol=1e-13)
        G_back = pressure_gradient_from_flow_rate(res.Q, r_tube, f)
        assert np.isclose(G_back, G, rtol=1e-12)


@pytest.mark.parametrize(
    "a,n,eta_inf,G",
    [
        (1.5, 0.5, 0.0, 1e6),               # exact integer (2-(1-n))/a = 1
        (3.0, 0.5, 0.0, 1e5),               # exact integer (4-2(1-n))/a = 1 with eta_inf=0
        (3.0, 0.5, 0.1, 1e5),               # exact integer (4-2(1-n))/a = 1 with eta_inf>0
        (3.0, 2.0 / 3.0, 0.0, 1e5),         # exact integer (4-3(1-n))/a = 1
        (2.0, 1.0 / 3.0, 0.0, 1e5),         # Carreau integer resonance
        (2.0, 1.0 / 3.0 + 1e-12, 1.0, 1e4), # Carreau near-integer resonance
        (0.4, 0.6 + 1e-11, 1.0, 1e4),       # Cross-like near-integer resonance
        (0.1, 0.02, 0.0, 1e6),              # very small a and n
        (50.0, 0.2, 0.0, 1e7),              # very large a (would overflow (lam*g)^a)
    ],
)
def test_hyp2f1_resonances_and_extreme_parameters(a, n, eta_inf, G):
    f = CarreauYasuda(eta0=100.0, eta_inf=eta_inf, lam=1.0, n=n, a=a)
    rp = reduced_parameters(G, R, f)
    res = solve_pipe_flow(G, R, f)
    assert np.isfinite(res.u_max_tilde) and np.isfinite(res.u_avg_tilde)
    assert np.isclose(res.u_max_tilde, u_max_tilde_numerical(rp, f), rtol=1e-10)
    assert np.isclose(res.u_avg_tilde, u_avg_tilde_numerical(rp, f), rtol=1e-10)


def test_power_law_limit_at_large_G():
    f = EXAMPLE_FLUID
    res = solve_pipe_flow(2e7, R, f)
    assert np.isclose(res.ratio, f.power_law_ratio, rtol=1e-4)


def test_eta_inf_positive_returns_to_newtonian_ratio_at_high_G():
    f = CarreauYasuda(eta0=1400.0, eta_inf=5.0, lam=1.6, n=0.2, a=1.25)
    c = flow_rate_curve([1e3, 3.5e5, 1e9], R, f)
    assert c["ratio"][0] > 1.99
    assert c["ratio"][1] < 1.55
    assert c["ratio"][2] > 1.99


def test_flow_rate_inversion_roundtrip():
    for f in FLUIDS:
        for G in [2e4, 5e5]:
            Q = solve_pipe_flow(G, R, f).Q
            assert np.isclose(pressure_gradient_from_flow_rate(Q, R, f), G, rtol=1e-9)


def test_extreme_tiny_shear_rate_and_large_Q_inversion():
    # Very small gamma_w where fixed absolute xtol=1e-14 would previously terminate early
    f_tiny = CarreauYasuda(eta0=1e6, eta_inf=0.0, lam=1e17, n=0.2, a=1.25)
    gw = wall_shear_rate(1e-6, 1e-4, f_tiny)
    assert np.isclose(float(f_tiny.shear_stress(gw)), 0.5e-10, rtol=1e-12)

    # Very large Q where G_true < 1e-12 * G_Newtonian(eta0)
    f_strong = CarreauYasuda(eta0=1400.0, eta_inf=0.0, lam=1.6, n=0.05, a=1.25)
    for Q in [1e-2, 10.0, 1e8]:
        G_inv = pressure_gradient_from_flow_rate(Q, R, f_strong)
        assert np.isclose(solve_pipe_flow(G_inv, R, f_strong).Q, Q, rtol=1e-10)


def test_profile_boundary_values_and_core_resolution():
    prof = velocity_profile(0.6e6, R, EXAMPLE_FLUID)
    assert prof.r[0] == 0.0 and np.isclose(prof.r[-1], R)
    assert np.isclose(prof.u[-1], 0.0, atol=1e-14)
    assert np.isclose(prof.u[0], prof.result.u_max)
    assert np.all(np.diff(prof.r) > 0) and np.all(np.diff(prof.u) <= 1e-15)
    # Graded s-grid must finely resolve the zero-shear core (no 20% first-step jump)
    assert prof.r_tilde[1] < 1e-3
    assert np.max(np.diff(prof.r_tilde)) < 0.02
    # Fig. 3 of the paper: reduced centreline velocity about 0.1686
    assert abs(prof.result.u_max_tilde - 0.1686) < 5e-4


def test_flow_rate_curve_scalar_and_empty():
    c1 = flow_rate_curve(0.6e6, R, EXAMPLE_FLUID)
    assert len(c1["Q"]) == 1
    assert np.isclose(c1["Q"][0], solve_pipe_flow(0.6e6, R, EXAMPLE_FLUID).Q)
    c0 = flow_rate_curve([], R, EXAMPLE_FLUID)
    assert len(c0["Q"]) == 0 and len(c0["ratio"]) == 0


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=1.0, eta_inf=2.0, lam=1.0, n=0.5, a=2.0)
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=1.0, eta_inf=0.0, lam=-1.0, n=0.5, a=2.0)
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=1.0, eta_inf=0.0, lam=1.0, n=1.5, a=2.0)    # shear-thickening rejected
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=1.0, eta_inf=float("nan"), lam=1.0, n=0.5, a=2.0)
    with pytest.raises(ValueError):
        CarreauYasuda(eta0=float("inf"), eta_inf=0.0, lam=1.0, n=0.5, a=2.0)
    with pytest.raises(ValueError):
        wall_shear_rate(float("nan"), R, EXAMPLE_FLUID)
    with pytest.raises(ValueError):
        pressure_gradient_from_flow_rate(1e-4, 0.0, EXAMPLE_FLUID)
    with pytest.raises(ValueError):
        pressure_gradient_from_flow_rate(float("nan"), R, EXAMPLE_FLUID)
    with pytest.raises(ValueError):
        velocity_profile(1e5, R, EXAMPLE_FLUID, n_points=1)


def test_package_doctest():
    res = doctest.testmod(cy_pipeflow)
    assert res.failed == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_web_calculator_matches_python():
    html_path = os.path.join(_REPO_ROOT, "web", "index.html")
    js = r"""
    const fs = require("fs"), vm = require("vm");
    const html = fs.readFileSync(process.argv[1], "utf8");
    const m = html.match(/<script id="core">([\s\S]*?)<\/script>/);
    const ctx = { Math, Float64Array, Number, Error };
    vm.createContext(ctx);
    vm.runInContext(m[1] + "\nthis.CY = CY;", ctx);
    const CY = ctx.CY;
    const R = 0.01;
    let rejected = false;
    try { CY.integral(1e4, R, { eta0: 10, etainf: 0, lam: 1, n: 1.5, a: 2 }); } catch { rejected = true; }
    const cases = [
      { f: { eta0: 1400, etainf: 0, lam: 1.6, n: 0.2, a: 1.25 }, G: 0.6e6 },
      { f: { eta0: 1400, etainf: 0, lam: 1.6, n: 0.2, a: 1.25 }, G: 1e7 },
      { f: { eta0: 1400, etainf: 5, lam: 1.6, n: 0.2, a: 1.25 }, G: 3e6 },
      { f: { eta0: 10, etainf: 0, lam: 1.0, n: 1.0, a: 2.0 }, G: 1e4 },
      { f: { eta0: 100, etainf: 0, lam: 1.0, n: 0.5, a: 1.5 }, G: 1e6 },
      { f: { eta0: 1000, etainf: 0, lam: 10.0, n: 0.2, a: 50.0 }, G: 1e7 },
    ];
    const results = cases.map(c => {
      const r = CY.integral(c.G, R, c.f);
      const Ginv = CY.pressureGradientFromQ(r.Q, R, c.f);
      return { f: c.f, G: c.G, gw: r.gammaWall, umt: r.uMaxT, uat: r.uAvgT, Ginv };
    });
    console.log(JSON.stringify({ rejected, results }));
    """
    proc = subprocess.run(["node", "-e", js, html_path], capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    assert payload["rejected"] is True
    for item in payload["results"]:
        fd = item["f"]
        f = CarreauYasuda(fd["eta0"], fd["etainf"], fd["lam"], fd["n"], fd["a"])
        py = solve_pipe_flow(item["G"], R, f)
        assert np.isclose(item["gw"], py.gamma_wall, rtol=1e-11)
        assert np.isclose(item["umt"], py.u_max_tilde, rtol=1e-11)
        assert np.isclose(item["uat"], py.u_avg_tilde, rtol=1e-11)
        assert np.isclose(item["Ginv"], item["G"], rtol=1e-10)
