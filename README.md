# Carreau–Yasuda pipe flow

Analytical solution of the steady, isothermal, laminar flow of a shear-thinning
Carreau–Yasuda fluid ($0 < n \le 1$) in a straight circular tube (the
"Hagen–Poiseuille flow of a Carreau–Yasuda fluid"), as a Python package,
command-line scripts, publication-grade graphics, and a browser calculator.

> Y. Wang, *Steady isothermal flow of a Carreau–Yasuda model fluid in a straight
> circular tube*, J. Non-Newtonian Fluid Mech. **310** (2022) 104937.
> <https://doi.org/10.1016/j.jnnfm.2022.104937>

The velocity distribution (Eq. 22) and the average velocity (Eq. 31) are
closed-form expressions in the Gauss hypergeometric function ₂F₁; the only
numerical step is solving one nonlinear equation for the wall shear rate (Eq. 4).

**Browser calculator (no installation):** <https://ktwyw.github.io/carreau-yasuda-pipe-flow/web/>

<p align="center"><img src="figures/velocity_profile.png" width="940" alt="velocity, shear-rate and viscosity profiles at G = 0.6 MPa/m"></p>

## What is here

| Path | Purpose |
|---|---|
| `cy_pipeflow/` | Library: fluid model and log-space wall shear rate (`model.py`), overflow-free hypergeometric solution and dimensional API (`solution.py`), adaptive quadrature cross-checks (`numerical.py`) |
| `scripts/reproduce_paper_figures.py` | Regenerates annotated Figs. 1–3 of the paper into `figures/` |
| `scripts/showcase_figures.py` | Generates four publication-grade multi-panel gallery figures (2-D split-disk cross sections, parametric study, dimensionless rheometry charts, and equal-*Q* 3-D velocity/viscosity domes) |
| `scripts/flow_rate_curve.py` | Volume flow rate (plus u<sub>avg</sub>, γ̇<sub>wall</sub>, u<sub>max</sub>/u<sub>avg</sub>) vs. pressure gradient for any fluid and range of G |
| `scripts/velocity_profile.py` | Velocity, shear-rate and viscosity profiles at one pressure gradient |
| `scripts/dome_animation.py` | Animated 3-D "dome" of the profile as G sweeps up, for lectures |
| `web/index.html` | Browser calculator, live at [ktwyw.github.io/carreau-yasuda-pipe-flow/web](https://ktwyw.github.io/carreau-yasuda-pipe-flow/web/) |
| `tests/` | `pytest` suite: quadrature closure, Newtonian & power-law limits, hypergeometric resonances, overflow/inversion edge cases, doctests, and JS parity |
| `figures/` | Sample output of every script |

## Installation

```bash
git clone https://github.com/ktwyw/carreau-yasuda-pipe-flow.git
cd carreau-yasuda-pipe-flow
pip install -e .                 # core library (numpy, scipy)
pip install -e ".[scripts]"      # also matplotlib for plotting scripts
pip install -e ".[all]"          # matplotlib, pillow (GIFs), and pytest
pytest                           # full verification suite (incl. JS parity if Node.js is installed)
```

The scripts also run without installing anything beyond `requirements.txt`
(they add the repository root to `sys.path` themselves).

## Command-line use

All scripts take the same fluid and tube options. The defaults are the paper's
example fluid (η₀ = 1400 Pa·s, η∞ = 0, λ = 1.6 s, n = 0.2, a = 1.25) in a tube
of radius R = 0.01 m. Pressure gradients G are in Pa/m (1 MPa/m = 1e6 Pa/m).
Add `--help` to any script for the full list.

```bash
# 1. Paper figures -> figures/fig1.png, fig2.png, fig3.png
python scripts/reproduce_paper_figures.py

# 2. Publication showcase gallery -> figures/showcase_*.png
python scripts/showcase_figures.py

# 3. Flow rate vs pressure gradient over a range of G, with a CSV of every quantity
python scripts/flow_rate_curve.py --gmin 5e3 --gmax 1e6 --num 100 --log --csv Q_vs_G.csv

# 4. Velocity profile at G = 0.6 MPa/m (the conditions of Fig. 3), with the Fig. 3(a) construction
python scripts/velocity_profile.py --G 6e5 --terms

# Your own shear-thinning fluid in a 2 mm capillary
python scripts/velocity_profile.py --eta0 50 --eta-inf 0.1 --lam 0.5 --n 0.4 --a 2 --radius 0.002 --G 2e6
python scripts/flow_rate_curve.py   --eta0 50 --eta-inf 0.1 --lam 0.5 --n 0.4 --a 2 --radius 0.002 --gmin 1e4 --gmax 1e7 --log

# Lecture animation: u/(R γ̇_wall) on a fixed scale, or --normalized for u/u_max (shape only)
python scripts/dome_animation.py --normalized
```

<p align="center"><img src="figures/flow_rate_curve.png" width="760" alt="flow curve"><br>
<img src="figures/dome_animation_normalized.gif" width="440" alt="dome animation"></p>

## Graphical gallery

Beyond reproducing Figs. 1–3 of the paper, `scripts/showcase_figures.py` produces
publication-grade visualisations of the physics and dimensionless design space:

### Transition from parabolic flow to a viscous plug core
<p align="center"><img src="figures/showcase_profile_evolution.png" width="900" alt="Parabolic to plug flow evolution and split-disk pipe cross sections"></p>

### 3-D velocity domes at equal flow rate (coloured by local viscosity contrast)
<p align="center"><img src="figures/showcase_3d_comparison.png" width="940" alt="Equal-Q 3-D velocity domes coloured by local viscosity"></p>

### Parametric study of *n*, *a*, and η<sub>∞</sub>/η<sub>0</sub>
<p align="center"><img src="figures/showcase_parameter_study.png" width="940" alt="Parametric study of Carreau-Yasuda pipe flow"></p>

### Universal dimensionless regime map & capillary-rheometry charts
<p align="center"><img src="figures/showcase_universal_map.png" width="940" alt="Universal dimensionless design map and Weissenberg-Rabinowitsch correction"></p>

## Reproduced paper figures

| Fig. 1 | Fig. 2 | Fig. 3 |
|---|---|---|
| ![](figures/fig1.png) | ![](figures/fig2.png) | ![](figures/fig3.png) |

## Library use

```python
from cy_pipeflow import (CarreauYasuda, solve_pipe_flow, velocity_profile,
                         flow_rate_curve, pressure_gradient_from_flow_rate)

fluid = CarreauYasuda(eta0=1400.0, eta_inf=0.0, lam=1.6, n=0.2, a=1.25)  # Pa·s, Pa·s, s, -, -
R = 0.01                                                                 # m

res = solve_pipe_flow(G=0.6e6, R=R, fluid=fluid)      # G in Pa/m
res.gamma_wall, res.u_max, res.u_avg, res.Q, res.ratio
# -> 296.5 s^-1, 0.500 m/s, 0.372 m/s, 1.169e-4 m^3/s, 1.343

prof  = velocity_profile(0.6e6, R, fluid)             # prof.r [m], prof.u [m/s], prof.gamma, prof.eta, prof.tau
curve = flow_rate_curve([1e4, 1e5, 1e6], R, fluid)    # dict of arrays: Q, u_avg, u_max, gamma_wall, ratio, ...
G = pressure_gradient_from_flow_rate(Q=1e-4, R=R, fluid=fluid)   # inverse problem, e.g. capillary rheometry
```

The dimensionless building blocks of the paper are exported with their equation
numbers in the docstrings: `reduced_parameters` (Table 1, Eq. 6), `eta_tilde` (9),
`r_tilde` (8), `Phi` (19), `w` (18), `u_tilde` (22), `u_max_tilde` (23),
`u_avg_tilde` (31). `cy_pipeflow.numerical` integrates Eqs. (17) and (26)
directly, without `hyp2f1`; the test suite verifies agreement across standard,
Newtonian (`n = 1`), and resonant `(a, n)` cases.

## Browser calculator

**Try it online: <https://ktwyw.github.io/carreau-yasuda-pipe-flow/web/>** — nothing to install.

Enter the five Carreau–Yasuda parameters ($0 < n \le 1$, $0 \le \eta_\infty < \eta_0$) and the tube radius, then use the three tabs:

- **Viscosity curve** — η(γ̇) and the shear stress η(γ̇)·γ̇ of the fluid (Fig. 1 of the paper).
- **Flow rate vs. pressure gradient** — Q, u<sub>avg</sub>, γ̇<sub>wall</sub> and u<sub>max</sub>/u<sub>avg</sub> over any range of G, with CSV export and the inverse problem (the G that gives a specified Q).
- **Velocity profile** — u(r), the local shear rate and viscosity at one G, an optional rotatable 3-D surface, and the Fig. 3(a)-style construction of Eq. (22).

The same page is in this repository as `web/index.html`; download it and open it in
any browser to run it locally. All calculations run in your browser in
JavaScript using overflow-free log-space root finding and composite 5-point
Gauss–Legendre quadrature on 400 panels graded toward the zero-shear core
(*s* ~ 1/λ̃), reproducing the Python package to ~12+ significant figures. Only the
plotting library, Plotly.js, is loaded from a CDN (cdn.plot.ly, with jsDelivr as
a fallback).

If the page reports that the plotting library could not be loaded, it was opened
somewhere that blocks external scripts (an e-mail or chat preview, a locked-down
network). Open the file directly in a browser, or for fully offline use download
[plotly-2.35.2.min.js](https://cdn.plot.ly/plotly-2.35.2.min.js), save it as
`web/plotly.min.js` next to the page, and reload.

## Citing

If you use this code, the browser calculator, or the figures in your work, please cite the accompanying paper:

> Y. Wang, "Steady isothermal flow of a Carreau–Yasuda model fluid in a straight circular tube," *Journal of Non-Newtonian Fluid Mechanics* **310** (2022) 104937. <https://doi.org/10.1016/j.jnnfm.2022.104937>

```bibtex
@article{Wang2022CarreauYasudaPipe,
  author  = {Wang, Yanwei},
  title   = {Steady isothermal flow of a {Carreau--Yasuda} model fluid in a straight circular tube},
  journal = {Journal of Non-Newtonian Fluid Mechanics},
  volume  = {310},
  pages   = {104937},
  year    = {2022},
  doi     = {10.1016/j.jnnfm.2022.104937}
}
```

To cite the software itself, use the **Cite this repository** button on this page (from [`CITATION.cff`](CITATION.cff)), or:

```bibtex
@software{Wang2026cypipeflow,
  author  = {Wang, Yanwei},
  title   = {cy\_pipeflow: analytical {Hagen--Poiseuille} flow of a {Carreau--Yasuda} fluid},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/carreau-yasuda-pipe-flow}
}
```

## Author

**Yanwei Wang**, Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan · yanwei.wang@nu.edu.kz · [GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

Related: [carreau-yasuda-determinant-fit](https://github.com/ktwyw/carreau-yasuda-determinant-fit), [herschel-bulkley-determinant-fit](https://github.com/ktwyw/herschel-bulkley-determinant-fit), [hassager2021-filament-stretching](https://github.com/ktwyw/hassager2021-filament-stretching), [publication-figures](https://github.com/ktwyw/publication-figures)

## License

- Code (`cy_pipeflow/`, `scripts/`, `web/`, `tests/`): [MIT](LICENSE).
- Rendered figures in `figures/`: [CC BY 4.0](DATA_LICENSE.md).
