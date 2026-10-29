# CCSN — 1D Stellar Hydrodynamics Simulation

An experimental Python numerical hydrodynamics solver developed to explore **core-collapse supernova (CCSN) physics** and related shock-wave problems. The project solves the one-dimensional Euler equations using a finite-volume approach, with optional spherical-geometry and self-gravity source terms.

> **Status:** Research/learning prototype. This is not a validated, complete core-collapse supernova model; it does not include detailed neutrino transport or realistic stellar microphysics.

## Numerical methods

- **HLLC approximate Riemann solver** for numerical fluxes
- **MUSCL piecewise-linear reconstruction** with a van Leer slope limiter
- **MUSCL–Hancock predictor** for time evolution of reconstructed interface states
- **Second-order Runge–Kutta (RK2)** integration of source terms
- **Operator splitting** between hydrodynamic flux updates and source terms
- **CFL-based adaptive time steps**, ghost-cell boundary conditions, and density/pressure floors
- **Numba JIT compilation** for performance-critical computations

The evolved conservative variables are density, momentum density, and total energy density.

## Initial conditions and test cases

The repository contains two initialization modes:

| Script | Purpose | Source-term function |
| --- | --- | --- |
| `lane_emden.py` | Generates a polytropic stellar profile from the Lane–Emden equation | `source_term_star` (spherical geometry and self-gravity) |
| `sedov_taylor.py` | Sets up a blast-wave test | `source_term_sphere` (spherical geometry without self-gravity) |

Select the initialization function and matching source-term function in `solver.py` by switching the relevant commented lines. The repository currently defaults to the Lane–Emden setup.

## Running the simulation

Requires Python with **NumPy**, **Numba**, and **Matplotlib**. To export the animation as an MP4, Matplotlib also needs a working video writer such as **FFmpeg**.

```bash
pip install numpy numba matplotlib
python solver.py
python render_data.py
```

The solver writes its output to `data_test.npz`, containing the radial grid, time values, and recorded density profiles. `render_data.py` reads this file and produces `animation.mp4`.

Adjust `iterations`, `frame_duty_cycle`, and other simulation parameters directly in `solver.py` before running. The default run may be computationally expensive.

## Files

| File | Purpose |
| --- | --- |
| `solver.py` | Hydrodynamic solver, source terms, time stepping, and data output |
| `lane_emden.py` | Polytropic stellar initial conditions |
| `sedov_taylor.py` | Blast-wave initial conditions |
| `render_data.py` | Density-profile animation |

## Example output

The repository includes an illustration of the simulation output:

<img width="1697" height="1267" alt="Example simulation output" src="https://github.com/user-attachments/assets/0148eb69-6166-43c9-864a-373933ad5575" />

## Scope

The project focuses on implementing and experimenting with numerical methods for compressible hydrodynamics and stellar models. Quantitative astrophysical conclusions require further physical modeling and numerical validation.
