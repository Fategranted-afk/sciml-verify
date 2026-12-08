# `sciml-verify`

**Automated CI/CD Verification & Stability Audit Gate for Stiff ODE/PDE Solvers and Physics-Informed Neural Networks (PINNs)**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-brightgreen.svg)](pyproject.toml)
[![Dependencies: Zero Mandatory](https://img.shields.io/badge/dependencies-zero%20mandatory%20(auto--NumPy)-informational.svg)](pyproject.toml)
[![Open Source: Pure Research](https://img.shields.io/badge/status-Apache--2.0%20Open%20Source-success.svg)](LICENSE)

---

## Why `sciml-verify` Exists

In **Quantitative Systems Pharmacology (QSP / Biometrics)**, **Quantitative Finance**, and **Scientific Machine Learning**, neural surrogates (PINNs, Neural ODEs) and numerical integrators frequently achieve low MSE training loss while silently failing production physics and risk constraints:
- **Unit & Scaling Bugs**: Mixing rate constants (`nM^-1 day^-1` vs `uM^-1 hr^-1`) across multi-compartment ODEs.
- **Hidden Stiffness & Ringing**: Applying explicit `RK45` or non-L-stable Crank–Nicolson to stiff boundary layers ($|\lambda \Delta t| \gg 1$), causing unphysical negative concentrations or CFL blowup.
- **Non-Normal Transient Amplification**: All Jacobian eigenvalues satisfy $\operatorname{Re}(\lambda_k) < 0$ (asymptotically stable), yet the numerical abscissa $\mu_2(J) = \lambda_{\max}\!\left(\frac{J + J^T}{2}\right) > 0$ drives severe short-time perturbation blowup $\|e^{tJ}\|_2 \gg 1$.
- **Arbitrage & Invariant Drift**: Neural PDE option pricers leaking negative deep-OTM prices or violating mass/positivity conservation laws.

`sciml-verify` runs in **milliseconds with zero mandatory third-party dependencies** (pure-Python Householder Hessenberg QR, cyclic Jacobi, and scaling-and-squaring matrix exponential kernels, automatically accelerated when `numpy`/`scipy` are installed) and outputs machine-readable **JSON & Markdown `PASS`/`FAIL` certificates** directly in CI/CD.

---

## Verified Industry Benchmarks (Reproducible via `--benchmark all`)

All metrics below are generated deterministically by `python3 -m sciml_verify.cli --benchmark all`:

| Domain Benchmark | Model / Variant | SI Terms | Stiffness Ratio $\kappa(J)$ | $\alpha(J)$ / $\mu_2(J)$ | Peak Gain $\max_t\|e^{tJ}\|_2$ | Audit Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pharma QSP (3D Stiff TMDD PK/PD)** | L-Stable Implicit BDF Solver | `9/9 PASS` | **`3,231.56`** (`Stiff`) | `-0.122` / **`+108.48`** | **`1.543`** ($t=0.019$) | **`PASS`** ($L_\infty = 0.0$) |
| **Pharma QSP (3D Stiff TMDD PK/PD)** | Corrupted Smooth Neural Surrogate | `9/9 PASS` | `3,231.56` (`Stiff`) | `-0.122` / `+108.48` | `1.543` | **`FAIL`** (Negative receptor `R = -0.229 nM`, $L_2 = 61.03$) |
| **Quant Finance (Black–Scholes MOL PDE)** | 31-Node Crank–Nicolson MOL (`err=0.0321` vs exact BS) | `3/3 PASS` | **`1,591.90`** (`Stiff`) | `-0.063` / `-0.062` | `1.000` | **`PASS`** (No-arbitrage margin `+0.964`) |
| **Quant Finance (Black–Scholes MOL PDE)** | Arbitrage-Leaking Neural Pricer | `3/3 PASS` | `1,591.90` (`Stiff`) | `-0.063` / `-0.062` | `1.000` | **`FAIL`** (Negative OTM price `-0.450`, $L_2 = 5.95$) |
| **Dynamical Systems (Non-Normal Operator)** | Exact Feedforward Damped System | `3/3 PASS` | `2.00` | `-1.000` / **`+4.521`** | **`3.052`** ($t=0.665$) | **`PASS`** (Flags transient amplification risk) |

> **Real-World Catch Highlight**: During benchmark construction, `sciml-verify` immediately rejected an A-stable (non-L-stable) Trapezoidal solver on the stiff 3D TMDD initial binding boundary layer ($|\lambda_{\text{fast}} \Delta t| \approx 6.66 > 2$), flagging transient negative receptor ringing (`min R = -2.36 nM`) until upgraded to an L-stable implicit BDF scheme.

*(Note: All pharmaceutical benchmarks use canonical synthetic Mager–Krzyzanski differential equations with zero patient data and make no clinical assertions.)*

---

## Core Capabilities

1. **Exact SI Dimensional Algebra (`sciml_verify.dimensions`)**
   - 7-base exact rational SI vector `[M, L, T, I, Theta, N, J]` with `verify_ode_dimensions(...)` checking every additive RHS term against `state_dim / time_dim`.
2. **Spectral, Stiffness & Non-Normal Operator Diagnostics (`sciml_verify.dynamics`)**
   - Central finite-difference Jacobian $J = \partial f / \partial y$;
   - Spectral abscissa $\alpha(J)$, numerical abscissa $\mu_2(J)$, departure from normality $\|J^T J - J J^T\|_F / \|J\|_F^2$, stiffness ratio $\kappa(J)$, transient amplification peak $\max_t \|e^{tJ}\|_2$, and automated solver recommendation (`BDF/Radau` vs `DOP853` vs `RK45`).
3. **PINN & Surrogate CI/CD Audit Gate (`sciml_verify.pinn_audit`)**
   - Collocation residuals ($L_2$ RMS, $L_\infty$, normalized relative $L_2$) via autograd derivatives or 2nd-order non-uniform finite differences;
   - Initial condition error, NaN/Inf screening, positivity/upper bounds, and user-defined algebraic conservation laws;
   - Deterministic `AuditReport.to_json()` and `AuditReport.to_markdown()` output.
4. **SBML Stoichiometry & Exact Left-Nullspace Moiety Discovery (`sciml_verify.sbml_qsp`, `v0.2.0`)**
   - Zero-dependency SBML Level 2/3 XML parser extracting the exact rational stoichiometric matrix $S$ (excluding `boundaryCondition` / `constant` species) and computing $\ker(S^T)$ via exact `Fraction` RREF to auto-discover conservation laws (`E + ES = const`, `E - S - P = const`, drift `< 6e-15` vs RK4).
5. **Quant Option Surface Static Arbitrage & Heston Feller Gate (`sciml_verify.quant_arbitrage`, `v0.2.0`)**
   - `SR 11-7` / `PRA SS1/23`-aligned static arbitrage checks across rectangular strike–maturity call grids: price bounds, vertical spread slopes ($-e^{-rT} \le \partial_K C \le 0$), butterfly convexity ($\partial_{KK} C \ge 0$), forward-moneyness calendar monotonicity, plus Heston Feller criterion ($2\kappa\theta > \sigma_v^2$).

---

## JOSS Software Paper (`paper/paper.md`)
A submission-ready manuscript for the *Journal of Open Source Software (JOSS)* documenting `sciml-verify`'s mathematical architecture and industry benchmarks is included in [paper/paper.md](paper/paper.md) and [paper/paper.bib](paper/paper.bib).

---

## 30-Second Quickstart

```bash
# 1. Run full core + industry benchmark test suite (0 external packages required)
python3 -m unittest discover -s tests -v

# 2. Run all 3 industry benchmarks (Pharma TMDD + Quant Black-Scholes PDE + Non-Normal)
python3 -m sciml_verify.cli --benchmark all

# 3. Emit machine-readable JSON for CI pipelines
python3 -m sciml_verify.cli --benchmark pharma --json
```

### Python API Example
```python
from sciml_verify import SI, verify_ode_dimensions, audit_pinn_solution

dim_ok = verify_ode_dimensions(
    state_dims={"C": SI.CONCENTRATION, "R": SI.CONCENTRATION},
    rhs_terms={
        "C": {"clearance": SI.RATE * SI.CONCENTRATION},
        "R": {"turnover": SI.RATE * SI.CONCENTRATION},
    },
)
assert dim_ok.passed
```

### Drop-In GitHub Actions CI Gate
```yaml
- name: Verify SciML / ODE-PDE Physics & Stability Invariants
  run: python3 -m sciml_verify.cli --benchmark all
```

---

## Repository Structure
```text
sciml_verify/
  _linalg.py                  # Zero-dependency QR/Jacobi/expm kernel (auto-NumPy accelerated)
  dimensions.py               # 7-base SI dimensional homogeneity engine
  dynamics.py                 # Jacobian, stiffness, numerical abscissa & transient gain peak
  pinn_audit.py               # Collocation residual, invariant & PASS/FAIL certificate gate
  sbml_qsp.py                 # SBML parser & exact rational ker(S^T) conservation discovery
  quant_arbitrage.py          # SR 11-7 / PRA SS1/23 surface no-arbitrage & Heston Feller gate
  cli.py                      # Command-line CI/CD runner (--benchmark all|nonnormal|pharma|sbml|quant|surface)
benchmarks/
  pharma_pkpd_tmdd.py         # Stiff 3D biologics TMDD PK/PD kinetics benchmark
  quant_blackscholes_pde.py   # 31-node Black-Scholes MOL parabolic PDE benchmark
paper/
  paper.md                    # Journal of Open Source Software (JOSS) manuscript
  paper.bib                   # BibTeX references
tests/
  test_sciml_verify.py        # Core mathematical & invariant tests
  test_benchmarks.py          # Pharma & Quant industry benchmark verification tests
  test_v02_sbml_and_arbitrage.py  # SBML moiety & option-surface arbitrage tests
```

---

## License & Open-Source Status
Licensed under **Apache-2.0** ([LICENSE](LICENSE)). Currently maintained as a **free (`£0`), non-commercial open-source technical research & verification library**.
