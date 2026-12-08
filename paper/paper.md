---
title: 'sciml-verify: Zero-Dependency CI/CD Verification and Stability Audit Gate for Stiff ODE/PDE Solvers and Physics-Informed Neural Networks'
tags:
  - Python
  - differential equations
  - physics-informed neural networks
  - quantitative systems pharmacology
  - quantitative finance
  - numerical stability
  - model verification
authors:
  - name: Hongjia Zhu
    affiliation: 1
affiliations:
  - name: School of Mathematics, University of Birmingham, United Kingdom
    index: 1
date: 8 December 2026
bibliography: paper.bib
---

# Summary

`sciml-verify` is a lightweight, zero-mandatory-dependency Python library and command-line CI/CD verification gate for ordinary and partial differential equation (ODE/PDE) solvers, Quantitative Systems Pharmacology (QSP) reaction networks, quantitative finance pricing models, and Physics-Informed Neural Networks (PINNs). Whereas machine-learning training pipelines typically report only scalar mean-squared collocation losses, `sciml-verify` audits whether a candidate trajectory or surrogate preserves physical and regulatory invariants required for trustworthy deployment: (i) exact SI dimensional homogeneity across differential equations, (ii) linearized Jacobian stiffness and non-normal transient amplification risk ($\max_t \|e^{tJ}\|_2$), (iii) automatic stoichiometric conservation-law discovery from Systems Biology Markup Language (SBML) reaction networks via exact rational linear algebra, (iv) positivity, collocation residuals, and initial-condition bounds, and (v) static no-arbitrage and Feller parameter checks on European option surfaces.

# Statement of Need

Deep neural surrogates such as PINNs [@raissi2019physics] and Neural ODEs increasingly approximate stiff nonlinear dynamical systems across biomedical modeling and computational finance. However, low point-wise training loss regularly masks failures that prevent operational trust or regulatory acceptance under frameworks such as FDA/EMA Model-Informed Drug Development (MIDD) or banking model risk governance [@fed2011sr117]:

1. **Silent unit & scaling errors**: In multi-compartment QSP systems, mixing concentration scales or bimolecular binding rate units breaks dimensional balance without triggering numerical runtime exceptions.
2. **Stiffness and non-L-stable ringing**: Applying explicit or merely A-stable schemes (such as Trapezoidal/Crank–Nicolson) to boundary layers with large $|\lambda_{\text{fast}} \Delta t|$ can produce unphysical negative concentrations despite global asymptotic stability.
3. **Non-normal transient growth**: Standard spectral stability ($\alpha(J) = \max_k \operatorname{Re}\lambda_k < 0$) ignores transient amplification driven by non-orthogonal eigenvectors whenever the numerical abscissa $\mu_2(J) = \lambda_{\max}((J + J^T)/2) > 0$ [@trefethen2005spectra].
4. **Conservation drift and pricing arbitrage**: Smooth unconstrained ML surrogates routinely violate stoichiometric moiety totals in biochemical reaction networks [@hucka2003sbml] or exhibit concave butterfly spreads and calendar-spread inversions across strike–maturity option grids [@gatheral2014arbitrage].

Existing scientific computing ecosystems often require heavy compiled stacks (`SciPy`, `CasADi`, `libSBML`) or lack unified pass/fail CI certificate emission spanning dimensional analysis, operator non-normality, SBML conservation discovery, and financial no-arbitrage checks. `sciml-verify` bridges this gap with pure-Python 3.10+ linear algebra kernels (cyclic Jacobi, Householder Hessenberg QR, exact `Fraction` reduced row echelon form, and scaling-and-squaring matrix exponentials) that execute deterministically in milliseconds and automatically accelerate when `NumPy` or `SciPy` are present.

# Mathematical & Verification Architecture

`sciml-verify` decomposes model verification into four composable gates:

1. **Exact Rational SI Algebra (`sciml_verify.dimensions`)**: Physical states and additive right-hand-side terms are represented as immutable 7-tuples over SI base dimensions $[M, L, T, I, \Theta, N, J]$ using exact rational exponents, verifying $\dim(\text{term}_{i,k}) = \dim(y_i) / \dim(t)$ across every equation.
2. **Stiffness & Non-Normal Operator Diagnostics (`sciml_verify.dynamics`)**: Given any callable vector field $f(t, y)$, central finite-difference Jacobians $J$ are analyzed for spectral abscissa $\alpha(J)$, numerical abscissa $\mu_2(J)$, departure from normality $\|J^T J - J J^T\|_F / \|J\|_F^2$, stiffness ratio $\kappa(J)$, and peak transient gain $\max_{\tau > 0} \|e^{\tau J}\|_2$, emitting explicit vs. implicit (`BDF`/`Radau`) solver guidance.
3. **Automated SBML Moiety Discovery (`sciml_verify.sbml_qsp`)**: Parsing SBML Level 2/3 XML networks without external bindings, `sciml-verify` builds the exact rational stoichiometric matrix $S$ over non-constant species and computes an integer minimal basis of $\ker(S^T)$ via exact `Fraction` Gauss–Jordan elimination, yielding exact conserved linear combinations $c^T y(t) = c^T y(0)$.
4. **Residual, Invariant & No-Arbitrage Certification (`sciml_verify.pinn_audit`, `sciml_verify.quant_arbitrage`)**: Collocation residuals $r(t) = \dot{\hat{y}}(t) - f(t, \hat{y}(t))$ (using autograd derivatives or second-order non-uniform finite differences) and trajectory invariants are aggregated into deterministic `PASS`/`FAIL` JSON and Markdown certificates (`sciml-verify --benchmark all`). On option grids, static arbitrage constraints—bounds, vertical spread slopes, butterfly convexity, forward-moneyness calendar monotonicity, and the Heston Feller criterion $2\kappa\theta > \sigma_v^2$—are audited directly.

# Industry Benchmarks

Reproducible verification benchmarks ship with the repository (`python3 -m sciml_verify.cli --benchmark all`):

- **Pharmaceutical 3D Stiff TMDD PK/PD [@mager2005tmdd]**: Verifies 9/9 SI terms, detects multi-timescale stiffness ($\kappa \approx 3.23 \times 10^3$) and positive numerical abscissa ($\mu_2(J) \approx 108.5$), certifies an L-stable implicit BDF trajectory (`PASS`), while automatically rejecting both non-L-stable Trapezoidal boundary-layer ringing and a corrupted smooth neural surrogate violating receptor non-negativity (`FAIL`).
- **SBML Michaelis–Menten Moiety Conservation**: Discovers both exact stoichiometric invariants (`E + ES = const` and `S + ES + P = const`) directly from SBML XML and catches surrogate mass drift.
- **Quantitative Finance Black–Scholes PDE & Option Surface**: Audits a 31-node Method-of-Lines Crank–Nicolson Black–Scholes PDE solver ($\kappa \approx 1.59 \times 10^3$, terminal error `0.032` vs. exact formula, `PASS`), verifies zero static arbitrage across a $4 \times 9$ call grid alongside Heston Feller compliance, and flags arbitrage-leaking surrogates (`FAIL`).

# References
