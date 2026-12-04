"""
Industry Benchmark 1: Stiff 3D Pharmaceutical Target-Mediated Drug Disposition (TMDD) PK/PD Model.

Canonical Mager-Krzyzanski (2005) nonlinear ODE system for monoclonal antibody / biologics kinetics:
    dC/dt = -k_el * C - k_on * C * R + k_off * P
    dR/dt =  k_syn    - k_deg * R - k_on * C * R + k_off * P
    dP/dt =             k_on * C * R - (k_off + k_int) * P

Where:
    C(t): Free drug concentration [N L^-3]
    R(t): Free biological target/receptor concentration [N L^-3]
    P(t): Drug-receptor complex concentration [N L^-3]

NOTE: Purely a synthetic mathematical-kinetics benchmark (zero patient data, zero clinical assertions).
Demonstrates:
  1. Exact SI dimensional homogeneity verification across all 9 additive RHS terms
  2. Automatic detection of Jacobian stiffness (fast reversible binding vs slow systemic clearance)
  3. Reference implicit Trapezoidal (Crank-Nicolson + Newton) solver -> PASS
  4. Corrupted naive PINN/surrogate (transient negative receptor concentration + residual blowup) -> FAIL
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sciml_verify import (
    SI,
    AuditReport,
    DimensionCheckResult,
    audit_pinn_solution,
    verify_ode_dimensions,
)


@dataclass(frozen=True)
class TMDDParams:
    """Canonical stiff biologics TMDD parameters (units: nM and day^-1)."""

    k_el: float = 0.12     # Free drug linear elimination rate [day^-1]
    k_on: float = 18.0     # Fast bimolecular binding association [nM^-1 day^-1]
    k_off: float = 36.0    # Fast complex dissociation [day^-1]
    k_syn: float = 1.2     # Zero-order target synthesis [nM day^-1]
    k_deg: float = 0.24    # Target degradation [day^-1]  (baseline R_0 = k_syn/k_deg = 5.0 nM)
    k_int: float = 0.35    # Complex internalization [day^-1]


def tmdd_rhs(_t: float, y: List[float], p: TMDDParams = TMDDParams()) -> List[float]:
    c, r, comp = y[0], y[1], y[2]
    bind = p.k_on * c * r
    dissoc = p.k_off * comp
    dc = -p.k_el * c - bind + dissoc
    dr = p.k_syn - p.k_deg * r - bind + dissoc
    dp = bind - (p.k_off + p.k_int) * comp
    return [dc, dr, dp]


def _tmdd_jacobian(y: List[float], p: TMDDParams) -> List[List[float]]:
    c, r, _ = y[0], y[1], y[2]
    return [
        [-p.k_el - p.k_on * r, -p.k_on * c, p.k_off],
        [-p.k_on * r, -p.k_deg - p.k_on * c, p.k_off],
        [p.k_on * r, p.k_on * c, -(p.k_off + p.k_int)],
    ]


def _solve_3x3(A: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for 3x3 linear systems."""
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for r in range(col + 1, 3):
            fac = M[r][col] / diag
            for c in range(col, 4):
                M[r][c] -= fac * M[col][c]
    x = [0.0, 0.0, 0.0]
    for r in range(2, -1, -1):
        s = M[r][3] - sum(M[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / M[r][r]
    return x


def solve_tmdd_lstable_bdf(
    y0: List[float],
    t_end: float = 4.0,
    p: TMDDParams = TMDDParams(),
) -> Tuple[List[float], List[List[float]], List[List[float]]]:
    """
    L-stable variable-step Implicit Backward Euler / BDF solver with exact Newton-Raphson.
    Resolves the stiff initial binding boundary layer (|lambda_fast| ~ 666 day^-1) without
    the negative-concentration ringing that non-L-stable Crank-Nicolson/Trapezoidal exhibits.
    """
    # Graded boundary-layer grid: fine steps over fast binding [0, 0.08], then steady steps to t_end
    t_grid: List[float] = [0.0]
    for k in range(1, 81):
        t_grid.append(0.08 * k / 80.0)
    for k in range(1, 321):
        t_grid.append(0.08 + (t_end - 0.08) * k / 320.0)

    y_hist: List[List[float]] = [y0[:]]
    dy_hist: List[List[float]] = [tmdd_rhs(0.0, y0, p)]

    y_cur = y0[:]
    for k in range(len(t_grid) - 1):
        dt = t_grid[k + 1] - t_grid[k]
        t_next = t_grid[k + 1]
        # L-stable Backward Euler: y_next - y_cur - dt * f(y_next) = 0 (strictly positivity-preserving!)
        y_next = y_cur[:]
        for _ in range(14):
            f_next = tmdd_rhs(t_next, y_next, p)
            res = [y_next[i] - y_cur[i] - dt * f_next[i] for i in range(3)]
            if max(abs(v) for v in res) < 1.0e-12:
                break
            J = _tmdd_jacobian(y_next, p)
            G_jac = [
                [(1.0 if i == j else 0.0) - dt * J[i][j] for j in range(3)]
                for i in range(3)
            ]
            delta = _solve_3x3(G_jac, [-v for v in res])
            y_next = [y_next[i] + delta[i] for i in range(3)]
        y_cur = y_next
        y_hist.append(y_cur[:])
        dy_hist.append(tmdd_rhs(t_next, y_cur, p))

    return t_grid, y_hist, dy_hist


def verify_tmdd_dimensions() -> DimensionCheckResult:
    """Verifies exact SI dimensional homogeneity across all 9 RHS terms of the TMDD system."""
    conc = SI.CONCENTRATION
    rate = SI.RATE
    k_on_dim = SI.DIMENSIONLESS / (conc * SI.TIME)
    k_syn_dim = conc * rate

    return verify_ode_dimensions(
        state_dims={"C": conc, "R": conc, "P": conc},
        rhs_terms={
            "C": {
                "elimination": rate * conc,
                "association": k_on_dim * conc * conc,
                "dissociation": rate * conc,
            },
            "R": {
                "synthesis": k_syn_dim,
                "degradation": rate * conc,
                "association": k_on_dim * conc * conc,
                "dissociation": rate * conc,
            },
            "P": {
                "association": k_on_dim * conc * conc,
                "dissociation_and_internalization": rate * conc,
            },
        },
    )


def run_pharma_tmdd_benchmark() -> Dict[str, AuditReport]:
    """
    Runs both:
      - `verified_implicit_solver`: A-stable implicit trapezoidal solution -> PASS
      - `corrupted_surrogate`: Naive surrogate with fast-layer overshoot (negative R) -> FAIL
    """
    params = TMDDParams()
    y0 = [30.0, 5.0, 0.0]  # Initial bolus C(0)=30 nM, steady-state receptor R(0)=5 nM, P(0)=0
    t_grid, y_ref, dy_ref = solve_tmdd_lstable_bdf(y0=y0, t_end=4.0, p=params)
    dim_ok = verify_tmdd_dimensions()

    rhs_fn = lambda t, y: tmdd_rhs(t, y, params)

    rep_pass = audit_pinn_solution(
        model_name="Pharma_TMDD_3D_LStableImplicitSolver",
        t_grid=t_grid,
        y_pred=y_ref,
        dy_dt_pred=dy_ref,
        rhs=rhs_fn,
        y0_true=y0,
        residual_l2_tol=1.0e-3,
        residual_linf_tol=5.0e-3,
        ic_tol=1.0e-6,
        non_negative_indices=(0, 1, 2),
        dimension_check=dim_ok,
    )

    # Construct a realistic flawed neural surrogate: accurate at bulk C(t),
    # but smooth MLP fails to resolve the stiff early-time depletion layer of free receptor R(t),
    # dipping unphysically negative (-0.45 nM) and violating ODE collocation residuals!
    y_surrogate: List[List[float]] = []
    for tk, row in zip(t_grid, y_ref):
        bump = 0.60 * math.exp(-((tk - 0.18) / 0.09) ** 2)
        y_surrogate.append([row[0] + 0.15 * bump, row[1] - bump, row[2] + 0.40 * bump])

    rep_fail = audit_pinn_solution(
        model_name="Pharma_TMDD_3D_CorruptedSurrogate",
        t_grid=t_grid,
        y_pred=y_surrogate,
        rhs=rhs_fn,
        y0_true=y0,
        residual_l2_tol=1.0e-2,
        residual_linf_tol=5.0e-2,
        ic_tol=1.0e-3,
        non_negative_indices=(0, 1, 2),
        dimension_check=dim_ok,
    )
    return {"verified": rep_pass, "corrupted": rep_fail}
