"""
Local Dynamical Stability, Stiffness, Non-Normal Transient Amplification & Invariant Diagnostics.

Zero mandatory dependencies (runs natively on bare Python 3.10+ and auto-accelerates with
NumPy/SciPy when installed):
  - Central-difference Jacobian J = df/dy
  - Spectral abscissa alpha(J) = max Re(lambda_k)
  - Numerical abscissa mu_2(J) = lambda_max((J + J^T) / 2)
  - Non-normal transient amplification detector (alpha(J) < 0 yet mu_2(J) > 0)
  - Matrix-exponential transient gain peak max_t ||exp(t J)||_2
  - Stiffness ratio max|lambda| / min_{nonzero}|lambda|
  - Positivity, boundedness, NaN/Inf, and algebraic conservation-law audits
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ._linalg import (
    Matrix,
    Vector,
    frobenius_norm_sq,
    matmul,
    matrix_exp,
    real_matrix_eigenvalues,
    spectral_2_norm,
    symmetric_eigenvalues,
    to_mat_2d,
    to_vec,
    transpose,
)

RHSFn = Callable[[float, Vector], Sequence[float]]


def numerical_jacobian(
    rhs: RHSFn,
    y: Sequence[float],
    t: float = 0.0,
    rel_step: float = 1.0e-6,
) -> Matrix:
    """Computes the central finite-difference Jacobian J_ij = df_i / dy_j at (t, y)."""
    y0 = to_vec(y)
    n = len(y0)
    J: Matrix = [[0.0] * n for _ in range(n)]
    for j in range(n):
        h = rel_step * max(1.0, abs(y0[j]))
        yp = y0[:]
        ym = y0[:]
        yp[j] += h
        ym[j] -= h
        fp = to_vec(rhs(t, yp))
        fm = to_vec(rhs(t, ym))
        inv_2h = 1.0 / (2.0 * h)
        for i in range(n):
            J[i][j] = (fp[i] - fm[i]) * inv_2h
    return J


@dataclass(frozen=True)
class DynamicsDiagnostics:
    spectral_abscissa: float
    numerical_abscissa: float
    stiffness_ratio: float
    max_eigenvalue_modulus: float
    departure_from_normality: float
    transient_amplification_risk: bool
    peak_transient_gain: float
    peak_transient_time: float
    stiff_system_flag: bool
    recommended_solver: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "spectral_abscissa": round(self.spectral_abscissa, 8),
            "numerical_abscissa": round(self.numerical_abscissa, 8),
            "stiffness_ratio": round(self.stiffness_ratio, 4) if math.isfinite(self.stiffness_ratio) else "inf",
            "max_eigenvalue_modulus": round(self.max_eigenvalue_modulus, 6),
            "departure_from_normality": round(self.departure_from_normality, 6),
            "transient_amplification_risk": self.transient_amplification_risk,
            "peak_transient_gain": round(self.peak_transient_gain, 6),
            "peak_transient_time": round(self.peak_transient_time, 6),
            "stiff_system_flag": self.stiff_system_flag,
            "recommended_solver": self.recommended_solver,
        }


def analyze_local_dynamics(
    rhs: RHSFn,
    y: Sequence[float],
    t: float = 0.0,
    stiffness_threshold: float = 1.0e3,
) -> DynamicsDiagnostics:
    """
    Analyzes local linearized dynamics at `(t, y)`:
      - Asymptotic stability via spectral abscissa `alpha(J)`
      - Instantaneous transient growth via numerical abscissa `mu_2(J)`
      - Non-normal transient peak gain `max_tau ||exp(tau J)||_2`
      - Stiffness ratio & explicit-vs-implicit integrator recommendation
    """
    J = numerical_jacobian(rhs, y, t=t)
    n = len(J)
    eigs = real_matrix_eigenvalues(J)
    moduli = [abs(z) for z in eigs]
    spectral_abscissa = max((z.real for z in eigs), default=0.0)

    sym_part = [[0.5 * (J[i][j] + J[j][i]) for j in range(n)] for i in range(n)]
    sym_eigs = symmetric_eigenvalues(sym_part)
    numerical_abscissa = max(sym_eigs) if sym_eigs else 0.0

    max_mod = max(moduli) if moduli else 0.0
    nonzero_mods = [m for m in moduli if m > 1.0e-12]
    if len(nonzero_mods) >= 2:
        stiffness_ratio = max(nonzero_mods) / min(nonzero_mods)
    else:
        stiffness_ratio = 1.0

    j_norm_sq = frobenius_norm_sq(J)
    if j_norm_sq > 1.0e-18:
        JT = transpose(J)
        JTJ = matmul(JT, J)
        JJT = matmul(J, JT)
        comm = [[JTJ[i][j] - JJT[i][j] for j in range(n)] for i in range(n)]
        dep_normality = math.sqrt(frobenius_norm_sq(comm)) / j_norm_sq
    else:
        dep_normality = 0.0

    transient_risk = (spectral_abscissa < -1.0e-9) and (numerical_abscissa > 1.0e-6)

    peak_gain = 1.0
    peak_time = 0.0
    if transient_risk:
        char_decay = max(1.0e-3, abs(spectral_abscissa))
        t_horizon = min(50.0, 6.0 / char_decay)
        log_lo = -4.0
        log_hi = math.log10(max(2.0e-4, t_horizon))
        grid = [10.0 ** (log_lo + (log_hi - log_lo) * k / 35.0) for k in range(36)]
        grid.extend(t_horizon * k / 24.0 for k in range(1, 25))
        for tau in grid:
            scaled = [[tau * v for v in row] for row in J]
            M = matrix_exp(scaled)
            gain = spectral_2_norm(M)
            if gain > peak_gain:
                peak_gain = gain
                peak_time = float(tau)

    stiff_flag = (stiffness_ratio >= stiffness_threshold) or (max_mod >= stiffness_threshold)
    if stiff_flag:
        rec = "Implicit BDF / Radau IIA (stiff Jacobian detected — explicit RK45 unstable/inefficient)"
    elif transient_risk:
        rec = "Adaptive DOP853 or Radau with tight rtol/atol (non-normal transient amplification detected)"
    else:
        rec = "Explicit RK45 / DOP853"

    return DynamicsDiagnostics(
        spectral_abscissa=spectral_abscissa,
        numerical_abscissa=numerical_abscissa,
        stiffness_ratio=stiffness_ratio,
        max_eigenvalue_modulus=max_mod,
        departure_from_normality=dep_normality,
        transient_amplification_risk=transient_risk,
        peak_transient_gain=peak_gain,
        peak_transient_time=peak_time,
        stiff_system_flag=stiff_flag,
        recommended_solver=rec,
    )


@dataclass(frozen=True)
class InvariantAuditResult:
    passed: bool
    has_non_finite: bool
    min_positivity_violation: float
    conservation_drifts: Dict[str, float]
    violations: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "has_non_finite": self.has_non_finite,
            "min_positivity_violation": round(self.min_positivity_violation, 10),
            "conservation_drifts": {k: round(v, 10) for k, v in self.conservation_drifts.items()},
            "violations": list(self.violations),
        }


def audit_trajectory_invariants(
    y_traj: object,
    non_negative_indices: Sequence[int] = (),
    positivity_tol: float = 1.0e-8,
    conservation_laws: Optional[Mapping[str, Tuple[Callable[[Vector], float], float]]] = None,
    upper_bounds: Optional[Mapping[int, float]] = None,
) -> InvariantAuditResult:
    """
    Audits a simulated or PINN-predicted trajectory of shape `(N_t, N_state)`:
      - Finite values (no NaN / Inf)
      - Non-negativity constraints on biological/physical states
      - Upper bounds
      - Exact algebraic conservation laws: `name -> (invariant_fn(y_vec), max_abs_drift)`
    """
    arr = to_mat_2d(y_traj)
    violations: List[str] = []
    has_non_finite = any(not math.isfinite(v) for row in arr for v in row)
    if has_non_finite:
        violations.append("Trajectory contains NaN or Inf values.")

    min_violation = 0.0
    for idx in non_negative_indices:
        finite_vals = [row[idx] for row in arr if math.isfinite(row[idx])]
        if finite_vals:
            col_min = min(finite_vals)
            if col_min < -positivity_tol:
                violations.append(
                    f"State[{idx}] violated non-negativity: min={col_min:.6g} < -{positivity_tol:.1e}"
                )
                min_violation = min(min_violation, col_min)

    if upper_bounds:
        for idx, hi in upper_bounds.items():
            finite_vals = [row[idx] for row in arr if math.isfinite(row[idx])]
            if finite_vals:
                col_max = max(finite_vals)
                if col_max > hi + positivity_tol:
                    violations.append(f"State[{idx}] exceeded upper bound {hi}: max={col_max:.6g}")

    drifts: Dict[str, float] = {}
    if conservation_laws and not has_non_finite and arr:
        for name, (inv_fn, tol) in conservation_laws.items():
            vals = [float(inv_fn(row)) for row in arr]
            max_drift = max(abs(v - vals[0]) for v in vals)
            drifts[name] = max_drift
            if max_drift > tol:
                violations.append(
                    f"Conservation law '{name}' drifted by {max_drift:.6g} (tolerance={tol:.2e})"
                )

    return InvariantAuditResult(
        passed=(len(violations) == 0),
        has_non_finite=has_non_finite,
        min_positivity_violation=min_violation,
        conservation_drifts=drifts,
        violations=tuple(violations),
    )
