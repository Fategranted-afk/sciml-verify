"""
Automated PINN & Numerical ODE/PDE Surrogate Verification Gate (Zero Mandatory Dependencies).

Evaluates collocation ODE residuals r(t) = dy_hat/dt - f(t, y_hat), initial-condition
discrepancies, trajectory positivity/conservation invariants, dimensional homogeneity,
and local stiffness / non-normal transient amplification diagnostics, emitting a
deterministic PASS/FAIL JSON & Markdown certificate suitable for CI/CD pipelines.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ._linalg import Vector, time_gradient_2d, to_mat_2d, to_vec
from .dimensions import DimensionCheckResult
from .dynamics import (
    DynamicsDiagnostics,
    InvariantAuditResult,
    RHSFn,
    analyze_local_dynamics,
    audit_trajectory_invariants,
)


@dataclass(frozen=True)
class AuditReport:
    model_name: str
    passed: bool
    residual_l2_rms: float
    residual_linf_max: float
    residual_relative_l2: float
    ic_linf_error: float
    dynamics: DynamicsDiagnostics
    invariants: InvariantAuditResult
    dimensions: Optional[DimensionCheckResult]
    failure_reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "verdict": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "residuals": {
                "l2_rms": round(self.residual_l2_rms, 10),
                "linf_max": round(self.residual_linf_max, 10),
                "relative_l2": round(self.residual_relative_l2, 10),
                "ic_linf_error": round(self.ic_linf_error, 10),
            },
            "dynamics": self.dynamics.to_dict(),
            "invariants": self.invariants.to_dict(),
            "dimensions": self.dimensions.to_dict() if self.dimensions is not None else None,
            "failure_reasons": list(self.failure_reasons),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        status_badge = "PASS" if self.passed else "FAIL"
        lines = [
            f"# `sciml-verify` Audit Certificate — {self.model_name}",
            f"**Overall Verdict**: `{status_badge}`",
            "",
            "## 1. Collocation & Initial Condition Residuals",
            f"- Residual $L_2$ RMS: `{self.residual_l2_rms:.4e}`",
            f"- Residual $L_\\infty$ Max: `{self.residual_linf_max:.4e}`",
            f"- Normalized Relative $L_2$: `{self.residual_relative_l2:.4e}`",
            f"- Initial Condition $L_\\infty$ Error: `{self.ic_linf_error:.4e}`",
            "",
            "## 2. Linearized Operator & Stability Diagnostics",
            f"- Spectral Abscissa $\\alpha(J)$: `{self.dynamics.spectral_abscissa:.4e}`",
            f"- Numerical Abscissa $\\mu_2(J)$: `{self.dynamics.numerical_abscissa:.4e}`",
            f"- Stiffness Ratio: `{self.dynamics.stiffness_ratio:.2f}` (Stiff Flag: `{self.dynamics.stiff_system_flag}`)",
            f"- Non-Normal Transient Amplification Risk: `{self.dynamics.transient_amplification_risk}` "
            f"(Peak Gain: `{self.dynamics.peak_transient_gain:.3f}` at $t={self.dynamics.peak_transient_time:.3f}$)",
            f"- Recommended Integrator: {self.dynamics.recommended_solver}",
            "",
            "## 3. Physical Invariants & Dimensional Homogeneity",
            f"- Trajectory Invariants Passed: `{self.invariants.passed}`",
        ]
        if self.dimensions is not None:
            lines.append(
                f"- SI Dimensional Homogeneity Passed: `{self.dimensions.passed}` "
                f"(`{self.dimensions.checked_terms}` RHS terms verified)"
            )
        if self.failure_reasons:
            lines.append("")
            lines.append("## 4. Failure Reasons")
            for reason in self.failure_reasons:
                lines.append(f"- {reason}")
        return "\n".join(lines) + "\n"


def audit_pinn_solution(
    model_name: str,
    t_grid: Sequence[float],
    y_pred: object,
    rhs: RHSFn,
    y0_true: Sequence[float],
    dy_dt_pred: Optional[object] = None,
    residual_l2_tol: float = 1.0e-2,
    residual_linf_tol: float = 5.0e-2,
    ic_tol: float = 1.0e-3,
    non_negative_indices: Sequence[int] = (),
    positivity_tol: float = 1.0e-8,
    conservation_laws: Optional[Mapping[str, Tuple[Callable[[Vector], float], float]]] = None,
    dimension_check: Optional[DimensionCheckResult] = None,
) -> AuditReport:
    """
    Runs a full deterministic verification gate on a PINN or numerical ODE trajectory.
    If `dy_dt_pred` (from autograd) is omitted, computes 2nd-order finite-difference `dy/dt`.
    """
    t_arr = to_vec(t_grid)
    y_arr = to_mat_2d(y_pred)
    y0_arr = to_vec(y0_true)

    if len(t_arr) != len(y_arr):
        raise ValueError(f"t_grid length ({len(t_arr)}) != y_pred rows ({len(y_arr)})")
    if not y_arr or len(y0_arr) != len(y_arr[0]):
        raise ValueError("y0_true length does not match state dimension")

    dydt = to_mat_2d(dy_dt_pred) if dy_dt_pred is not None else time_gradient_2d(t_arr, y_arr)
    rhs_vals = [to_vec(rhs(t_arr[k], y_arr[k])) for k in range(len(t_arr))]

    sq_res = 0.0
    sq_rhs = 0.0
    max_res = 0.0
    count = 0
    for k in range(len(t_arr)):
        for j in range(len(y0_arr)):
            r = dydt[k][j] - rhs_vals[k][j]
            sq_res += r * r
            sq_rhs += rhs_vals[k][j] * rhs_vals[k][j]
            if abs(r) > max_res:
                max_res = abs(r)
            count += 1

    res_l2 = math.sqrt(sq_res / max(1, count))
    rhs_rms = math.sqrt(sq_rhs / max(1, count))
    rel_l2 = res_l2 / max(1.0e-12, rhs_rms)
    ic_err = max(abs(y_arr[0][j] - y0_arr[j]) for j in range(len(y0_arr)))

    mid_idx = len(t_arr) // 2
    dyn = analyze_local_dynamics(rhs, y_arr[mid_idx], t=t_arr[mid_idx])
    inv = audit_trajectory_invariants(
        y_arr,
        non_negative_indices=non_negative_indices,
        positivity_tol=positivity_tol,
        conservation_laws=conservation_laws,
    )

    failures: List[str] = []
    if res_l2 > residual_l2_tol:
        failures.append(f"Collocation residual L2 RMS ({res_l2:.4e}) > tolerance ({residual_l2_tol:.2e})")
    if max_res > residual_linf_tol:
        failures.append(f"Collocation residual L_inf ({max_res:.4e}) > tolerance ({residual_linf_tol:.2e})")
    if ic_err > ic_tol:
        failures.append(f"Initial condition L_inf error ({ic_err:.4e}) > tolerance ({ic_tol:.2e})")
    if not inv.passed:
        failures.extend(inv.violations)
    if dimension_check is not None and not dimension_check.passed:
        failures.extend(dimension_check.violations)

    return AuditReport(
        model_name=model_name,
        passed=(len(failures) == 0),
        residual_l2_rms=res_l2,
        residual_linf_max=max_res,
        residual_relative_l2=rel_l2,
        ic_linf_error=ic_err,
        dynamics=dyn,
        invariants=inv,
        dimensions=dimension_check,
        failure_reasons=tuple(failures),
    )
