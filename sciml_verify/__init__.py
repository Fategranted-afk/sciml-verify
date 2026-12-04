"""
sciml_verify: Automated Verification & Stability Audit Gate for Stiff ODE/PDE & PINN Models.

Stage-1 Open-Source Release (Apache-2.0, £0 non-commercial technical library).
"""

from .dimensions import Dimension, SI, verify_ode_dimensions, DimensionCheckResult
from .dynamics import (
    DynamicsDiagnostics,
    InvariantAuditResult,
    analyze_local_dynamics,
    audit_trajectory_invariants,
    numerical_jacobian,
)
from .pinn_audit import AuditReport, audit_pinn_solution

__all__ = [
    "Dimension",
    "SI",
    "DimensionCheckResult",
    "verify_ode_dimensions",
    "DynamicsDiagnostics",
    "InvariantAuditResult",
    "numerical_jacobian",
    "analyze_local_dynamics",
    "audit_trajectory_invariants",
    "AuditReport",
    "audit_pinn_solution",
]
__version__ = "0.1.0"
