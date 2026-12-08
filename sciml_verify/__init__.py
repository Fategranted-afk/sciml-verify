"""
sciml_verify: Automated Verification & Stability Audit Gate for Stiff ODE/PDE, QSP SBML & Quant Models.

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
from .quant_arbitrage import (
    HestonFellerResult,
    SurfaceArbitrageReport,
    audit_call_surface_arbitrage,
    audit_heston_feller,
    run_quant_surface_benchmark,
)
from .sbml_qsp import (
    ConservationMoiety,
    SBMLNetwork,
    audit_sbml_trajectory,
    build_conservation_dict,
    compute_left_nullspace_conservation_laws,
    parse_sbml_stoichiometry,
    run_sbml_qsp_benchmark,
)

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
    "SBMLNetwork",
    "ConservationMoiety",
    "parse_sbml_stoichiometry",
    "compute_left_nullspace_conservation_laws",
    "build_conservation_dict",
    "audit_sbml_trajectory",
    "run_sbml_qsp_benchmark",
    "HestonFellerResult",
    "SurfaceArbitrageReport",
    "audit_heston_feller",
    "audit_call_surface_arbitrage",
    "run_quant_surface_benchmark",
]
__version__ = "0.2.0"
