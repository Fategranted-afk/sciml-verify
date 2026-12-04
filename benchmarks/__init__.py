"""Industry benchmark suite for sciml-verify (Pharma QSP TMDD & Quant Finance Black-Scholes PDE)."""

from .pharma_pkpd_tmdd import run_pharma_tmdd_benchmark, verify_tmdd_dimensions
from .quant_blackscholes_pde import run_quant_blackscholes_benchmark, verify_bs_pde_dimensions

__all__ = [
    "run_pharma_tmdd_benchmark",
    "verify_tmdd_dimensions",
    "run_quant_blackscholes_benchmark",
    "verify_bs_pde_dimensions",
]
