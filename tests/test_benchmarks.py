"""Automated tests for Pharma QSP TMDD and Quant Black-Scholes PDE industry benchmarks."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from benchmarks.pharma_pkpd_tmdd import run_pharma_tmdd_benchmark, verify_tmdd_dimensions
from benchmarks.quant_blackscholes_pde import (
    black_scholes_call_exact,
    run_quant_blackscholes_benchmark,
    verify_bs_pde_dimensions,
)


class TestIndustryBenchmarks(unittest.TestCase):
    def test_pharma_tmdd_benchmark_pass_and_corrupted_fail(self) -> None:
        dim_res = verify_tmdd_dimensions()
        self.assertTrue(dim_res.passed)
        self.assertEqual(dim_res.checked_terms, 9)

        out = run_pharma_tmdd_benchmark()
        rep_ok = out["verified"]
        rep_bad = out["corrupted"]

        # Reference implicit Trapezoidal solver passes all residuals, positivity, and SI checks
        self.assertTrue(rep_ok.passed, rep_ok.failure_reasons)
        self.assertLess(rep_ok.residual_linf_max, 1.0e-12)
        # TMDD exhibits genuine multi-timescale stiffness (fast binding vs slow elimination)
        self.assertGreater(rep_ok.dynamics.stiffness_ratio, 500.0)
        self.assertLess(rep_ok.dynamics.spectral_abscissa, 0.0)

        # Corrupted neural surrogate fails both positivity (negative free receptor) and ODE residual
        self.assertFalse(rep_bad.passed)
        self.assertLess(rep_bad.invariants.min_positivity_violation, -0.05)
        self.assertGreaterEqual(len(rep_bad.failure_reasons), 2)

    def test_quant_blackscholes_pde_benchmark_pass_and_arbitrage_fail(self) -> None:
        dim_res = verify_bs_pde_dimensions()
        self.assertTrue(dim_res.passed)
        self.assertEqual(dim_res.checked_terms, 3)

        # Sanity-check exact closed-form Black-Scholes ATM Call (S=100, K=100, r=0.05, sigma=0.25, T=1.0 -> ~12.336)
        atm_price = black_scholes_call_exact(100.0, 100.0, 0.05, 0.25, 1.0)
        self.assertAlmostEqual(atm_price, 12.3360, places=3)

        out = run_quant_blackscholes_benchmark()
        rep_ok = out["verified"]
        rep_bad = out["corrupted"]

        # Crank-Nicolson MOL solver passes exact PDE residual & positivity checks
        self.assertTrue(rep_ok.passed, rep_ok.failure_reasons)
        self.assertLess(rep_ok.residual_linf_max, 1.0e-12)
        # Method-of-Lines parabolic operator is strictly dissipative (alpha < 0) and stiff!
        self.assertLess(rep_ok.dynamics.spectral_abscissa, 0.0)
        self.assertGreater(rep_ok.dynamics.stiffness_ratio, 50.0)
        self.assertLess(out["max_err_vs_analytic_bs"], 0.20)
        self.assertGreater(out["min_atm_no_arbitrage_margin"], 0.0)

        # Corrupted neural pricing surrogate fails positivity (negative OTM prices) and PDE residual
        self.assertFalse(rep_bad.passed)
        self.assertLess(rep_bad.invariants.min_positivity_violation, -0.10)
        self.assertGreaterEqual(len(rep_bad.failure_reasons), 2)


if __name__ == "__main__":
    unittest.main()
