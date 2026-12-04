"""Automated verification test suite for Pillar 2 (sciml-verify Stage-1 OSS product)."""

from __future__ import annotations

import math
import os
import sys
import unittest
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sciml_verify import (
    SI,
    analyze_local_dynamics,
    audit_pinn_solution,
    audit_trajectory_invariants,
    verify_ode_dimensions,
)


class TestDimensionalHomogeneity(unittest.TestCase):
    def test_valid_car_t_like_ode_dimensions_pass(self) -> None:
        conc = SI.CONCENTRATION
        rate = SI.RATE
        bimolecular_rate = SI.DIMENSIONLESS / (conc * SI.TIME)

        res = verify_ode_dimensions(
            state_dims={"T": conc, "E": conc},
            rhs_terms={
                "T": {"proliferation": rate * conc, "killing": bimolecular_rate * conc * conc},
                "E": {"expansion": bimolecular_rate * conc * conc, "exhaustion": rate * conc},
            },
        )
        self.assertTrue(res.passed, res.violations)
        self.assertEqual(res.checked_terms, 4)

    def test_mismatched_unit_caught_precisely(self) -> None:
        res = verify_ode_dimensions(
            state_dims={"T": SI.CONCENTRATION},
            rhs_terms={
                "T": {
                    "growth": SI.RATE * SI.CONCENTRATION,
                    "broken_term": SI.RATE,
                }
            },
        )
        self.assertFalse(res.passed)
        self.assertEqual(len(res.violations), 1)
        self.assertIn("broken_term", res.violations[0])


class TestDynamicsAndNonNormality(unittest.TestCase):
    def test_non_normal_transient_amplification_detected(self) -> None:
        # Eigenvalues = -1, -2 (asymptotically stable),
        # yet numerical abscissa mu_2(J) = (-3 + sqrt(401))/2 ~ +8.512 > 0!
        def rhs(_t: float, y: List[float]) -> List[float]:
            return [-1.0 * y[0] + 20.0 * y[1], -2.0 * y[1]]

        diag = analyze_local_dynamics(rhs, y=[1.0, 1.0])
        self.assertLess(diag.spectral_abscissa, -0.99)
        self.assertGreater(diag.numerical_abscissa, 8.5)
        self.assertTrue(diag.transient_amplification_risk)
        self.assertGreater(diag.peak_transient_gain, 4.5)
        self.assertGreater(diag.departure_from_normality, 0.5)

    def test_robertson_stiff_kinetics_detected(self) -> None:
        # Classic 3D Robertson stiff ODE (1966): k1=0.04, k2=3e7, k3=1e4
        def robertson(_t: float, y: List[float]) -> List[float]:
            y1, y2, y3 = y
            return [
                -0.04 * y1 + 1.0e4 * y2 * y3,
                0.04 * y1 - 1.0e4 * y2 * y3 - 3.0e7 * y2 * y2,
                3.0e7 * y2 * y2,
            ]

        diag = analyze_local_dynamics(robertson, y=[0.8, 1.0e-5, 0.2])
        self.assertTrue(diag.stiff_system_flag)
        self.assertGreater(diag.stiffness_ratio, 1.0e4)
        self.assertIn("BDF", diag.recommended_solver)

    def test_3d_complex_oscillator_spectral_abscissa(self) -> None:
        # 3D system with eigenvalues {-0.5 +/- 3i, -2.0} -> alpha(J) == -0.5
        def osc(_t: float, y: List[float]) -> List[float]:
            return [-0.5 * y[0] - 3.0 * y[1], 3.0 * y[0] - 0.5 * y[1], -2.0 * y[2]]

        diag = analyze_local_dynamics(osc, y=[1.0, 0.0, 1.0])
        self.assertAlmostEqual(diag.spectral_abscissa, -0.5, places=4)
        self.assertFalse(diag.transient_amplification_risk)


class TestPINNAuditGate(unittest.TestCase):
    def test_exact_conservation_pinn_passes_and_corrupted_fails(self) -> None:
        # Closed 2-compartment mass-conserving exchange: y1+y2 == 1.0
        def rhs(_t: float, y: List[float]) -> List[float]:
            return [-2.0 * y[0] + y[1], 2.0 * y[0] - y[1]]

        n = 150
        t = [3.0 * k / float(n - 1) for k in range(n)]
        y_good = [[1.0 / 3.0 + (2.0 / 3.0) * math.exp(-3.0 * tk), 2.0 / 3.0 - (2.0 / 3.0) * math.exp(-3.0 * tk)] for tk in t]
        dy_good = [[-2.0 * math.exp(-3.0 * tk), 2.0 * math.exp(-3.0 * tk)] for tk in t]

        mass_law = {"total_mass": (lambda vec: float(vec[0] + vec[1]), 1.0e-6)}
        rep_pass = audit_pinn_solution(
            model_name="TwoCompartmentMassConserving",
            t_grid=t,
            y_pred=y_good,
            dy_dt_pred=dy_good,
            rhs=rhs,
            y0_true=[1.0, 0.0],
            non_negative_indices=(0, 1),
            conservation_laws=mass_law,
        )
        self.assertTrue(rep_pass.passed, rep_pass.failure_reasons)
        self.assertLess(rep_pass.residual_linf_max, 1.0e-12)
        self.assertIn("PASS", rep_pass.to_markdown())

        # Also test finite-difference gradient mode (without autograd dy_dt_pred)
        rep_fd = audit_pinn_solution(
            model_name="TwoCompartmentFiniteDiff",
            t_grid=t,
            y_pred=y_good,
            rhs=rhs,
            y0_true=[1.0, 0.0],
            non_negative_indices=(0, 1),
            conservation_laws=mass_law,
        )
        self.assertTrue(rep_fd.passed, rep_fd.failure_reasons)
        self.assertLess(rep_fd.residual_l2_rms, 1.0e-3)

        # Corrupt trajectory: breaks mass conservation, residual, and positivity
        y_bad = [[row[0] - 0.25 * tk, row[1]] for row, tk in zip(y_good, t)]
        rep_fail = audit_pinn_solution(
            model_name="CorruptedPINN",
            t_grid=t,
            y_pred=y_bad,
            rhs=rhs,
            y0_true=[1.0, 0.0],
            non_negative_indices=(0, 1),
            conservation_laws=mass_law,
        )
        self.assertFalse(rep_fail.passed)
        self.assertGreaterEqual(len(rep_fail.failure_reasons), 3)
        self.assertIn("FAIL", rep_fail.to_markdown())

    def test_invariant_audit_catches_nan(self) -> None:
        arr = [[1.0, 2.0], [float("nan"), 1.5]]
        res = audit_trajectory_invariants(arr, non_negative_indices=(0, 1))
        self.assertFalse(res.passed)
        self.assertTrue(res.has_non_finite)


if __name__ == "__main__":
    unittest.main()
