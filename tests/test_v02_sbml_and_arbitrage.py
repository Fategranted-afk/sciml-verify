"""Automated unit tests for sciml-verify v0.2.0 (SBML ker(S^T) & Quant No-Arbitrage/Feller)."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sciml_verify import (
    audit_call_surface_arbitrage,
    audit_heston_feller,
    compute_left_nullspace_conservation_laws,
    parse_sbml_stoichiometry,
    run_quant_surface_benchmark,
    run_sbml_qsp_benchmark,
)


class TestSBMLStoichiometryAndMoietyDiscovery(unittest.TestCase):
    def test_michaelis_menten_discovers_exact_two_moieties(self) -> None:
        res = run_sbml_qsp_benchmark()
        moieties = res["moieties_discovered"]
        self.assertEqual(len(moieties), 2)
        self.assertEqual(res["species_ids"], ["E", "S", "ES", "P"])
        self.assertTrue(res["verified"].passed, res["verified"].violations)
        self.assertFalse(res["corrupted"].passed)
        self.assertGreaterEqual(len(res["corrupted"].conservation_drifts), 2)

    def test_boundary_species_excluded_from_stoichiometry(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="open_flow">
    <listOfSpecies>
      <species id="Source" initialConcentration="5.0" boundaryCondition="true" constant="true"/>
      <species id="A" initialConcentration="1.0" boundaryCondition="false" constant="false"/>
      <species id="B" initialConcentration="0.0" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="flux" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1"/></listOfProducts>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
        net = parse_sbml_stoichiometry(xml)
        self.assertEqual(net.species_ids, ("A", "B"))
        laws = compute_left_nullspace_conservation_laws(net.stoichiometry, net.species_ids)
        self.assertEqual(len(laws), 1)
        self.assertEqual(laws[0].species_weights, {"A": 1, "B": 1})


class TestQuantOptionSurfaceAndFeller(unittest.TestCase):
    def test_clean_bs_surface_zero_arbitrage_and_corrupted_fails(self) -> None:
        out = run_quant_surface_benchmark()
        rep_ok = out["surface_verified"]
        rep_bad = out["surface_corrupted"]
        f_ok = out["feller_verified"]
        f_bad = out["feller_corrupted"]

        self.assertTrue(rep_ok.passed, rep_ok.sample_violations)
        self.assertEqual(rep_ok.total_violations, 0)
        self.assertTrue(f_ok.passed, f_ok.violations)
        self.assertGreater(f_ok.feller_ratio, 1.0)

        self.assertFalse(rep_bad.passed)
        self.assertGreater(rep_bad.butterfly_violations, 0)
        self.assertGreater(rep_bad.calendar_violations, 0)
        self.assertFalse(f_bad.passed)
        self.assertLessEqual(f_bad.feller_ratio, 1.0)

    def test_bounds_and_vertical_spread_violations_caught(self) -> None:
        strikes = [90.0, 100.0, 110.0]
        maturities = [1.0]
        # Violates monotonicity (K=100 higher than K=90) and upper bound (> S=100)
        prices = [[18.0, 105.0, 4.0]]
        rep = audit_call_surface_arbitrage(
            model_name="BrokenBoundsAndVertical",
            strikes=strikes,
            maturities=maturities,
            call_prices=prices,
            spot=100.0,
            rate_r=0.05,
            div_q=0.0,
        )
        self.assertFalse(rep.passed)
        self.assertGreater(rep.bounds_violations, 0)
        self.assertGreater(rep.vertical_violations, 0)


if __name__ == "__main__":
    unittest.main()
