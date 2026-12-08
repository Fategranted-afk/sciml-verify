"""JOSS submission readiness & PEP 427 pure-wheel build verification tests."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from build_pure_wheel import build_distributions


class TestJOSSAndWheelReadiness(unittest.TestCase):
    def test_joss_manuscript_citations_and_compliance_files(self) -> None:
        paper_md = os.path.join(ROOT, "paper", "paper.md")
        paper_bib = os.path.join(ROOT, "paper", "paper.bib")
        contrib = os.path.join(ROOT, "CONTRIBUTING.md")
        license_f = os.path.join(ROOT, "LICENSE")

        for p in (paper_md, paper_bib, contrib, license_f):
            self.assertTrue(os.path.isfile(p), f"Missing required JOSS file: {p}")

        md_text = open(paper_md, "r", encoding="utf-8").read()
        bib_text = open(paper_bib, "r", encoding="utf-8").read()

        words = len(re.findall(r"\S+", md_text))
        self.assertGreaterEqual(words, 400)
        self.assertLessEqual(words, 1500)

        cited = set(re.findall(r"@([a-zA-Z0-9_]+)", md_text))
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
        self.assertTrue(cited, "paper.md must cite BibTeX keys")
        self.assertTrue(cited.issubset(bib_keys), f"Uncited/missing keys: {cited - bib_keys}")

    def test_pure_wheel_builds_and_imports_cleanly(self) -> None:
        whl_path, sdist_path = build_distributions(ROOT)
        self.assertTrue(os.path.isfile(whl_path))
        self.assertTrue(os.path.isfile(sdist_path))

        with zipfile.ZipFile(whl_path, "r") as zf:
            names = set(zf.namelist())
            for req in (
                "sciml_verify/__init__.py",
                "sciml_verify/dimensions.py",
                "sciml_verify/dynamics.py",
                "sciml_verify/sbml_qsp.py",
                "sciml_verify/quant_arbitrage.py",
                "sciml_verify-0.2.0.dist-info/METADATA",
                "sciml_verify-0.2.0.dist-info/WHEEL",
                "sciml_verify-0.2.0.dist-info/RECORD",
            ):
                self.assertIn(req, names)

        # Verify importing built .whl inside an isolated temp cwd works with zero external deps
        with tempfile.TemporaryDirectory() as tmpd:
            env = os.environ.copy()
            env["PYTHONPATH"] = whl_path
            proc = subprocess.run(
                [sys.executable, "-c", "import sciml_verify; assert sciml_verify.__version__ == '0.2.0'; print('WHL_IMPORT_OK')"],
                cwd=tmpd,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertIn("WHL_IMPORT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
