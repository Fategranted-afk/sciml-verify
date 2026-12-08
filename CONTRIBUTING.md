# Contributing to `sciml-verify`

Thank you for your interest in contributing to `sciml-verify`! This project adheres to open-source scientific software standards aligned with the *Journal of Open Source Software (JOSS)*.

## 1. Reporting Issues & Scientific Edge Cases
Please open a GitHub issue with:
- A minimal reproducible Python snippet (preferably zero-dependency or standard `NumPy` arrays);
- Expected mathematical invariant behavior (dimensional exponents, Jacobian eigenvalues / numerical abscissa, SBML stoichiometric moieties, or static arbitrage bounds) vs. observed output.

## 2. Local Development Setup (`0` Mandatory Dependencies)
`sciml-verify` requires only Python 3.10+. No external packages are mandatory for core tests or benchmarks:

```bash
git clone https://github.com/Fategranted-afk/sciml-verify.git
cd sciml-verify

# Run full unit & integration test suite
python3 -m unittest discover -s tests -v

# Run all 5 industry verification benchmarks
python3 -m sciml_verify.cli --benchmark all
```

Optionally install `numpy>=1.24` and `scipy>=1.10` (`pip install -e ".[fast]"`) to enable accelerated `LAPACK` / Padé matrix exponentials.

## 3. Coding & Mathematical Standards
- Every public function and dataclass should carry concise docstrings specifying inputs, physical/mathematical assumptions, and return structures.
- Pull requests modifying solvers or verification bounds must pass `python3 -m unittest discover -s tests -v` and preserve determinism.

## 4. License
By submitting a pull request, you agree that your contributions will be licensed under the **Apache License 2.0** ([LICENSE](LICENSE)).
