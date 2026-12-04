"""
Exact SI Dimensional Homogeneity & ODE/PDE Unit-Balance Verifier.

Represents physical & biological dimensions as immutable 7-tuple integer/fraction
exponent vectors over SI base dimensions `[M, L, T, I, Theta, N, J]`
(Mass, Length, Time, Current, Temperature, Substance/Count, Luminous Intensity).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Sequence, Tuple, Union

Number = Union[int, Fraction]
BASE_SYMBOLS: Tuple[str, ...] = ("M", "L", "T", "I", "Theta", "N", "J")


def _to_frac(v: Number) -> Fraction:
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v, 1)
    raise TypeError(f"Exponent must be int or Fraction, got {type(v).__name__}")


@dataclass(frozen=True)
class Dimension:
    """Immutable 7-base SI dimension vector supporting exact *, /, ** algebra."""

    exponents: Tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction, Fraction]

    @classmethod
    def from_vec(cls, vec: Sequence[Number]) -> "Dimension":
        if len(vec) != 7:
            raise ValueError(f"Expected 7 SI exponents, got {len(vec)}")
        return cls(tuple(_to_frac(x) for x in vec))  # type: ignore[arg-type]

    def __mul__(self, other: "Dimension") -> "Dimension":
        return Dimension(tuple(a + b for a, b in zip(self.exponents, other.exponents)))  # type: ignore[arg-type]

    def __truediv__(self, other: "Dimension") -> "Dimension":
        return Dimension(tuple(a - b for a, b in zip(self.exponents, other.exponents)))  # type: ignore[arg-type]

    def __pow__(self, power: Number) -> "Dimension":
        p = _to_frac(power)
        return Dimension(tuple(a * p for a in self.exponents))  # type: ignore[arg-type]

    def is_dimensionless(self) -> bool:
        return all(e == 0 for e in self.exponents)

    def format_symbol(self) -> str:
        parts: List[str] = []
        for sym, exp in zip(BASE_SYMBOLS, self.exponents):
            if exp == 0:
                continue
            if exp == 1:
                parts.append(sym)
            elif exp.denominator == 1:
                parts.append(f"{sym}^{exp.numerator}")
            else:
                parts.append(f"{sym}^({exp.numerator}/{exp.denominator})")
        return "[" + " ".join(parts) + "]" if parts else "[1]"

    def __str__(self) -> str:
        return self.format_symbol()


class SI:
    """Standard SI & Quantitative Systems Biology / Physics base & derived dimensions."""

    DIMENSIONLESS = Dimension.from_vec((0, 0, 0, 0, 0, 0, 0))
    MASS = Dimension.from_vec((1, 0, 0, 0, 0, 0, 0))
    LENGTH = Dimension.from_vec((0, 1, 0, 0, 0, 0, 0))
    TIME = Dimension.from_vec((0, 0, 1, 0, 0, 0, 0))
    CURRENT = Dimension.from_vec((0, 0, 0, 1, 0, 0, 0))
    TEMPERATURE = Dimension.from_vec((0, 0, 0, 0, 1, 0, 0))
    AMOUNT = Dimension.from_vec((0, 0, 0, 0, 0, 1, 0))  # mol or cell count
    LUMINOUS = Dimension.from_vec((0, 0, 0, 0, 0, 0, 1))

    AREA = LENGTH ** 2
    VOLUME = LENGTH ** 3
    RATE = DIMENSIONLESS / TIME
    VELOCITY = LENGTH / TIME
    ACCELERATION = VELOCITY / TIME
    DIFFUSIVITY = AREA / TIME
    FORCE = MASS * ACCELERATION
    ENERGY = FORCE * LENGTH
    PRESSURE = FORCE / AREA
    CONCENTRATION = AMOUNT / VOLUME
    MASS_CONCENTRATION = MASS / VOLUME


@dataclass(frozen=True)
class DimensionCheckResult:
    passed: bool
    checked_terms: int
    violations: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "checked_terms": self.checked_terms,
            "violations": list(self.violations),
        }


def verify_ode_dimensions(
    state_dims: Mapping[str, Dimension],
    rhs_terms: Mapping[str, Mapping[str, Dimension]],
    independent_var_dim: Dimension = SI.TIME,
) -> DimensionCheckResult:
    """
    Verifies dimensional homogeneity for every additive term in an ODE system:
        d(state_i) / d(t) = sum_k term_{i,k}
    Every term_{i,k} MUST have exact dimension `state_dims[state_i] / independent_var_dim`.
    """
    violations: List[str] = []
    checked = 0

    for state_name, terms in rhs_terms.items():
        if state_name not in state_dims:
            violations.append(f"State '{state_name}' declared in rhs_terms is missing from state_dims.")
            continue
        expected = state_dims[state_name] / independent_var_dim
        for term_name, term_dim in terms.items():
            checked += 1
            if term_dim != expected:
                violations.append(
                    f"Equation d({state_name})/dt term '{term_name}' has dimension {term_dim}, "
                    f"expected {expected}."
                )

    for state_name in state_dims:
        if state_name not in rhs_terms or not rhs_terms[state_name]:
            violations.append(f"State '{state_name}' has no RHS terms specified.")

    return DimensionCheckResult(
        passed=(len(violations) == 0),
        checked_terms=checked,
        violations=tuple(violations),
    )
