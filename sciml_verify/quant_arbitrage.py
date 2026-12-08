"""
Quantitative Finance Static Arbitrage & Heston Feller Verification Gate (SR 11-7 / PRA SS1/23 Aligned).

Zero-dependency validation suite for European option pricing grids & neural volatility surrogates:
  1. No-Arbitrage Bounds: max(0, S*exp(-qT) - K*exp(-rT)) <= C(K, T) <= S*exp(-qT)
  2. Vertical Spread Monotonicity: -exp(-rT) <= dC/dK <= 0
  3. Butterfly Spread Convexity (Non-Negative Risk-Neutral Density): d2C/dK2 >= 0
  4. Calendar Spread Monotonicity in Forward Moneyness: C(T2, F_{T2} k) * exp(q T2) >= C(T1, F_{T1} k) * exp(q T1)
  5. Heston Stochastic Volatility Feller Positivity Gate: 2 * kappa * theta > sigma_v^2
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class HestonFellerResult:
    passed: bool
    feller_lhs: float       # 2 * kappa * theta
    feller_rhs: float       # sigma_v^2
    feller_ratio: float     # (2 * kappa * theta) / sigma_v^2 (> 1.0 strictly satisfies Feller)
    violations: Tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "feller_lhs": round(self.feller_lhs, 8),
            "feller_rhs": round(self.feller_rhs, 8),
            "feller_ratio": round(self.feller_ratio, 6),
            "violations": list(self.violations),
        }


def audit_heston_feller(
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    v0: float,
) -> HestonFellerResult:
    """Verifies parameter admissibility and Heston Feller boundary attainment condition."""
    violations: List[str] = []
    if kappa <= 0.0:
        violations.append(f"Mean-reversion speed kappa={kappa} must be > 0.")
    if theta <= 0.0:
        violations.append(f"Long-run variance theta={theta} must be > 0.")
    if sigma_v <= 0.0:
        violations.append(f"Vol-of-vol sigma_v={sigma_v} must be > 0.")
    if v0 <= 0.0:
        violations.append(f"Initial variance v0={v0} must be > 0.")
    if abs(rho) >= 1.0:
        violations.append(f"Correlation rho={rho} must satisfy |rho| < 1.")

    lhs = 2.0 * kappa * theta
    rhs = sigma_v * sigma_v
    ratio = lhs / max(1.0e-18, rhs)
    if lhs <= rhs:
        violations.append(
            f"Feller condition violated: 2*kappa*theta ({lhs:.6g}) <= sigma_v^2 ({rhs:.6g}); "
            f"variance process can hit zero boundary."
        )

    return HestonFellerResult(
        passed=(len(violations) == 0),
        feller_lhs=lhs,
        feller_rhs=rhs,
        feller_ratio=ratio,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class SurfaceArbitrageReport:
    model_name: str
    passed: bool
    bounds_violations: int
    vertical_violations: int
    butterfly_violations: int
    calendar_violations: int
    sample_violations: Tuple[str, ...]

    @property
    def total_violations(self) -> int:
        return (
            self.bounds_violations
            + self.vertical_violations
            + self.butterfly_violations
            + self.calendar_violations
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "verdict": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "total_violations": self.total_violations,
            "bounds_violations": self.bounds_violations,
            "vertical_violations": self.vertical_violations,
            "butterfly_violations": self.butterfly_violations,
            "calendar_violations": self.calendar_violations,
            "sample_violations": list(self.sample_violations),
        }

    def to_markdown(self) -> str:
        badge = "PASS" if self.passed else "FAIL"
        lines = [
            f"# `sciml-verify` Option Surface Arbitrage Audit (SR 11-7 / PRA SS1/23) — {self.model_name}",
            f"**Overall Verdict**: `{badge}` (`{self.total_violations}` total arbitrage violations)",
            f"- Price Bound Violations: `{self.bounds_violations}`",
            f"- Vertical Spread Slope Violations (`-exp(-rT) <= dC/dK <= 0`): `{self.vertical_violations}`",
            f"- Butterfly Convexity Violations (`d2C/dK2 >= 0`): `{self.butterfly_violations}`",
            f"- Forward-Moneyness Calendar Spread Violations: `{self.calendar_violations}`",
        ]
        if self.sample_violations:
            lines.append("- Sample Findings:")
            for v in self.sample_violations:
                lines.append(f"  - {v}")
        return "\n".join(lines) + "\n"


def _interp_1d(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Piecewise linear interpolation on strictly increasing `xs`."""
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    for idx in range(len(xs) - 1):
        if xs[idx] <= x <= xs[idx + 1]:
            w = (x - xs[idx]) / (xs[idx + 1] - xs[idx])
            return float(ys[idx]) * (1.0 - w) + float(ys[idx + 1]) * w
    return float(ys[-1])


def audit_call_surface_arbitrage(
    model_name: str,
    strikes: Sequence[float],
    maturities: Sequence[float],
    call_prices: Sequence[Sequence[float]],
    spot: float,
    rate_r: float = 0.0,
    div_q: float = 0.0,
    tol: float = 1.0e-6,
) -> SurfaceArbitrageReport:
    """
    Checks a rectangular European Call price surface `call_prices[m][j]` across
    strictly increasing `maturities[m]` and `strikes[j]` for all static arbitrage conditions.
    """
    M = len(maturities)
    J = len(strikes)
    if M == 0 or J < 3:
        raise ValueError("Surface requires >= 1 maturity and >= 3 strictly increasing strikes.")
    if any(maturities[i] <= 0 or (i > 0 and maturities[i] <= maturities[i - 1]) for i in range(M)):
        raise ValueError("Maturities must be positive and strictly increasing.")
    if any(strikes[j] <= 0 or (j > 0 and strikes[j] <= strikes[j - 1]) for j in range(J)):
        raise ValueError("Strikes must be positive and strictly increasing.")
    if len(call_prices) != M or any(len(row) != J for row in call_prices):
        raise ValueError("call_prices shape must match (len(maturities), len(strikes)).")

    bounds_v = 0
    vertical_v = 0
    butterfly_v = 0
    calendar_v = 0
    samples: List[str] = []

    def _add_sample(msg: str) -> None:
        if len(samples) < 8:
            samples.append(msg)

    for m, T in enumerate(maturities):
        df_r = math.exp(-rate_r * T)
        df_q = math.exp(-div_q * T)
        row = call_prices[m]

        # 1. Price Bounds
        for j, K in enumerate(strikes):
            c = float(row[j])
            lo = max(0.0, spot * df_q - K * df_r)
            hi = spot * df_q
            if (not math.isfinite(c)) or c < lo - tol or c > hi + tol:
                bounds_v += 1
                _add_sample(f"Bound T={T:.3f}, K={K:.1f}: C={c:.4f} outside [{lo:.4f}, {hi:.4f}]")

        # 2. Vertical Spread Slopes
        slopes: List[float] = []
        for j in range(J - 1):
            dK = float(strikes[j + 1] - strikes[j])
            slope = float(row[j + 1] - row[j]) / dK
            slopes.append(slope)
            if slope > tol or slope < -df_r - tol:
                vertical_v += 1
                _add_sample(
                    f"Vertical slope T={T:.3f}, K=[{strikes[j]:.1f},{strikes[j+1]:.1f}]: "
                    f"dC/dK={slope:.5f} outside [{-df_r:.5f}, 0]"
                )

        # 3. Butterfly Convexity
        for j in range(1, J - 1):
            conv = slopes[j] - slopes[j - 1]
            if conv < -tol:
                butterfly_v += 1
                _add_sample(
                    f"Butterfly concavity T={T:.3f}, K={strikes[j]:.1f}: "
                    f"slope jump={conv:.5f} < 0"
                )

    # 4. Calendar Spread Monotonicity along constant forward moneyness k = K / F_T
    if M >= 2:
        for m in range(M - 1):
            T1, T2 = maturities[m], maturities[m + 1]
            F1 = spot * math.exp((rate_r - div_q) * T1)
            F2 = spot * math.exp((rate_r - div_q) * T2)
            # Evaluate on forward-undiscounted forward prices C_fwd(T, k) = exp(q*T) * C(T, k * F_T)
            row1 = [math.exp(div_q * T1) * float(v) for v in call_prices[m]]
            row2 = [math.exp(div_q * T2) * float(v) for v in call_prices[m + 1]]
            for K1 in strikes:
                k_mny = K1 / F1
                K2_target = k_mny * F2
                if strikes[0] <= K2_target <= strikes[-1]:
                    c1_fwd = _interp_1d(strikes, row1, K1)
                    c2_fwd = _interp_1d(strikes, row2, K2_target)
                    if c2_fwd < c1_fwd - max(tol, 1.0e-5):
                        calendar_v += 1
                        _add_sample(
                            f"Calendar violation k={k_mny:.3f} between T={T1:.3f} and T={T2:.3f}: "
                            f"C_fwd({T2:.3f})={c2_fwd:.4f} < C_fwd({T1:.3f})={c1_fwd:.4f}"
                        )

    total = bounds_v + vertical_v + butterfly_v + calendar_v
    return SurfaceArbitrageReport(
        model_name=model_name,
        passed=(total == 0),
        bounds_violations=bounds_v,
        vertical_violations=vertical_v,
        butterfly_violations=butterfly_v,
        calendar_violations=calendar_v,
        sample_violations=tuple(samples),
    )


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_call(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return S * math.exp(-q * T) * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)


def run_quant_surface_benchmark() -> Dict[str, object]:
    """
    Audits a 4x9 European Call option surface + Heston Feller parameter check (`PASS`)
    vs a concave butterfly/calendar-leaking neural volatility surrogate + Feller breach (`FAIL`).
    """
    spot = 100.0
    r = 0.04
    q = 0.01
    strikes = [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0]
    maturities = [0.25, 0.50, 1.00, 2.00]
    sigma = 0.22

    surf_ok = [[_bs_call(spot, K, r, q, sigma, T) for K in strikes] for T in maturities]
    rep_ok = audit_call_surface_arbitrage(
        model_name="Quant_OptionSurface_CleanBS",
        strikes=strikes,
        maturities=maturities,
        call_prices=surf_ok,
        spot=spot,
        rate_r=r,
        div_q=q,
    )
    feller_ok = audit_heston_feller(kappa=2.5, theta=0.04, sigma_v=0.30, rho=-0.65, v0=0.04)

    # Corrupted neural surrogate: local bump creates butterfly concavity + calendar inversion
    surf_bad = [row[:] for row in surf_ok]
    surf_bad[1][4] -= 3.8  # Depresses ATM K=100 at T=0.50 -> breaks convexity & calendar order!
    rep_bad = audit_call_surface_arbitrage(
        model_name="Quant_OptionSurface_ArbitrageSurrogate",
        strikes=strikes,
        maturities=maturities,
        call_prices=surf_bad,
        spot=spot,
        rate_r=r,
        div_q=q,
    )
    feller_bad = audit_heston_feller(kappa=1.0, theta=0.04, sigma_v=0.60, rho=-0.70, v0=0.04)

    return {
        "surface_verified": rep_ok,
        "surface_corrupted": rep_bad,
        "feller_verified": feller_ok,
        "feller_corrupted": feller_bad,
    }
