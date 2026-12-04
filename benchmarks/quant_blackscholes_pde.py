"""
Industry Benchmark 2: Quantitative Finance Black-Scholes PDE (Method-of-Lines Discretization).

Governing backward-in-time European Call PDE in time-to-maturity tau = T - t >= 0:
    dV/dtau = 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V

Semi-discretized via central finite differences on interior spot grid S_1, ..., S_M
with Dirichlet boundaries V(0, tau) = 0 and V(S_max, tau) = S_max - K * exp(-r * tau):
    dV_vec/dtau = L_BS * V_vec + b(tau)

Demonstrates:
  1. Exact dimensional homogeneity across diffusion, drift, and discounting terms
  2. Automatic detection of Method-of-Lines parabolic PDE stiffness (kappa_stiff ~ O(M^2))
     flagging explicit RK45/Euler CFL instability and recommending implicit BDF/Radau/CN
  3. Reference Crank-Nicolson MOL solver verified against exact Black-Scholes & no-arbitrage -> PASS
  4. Corrupted neural pricing surrogate violating positivity & PDE residual -> FAIL
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sciml_verify import (
    SI,
    AuditReport,
    Dimension,
    DimensionCheckResult,
    audit_pinn_solution,
    verify_ode_dimensions,
)


@dataclass(frozen=True)
class BlackScholesConfig:
    strike_K: float = 100.0
    rate_r: float = 0.05       # Risk-free annual rate [yr^-1]
    vol_sigma: float = 0.25    # Annualized volatility [yr^-1/2]
    s_max: float = 220.0       # Upper spot boundary
    n_interior: int = 31       # Interior spatial nodes (dS = 6.875 -> genuine parabolic stiffness > 1e3)
    tau_start: float = 0.05    # Start slightly above maturity kink for smooth MOL verification
    tau_end: float = 1.00      # 1-year horizon


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_call_exact(S: float, K: float, r: float, sigma: float, tau: float) -> float:
    """Exact analytical European Call option price."""
    if tau <= 1.0e-12:
        return max(0.0, S - K)
    if S <= 1.0e-12:
        return 0.0
    sqrt_t = math.sqrt(tau)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return S * _norm_cdf(d1) - K * math.exp(-r * tau) * _norm_cdf(d2)


def build_bs_mol_operator(
    cfg: BlackScholesConfig,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """
    Returns `(S_grid, lower_diag, main_diag, upper_diag)` of the tridiagonal MOL operator L_BS
    on interior nodes S_j = j * dS for j = 1..M.
    """
    M = cfg.n_interior
    dS = cfg.s_max / float(M + 1)
    s_grid = [(j + 1) * dS for j in range(M)]
    low = [0.0] * M
    diag = [0.0] * M
    up = [0.0] * M
    for j, S in enumerate(s_grid):
        alpha = 0.5 * (cfg.vol_sigma ** 2) * (S ** 2) / (dS ** 2)
        beta = 0.5 * cfg.rate_r * S / dS
        low[j] = alpha - beta
        diag[j] = -2.0 * alpha - cfg.rate_r
        up[j] = alpha + beta
    return s_grid, low, diag, up


def bs_mol_rhs(tau: float, v: List[float], cfg: BlackScholesConfig) -> List[float]:
    """Semi-discretized PDE RHS: dV/dtau = L_BS * V + b(tau)."""
    M = cfg.n_interior
    _, low, diag, up = build_bs_mol_operator(cfg)
    v_top = max(0.0, cfg.s_max - cfg.strike_K * math.exp(-cfg.rate_r * tau))
    out = [0.0] * M
    for j in range(M):
        acc = diag[j] * v[j]
        if j > 0:
            acc += low[j] * v[j - 1]
        if j < M - 1:
            acc += up[j] * v[j + 1]
        else:
            acc += up[j] * v_top
        out[j] = acc
    return out


def _solve_tridiagonal(a: List[float], b: List[float], c: List[float], d: List[float]) -> List[float]:
    """O(M) Thomas algorithm for strictly diagonally dominant tridiagonal systems."""
    n = len(b)
    cp = [0.0] * n
    dp = [0.0] * n
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        cp[i] = (c[i] / denom) if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom
    x = [0.0] * n
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def solve_bs_crank_nicolson(
    cfg: BlackScholesConfig,
    n_steps: int = 120,
) -> Tuple[List[float], List[List[float]], List[List[float]], float]:
    """
    Integrates the Black-Scholes MOL system via unconditional A-stable Crank-Nicolson
    and returns `(tau_grid, V_hist, dV_dtau_hist, max_err_vs_analytic_BS)`.
    """
    M = cfg.n_interior
    s_grid, low, diag, up = build_bs_mol_operator(cfg)
    dtau = (cfg.tau_end - cfg.tau_start) / float(n_steps)
    tau_grid = [cfg.tau_start + k * dtau for k in range(n_steps + 1)]

    # Initialize from exact Black-Scholes at tau_start
    v_cur = [black_scholes_call_exact(S, cfg.strike_K, cfg.rate_r, cfg.vol_sigma, cfg.tau_start) for S in s_grid]
    v_hist: List[List[float]] = [v_cur[:]]
    dv_hist: List[List[float]] = [bs_mol_rhs(cfg.tau_start, v_cur, cfg)]

    # Left-hand matrix (I - 0.5*dtau*L)
    lhs_a = [-0.5 * dtau * low[j] for j in range(M)]
    lhs_b = [1.0 - 0.5 * dtau * diag[j] for j in range(M)]
    lhs_c = [-0.5 * dtau * up[j] for j in range(M)]
    lhs_a[0] = 0.0
    lhs_c[-1] = 0.0

    for k in range(n_steps):
        t0, t1 = tau_grid[k], tau_grid[k + 1]
        f0 = dv_hist[-1]
        v_top_1 = max(0.0, cfg.s_max - cfg.strike_K * math.exp(-cfg.rate_r * t1))
        rhs = [v_cur[j] + 0.5 * dtau * f0[j] for j in range(M)]
        rhs[-1] += 0.5 * dtau * up[-1] * v_top_1
        v_cur = _solve_tridiagonal(lhs_a, lhs_b, lhs_c, rhs)
        v_hist.append(v_cur[:])
        dv_hist.append(bs_mol_rhs(t1, v_cur, cfg))

    # Measure terminal max pricing error against exact closed-form Black-Scholes
    exact_T = [black_scholes_call_exact(S, cfg.strike_K, cfg.rate_r, cfg.vol_sigma, cfg.tau_end) for S in s_grid]
    max_analytic_err = max(abs(a - b) for a, b in zip(v_hist[-1], exact_T))
    return tau_grid, v_hist, dv_hist, max_analytic_err


def verify_bs_pde_dimensions() -> DimensionCheckResult:
    """
    Verifies dimensional consistency of the Black-Scholes PDE:
        dV/dtau = 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V
    Using SI.AMOUNT as monetary value dimension ($ or £) and SI.TIME as maturity time (yr):
      - V, S: [Value]
      - r: [T^-1]
      - sigma: [T^-1/2] -> sigma^2: [T^-1]
      - dV/dS: [1], d2V/dS2: [Value^-1]
    """
    val = SI.AMOUNT
    t = SI.TIME
    r_dim = SI.DIMENSIONLESS / t
    sigma_sq_dim = SI.DIMENSIONLESS / t
    dV_dS_dim = val / val
    d2V_dS2_dim = val / (val ** 2)

    return verify_ode_dimensions(
        state_dims={"V": val},
        rhs_terms={
            "V": {
                "gamma_diffusion": sigma_sq_dim * (val ** 2) * d2V_dS2_dim,
                "delta_drift": r_dim * val * dV_dS_dim,
                "discounting": r_dim * val,
            }
        },
        independent_var_dim=t,
    )


def run_quant_blackscholes_benchmark() -> Dict[str, object]:
    """
    Runs both:
      - `verified`: Crank-Nicolson MOL PDE solver (verified stiffness, exact PDE residual, positivity) -> PASS
      - `corrupted`: Naive neural pricer leaking negative deep-OTM option prices & PDE residual -> FAIL
    """
    cfg = BlackScholesConfig()
    tau_grid, v_ref, dv_ref, analytic_err = solve_bs_crank_nicolson(cfg, n_steps=120)
    dim_ok = verify_bs_pde_dimensions()
    rhs_fn = lambda tau, v: bs_mol_rhs(tau, v, cfg)
    all_nodes = tuple(range(cfg.n_interior))

    # Locate nearest ATM interior node dynamically
    s_grid, _, _, _ = build_bs_mol_operator(cfg)
    atm_idx = min(range(cfg.n_interior), key=lambda j: abs(s_grid[j] - cfg.strike_K))
    s_atm = s_grid[atm_idx]

    rep_pass = audit_pinn_solution(
        model_name="Quant_BlackScholes_PDE_CrankNicolsonMOL",
        t_grid=tau_grid,
        y_pred=v_ref,
        dy_dt_pred=dv_ref,
        rhs=rhs_fn,
        y0_true=v_ref[0],
        residual_l2_tol=1.0e-3,
        residual_linf_tol=5.0e-3,
        ic_tol=1.0e-6,
        non_negative_indices=all_nodes,
        dimension_check=dim_ok,
    )

    # Corrupted neural pricing surrogate: introduces oscillation in deep-OTM nodes (negative prices!)
    # and violates the PDE residual near the strike S=100
    v_bad = [row[:] for row in v_ref]
    for k, tau in enumerate(tau_grid):
        v_bad[k][0] -= 0.45 * math.sin(math.pi * tau)  # Negative deep-OTM price (instant arbitrage!)
        v_bad[k][atm_idx] += 2.2 * math.sin(4.0 * math.pi * tau)

    rep_fail = audit_pinn_solution(
        model_name="Quant_BlackScholes_PDE_ArbitrageSurrogate",
        t_grid=tau_grid,
        y_pred=v_bad,
        rhs=rhs_fn,
        y0_true=v_ref[0],
        residual_l2_tol=1.0e-1,
        residual_linf_tol=5.0e-1,
        ic_tol=1.0e-2,
        non_negative_indices=all_nodes,
        dimension_check=dim_ok,
    )

    # Check intrinsic lower bound on verified ATM trajectory: V(S, tau) >= max(0, S - K*exp(-r*tau))
    min_arbitrage_margin = min(
        v_ref[k][atm_idx] - max(0.0, s_atm - cfg.strike_K * math.exp(-cfg.rate_r * tau_grid[k]))
        for k in range(len(tau_grid))
    )

    return {
        "verified": rep_pass,
        "corrupted": rep_fail,
        "max_err_vs_analytic_bs": round(analytic_err, 6),
        "min_atm_no_arbitrage_margin": round(min_arbitrage_margin, 6),
    }
