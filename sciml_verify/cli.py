"""Command-line CI/CD runner & industry benchmark showcase for sciml-verify."""

from __future__ import annotations

import argparse
import json
import math
from typing import Dict, List, Optional, Sequence

from .dimensions import SI, verify_ode_dimensions
from .pinn_audit import AuditReport, audit_pinn_solution


def _run_nonnormal_demo() -> AuditReport:
    """Runs the built-in non-normal linear feedforward transient-amplification benchmark."""
    def rhs(_t: float, y: List[float]) -> List[float]:
        return [-y[0] + 12.0 * y[1], -2.0 * y[1]]

    n = 200
    t = [6.0 * k / float(n - 1) for k in range(n)]
    y_exact = []
    dy_exact = []
    for tk in t:
        e1 = math.exp(-tk)
        e2 = math.exp(-2.0 * tk)
        y1 = 12.0 * (e1 - e2)
        y2 = e2
        y_exact.append([y1, y2])
        dy_exact.append([-y1 + 12.0 * y2, -2.0 * y2])

    dim_res = verify_ode_dimensions(
        state_dims={"y1": SI.CONCENTRATION, "y2": SI.CONCENTRATION},
        rhs_terms={
            "y1": {"decay": SI.RATE * SI.CONCENTRATION, "feedforward": SI.RATE * SI.CONCENTRATION},
            "y2": {"decay": SI.RATE * SI.CONCENTRATION},
        },
    )

    return audit_pinn_solution(
        model_name="NonNormalFeedforwardBenchmark",
        t_grid=t,
        y_pred=y_exact,
        dy_dt_pred=dy_exact,
        rhs=rhs,
        y0_true=[0.0, 1.0],
        non_negative_indices=(0, 1),
        dimension_check=dim_res,
    )


def _run_benchmarks(choice: str, emit_json: bool = False) -> int:
    from benchmarks.pharma_pkpd_tmdd import run_pharma_tmdd_benchmark
    from benchmarks.quant_blackscholes_pde import run_quant_blackscholes_benchmark

    summary: Dict[str, object] = {}
    all_expected_ok = True

    if choice in ("all", "nonnormal"):
        rep = _run_nonnormal_demo()
        summary["nonnormal"] = rep.to_dict()
        all_expected_ok = all_expected_ok and rep.passed
        if not emit_json:
            print(rep.to_markdown())

    if choice in ("all", "pharma"):
        ph = run_pharma_tmdd_benchmark()
        summary["pharma_tmdd"] = {
            "verified": ph["verified"].to_dict(),
            "corrupted": ph["corrupted"].to_dict(),
        }
        all_expected_ok = all_expected_ok and ph["verified"].passed and (not ph["corrupted"].passed)
        if not emit_json:
            print(ph["verified"].to_markdown())
            print(ph["corrupted"].to_markdown())

    if choice in ("all", "quant"):
        qn = run_quant_blackscholes_benchmark()
        rep_v: AuditReport = qn["verified"]  # type: ignore[assignment]
        rep_c: AuditReport = qn["corrupted"]  # type: ignore[assignment]
        summary["quant_blackscholes"] = {
            "verified": rep_v.to_dict(),
            "corrupted": rep_c.to_dict(),
            "max_err_vs_analytic_bs": qn["max_err_vs_analytic_bs"],
            "min_atm_no_arbitrage_margin": qn["min_atm_no_arbitrage_margin"],
        }
        all_expected_ok = all_expected_ok and rep_v.passed and (not rep_c.passed)
        if not emit_json:
            print(rep_v.to_markdown())
            print(
                f"  [Black-Scholes Check] Max Terminal Error vs Exact Formula: {qn['max_err_vs_analytic_bs']:.6f} | "
                f"Min ATM No-Arbitrage Margin: +{qn['min_atm_no_arbitrage_margin']:.6f}\n"
            )
            print(rep_c.to_markdown())

    if emit_json:
        print(json.dumps(summary, indent=2))

    return 0 if all_expected_ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="sciml-verify: ODE/PDE & PINN Verification Gate")
    parser.add_argument("--demo", action="store_true", help="Run built-in non-normal benchmark audit")
    parser.add_argument(
        "--benchmark",
        choices=("all", "nonnormal", "pharma", "quant"),
        default="",
        help="Run industry verification benchmarks (Pharma TMDD, Quant Black-Scholes PDE, Non-Normal)",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    if args.benchmark:
        return _run_benchmarks(args.benchmark, emit_json=args.json)
    if args.demo:
        return _run_benchmarks("nonnormal", emit_json=args.json)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
