"""
Pure-Python Numerical Linear Algebra Kernel (Zero Mandatory Dependencies, Auto-NumPy Accelerated).

Provides exact machine-precision fallbacks when NumPy/SciPy are absent:
  - Symmetric eigensolver (cyclic Jacobi) -> exact numerical abscissa mu_2(J) & 2-norm ||M||_2
  - General real eigensolver (Householder Hessenberg + shifted QR with 2x2 complex deflation)
  - Matrix exponential (scaling-and-squaring order-13 Taylor, ||B||_inf <= 0.25 -> error < 1e-19)
  - 2nd-order non-uniform finite-difference time derivative (for PINN trajectory fallback)
"""

from __future__ import annotations

import cmath
import math
from typing import List, Sequence, Tuple

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:
    _np = None

try:
    from scipy.linalg import expm as _scipy_expm  # type: ignore[import-not-found]
except Exception:
    _scipy_expm = None

Matrix = List[List[float]]
Vector = List[float]


def to_vec(x: Sequence[float]) -> Vector:
    if hasattr(x, "tolist"):
        raw = x.tolist()  # type: ignore[attr-defined]
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            return [float(v) for row in raw for v in row]
        return [float(v) for v in raw]
    return [float(v) for v in x]


def to_mat_2d(y: object) -> Matrix:
    """Converts 1D or 2D sequence / ndarray into list-of-lists of shape `(N_t, N_state)`."""
    raw = y.tolist() if hasattr(y, "tolist") else list(y)  # type: ignore[arg-type]
    if not raw:
        return []
    if isinstance(raw[0], (list, tuple)):
        return [[float(v) for v in row] for row in raw]
    return [[float(v)] for v in raw]


def matmul(A: Matrix, B: Matrix) -> Matrix:
    m, k_dim, n = len(A), len(B), len(B[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = A[i]
        oi = out[i]
        for k in range(k_dim):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = B[k]
            for j in range(n):
                oi[j] += aik * bk[j]
    return out


def matvec(A: Matrix, v: Vector) -> Vector:
    return [sum(a * b for a, b in zip(row, v)) for row in A]


def transpose(A: Matrix) -> Matrix:
    if not A:
        return []
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def frobenius_norm_sq(A: Matrix) -> float:
    return sum(v * v for row in A for v in row)


def inf_norm(A: Matrix) -> float:
    return max((sum(abs(v) for v in row) for row in A), default=0.0)


def symmetric_eigenvalues(S: Matrix) -> List[float]:
    """Computes all eigenvalues of a real symmetric matrix S."""
    n = len(S)
    if n == 0:
        return []
    if _np is not None:
        return [float(v) for v in _np.linalg.eigvalsh(_np.asarray(S, dtype=float))]
    if n == 1:
        return [float(S[0][0])]

    A = [[0.5 * (S[i][j] + S[j][i]) for j in range(n)] for i in range(n)]
    max_sweeps = 60
    for _ in range(max_sweeps):
        off_norm = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                off_norm += A[p][q] * A[p][q]
        if math.sqrt(off_norm) <= 1.0e-14 * max(1.0, math.sqrt(frobenius_norm_sq(A))):
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) <= 1.0e-15:
                    continue
                app, aqq = A[p][p], A[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = 0.0
                A[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = A[r][p], A[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        A[r][p] = A[p][r] = nrp
                        A[r][q] = A[q][r] = nrq
    return sorted(A[i][i] for i in range(n))


def _eigs_2x2(a: float, b: float, c: float, d: float) -> Tuple[complex, complex]:
    tr = a + d
    det = a * d - b * c
    disc = tr * tr - 4.0 * det
    root = cmath.sqrt(disc)
    return (0.5 * (tr + root), 0.5 * (tr - root))


def _hessenberg_reduce(A: Matrix) -> Matrix:
    """In-place copy Householder reduction of real matrix A to upper Hessenberg form."""
    n = len(A)
    H = [row[:] for row in A]
    for k in range(n - 2):
        # Build Householder vector on H[k+1:, k]
        x = [H[i][k] for i in range(k + 1, n)]
        norm_x = math.sqrt(sum(v * v for v in x))
        if norm_x <= 1.0e-15:
            continue
        sign = 1.0 if x[0] >= 0.0 else -1.0
        x[0] += sign * norm_x
        norm_v_sq = sum(v * v for v in x)
        if norm_v_sq <= 1.0e-30:
            continue
        beta = 2.0 / norm_v_sq
        # Left multiply: H[k+1:, k:] -= beta * v * (v^T * H[k+1:, k:])
        for j in range(k, n):
            dot = sum(x[i - (k + 1)] * H[i][j] for i in range(k + 1, n))
            for i in range(k + 1, n):
                H[i][j] -= beta * x[i - (k + 1)] * dot
        # Right multiply: H[:, k+1:] -= beta * (H[:, k+1:] * v) * v^T
        for i in range(n):
            dot = sum(H[i][j] * x[j - (k + 1)] for j in range(k + 1, n))
            for j in range(k + 1, n):
                H[i][j] -= beta * dot * x[j - (k + 1)]
        for i in range(k + 2, n):
            H[i][k] = 0.0
    return H


def _qr_step_givens(H: Matrix, m: int, shift: float) -> None:
    """Single shifted QR step on leading m x m upper Hessenberg block using Givens rotations."""
    cs: List[Tuple[float, float]] = []
    for i in range(m):
        H[i][i] -= shift
    for k in range(m - 1):
        a = H[k][k]
        b = H[k + 1][k]
        r = math.hypot(a, b)
        if r <= 1.0e-30:
            cs.append((1.0, 0.0))
            continue
        c = a / r
        s = b / r
        cs.append((c, s))
        for j in range(k, m):
            v1, v2 = H[k][j], H[k + 1][j]
            H[k][j] = c * v1 + s * v2
            H[k + 1][j] = -s * v1 + c * v2
        H[k + 1][k] = 0.0
    for k, (c, s) in enumerate(cs):
        if s == 0.0:
            continue
        lim = min(m, k + 3)
        for i in range(lim):
            v1, v2 = H[i][k], H[i][k + 1]
            H[i][k] = c * v1 + s * v2
            H[i][k + 1] = -s * v1 + c * v2
    for i in range(m):
        H[i][i] += shift


def real_matrix_eigenvalues(A: Matrix) -> List[complex]:
    """Computes all (possibly complex) eigenvalues of an n x n real matrix A."""
    n = len(A)
    if n == 0:
        return []
    if _np is not None:
        return [complex(v) for v in _np.linalg.eigvals(_np.asarray(A, dtype=float))]
    if n == 1:
        return [complex(A[0][0], 0.0)]
    if n == 2:
        l1, l2 = _eigs_2x2(A[0][0], A[0][1], A[1][0], A[1][1])
        return [l1, l2]

    H = _hessenberg_reduce(A)
    eigs: List[complex] = []
    m = n
    max_iter = 250 * n
    it = 0

    while m > 0 and it < max_iter:
        if m == 1:
            eigs.append(complex(H[0][0], 0.0))
            break
        if m == 2:
            l1, l2 = _eigs_2x2(H[0][0], H[0][1], H[1][0], H[1][1])
            eigs.extend([l1, l2])
            break

        # Check deflation at trailing subdiagonal H[m-1][m-2]
        scale1 = abs(H[m - 2][m - 2]) + abs(H[m - 1][m - 1])
        if abs(H[m - 1][m - 2]) <= 1.0e-12 * max(1.0, scale1):
            eigs.append(complex(H[m - 1][m - 1], 0.0))
            m -= 1
            continue

        # Check 2x2 block deflation at H[m-2][m-3]
        if m >= 3:
            scale2 = abs(H[m - 3][m - 3]) + abs(H[m - 2][m - 2])
            if abs(H[m - 2][m - 3]) <= 1.0e-12 * max(1.0, scale2):
                l1, l2 = _eigs_2x2(H[m - 2][m - 2], H[m - 2][m - 1], H[m - 1][m - 2], H[m - 1][m - 1])
                eigs.extend([l1, l2])
                m -= 2
                continue

        # Wilkinson shift from trailing 2x2 block (use real shift closest to H[m-1][m-1])
        a, b = H[m - 2][m - 2], H[m - 2][m - 1]
        c, d = H[m - 1][m - 2], H[m - 1][m - 1]
        tr = a + d
        disc = tr * tr - 4.0 * (a * d - b * c)
        if disc >= 0.0:
            r = math.sqrt(disc)
            mu1, mu2 = 0.5 * (tr + r), 0.5 * (tr - r)
            shift = mu1 if abs(mu1 - d) < abs(mu2 - d) else mu2
        else:
            # Exceptional small perturbation every 10 steps to break symmetry / accelerate 2x2 split
            shift = d + (0.75 * abs(H[m - 1][m - 2]) if (it % 10 == 9) else 0.0)
        _qr_step_givens(H, m, shift)
        it += 1

    # Collect any remaining diagonal / 2x2 blocks if iteration cap hit
    while len(eigs) < n and m > 0:
        if m >= 2 and abs(H[m - 1][m - 2]) > 1.0e-10:
            l1, l2 = _eigs_2x2(H[m - 2][m - 2], H[m - 2][m - 1], H[m - 1][m - 2], H[m - 1][m - 1])
            eigs.extend([l1, l2])
            m -= 2
        else:
            eigs.append(complex(H[m - 1][m - 1], 0.0))
            m -= 1
    return eigs


def matrix_exp(A: Matrix) -> Matrix:
    """Computes exp(A) via SciPy if available, else scaling-and-squaring Taylor order 13."""
    if _scipy_expm is not None and _np is not None:
        return _scipy_expm(_np.asarray(A, dtype=float)).tolist()
    n = len(A)
    norm = inf_norm(A)
    s = max(0, int(math.ceil(math.log2(max(1.0, norm / 0.25)))))
    scale = 2.0 ** s
    B = [[v / scale for v in row] for row in A]

    out = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    term = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for k in range(1, 14):
        term = matmul(term, B)
        inv_k = 1.0 / float(k)
        for i in range(n):
            for j in range(n):
                term[i][j] *= inv_k
                out[i][j] += term[i][j]
    for _ in range(s):
        out = matmul(out, out)
    return out


def spectral_2_norm(M: Matrix) -> float:
    """Exact operator 2-norm ||M||_2 = sqrt(lambda_max(M^T M))."""
    if _np is not None:
        return float(_np.linalg.norm(_np.asarray(M, dtype=float), ord=2))
    mtm = matmul(transpose(M), M)
    eigs = symmetric_eigenvalues(mtm)
    return math.sqrt(max(0.0, max(eigs))) if eigs else 0.0


def time_gradient_2d(t_grid: Sequence[float], y_traj: Matrix) -> Matrix:
    """2nd-order finite-difference derivative dy/dt on possibly non-uniform grid `t_grid`."""
    n = len(t_grid)
    d = len(y_traj[0]) if y_traj else 0
    if n < 2:
        return [[0.0] * d for _ in range(n)]
    if _np is not None:
        g = _np.gradient(_np.asarray(y_traj, dtype=float), _np.asarray(t_grid, dtype=float), axis=0, edge_order=2 if n >= 3 else 1)
        return g.tolist()

    out = [[0.0] * d for _ in range(n)]
    for j in range(d):
        if n == 2:
            dt0 = float(t_grid[1]) - float(t_grid[0])
            slope = (y_traj[1][j] - y_traj[0][j]) / dt0
            out[0][j] = slope
            out[1][j] = slope
            continue
        # Left endpoint (2nd-order 3-point Lagrange derivative)
        h0 = float(t_grid[1]) - float(t_grid[0])
        h1 = float(t_grid[2]) - float(t_grid[1])
        out[0][j] = (
            -(2.0 * h0 + h1) / (h0 * (h0 + h1)) * y_traj[0][j]
            + (h0 + h1) / (h0 * h1) * y_traj[1][j]
            - h0 / (h1 * (h0 + h1)) * y_traj[2][j]
        )
        # Interior points
        for i in range(1, n - 1):
            hm = float(t_grid[i]) - float(t_grid[i - 1])
            hp = float(t_grid[i + 1]) - float(t_grid[i])
            out[i][j] = (
                -hp / (hm * (hm + hp)) * y_traj[i - 1][j]
                + (hp - hm) / (hm * hp) * y_traj[i][j]
                + hm / (hp * (hm + hp)) * y_traj[i + 1][j]
            )
        # Right endpoint
        hm1 = float(t_grid[n - 2]) - float(t_grid[n - 3])
        hm0 = float(t_grid[n - 1]) - float(t_grid[n - 2])
        out[n - 1][j] = (
            hm0 / (hm1 * (hm1 + hm0)) * y_traj[n - 3][j]
            - (hm1 + hm0) / (hm1 * hm0) * y_traj[n - 2][j]
            + (hm1 + 2.0 * hm0) / (hm0 * (hm1 + hm0)) * y_traj[n - 1][j]
        )
    return out
