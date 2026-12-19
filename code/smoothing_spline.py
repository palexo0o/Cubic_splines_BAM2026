"""Cubic smoothing spline (Reinsch form).

Minimises  sum_i (y_i - g(x_i))^2 + lam * int g''(x)^2 dx .
"""
import numpy as np
from scipy.linalg import solveh_banded, cholesky, solve_triangular, svd


def qr_matrices(x):
    """Dense Q (N+1 x N-1) and R (N-1 x N-1). Only used to choose lambda."""
    h = np.diff(x)
    m = len(x) - 2
    Q = np.zeros((m + 2, m))
    R = np.zeros((m, m))
    for j in range(m):
        Q[j, j] = 1 / h[j]
        Q[j + 1, j] = -1 / h[j] - 1 / h[j + 1]
        Q[j + 2, j] = 1 / h[j + 1]
        R[j, j] = (h[j] + h[j + 1]) / 3
        if j + 1 < m:
            R[j, j + 1] = R[j + 1, j] = h[j + 1] / 6
    return Q, R


def fit(x, y, lam):
    """Return nodal values g and second derivatives gam. O(N) work."""
    h = np.diff(x)
    a = 1 / h[:-1]                    # the three non-zeros in column j of Q
    c = 1 / h[1:]
    b = -a - c
    m = len(x) - 2
    ab = np.zeros((3, m))             # upper band storage of R + lam Q^T Q
    ab[2] = (h[:-1] + h[1:]) / 3 + lam * (a*a + b*b + c*c)
    ab[1, 1:] = h[1:-1] / 6 + lam * (b[:-1]*a[1:] + c[:-1]*b[1:])
    ab[0, 2:] = lam * c[:-2] * a[2:]
    rhs = a*y[:-2] + b*y[1:-1] + c*y[2:]          # Q^T y
    u = solveh_banded(ab, rhs)
    Qu = np.zeros_like(y, dtype=float)
    Qu[:-2] += a*u
    Qu[1:-1] += b*u
    Qu[2:] += c*u
    g = y - lam * Qu
    gam = np.concatenate(([0.0], u, [0.0]))       # natural end conditions
    return g, gam


def evaluate(x, g, gam, t):
    """Evaluate the spline at points t inside [x[0], x[-1]]."""
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    h = x[i + 1] - x[i]
    l, r = t - x[i], x[i + 1] - t
    return ((r*g[i] + l*g[i+1]) / h
            - l*r/6 * ((1 + l/h)*gam[i+1] + (1 + r/h)*gam[i]))


class Selector:
    """Diagonalise the smoother once per set of nodes, then GCV is cheap.

    S_lam = (I + lam K)^-1,  K = Q R^-1 Q^T = U diag(d) U^T.
    """
    def __init__(self, x):
        Q, R = qr_matrices(x)
        L = cholesky(R, lower=True)
        M = solve_triangular(L, Q.T, lower=True).T     # K = M M^T
        U, s, _ = svd(M, full_matrices=True)
        self.U = U
        self.d = np.concatenate((s**2, [0.0, 0.0]))    # straight lines: d = 0

    def gcv(self, y, lams):
        z2 = (self.U.T @ y)**2
        ld = np.outer(lams, self.d)
        w = ld / (1 + ld)                              # eigenvalues of I - S
        return len(y) * (w**2 @ z2) / w.sum(axis=1)**2

    def smooth(self, y, lams):
        """Nodal values for every lambda (one row each)."""
        z = self.U.T @ y
        return (z / (1 + np.outer(lams, self.d))) @ self.U.T

    def dof(self, lam):
        return np.sum(1 / (1 + lam * self.d))


LAMS = np.logspace(-10, 2, 241)


def gcv_lambda(sel, y):
    return LAMS[np.argmin(sel.gcv(y, LAMS))]
