import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solveh_banded


def fit(x, y, lam):
    """Heights g and second derivatives gam of the smoothing spline."""
    h = np.diff(x)
    a, c = 1/h[:-1], 1/h[1:]          # non-zeros of each column of Q: a, b, c
    b = -a - c
    m = len(x) - 2
    ab = np.zeros((3, m))             # R + lam Q^T Q, upper bands only
    ab[2] = (h[:-1] + h[1:])/3 + lam*(a*a + b*b + c*c)
    ab[1, 1:] = h[1:-1]/6 + lam*(b[:-1]*a[1:] + c[:-1]*b[1:])
    ab[0, 2:] = lam*c[:-2]*a[2:]
    u = solveh_banded(ab, a*y[:-2] + b*y[1:-1] + c*y[2:])
    Qu = np.zeros(len(x))
    Qu[:-2] += a*u
    Qu[1:-1] += b*u
    Qu[2:] += c*u
    return y - lam*Qu, np.concatenate(([0.0], u, [0.0]))


def evaluate(x, g, gam, t):
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 2)
    h = x[i+1] - x[i]
    l, r = t - x[i], x[i+1] - t
    return (r*g[i] + l*g[i+1])/h - l*r/6*((1 + l/h)*gam[i+1] + (1 + r/h)*gam[i])


def gcv(x, y, lam):
    n = len(x)
    # column j of the smoother matrix S is the fit to the j-th unit vector
    S = np.column_stack([fit(x, e, lam)[0] for e in np.eye(n)])
    res = y - S @ y
    return n*np.sum(res**2) / np.trace(np.eye(n) - S)**2


f = lambda x: 1/(1 + 25*x**2)
x = np.linspace(-1, 1, 31)
y = f(x) + 0.1*np.random.default_rng(2026).standard_normal(len(x))

lams = np.logspace(-10, 2, 241)
lam = lams[np.argmin([gcv(x, y, l) for l in lams])]

t = np.linspace(-1, 1, 2001)
s = evaluate(x, *fit(x, y, lam), t)
print("lambda =", lam)
print("RMSE   =", np.sqrt(np.mean((s - f(t))**2)))

plt.plot(t, f(t), color="gray", label="true f")
plt.plot(t, s, label="smoothing spline")
plt.plot(x, y, "k.", label="data")
plt.legend()
plt.show()
