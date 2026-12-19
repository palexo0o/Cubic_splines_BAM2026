import time
import numpy as np
from scipy.interpolate import make_smoothing_spline, CubicSpline
from smoothing_spline import fit, evaluate, Selector

rng = np.random.default_rng(1)
x = np.sort(np.concatenate(([-1, 1], rng.uniform(-1, 1, 29))))
y = 1/(1 + 25*x**2) + 0.1*rng.standard_normal(len(x))
t = np.linspace(-1, 1, 2001)

for lam in [1e-6, 1e-4, 1e-2, 1.0]:
    mine = evaluate(x, *fit(x, y, lam), t)
    ref = make_smoothing_spline(x, y, lam=lam)(t)
    print("scipy      lam=%g  max diff %.2e" % (lam, np.abs(mine - ref).max()))
mine = evaluate(x, *fit(x, y, 0.0), t)
print("lam=0 vs natural spline  %.2e" % np.abs(mine - CubicSpline(x, y, bc_type="natural")(t)).max())
for lam in [1e2, 1e4, 1e6]:
    mine = evaluate(x, *fit(x, y, lam), t)
    print("lam=%g vs LS line  %.2e" % (lam, np.abs(mine - np.polyval(np.polyfit(x, y, 1), t)).max()))

# jump condition lam [g'''] = y - g
lam = 1e-4
g, gam = fit(x, y, lam)
g3 = np.diff(gam)/np.diff(x)
jump = np.diff(np.concatenate(([0], g3, [0])))
print("jump condition residual %.2e" % np.abs(lam*jump - (y - g)).max())

# banded solve against the eigen-decomposition
sel = Selector(x)
print("banded vs eig %.2e" % np.abs(sel.smooth(y, [lam])[0] - g).max())

for n in [10**3, 10**4, 10**5, 10**6]:
    xx = np.linspace(-1, 1, n)
    yy = 1/(1 + 25*xx**2) + 0.1*rng.standard_normal(n)
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter(); g, gam = fit(xx, yy, 1e-4); best = min(best, time.perf_counter() - t0)
    print("n=%d time %.2f ms" % (n, 1e3*best), end="")
    if n <= 10**5:
        ref = make_smoothing_spline(xx, yy, lam=1e-4)(xx)
        print("  diff to scipy %.2e" % np.abs(ref - g).max())
    else:
        print()
