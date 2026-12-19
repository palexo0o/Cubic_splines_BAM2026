import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial import legendre
from scipy.interpolate import BarycentricInterpolator
from smoothing_spline import fit, evaluate, Selector, gcv_lambda, LAMS

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "font.serif": ["cmr10"], "axes.unicode_minus": False,
                     "axes.formatter.use_mathtext": True, "font.size": 9,
                     "legend.frameon": False, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN = "#2a78d6", "#d9541e", "#0f8a5f"

f = lambda x: 1/(1 + 25*x**2)
SIGMA = 0.1
T = np.linspace(-1, 1, 2001)
rmse = lambda s: np.sqrt(np.mean((s - f(T))**2))
emax = lambda s: np.abs(s - f(T)).max()


def lsq_poly(x, y, maxdeg=20):
    """Least-squares polynomial, degree picked by GCV (Legendre basis)."""
    best = None
    for p in range(1, min(maxdeg, len(x) - 2) + 1):
        V = legendre.legvander(x, p)
        c = np.linalg.lstsq(V, y, rcond=None)[0]
        score = len(x)*np.sum((y - V @ c)**2) / (len(x) - p - 1)**2
        if best is None or score < best[0]:
            best = (score, p, c)
    return legendre.legval(T, best[2]), best[1]


def interp_poly(x, y):
    return BarycentricInterpolator(x, y, rng=np.random.default_rng(0))(T)


def spline(x, y, lam):
    return evaluate(x, *fit(x, y, lam), T)


N = 30
x = np.linspace(-1, 1, N + 1)
xc = -np.cos((2*np.arange(N + 1) + 1)*np.pi/(2*N + 2))   # Chebyshev nodes
sel = Selector(x)
out = {}

# ---- one data set ------------------------------------------------------
rng = np.random.default_rng(2026)
y = f(x) + SIGMA*rng.standard_normal(N + 1)
lam = gcv_lambda(sel, y)
sp = spline(x, y, lam)
deg = 12                      # best fixed degree over 500 trials (see table)
pl = legendre.legval(T, np.linalg.lstsq(legendre.legvander(x, deg), y, rcond=None)[0])
out["one_gcv_degree"] = lsq_poly(x, y)[1]
P = interp_poly(x, y)
S0 = spline(x, y, 0.0)
out["one"] = dict(lam=lam, dof=sel.dof(lam), deg=deg,
                  P=[rmse(P), emax(P)], S0=[rmse(S0), emax(S0)],
                  lsq=[rmse(pl), emax(pl)], sp=[rmse(sp), emax(sp)])

fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
ax[0].plot(T, P, color=ORANGE, lw=1, label=r"polynomial $p_{30}$")
ax[0].plot(T, S0, color=BLUE, lw=1, ls="--", label=r"spline, $\lambda=0$")
ax[0].set_yscale("symlog", linthresh=1)
ax[0].set_title("interpolation (symlog scale)", fontsize=9)
ax[1].plot(T, f(T), color="0.55", lw=1, label=r"$f$")
ax[1].plot(T, pl, color=GREEN, lw=1.2, ls="-.", label="LSQ, degree %d" % deg)
ax[1].plot(T, sp, color=BLUE, lw=1.4, label="smoothing spline")
ax[1].set_ylim(-0.35, 1.45)
ax[1].set_title("regression", fontsize=9)
for a in ax:
    a.plot(x, y, "k.", ms=4)
    a.set_xlabel("$x$")
ax[0].legend(loc="upper center", fontsize=8)
ax[1].legend(loc="upper left", fontsize=7)
fig.savefig("../fig/compare.pdf"); plt.close(fig)

# ---- three values of lambda --------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.0), sharey=True)
for a, l, name in zip(ax, [1e-7, lam, 1e-1], ["too small", "GCV", "too large"]):
    a.plot(T, f(T), color="0.55", lw=1)
    a.plot(T, spline(x, y, l), color=BLUE, lw=1.3)
    a.plot(x, y, "k.", ms=3.5)
    m, e = ("%.0e" % l).split("e")
    a.set_title(r"%s: $\lambda=%s\times10^{%d}$" % (name, m, int(e)), fontsize=8)
    a.set_xlabel("$x$")
fig.savefig("../fig/lambdas.pdf"); plt.close(fig)

# ---- error and GCV score against lambda --------------------------------
grid = np.logspace(-8, 0, 161)
G = sel.smooth(y, grid)
err = [rmse(evaluate(x, *fit(x, y, l), T)) for l in grid]
score = sel.gcv(y, grid)
best = grid[np.argmin(err)]
out["sweep"] = dict(best=best, best_err=min(err), gcv_err=rmse(sp))
fig, ax = plt.subplots(2, 1, figsize=(4.6, 3.4), sharex=True)
ax[0].loglog(grid, err, color=BLUE); ax[0].set_ylabel("true RMSE")
ax[1].loglog(grid, score, color=ORANGE); ax[1].set_ylabel(r"GCV($\lambda$)")
ax[1].set_xlabel(r"$\lambda$")
for a in ax:
    a.axvline(lam, color="k", lw=0.8, ls="--")
    a.axvline(best, color="0.5", lw=0.8, ls=":")
ax[0].text(lam, max(err)*0.9, " GCV", fontsize=8, ha="left", va="top") if lam > best else \
    ax[0].text(lam, max(err)*0.9, "GCV ", fontsize=8, ha="right", va="top")
ax[0].text(best, max(err)*0.9, "best ", fontsize=8, ha="right", va="top") if lam > best else \
    ax[0].text(best, max(err)*0.9, " best", fontsize=8, ha="left", va="top")
fig.savefig("../fig/gcv.pdf"); plt.close(fig)

# ---- repeated trials ---------------------------------------------------
def trials(sigma, R):
    rng = np.random.default_rng(7)
    res = {k: [] for k in ["P", "Pc", "S0", "lsq", "lsqbest", "gcv", "oracle"]}
    for _ in range(R):
        e = sigma*rng.standard_normal(N + 1)
        y, yc = f(x) + e, f(xc) + e
        curves = {"P": interp_poly(x, y), "Pc": interp_poly(xc, yc),
                  "S0": spline(x, y, 0.0), "lsq": lsq_poly(x, y)[0],
                  "gcv": spline(x, y, gcv_lambda(sel, y))}
        c = np.linalg.lstsq(legendre.legvander(x, 12), y, rcond=None)[0]
        curves["lsqbest"] = legendre.legval(T, c)
        fine = np.logspace(-8, 0, 81)
        errs = [rmse(spline(x, y, l)) for l in fine]
        curves["oracle"] = spline(x, y, fine[np.argmin(errs)])
        for k, s in curves.items():
            res[k].append((rmse(s), emax(s)))
    return {k: np.median(np.array(v), axis=0).tolist() for k, v in res.items()}

out["clean"] = trials(0.0, 1)
out["noisy"] = trials(SIGMA, 500)

# ---- more data ----------------------------------------------------------
Ns = [20, 40, 80, 160, 320, 640]
conv = {"S0": [], "gcv": []}
for n in Ns:
    xx = np.linspace(-1, 1, n + 1)
    s_n = Selector(xx)
    rng = np.random.default_rng(11)
    a, b = [], []
    for _ in range(200):
        yy = f(xx) + SIGMA*rng.standard_normal(n + 1)
        a.append(rmse(spline(xx, yy, 0.0)))
        b.append(rmse(spline(xx, yy, gcv_lambda(s_n, yy))))
    conv["S0"].append(np.median(a)); conv["gcv"].append(np.median(b))
slope = np.polyfit(np.log(np.array(Ns) + 1), np.log(conv["gcv"]), 1)[0]
out["conv"] = dict(N=Ns, **conv, slope=slope)
fig, ax = plt.subplots(figsize=(4.4, 2.6))
ax.loglog(Ns, conv["S0"], "s--", color=ORANGE, ms=4, label=r"interpolating spline ($\lambda=0$)")
ax.loglog(Ns, conv["gcv"], "o-", color=BLUE, ms=4, label="smoothing spline (GCV)")
ax.set_xticks(Ns, [str(n) for n in Ns]); ax.minorticks_off()
ax.set_yticks([0.02, 0.03, 0.05, 0.1], ["0.02", "0.03", "0.05", "0.1"])
ax.set_xlabel("$N$"); ax.set_ylabel("median RMSE"); ax.legend(fontsize=8)
fig.savefig("../fig/conv.pdf"); plt.close(fig)

# ---- how often does GCV fail? --------------------------------------------
fail = {}
for n in [10, 30, 100]:
    xx = np.linspace(-1, 1, n + 1)
    s_n = Selector(xx)
    rng = np.random.default_rng(5)
    fine = np.logspace(-8, 0, 81)
    bad = low = 0
    R = 500
    for _ in range(R):
        yy = f(xx) + SIGMA*rng.standard_normal(n + 1)
        lg = gcv_lambda(s_n, yy)
        e_or = min(rmse(spline(xx, yy, l)) for l in fine)
        bad += rmse(spline(xx, yy, lg)) > 1.5*e_or
        low += s_n.dof(lg) > 0.8*(n + 1)
    fail[n] = [100*bad/R, 100*low/R]
out["fail"] = fail

json.dump(out, open("results.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

from scipy.interpolate import BarycentricInterpolator as B
for name, nodes in [("equi", x), ("cheb", xc)]:
    L = B(nodes, np.eye(N + 1), rng=np.random.default_rng(0))(T)
    print("Lebesgue", name, np.abs(L).sum(axis=1).max())
