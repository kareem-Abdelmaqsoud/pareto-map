"""Element-parametric GP surrogate + pounce front for a ternary alloy.

Generalizes nbwta_surrogate.py: reuses the element-agnostic GP fit and JAX posterior
mean/std, and parametrizes the melting-temperature coefficients and cache. Design variable
is the first two element fractions (x0, x1); x2 = 1 - x0 - x1.
"""
import os, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from pounce.jax import from_jax
from nbwta_surrogate import fit_gp, gp_params, mu_jax, sigma_jax, HERE   # reuse GP machinery
from paths import DATA

TMv = np.array([2896.0, 2750.0, 3290.0])          # Tm aligned to element order [0,1,2]
CACHE = os.path.join(DATA, "monbta_cache.json")
LABELS = ("Mo", "Nb", "Ta")

def set_system(tmv, cache_name, labels):
    global TMv, CACHE, LABELS
    TMv = np.asarray(tmv, float); CACHE = os.path.join(DATA, cache_name); LABELS = tuple(labels)

def load_data(cache=None):
    recs = [r for r in json.load(open(cache or CACHE)).values() if r.get("ok") and r.get("stable")]
    by = {}
    for r in recs:
        by.setdefault(tuple(r["counts"]), []).append(r)
    X, y, spread, Tm = [], [], [], []
    for cnt, g in by.items():
        X.append([g[0]["fracs"][0], g[0]["fracs"][1]])
        pp = [gi["pugh"] for gi in g]
        y.append(np.mean(pp)); spread.append(np.std(pp) if len(pp) > 1 else 0.0)
        Tm.append(g[0]["Tm"])
    return np.array(X), np.array(y), np.array(spread), np.array(Tm), len(recs), len(by)

def tm_np(x):
    x0, x1 = x[0], x[1]
    return TMv[0] * x0 + TMv[1] * x1 + TMv[2] * (1 - x0 - x1)

def tm_jax(x):
    x0, x1 = x[0], x[1]
    return TMv[0] * x0 + TMv[1] * x1 + TMv[2] * (1 - x0 - x1)

def solve_point(p, eps, x0, k_sigma=0.0, sig=None):
    def f(x):
        v = mu_jax(x, p)
        return -(v - k_sigma * sig(x)) if k_sigma and sig else -v
    def g(x):
        return jnp.array([tm_jax(x) - eps, 1.0 - x[0] - x[1]])
    prob = from_jax(f, g, n=2, m=2, lb=[0.0, 0.0], ub=[1.0, 1.0], cl=[0.0, 0.0], cu=[1e19, 1e19])
    prob.add_option("print_level", 0); prob.add_option("tol", 1e-8)
    x, info = prob.solve(np.clip(x0, 1e-6, 1 - 1e-6))
    ok = "Succeeded" in info.get("status_msg", "")
    return (np.asarray(x, float) if ok else None), info.get("status_msg", "")

def map_front(p, eps_grid, dedupe_tol=0.01, **kw):
    """Sweep eps; skip a solve that lands within dedupe_tol (composition, L-inf) of the
    last kept point -- this happens once eps drops below the front's own achievable
    floor, where every lower eps just re-finds the same optimum."""
    front, x0, last_kept = [], np.array([0.34, 0.33]), None
    for eps in eps_grid:
        x, _ = solve_point(p, eps, x0, **kw)
        if x is None: continue
        x0 = x
        if last_kept is not None and np.max(np.abs(x - last_kept)) < dedupe_tol:
            continue
        last_kept = x
        front.append(dict(x0=float(x[0]), x1=float(x[1]), x2=float(1 - x[0] - x[1]),
                          Tm=float(tm_np(x)), pugh=float(mu_jax(x, p))))
    return front
