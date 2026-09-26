"""Phase C helpers: GP surrogate for Pugh(composition) + pounce Pareto-front mapping.

Loads the cached UMA evaluations, fits a Gaussian process (RBF·Constant + WhiteKernel,
the nugget absorbing the k/64 quantization + random-realization scatter), exposes the
closed-form posterior mean as a JAX function, and maps the Pugh-vs-Tm Pareto front with
pounce (ε-constraint over the composition simplex, derivatives via JAX autodiff).
"""
import os, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel
from pounce.jax import from_jax

HERE = os.path.dirname(os.path.abspath(__file__))
from paths import DATA
CACHE = os.path.join(DATA, "nbwta_cache.json")
TM = {"Nb": 2750.0, "W": 3695.0, "Ta": 3290.0}

# ---- data ------------------------------------------------------------------
def load_data(cache=CACHE):
    recs = [r for r in json.load(open(cache)).values() if r.get("ok") and r.get("stable")]
    # aggregate realizations by composition (mean Pugh, spread)
    by = {}
    for r in recs:
        by.setdefault((r["nNb"], r["nW"], r["nTa"]), []).append(r)
    X, y, spread, Tm = [], [], [], []
    for (nNb, nW, nTa), g in by.items():
        X.append([nNb / 64, nW / 64])
        p = [gi["pugh"] for gi in g]
        y.append(np.mean(p)); spread.append(np.std(p) if len(p) > 1 else 0.0)
        Tm.append(g[0]["Tm"])
    return (np.array(X), np.array(y), np.array(spread), np.array(Tm),
            len(recs), len(by))

def tm_np(x):                                   # x = (xNb, xW)
    xNb, xW = x[0], x[1]; xTa = 1 - xNb - xW
    return xNb * TM["Nb"] + xW * TM["W"] + xTa * TM["Ta"]

# ---- GP fit + closed-form JAX posterior mean -------------------------------
def fit_gp(X, y, noise0=0.05):
    k = (C(1.0, (1e-2, 1e2)) * RBF([0.3, 0.3], (0.08, 2.0))
         + WhiteKernel(noise0**2, (1e-4, 5.0)))
    return GaussianProcessRegressor(kernel=k, normalize_y=True,
                                    n_restarts_optimizer=8, random_state=0).fit(X, y)

def gp_params(gp):
    p = gp.kernel_.get_params()
    cval = float(next(v for kk, v in p.items() if kk.endswith("constant_value")))
    ls = np.atleast_1d(next(v for kk, v in p.items() if kk.endswith("length_scale"))).astype(float)
    if ls.size == 1: ls = np.repeat(ls, gp.X_train_.shape[1])
    noise = float(next((v for kk, v in p.items() if kk.endswith("noise_level")), 0.0))
    Kinv = np.linalg.inv(gp.L_ @ gp.L_.T)       # K^-1 (K already includes the WhiteKernel)
    return dict(cval=cval, ls=jnp.asarray(ls), X=jnp.asarray(gp.X_train_),
                alpha=jnp.asarray(gp.alpha_.ravel()), Kinv=jnp.asarray(Kinv), noise=noise,
                ymean=float(np.ravel(gp._y_train_mean)[0]),
                ystd=float(np.ravel(gp._y_train_std)[0]))

def _kvec(x, p):
    d = (x - p["X"]) / p["ls"]
    return p["cval"] * jnp.exp(-0.5 * jnp.sum(d * d, axis=1))

def mu_jax(x, p):                               # differentiable Pugh posterior mean
    return p["ymean"] + p["ystd"] * jnp.sum(p["alpha"] * _kvec(x, p))

def sigma_jax(x, p):                            # differentiable Pugh posterior std
    k = _kvec(x, p)
    var = (p["cval"] + p["noise"]) - k @ (p["Kinv"] @ k)
    return p["ystd"] * jnp.sqrt(jnp.clip(var, 1e-10))

def tm_jax(x):
    xNb, xW = x[0], x[1]; xTa = 1 - xNb - xW
    return xNb * TM["Nb"] + xW * TM["W"] + xTa * TM["Ta"]

# ---- pounce front: max Pugh s.t. Tm >= eps, x on simplex -------------------
def solve_point(p, eps, x0, k_sigma=0.0, sig=None):
    """One front point. k_sigma>0 with a sigma(x) callable gives the robust (LCB) front."""
    def f(x):
        v = mu_jax(x, p)
        return -(v - k_sigma * sig(x)) if k_sigma and sig else -v
    def g(x):
        return jnp.array([tm_jax(x) - eps, 1.0 - x[0] - x[1]])   # Tm>=eps ; simplex
    prob = from_jax(f, g, n=2, m=2, lb=[0.0, 0.0], ub=[1.0, 1.0],
                    cl=[0.0, 0.0], cu=[1e19, 1e19])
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
        x, status = solve_point(p, eps, x0, **kw)
        if x is None:
            continue
        x0 = x
        if last_kept is not None and np.max(np.abs(x - last_kept)) < dedupe_tol:
            continue
        last_kept = x
        front.append(dict(xNb=float(x[0]), xW=float(x[1]), xTa=float(1 - x[0] - x[1]),
                          Tm=float(tm_np(x)), pugh=float(mu_jax(x, p))))
    return front
