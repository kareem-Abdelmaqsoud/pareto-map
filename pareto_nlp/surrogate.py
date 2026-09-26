"""Shared GPR surrogate for the Pareto-front-mapping demos.

Fits one GPR per objective (yield Y, selectivity S) on the same non-convex toy
reaction used in gpr_pounce_front.py, and exposes closed-form posterior mean,
gradient, and Hessian (analytic), plus a Pyomo expression builder and a pounce
solve driver. Deterministic (seed 0), so it reproduces the earlier front.
"""
import os, json, subprocess, numpy as np
import pyomo.environ as pyo
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "runs"); os.makedirs(WORK, exist_ok=True)
RNG = np.random.default_rng(0)
NOISE = 0.02

# resolve pounce binary: POUNCE_BIN env, else the current 0.8.0 release, else PATH
_P08 = "/Users/jkitchin/projects/pounce/target/release/pounce"
POUNCE = os.environ.get("POUNCE_BIN") or (_P08 if os.path.exists(_P08) else "pounce")

def g(x2):     return np.exp(-((x2 - 0.5) / 0.30) ** 2)
def Y_true(X): return (1 - X[:, 0]) ** 2 * g(X[:, 1])
def S_true(X): return X[:, 0] * g(X[:, 1])

_grid = np.linspace(0.05, 0.95, 6)
Xtr = np.array([[a, b] for a in _grid for b in _grid])
_Ytr = Y_true(Xtr) + RNG.normal(0, NOISE, len(Xtr))
_Str = S_true(Xtr) + RNG.normal(0, NOISE, len(Xtr))

def _fit(y):
    k = C(1.0, (1e-2, 1e2)) * RBF(0.25, (5e-2, 1.0)) + WhiteKernel(NOISE**2, (1e-6, 1e-1))
    return GaussianProcessRegressor(kernel=k, normalize_y=True,
                                    n_restarts_optimizer=4, random_state=0).fit(Xtr, y)

def _params(gp):
    p = gp.kernel_.get_params()
    cval = float(next(v for kk, v in p.items() if kk.endswith("constant_value")))
    ell  = float(next(v for kk, v in p.items() if kk.endswith("length_scale")))
    ymean = float(np.ravel(gp._y_train_mean)[0])
    ystd  = float(np.ravel(gp._y_train_std)[0])
    # fold constants into beta_i so mu(x) = ymean + sum_i beta_i * exp(-||x-Xi||^2/(2 ell^2))
    beta = ystd * gp.alpha_.ravel() * cval
    return dict(ell=ell, ymean=ymean, beta=beta, X=gp.X_train_.copy())

gpY, gpS = _fit(_Ytr), _fit(_Str)
pY, pS = _params(gpY), _params(gpS)

# ---- analytic closed form: mean, gradient, Hessian --------------------------
def mu(x, p):
    d = p["X"] - x
    e = p["beta"] * np.exp(-0.5 * np.sum(d * d, axis=1) / p["ell"]**2)
    return p["ymean"] + e.sum()

def grad(x, p):
    d = x - p["X"]                                   # (n,2)
    e = p["beta"] * np.exp(-0.5 * np.sum(d * d, axis=1) / p["ell"]**2)
    return -(e[:, None] * d).sum(0) / p["ell"]**2

def hess(x, p):
    l2 = p["ell"]**2
    d = x - p["X"]
    e = p["beta"] * np.exp(-0.5 * np.sum(d * d, axis=1) / l2)
    H = np.zeros((2, 2))
    for i in range(len(e)):
        H += e[i] * (np.outer(d[i], d[i]) / l2**2 - np.eye(2) / l2)
    return H

# validate analytic mean/grad against sklearn + finite differences (import-time)
_Xchk = RNG.random((150, 2))
assert np.max(np.abs([mu(x, pY) for x in _Xchk] - gpY.predict(_Xchk))) < 1e-8
assert np.max(np.abs([mu(x, pS) for x in _Xchk] - gpS.predict(_Xchk))) < 1e-8
_h = 1e-6
for p in (pY, pS):
    x = np.array([0.37, 0.52])
    fd = np.array([(mu(x + _h*ei, p) - mu(x - _h*ei, p)) / (2*_h) for ei in np.eye(2)])
    assert np.max(np.abs(fd - grad(x, p))) < 1e-6

# ---- Pyomo expression + pounce driver --------------------------------------
def gp_expr(m, p):
    b, X, l2 = p["beta"], p["X"], p["ell"]**2
    return p["ymean"] + sum(
        b[i] * pyo.exp(-0.5 * ((m.x1 - X[i, 0])**2 + (m.x2 - X[i, 1])**2) / l2)
        for i in range(len(b)))

def solve_pounce(m, tag):
    stub = os.path.join(WORK, tag)
    m.write(stub + ".nl", format="nl", io_options={"symbolic_solver_labels": True})
    cols = [l.strip() for l in open(stub + ".col")]
    subprocess.run([POUNCE, stub + ".nl", stub + ".sol", "--json-output", stub + ".json",
                    "--json-detail", "full", "tol=1e-9"], capture_output=True, text=True)
    rep = json.load(open(stub + ".json"))
    sol = rep["solution"]
    niter = len(rep.get("iterations", []) or [])
    if "x" not in sol:
        return dict(status=sol["status"], x=None, S=None, Y=None, niter=niter, stub=stub)
    xm = dict(zip(cols, sol["x"]))
    x = np.array([xm["x1"], xm["x2"]])
    return dict(status=sol["status"], x=x, S=mu(x, pS), Y=mu(x, pY), niter=niter, stub=stub)
