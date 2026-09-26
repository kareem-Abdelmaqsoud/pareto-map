"""
Constraint-based Pareto-front mapping on a GPR surrogate, solved with pounce.

Contrast with the Abolhasani sampling/BO approach: instead of accumulating
non-dominated *samples*, we fit a differentiable GPR surrogate and then SOLVE
for each front point as a constrained NLP (epsilon-constraint), tracing the
front by warm-started continuation. A weighted-sum sweep is run through the
same solver to show it misses the non-convex interior that epsilon-constraint
recovers.

Reaction toy (2 conditions x in [0,1]^2):
    x1  ~ normalized "temperature"  (drives the yield/selectivity trade-off)
    x2  ~ a nuisance condition, optimal at 0.5 for both objectives
Ground truth (before GP fit):
    g(x2) = exp(-((x2-0.5)/0.30)^2)
    Yield        Y(x) = (1-x1)^2 * g(x2)
    Selectivity  S(x) =  x1      * g(x2)
Along the Pareto set (x2=0.5): Y = (1-S)^2  -> a front bowed toward the origin,
i.e. NON-CONVEX: weighted-sum scalarization can only reach its two endpoints.
"""
import os, json, subprocess, numpy as np
import pyomo.environ as pyo
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel

HERE = os.path.dirname(os.path.abspath(__file__))
from paths import DATA
WORK = os.path.join(HERE, "runs"); os.makedirs(WORK, exist_ok=True)
RNG = np.random.default_rng(0)

# ----------------------------------------------------------------------------
# 1. Ground truth + noisy "experiments"
# ----------------------------------------------------------------------------
def g(x2):      return np.exp(-((x2 - 0.5) / 0.30) ** 2)
def Y_true(X):  return (1 - X[:, 0]) ** 2 * g(X[:, 1])
def S_true(X):  return X[:, 0] * g(X[:, 1])

grid = np.linspace(0.05, 0.95, 6)
Xtr = np.array([[a, b] for a in grid for b in grid])          # 36 experiments
noise = 0.02
Ytr = Y_true(Xtr) + RNG.normal(0, noise, len(Xtr))
Str = S_true(Xtr) + RNG.normal(0, noise, len(Xtr))

# ----------------------------------------------------------------------------
# 2. Fit one GPR per objective; extract a closed-form posterior mean
# ----------------------------------------------------------------------------
def fit_gp(y):
    k = C(1.0, (1e-2, 1e2)) * RBF(0.25, (5e-2, 1.0)) + WhiteKernel(noise**2, (1e-6, 1e-1))
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=4,
                                  random_state=0).fit(Xtr, y)
    return gp

def closed_form_params(gp):
    """Return (cval, ell, alpha, Xtr, ymean, ystd) for mu(x)=ymean+ystd*sum_i alpha_i*cval*exp(-0.5*||x-Xi||^2/ell^2)."""
    p = gp.kernel_.get_params()
    cval = next(v for kk, v in p.items() if kk.endswith("constant_value"))
    ell  = next(v for kk, v in p.items() if kk.endswith("length_scale"))
    ymean = float(np.ravel(gp._y_train_mean)[0])
    ystd  = float(np.ravel(gp._y_train_std)[0])
    return float(cval), float(ell), gp.alpha_.ravel().copy(), gp.X_train_.copy(), ymean, ystd

def mu_np(x, params):
    cval, ell, alpha, Xt, ymean, ystd = params
    d2 = np.sum((Xt - x) ** 2, axis=1)
    return ymean + ystd * np.sum(alpha * cval * np.exp(-0.5 * d2 / ell**2))

gpY, gpS = fit_gp(Ytr), fit_gp(Str)
pY, pS = closed_form_params(gpY), closed_form_params(gpS)

# validate closed form vs sklearn.predict on a random grid
Xchk = RNG.random((200, 2))
errY = np.max(np.abs([mu_np(x, pY) for x in Xchk] - gpY.predict(Xchk)))
errS = np.max(np.abs([mu_np(x, pS) for x in Xchk] - gpS.predict(Xchk)))
assert errY < 1e-8 and errS < 1e-8, (errY, errS)
print(f"[validate] closed-form vs sklearn max err: Y={errY:.1e} S={errS:.1e}")

# ----------------------------------------------------------------------------
# 3. Pyomo model builder (GP means written out as algebra) + pounce driver
# ----------------------------------------------------------------------------
def gp_expr(m, params):
    cval, ell, alpha, Xt, ymean, ystd = params
    return ymean + ystd * sum(
        alpha[i] * cval * pyo.exp(-0.5 * ((m.x1 - Xt[i, 0])**2 + (m.x2 - Xt[i, 1])**2) / ell**2)
        for i in range(len(alpha)))

def build(mode, level, x0):
    m = pyo.ConcreteModel()
    x0 = np.clip(x0, 1e-6, 1 - 1e-6)         # keep warm-start strictly inside the box
    m.x1 = pyo.Var(bounds=(0, 1), initialize=float(x0[0]))
    m.x2 = pyo.Var(bounds=(0, 1), initialize=float(x0[1]))
    Yhat, Shat = gp_expr(m, pY), gp_expr(m, pS)
    if mode == "eps":                       # max Yhat s.t. Shat >= level
        m.obj = pyo.Objective(expr=Yhat, sense=pyo.maximize)
        m.con = pyo.Constraint(expr=Shat >= level)
    else:                                   # weighted sum: max w*Shat+(1-w)*Yhat
        w = level
        m.obj = pyo.Objective(expr=w * Shat + (1 - w) * Yhat, sense=pyo.maximize)
    return m

def solve(m, tag):
    stub = os.path.join(WORK, tag)
    m.write(stub + ".nl", format="nl", io_options={"symbolic_solver_labels": True})
    cols = [l.strip() for l in open(stub + ".col")]
    r = subprocess.run(["pounce", stub + ".nl", stub + ".sol",
                        "--json-output", stub + ".json", "--json-detail", "full",
                        "tol=1e-9"], capture_output=True, text=True)
    rep = json.load(open(stub + ".json"))
    sol = rep["solution"]
    niter = len(rep.get("iterations", []) or [])
    if "x" not in sol:                        # infeasible / failed: no primal returned
        return dict(status=sol["status"], x=None, Y=None, S=None,
                    niter=niter, report=stub + ".json", nl=stub + ".nl", sol=stub + ".sol")
    xmap = dict(zip(cols, sol["x"]))
    x = np.array([xmap["x1"], xmap["x2"]])
    return dict(status=sol["status"], x=x,
                Y=mu_np(x, pY), S=mu_np(x, pS),
                niter=niter, report=stub + ".json", nl=stub + ".nl", sol=stub + ".sol")

# ----------------------------------------------------------------------------
# 4a. epsilon-constraint sweep with WARM-STARTED continuation
# ----------------------------------------------------------------------------
eps_levels = np.linspace(0.02, 0.98, 17)
x0 = np.array([0.5, 0.5])                    # cold start for the first point only
eps_front, eps_rows = [], []
for j, eps in enumerate(eps_levels):
    res = solve(build("eps", eps, x0), f"eps_{j:02d}")
    if res["x"] is None:                     # hit the achievable-selectivity limit
        eps_rows.append(dict(eps=float(eps), x1=None, x2=None, S=None, Y=None,
                             status=res["status"], niter=res["niter"]))
        print(f"[eps ] eps={eps:0.3f}  --INFEASIBLE ({res['status']}): "
              f"epsilon exceeds achievable selectivity; front endpoint reached")
        continue
    x0 = res["x"]                            # <-- warm start next solve from previous x*
    eps_front.append((res["S"], res["Y"]))
    eps_rows.append(dict(eps=float(eps), x1=float(res["x"][0]), x2=float(res["x"][1]),
                         S=float(res["S"]), Y=float(res["Y"]),
                         status=res["status"], niter=res["niter"]))
    print(f"[eps ] eps={eps:0.3f}  x=({res['x'][0]:0.3f},{res['x'][1]:0.3f})  "
          f"S={res['S']:0.3f} Y={res['Y']:0.3f}  {res['status']} ({res['niter']} it)")

# ----------------------------------------------------------------------------
# 4b. weighted-sum sweep (same solver) -- collapses to the endpoints
# ----------------------------------------------------------------------------
ws_front = []
for j, w in enumerate(np.linspace(0.02, 0.98, 17)):
    res = solve(build("ws", w, [0.5, 0.5]), f"ws_{j:02d}")
    ws_front.append((res["S"], res["Y"]))

# ----------------------------------------------------------------------------
# 5. dense "true" surrogate front (fine grid over GP means) for reference
# ----------------------------------------------------------------------------
gx = np.linspace(0, 1, 121)
G = np.array([[a, b] for a in gx for b in gx])
Sg = np.array([mu_np(x, pS) for x in G]); Yg = np.array([mu_np(x, pY) for x in G])
pts = np.column_stack([Sg, Yg])
nd = np.ones(len(pts), bool)                 # non-dominated filter (maximize both)
for i in range(len(pts)):
    # i is dominated if some other point is >= in both and > in at least one
    dominated = np.any(np.all(pts >= pts[i], axis=1) & np.any(pts > pts[i], axis=1))
    nd[i] = not dominated
true_front = pts[nd]; true_front = true_front[np.argsort(true_front[:, 0])]

out = dict(eps_rows=eps_rows,
           eps_front=[list(map(float, p)) for p in eps_front],
           ws_front=[list(map(float, p)) for p in ws_front],
           true_front=true_front.tolist())
json.dump(out, open(os.path.join(DATA, "results.json"), "w"), indent=2)
x2s = [r["x2"] for r in eps_rows if r["x2"] is not None]
print(f"\n[done] {len(x2s)} feasible eps-constraint points, "
      f"nuisance x2 mean={np.mean(x2s):.3f} (target 0.5)")
print(f"[files] reports in {WORK}")
