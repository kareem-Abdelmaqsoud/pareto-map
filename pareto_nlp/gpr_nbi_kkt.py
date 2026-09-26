"""Two more principled front-mapping methods on the GPR surrogate.

(A) Normal Boundary Intersection (NBI): a sequence of NLPs solved by pounce that
    place points EVENLY along the front (fixes epsilon-constraint's uneven spacing).
(B) KKT pseudo-arclength predictor-corrector continuation: walks the Pareto
    manifold directly by solving the first-order optimality equations, with NO
    epsilon grid. Traces non-convex fronts because it solves the stationarity
    equations rather than minimizing a scalarization.
"""
import os, json, numpy as np
import pyomo.environ as pyo
from surrogate import pS, pY, mu, grad, hess, gp_expr, solve_pounce, HERE
from paths import DATA

# ---------------------------------------------------------------------------
# anchors: maximize S alone and Y alone (single-objective solves via pounce)
# ---------------------------------------------------------------------------
def anchor(which):
    m = pyo.ConcreteModel()
    m.x1 = pyo.Var(bounds=(0, 1), initialize=0.5)
    m.x2 = pyo.Var(bounds=(0, 1), initialize=0.5)
    m.obj = pyo.Objective(expr=gp_expr(m, pS if which == "S" else pY), sense=pyo.maximize)
    return solve_pounce(m, f"anchor_{which}")

aS, aY = anchor("S"), anchor("Y")
Smax, YatS = aS["S"], aS["Y"]
Ymax, SatY = aY["Y"], aY["S"]
print(f"[anchors] S-opt: S={Smax:.3f} Y={YatS:.3f}   Y-opt: S={SatY:.3f} Y={Ymax:.3f}")

# ---------------------------------------------------------------------------
# (A) NBI: even spacing.  Work in minimization sense f=(-S,-Y); utopia F*=(-Smax,-Ymax)
#     Phi columns = F(anchor)-F* ; quasi-normal n = -Phi @ 1
# ---------------------------------------------------------------------------
Phi = np.array([[0.0, Smax - SatY],
                [Ymax - YatS, 0.0]])
n = -Phi @ np.ones(2)

def build_nbi(b):
    m = pyo.ConcreteModel()
    m.x1 = pyo.Var(bounds=(0, 1), initialize=0.5)
    m.x2 = pyo.Var(bounds=(0, 1), initialize=0.5)
    m.t = pyo.Var(initialize=0.0)
    Shat, Yhat = gp_expr(m, pS), gp_expr(m, pY)
    lhs = Phi @ np.array([b, 1 - b])
    m.c1 = pyo.Constraint(expr=lhs[0] + m.t * n[0] == Smax - Shat)  # F(x)-F* = (Smax-S, Ymax-Y)
    m.c2 = pyo.Constraint(expr=lhs[1] + m.t * n[1] == Ymax - Yhat)
    m.obj = pyo.Objective(expr=m.t, sense=pyo.maximize)
    return m

nbi = []
for j, b in enumerate(np.linspace(0.0, 1.0, 13)):
    r = solve_pounce(build_nbi(b), f"nbi_{j:02d}")
    if r["x"] is not None:
        nbi.append((r["S"], r["Y"]))
nbi = np.array(sorted(nbi))
# arc-length spacing of the point set, coefficient of variation (lower = more even)
def cv_spacing(front):
    d = np.linalg.norm(np.diff(front, axis=0), axis=1)
    return d.std() / d.mean()
print(f"[NBI ] {len(nbi)} points, spacing CV={cv_spacing(nbi):.3f}")

# ---------------------------------------------------------------------------
# (B) KKT pseudo-arclength continuation.  Interior Pareto stationarity (max both):
#     G(x,w) = w*gradY(x) + (1-w)*gradS(x) = 0    (2 eqns; unknowns u=(x1,x2,w))
# ---------------------------------------------------------------------------
def G(u):
    x, w = u[:2], u[2]
    return w * grad(x, pY) + (1 - w) * grad(x, pS)

def J(u):
    x, w = u[:2], u[2]
    Jx = w * hess(x, pY) + (1 - w) * hess(x, pS)          # 2x2
    Jw = (grad(x, pY) - grad(x, pS)).reshape(2, 1)        # 2x1
    return np.hstack([Jx, Jw])                            # 2x3

def newton_fixed_w(x0, w, it=40):
    x = x0.copy()
    for _ in range(it):
        r = w * grad(x, pY) + (1 - w) * grad(x, pS)
        if np.linalg.norm(r) < 1e-12: break
        Hx = w * hess(x, pY) + (1 - w) * hess(x, pS)
        x = x - np.linalg.solve(Hx, r)
    return x

# seed at a mid-front interior point (w=0.5), then trace both ways along the manifold
u = np.array([*newton_fixed_w(np.array([0.4, 0.5]), 0.5), 0.5])
def tangent(u, prev=None):
    _, _, Vt = np.linalg.svd(J(u))
    tau = Vt[-1]
    if prev is not None and tau @ prev < 0: tau = -tau
    return tau / np.linalg.norm(tau)

def trace(u0, sign, h=0.03, nmax=200):
    pts, u, prev = [], u0.copy(), None
    for _ in range(nmax):
        x, w = u[:2], u[2]
        if not (0.01 < w < 0.999 and -0.005 < x[0] < 1.005 and 0.02 < x[1] < 0.98):
            break
        pts.append((mu(x, pS), mu(x, pY)))
        tau = tangent(u, prev if prev is not None else sign * np.array([0, 0, -1.0]))
        prev = tau
        up = u + h * tau                                  # predictor
        for _ in range(12):                               # pseudo-arclength corrector
            H = np.concatenate([G(up), [tau @ (up - (u + h * tau))]])
            if np.linalg.norm(H) < 1e-11: break
            JH = np.vstack([J(up), tau])
            up = up - np.linalg.solve(JH, H)
        u = up
    return pts

kkt = np.array(sorted(trace(u, +1) + trace(u, -1)))
print(f"[KKT ] {len(kkt)} continuation points, spacing CV={cv_spacing(kkt):.3f}")
# check the traced points sit on the surrogate front (compare Y to reference near each S)
json.dump(dict(nbi=nbi.tolist(), kkt=kkt.tolist(),
               anchors=dict(Smax=Smax, Ymax=Ymax, YatS=YatS, SatY=SatY)),
          open(os.path.join(DATA, "results_nbi_kkt.json"), "w"), indent=2)
print("[done] wrote results_nbi_kkt.json")
