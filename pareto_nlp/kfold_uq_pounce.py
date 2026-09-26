"""UQ-aware Pareto-front mapping with a pycse KfoldNN surrogate, solved by pounce
via JAX autodiff derivatives -- no equation/.nl form written.

Where UQ enters (all still smooth NLPs pounce solves):
  * mean front:            max mu_Y(x)                 s.t. mu_S(x) >= eps
  * robust / chance front: max (mu_Y - k.sig_Y)(x)     s.t. mu_S(x) - k.sig_S(x) >= eps
    (Gaussian chance-constraint reformulation: P(S>=eps) >= 1-alpha with k = z_{1-alpha})
The KfoldNN gives mu and sigma from its ensemble; both are pure JAX, so pounce.jax
`from_jax` builds gradient/Jacobian/Hessian by autodiff. sigma(x) and its derivatives
come for free -- the whole point of routing derivatives through JAX instead of algebra.
"""
import os, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from pounce.jax import from_jax
from pycse.sklearn.kfoldnn import KfoldNN
from surrogate import Y_true, S_true, HERE
from paths import DATA, FIGS
RNG = np.random.default_rng(0)

# ---- data: sparse noisy experiments of the same non-convex toy reaction -----
grid = np.linspace(0.05, 0.95, 6)
X = np.array([[a, b] for a in grid for b in grid])          # 36 sparse experiments
yS = S_true(X) + RNG.normal(0, 0.04, len(X))
yY = Y_true(X) + RNG.normal(0, 0.04, len(X))

# ---- fit two KfoldNN UQ surrogates (JAX/Flax ensembles) ---------------------
# small xtrain fraction -> diverse ensemble -> honest, spatially varying uncertainty
def fit(y):
    m = KfoldNN(layers=(2, 32, 30), xtrain=0.15, seed=3)
    m.fit(X, y, maxiter=1200)
    return m
mS, mY = fit(yS), fit(yY)
print(f"[fit] KfoldNN R^2  S={mS.score(X,yS):.3f}  Y={mY.score(X,yY):.3f}")

# ---- pure-JAX mean / std from the ensemble params (float64 for pounce) ------
def jaxify(model):
    pars = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), model.optpars_)
    apply = model.nn_.apply
    def mean(x): return apply(pars, x.reshape(1, -1))[0].mean()
    def std(x):  P = apply(pars, x.reshape(1, -1))[0]; return jnp.sqrt(P.var() + 1e-9)
    return mean, std
muS, sigS = jaxify(mS)
muY, sigY = jaxify(mY)

# ---- solve a front by sweeping eps; derivatives via JAX autodiff ------------
LB, UB = [0.0, 0.0], [1.0, 1.0]
def sweep(fobj, gcon, epslist):
    front, x0 = [], np.array([0.5, 0.5])
    for eps in epslist:
        prob = from_jax(fobj, lambda x, e=eps: jnp.array([gcon(x) - e]),
                        n=2, m=1, lb=LB, ub=UB, cl=[0.0], cu=[1e19])
        prob.add_option("print_level", 0); prob.add_option("tol", 1e-8)
        r = prob.solve(x0)
        x = np.asarray(getattr(r, "x", r[0] if isinstance(r, tuple) else None), float)
        st = getattr(r, "status", None)
        if x is None or (st is not None and "Infeas" in str(st)):
            continue
        x0 = x
        front.append(dict(x=x.tolist(),
                          muS=float(muS(x)), muY=float(muY(x)),
                          sigS=float(sigS(x)), sigY=float(sigY(x))))
    return front

K = 1.645                                   # ~95% one-sided chance constraint
eps_grid = np.linspace(0.05, 0.85, 15)
mean_front  = sweep(lambda x: -muY(x), muS, eps_grid)                       # max muY s.t. muS>=eps
robust_front = sweep(lambda x: -(muY(x) - K * sigY(x)),                     # max LCB_Y
                     lambda x: muS(x) - K * sigS(x), eps_grid)              # s.t. LCB_S>=eps
print(f"[front] mean: {len(mean_front)} pts   robust(k={K}): {len(robust_front)} pts")

json.dump(dict(mean=mean_front, robust=robust_front, K=K),
          open(os.path.join(DATA, "results_kfold_uq.json"), "w"), indent=2)
print("[done] wrote results_kfold_uq.json -- run plot_analytic_validation.py to plot it "
      "alongside the epsilon-constraint-vs-weighted-sum panel")
