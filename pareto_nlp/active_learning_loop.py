"""Closing the loop: front-focused active learning on the synthetic yield/selectivity
problem (data source for the manuscript's front-to-truth-gap claim, Fig. 1b / Section 3.1).

fit KfoldNN surrogates -> trace the mean front with pounce -> pick the highest-sigma
points on the front (pycse's ActiveSurrogate variance acquisition) -> run those
experiments (ground truth) -> refit. Tracks convergence by the mean distance from the
surrogate front to the closed-form true front ("front_gap").

Recovered from active_learning_loop.ipynb (present in the initial commit, dropped when
this directory was cut down to a curated snapshot without being ported to a script).
"""
import os, json, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from pounce.jax import from_jax
from pycse.pyroxy import ActiveSurrogate
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from uq_surrogate import fit_uq, jaxify, sample_experiments, BOUNDS
from surrogate import S_true, Y_true
from paths import DATA, FIGS

rng = np.random.default_rng(1)

# ---- reference true front + a front-tracer and accuracy metric -------------
gx = np.linspace(0, 1, 121); G = np.array([[a, b] for a in gx for b in gx])
P = np.column_stack([S_true(G), Y_true(G)])
nd = np.array([not np.any(np.all(P >= P[i], 1) & np.any(P > P[i], 1)) for i in range(len(P))])
true_front = P[nd][np.argsort(P[nd][:, 0])]

EPS = np.linspace(0.05, 0.85, 10)
def trace_front(muS, muY):
    pts, x0 = [], np.array([0.5, 0.5])
    for eps in EPS:
        prob = from_jax(lambda x: -muY(x), lambda x, e=eps: jnp.array([muS(x) - e]),
                        n=2, m=1, lb=[0, 0], ub=[1, 1], cl=[0.0], cu=[1e19])
        prob.add_option("print_level", 0)
        x, info = prob.solve(x0)
        if "Succeeded" not in info.get("status_msg", ""): continue
        x0 = np.asarray(x, float); pts.append(x0)
    return np.array(pts)

def front_gap(muSf, muYf):
    sf = np.column_stack([muSf, muYf])
    d = np.min(np.linalg.norm(true_front[None] - sf[:, None], axis=2), axis=1)
    return float(np.mean(d))

# ---- the active-learning loop: LHS init design, batches of highest-sigma ---
if __name__ == "__main__":
    ROUNDS, BATCH = 7, 3
    X = ActiveSurrogate._generate_lhs_samples(BOUNDS, 12)      # initial design
    yS, yY = sample_experiments(X, rng)

    history = []
    for r in range(ROUNDS):
        mS, mY = fit_uq(X, yS, yY, xtrain=0.25)
        muS, sigS = jaxify(mS); muY, sigY = jaxify(mY)
        Xf = trace_front(muS, muY)                             # design pts on the mean front
        muSf, sSf = mS.predict(Xf, return_std=True)
        muYf, sYf = mY.predict(Xf, return_std=True)
        gap = front_gap(muSf, muYf)
        history.append(dict(r=r, muSf=muSf.tolist(), muYf=muYf.tolist(), gap=gap, n=len(X)))
        print(f"round {r}: {len(X):2d} expts | front->true gap={gap:.3f} "
              f"| mean front sigma={np.mean(sSf+sYf):.3f}")
        # acquisition: highest total predictive std ON the front (ActiveSurrogate variance)
        acq = (ActiveSurrogate._acquisition_variance(Xf, mS)
               + ActiveSurrogate._acquisition_variance(Xf, mY))
        picks = Xf[np.argsort(acq)[::-1][:BATCH]]              # batch of most-uncertain
        xs, yy = sample_experiments(picks, rng)                # run the experiments
        X = np.vstack([X, picks]); yS = np.append(yS, xs); yY = np.append(yY, yy)

    json.dump(dict(history=history, true_front=true_front.tolist()),
              open(os.path.join(DATA, "active_learning_loop.json"), "w"), indent=1)

    # ---- fronts converge to the truth; the gap shrinks ----------------------
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    cmap = plt.cm.viridis
    for h in history:
        muSf, muYf = np.array(h["muSf"]), np.array(h["muYf"])
        o = np.argsort(muSf); col = cmap(h["r"] / (ROUNDS - 1))
        ax[0].plot(muSf[o], muYf[o], "-", color=col, alpha=.85,
                   label=f"round {h['r']} (n={h['n']})")
    ax[0].plot(true_front[:, 0], true_front[:, 1], "k--", lw=2, label="true front")
    ax[0].set_xlabel("selectivity $\\mu_S$"); ax[0].set_ylabel("yield $\\mu_Y$")
    ax[0].set_title("Surrogate front -> true front"); ax[0].legend(fontsize=7, frameon=False)
    ax[0].grid(alpha=.3)

    ns = [h["n"] for h in history]; gaps = [h["gap"] for h in history]
    ax[1].plot(ns, gaps, "-o", color="#b2182b")
    ax[1].set_xlabel("number of experiments"); ax[1].set_ylabel("mean front->true gap")
    ax[1].set_title("Front accuracy improves as the loop runs"); ax[1].grid(alpha=.3)
    fig.tight_layout()
    out = os.path.join(FIGS, "active_learning_loop.png")
    fig.savefig(out, dpi=150)
    print(f"front->true gap: {gaps[0]:.3f} -> {gaps[-1]:.3f} over {ns[0]}->{ns[-1]} experiments")
    print(f"wrote {out}")
