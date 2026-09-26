"""W-Ta-Mo analysis + figure (front, ternary, parity), matching the style of
Fig 3/monbta_fig.png in the manuscript."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})
from scipy.stats.qmc import LatinHypercube
import alloy_surrogate as S
ELS = ("W", "Ta", "Mo")
S.set_system([3695., 3290., 2896.], "wtamo_cache.json", ELS)
HERE = S.HERE
from paths import DATA, FIGS

X, y, spread, Tm, nrec, ncomp = S.load_data()
gp = S.fit_gp(X, y); p = S.gp_params(gp)
front = S.map_front(p, np.linspace(2900, 3688, 24))
robust = S.map_front(p, np.linspace(2900, 3688, 24), k_sigma=1.645, sig=lambda x: S.sigma_jax(x, p))
json.dump(dict(front=front, robust=robust, elements=ELS, n_evals=nrec, n_comps=ncomp),
          open(os.path.join(DATA, "wtamo_front.json"), "w"), indent=1)

# leave-one-out parity
loo = []
for i in range(len(X)):
    m = np.ones(len(X), bool); m[i] = False
    loo.append(float(S.fit_gp(X[m], y[m]).predict(X[i:i+1])[0]))
loo = np.array(loo); r2 = 1 - np.sum((loo - y)**2) / np.sum((y - y.mean())**2)

# init vs active-learning tagging
def simplex_lhs(n, seed=1):
    r = LatinHypercube(d=3, seed=seed).random(n)
    r = r / r.sum(axis=1, keepdims=True)
    return [tuple(row) for row in r]
init = [(1,0,0),(0,1,0),(0,0,1),(0.5,0.5,0),(0.5,0,0.5),(0,0.5,0.5),(1/3,1/3,1/3)] + simplex_lhs(9,1)
def cnt(fr):
    raw=np.array(fr)*64; n=np.floor(raw).astype(int)
    for _ in range(64-n.sum()): n[np.argmax(raw-n)]+=1
    return tuple(int(v) for v in n)
init_keys = {cnt(f) for f in init}
keys = [cnt((x[0], x[1], 1-x[0]-x[1])) for x in X]
is_init = np.array([k in init_keys for k in keys])
r_corr = np.corrcoef(Tm, y)[0, 1]

def tern(a, b, c): return 0.5*(2*b+c), (np.sqrt(3)/2)*c

# ---- Figure: front (init/AL) + ternary ----
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2))
ff = np.array([[f["Tm"], f["pugh"]] for f in front])
ax[0].plot(ff[:,0], ff[:,1], "-", color="#2166ac", lw=2, zorder=2, label="Pareto front")
ax[0].scatter(Tm[is_init], y[is_init], s=55, c="0.55", ec="w", lw=.6, zorder=4,
              label="initial design")
ax[0].scatter(Tm[~is_init], y[~is_init], s=70, marker="^", c="#f1a340", ec="k", lw=.5, zorder=5,
              label="active learning")
ax[0].set_xlabel("melting temperature $T_m$ (K)"); ax[0].set_ylabel("Pugh ratio $B/G$")
ax[0].text(-0.16, 1.02, "(a)", transform=ax[0].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")
ax[0].legend(frameon=False, loc="upper left"); ax[0].grid(alpha=.25)

tri = np.array([tern(1,0,0), tern(0,1,0), tern(0,0,1), tern(1,0,0)]); ax[1].plot(tri[:,0], tri[:,1], "k-", lw=1)
for (a,b,c), lab in zip([(1,0,0),(0,1,0),(0,0,1)], ELS):
    tx, ty = tern(a,b,c); ax[1].text(tx, ty+(0.03 if lab==ELS[2] else -0.07), lab, ha="center", fontsize=18, fontweight="bold")
Xc = np.column_stack([X[:,0], X[:,1], 1-X.sum(1)]); txy = np.array([tern(*c) for c in Xc])
sc = ax[1].scatter(txy[:,0], txy[:,1], c=y, cmap="viridis", s=60, ec="w", zorder=3)
ax[1].scatter(txy[~is_init,0], txy[~is_init,1], s=150, marker="^", facecolor="none", ec="#f1a340", lw=1.6, zorder=4)
fxy = np.array([tern(f["x0"], f["x1"], f["x2"]) for f in front])
ax[1].plot(fxy[:,0], fxy[:,1], "-", color="#b2182b", lw=2, zorder=5, label="Pareto path")
fig.colorbar(sc, ax=ax[1], label="Pugh ratio $B/G$", shrink=.8)
ax[1].margins(0.0); ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.04)); ax[1].set_aspect("equal", adjustable="datalim"); ax[1].axis("off")
ax[1].text(-0.16, 1.02, "(b)", transform=ax[1].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "wtamo_fig.png"), dpi=220)

# ---- parity + stability ----
hist = json.load(open(os.path.join(DATA, "wtamo_active_history.json")))
f0 = np.array([[f["Tm"], f["pugh"]] for f in hist[0]["front"]])
fig3, ax3 = plt.subplots(1, 2, figsize=(11, 4.3))
ax3[0].plot(f0[:,0], f0[:,1], "-s", color="0.6", ms=4, label=f"initial (n={hist[0]['n']})")
ax3[0].plot(ff[:,0], ff[:,1], "-o", color="#2166ac", ms=4, label=f"after AL (n={ncomp})")
ax3[0].set_xlabel("$T_m$ (K)"); ax3[0].set_ylabel("Pugh $B/G$"); ax3[0].legend(frameon=False)
ax3[0].set_title("Front stability"); ax3[0].grid(alpha=.3)
lo, hi = min(y.min(), loo.min()), max(y.max(), loo.max())
ax3[1].plot([lo,hi],[lo,hi],"k--",lw=.8); ax3[1].scatter(y, loo, s=30, c="#8c510a")
ax3[1].set_xlabel("UMA Pugh"); ax3[1].set_ylabel("GP leave-one-out"); ax3[1].grid(alpha=.3)
ax3[1].set_title(f"Surrogate accuracy (LOO $R^2$={r2:.3f})")
fig3.tight_layout(); fig3.savefig(os.path.join(FIGS, "wtamo_parity.png"), dpi=220)

print(f"n_evals={nrec} n_comps={ncomp} init={is_init.sum()} AL={(~is_init).sum()} corr={r_corr:.3f} LOO_R2={r2:.3f}")
print(f"front: Tm {ff[0,0]:.0f}->{ff[-1,0]:.0f}, Pugh {ff[0,1]:.2f}->{ff[-1,1]:.2f}")
mo_on_front = [(f['Tm'], f['x2']) for f in front if f['x2'] > 0.01]
print(f"front points with Mo>0: {len(mo_on_front)}/{len(front)}")
print("wrote wtamo_fig.png, wtamo_parity.png")
