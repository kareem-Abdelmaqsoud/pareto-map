"""Final analysis + figures for the Nb-W-Ta Pugh-vs-Tm study (no UMA calls)."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})
import nbwta_surrogate as S
HERE = S.HERE
from paths import DATA, FIGS

X, y, spread, Tm, nrec, ncomp = S.load_data()
gp = S.fit_gp(X, y); p = S.gp_params(gp)
EPS = np.linspace(2755, 3690, 22)
front = S.map_front(p, EPS)
robust = S.map_front(p, EPS, k_sigma=1.645, sig=lambda x: S.sigma_jax(x, p))
json.dump(dict(front=front, robust=robust, n_evals=nrec, n_comps=ncomp),
          open(os.path.join(DATA, "nbwta_front.json"), "w"), indent=1)

# leave-one-out parity (surrogate accuracy vs direct UMA)
loo = []
for i in range(len(X)):
    m = np.ones(len(X), bool); m[i] = False
    g = S.fit_gp(X[m], y[m])
    loo.append(float(g.predict(X[i:i+1])[0]))
loo = np.array(loo); r2 = 1 - np.sum((loo - y)**2) / np.sum((y - y.mean())**2)

hist = json.load(open(os.path.join(DATA, "nbwta_active_history.json")))
n0 = hist[0]["n"]                                   # initial-design size
ff = np.array([[f["Tm"], f["pugh"]] for f in front])

# ---------- Figure: front stability (initial design vs after active learning) ----------
# single-panel SI figure; the leave-one-out parity panel now lives in elastic_validation.png
fig, ax = plt.subplots(figsize=(6.2, 4.6))
f0 = np.array([[f["Tm"], f["pugh"]] for f in hist[0]["front"]])   # initial design
ax.plot(f0[:, 0], f0[:, 1], "-s", color="0.6", ms=4,
        label="initial design")
ax.plot(ff[:, 0], ff[:, 1], "-o", color="#2166ac", ms=4,
        label="after active learning")
ax.set_xlabel("melting temperature $T_m$ (K)"); ax.set_ylabel("Pugh ratio $B/G$")
ax.legend(frameon=False); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "nbwta_front_stability.png"), dpi=220)

print(f"n_evals={nrec} n_comps={ncomp} | front pts={len(front)} | LOO R2={r2:.3f}")
print(f"front endpoints: Tm={front[0]['Tm']:.0f} Pugh={front[0]['pugh']:.2f}  ...  "
      f"Tm={front[-1]['Tm']:.0f} Pugh={front[-1]['pugh']:.2f}")
print("wrote nbwta_front_stability.png, nbwta_front.json")
