"""Two-panel Figure 4: (a) Pugh-vs-Tm front with initial-design vs active-learning
points and the dominated band, (b) composition simplex with all sampled alloys."""
import os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})
import nbwta_surrogate as S
HERE = S.HERE
from paths import DATA, FIGS

X, y, spread, Tm, nrec, ncomp = S.load_data()
gp = S.fit_gp(X, y); p = S.gp_params(gp)
front = S.map_front(p, np.linspace(2755, 3690, 22))

# Tag initial-design vs active-learning points from the recorded run history rather
# than re-deriving the design: load_data preserves cache order, and each round of the
# loop appended exactly one new composition, so the initial design is the leading block.
hist = json.load(open(os.path.join(DATA, "nbwta_active_history.json")))
n_init = hist[0]["ncomp"]                       # compositions present before round 0
assert n_init + len(hist) == len(X), (n_init, len(hist), len(X))
is_init = np.arange(len(X)) < n_init
r_corr = np.corrcoef(Tm, y)[0, 1]

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2))

# ---- (a) Pugh vs Tm ----
ff = np.array([[f["Tm"], f["pugh"]] for f in front])
ax[0].plot(ff[:, 0], ff[:, 1], "-", color="#2166ac", lw=2, zorder=2, label="Pareto front")
ax[0].scatter(Tm[is_init], y[is_init], s=55, c="0.55", ec="w", lw=.6, zorder=4,
              label="initial space-filling design")
ax[0].scatter(Tm[~is_init], y[~is_init], s=70, marker="^", c="#f1a340", ec="k", lw=.5, zorder=5,
              label="active-learning points")
fTm = ff[:, 0]; fP = ff[:, 1]
gap = np.array([np.interp(t, fTm, fP) - yi for t, yi in zip(Tm, y)])
ax[0].set_xlabel("melting temperature  $T_m$  (K)"); ax[0].set_ylabel("Pugh ratio  $B/G$")
ax[0].text(-0.16, 1.02, "(a)", transform=ax[0].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")
ax[0].legend(frameon=False); ax[0].grid(alpha=.25)

# ---- (b) ternary ----
def tern(nb, w, ta): return 0.5 * (2 * w + ta), (np.sqrt(3) / 2) * ta
tri = np.array([tern(1,0,0), tern(0,1,0), tern(0,0,1), tern(1,0,0)])
ax[1].plot(tri[:, 0], tri[:, 1], "k-", lw=1)
for (a, b, c), lab in [((1,0,0),"Nb"),((0,1,0),"W"),((0,0,1),"Ta")]:
    tx, ty = tern(a, b, c); ax[1].text(tx, ty + (0.03 if lab=="Ta" else -0.07), lab,
                                       ha="center", fontsize=18, fontweight="bold")
Xc = np.column_stack([X[:, 0], X[:, 1], 1 - X.sum(1)])
txy = np.array([tern(*c) for c in Xc])
sc = ax[1].scatter(txy[:, 0], txy[:, 1], c=y, cmap="viridis", s=60, ec="w", zorder=3)
ax[1].scatter(txy[~is_init, 0], txy[~is_init, 1], s=150, marker="^", facecolor="none",
              ec="#f1a340", lw=1.6, zorder=4, label="active-learning")
fxy = np.array([tern(f["xNb"], f["xW"], f["xTa"]) for f in front])
ax[1].plot(fxy[:, 0], fxy[:, 1], "-", color="#b2182b", lw=2, zorder=5, label="Pareto path")
fig.colorbar(sc, ax=ax[1], label="Pugh ratio $B/G$", shrink=.8)
ax[1].margins(0.0); ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2); ax[1].set_aspect("equal", adjustable="datalim"); ax[1].axis("off")
ax[1].text(-0.16, 1.02, "(b)", transform=ax[1].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")

fig.tight_layout(); fig.savefig(os.path.join(FIGS, "nbwta_fig4.png"), dpi=220)
print(f"initial={is_init.sum()} active-learning={(~is_init).sum()} corr={r_corr:.3f}")
print(f"dominated (gap>0.5): {int(np.sum(gap>0.5))}/{ncomp}; within 0.3 of front: {int(np.sum(gap<0.3))}/{ncomp}")
print("wrote nbwta_fig4.png")
