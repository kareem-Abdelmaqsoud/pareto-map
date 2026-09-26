"""Overlay all three principled front-mapping methods on the GPR surrogate."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})

HERE = os.path.dirname(os.path.abspath(__file__))
from paths import DATA, FIGS
d0 = json.load(open(os.path.join(DATA, "results.json")))
d1 = json.load(open(os.path.join(DATA, "results_nbi_kkt.json")))
tf = np.array(d0["true_front"]); ef = np.array(d0["eps_front"])
nbi = np.array(d1["nbi"]); kkt = np.array(d1["kkt"])[:, :2]

def cv(front):
    front = front[np.argsort(front[:, 0])]
    dd = np.linalg.norm(np.diff(front, axis=0), axis=1)
    return dd.std() / dd.mean()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
for a in ax:
    a.plot(tf[:, 0], tf[:, 1], "-", color="0.75", lw=6, alpha=0.6, zorder=1,
           label="surrogate front")
    a.set_xlabel("selectivity  $\\hat{S}$"); a.grid(alpha=0.25)
ax[0].set_ylabel("yield  $\\hat{Y}$")

ax[0].scatter(ef[:, 0], ef[:, 1], s=55, c="#2166ac", ec="w", lw=.8, zorder=3,
              label=f"$\\epsilon$-constraint (CV={cv(ef):.2f})")
ax[0].scatter(nbi[:, 0], nbi[:, 1], s=95, marker="s", c="#1a9850", ec="w", lw=.8, zorder=4,
              label=f"NBI, even spacing (CV={cv(nbi):.2f})")
ax[0].text(-0.16, 1.02, "(a)", transform=ax[0].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")
ax[0].legend(loc="upper right", frameon=False)

ax[1].scatter(kkt[:, 0], kkt[:, 1], s=22, c="#762a83", ec="none", zorder=3,
              label=f"KKT continuation ({len(kkt)} pts, no grid)")
ax[1].text(-0.16, 1.02, "(b)", transform=ax[1].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")
ax[1].legend(loc="upper right", frameon=False)

fig.tight_layout()
out = os.path.join(FIGS, "methods.png"); fig.savefig(out, dpi=220)
print("wrote", out, "| NBI CV", round(cv(nbi), 3), "| eps CV", round(cv(ef), 3))
