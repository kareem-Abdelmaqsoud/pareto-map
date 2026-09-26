"""Supporting Information figure: the chance-constrained robust front on the same
analytic problem and KfoldNN ensemble surrogate as the main-text active-learning
demo (Fig. 1b / plot_analytic_validation.py). Shown separately here because, unlike
active learning, the robust front is not the version of the front actually reported
in the alloy case studies (where it was checked and found to coincide with the mean
front); it is demonstrated here purely to show the capability exists.

Data from kfold_uq_pounce.py's results_kfold_uq.json (same run as the main-text figure).
"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 14})

from paths import DATA, FIGS

q = json.load(open(os.path.join(DATA, "results_kfold_uq.json")))
K = q["K"]
mf = np.array([[p["muS"], p["muY"], p["sigY"], p["sigS"]] for p in q["mean"]])
rf = np.array([[p["muS"], p["muY"]] for p in q["robust"]])
mf = mf[np.argsort(mf[:, 0])]
rf = rf[np.argsort(rf[:, 0])]

fig, ax = plt.subplots(figsize=(6.6, 5.4))
ax.fill_between(mf[:, 0], mf[:, 1] - K*mf[:, 2], mf[:, 1] + K*mf[:, 2],
                color="#2166ac", alpha=0.15, label=f"$\\pm{K}\\,\\sigma_Y$ (front uncertainty)")
ax.plot(mf[:, 0], mf[:, 1], "-o", color="#2166ac", ms=5, label="mean front")
ax.plot(rf[:, 0], rf[:, 1], "--s", color="#b2182b", ms=5,
        label=f"robust front ($\\mu-{K}\\sigma$ chance constr.)")
ax.set_xlabel("selectivity  $\\mu_S(x)$"); ax.set_ylabel("yield  $\\mu_Y(x)$")
ax.legend(frameon=False, loc="upper right", fontsize=12); ax.grid(alpha=.25)

fig.tight_layout()
out = os.path.join(FIGS, "robust_front_si.png")
fig.savefig(out, dpi=220)
print("wrote", out)
