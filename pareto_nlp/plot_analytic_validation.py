"""Combined 2-panel analytic-validation figure.
(a) epsilon-constraint vs weighted-sum front mapping on the GPR surrogate (data from
    gpr_pounce_front.py's results.json).
(b) Active-learning front on a KfoldNN ensemble surrogate: mean front, uncertainty
    band, and the max-uncertainty next-experiment point (data from kfold_uq_pounce.py's
    results_kfold_uq.json). The chance-constrained robust-front variant of this same
    data is shown separately in the Supporting Information (plot_robust_front_si.py).
Run gpr_pounce_front.py and kfold_uq_pounce.py first.
"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})

from paths import DATA, FIGS

fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.2))

# ---- (a) epsilon-constraint vs weighted-sum ----
d = json.load(open(os.path.join(DATA, "results.json")))
tf = np.array(d["true_front"]); ef = np.array(d["eps_front"]); wf = np.array(d["ws_front"])
uw = np.unique(np.round(wf, 2), axis=0)
print(f"weighted-sum distinct points (2dp): {len(uw)} / {len(wf)} solves")
print(f"eps-constraint points: {len(ef)}")

a = ax[0]
a.plot(tf[:, 0], tf[:, 1], "-", color="0.7", lw=6, alpha=0.6,
       label="brute-force Pareto front", zorder=1)
a.scatter(ef[:, 0], ef[:, 1], s=70, facecolor="#2166ac", edgecolor="w", lw=1.0,
          zorder=2, label="$\\epsilon$-constraint method")
a.scatter(wf[:, 0], wf[:, 1], s=280, marker="X", facecolor="#b2182b", edgecolor="w",
          lw=1.2, zorder=3, label="weighted-sum method")
a.set_xlabel("selectivity  $\\mu_S(x)$")
a.set_ylabel("yield  $\\mu_Y(x)$")
a.set_xlim(-0.02, 1.0); a.set_ylim(-0.02, 1.02)
h, l = a.get_legend_handles_labels()
order = [0, 2, 1]  # brute-force front, weighted-sum method, then epsilon-constraint method last
a.legend([h[i] for i in order], [l[i] for i in order], loc="upper right", frameon=False)
a.grid(alpha=0.25)
a.text(-0.16, 1.02, "(a)", transform=a.transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")

# ---- (b) active-learning front (mean front + uncertainty band + next experiment) ----
q = json.load(open(os.path.join(DATA, "results_kfold_uq.json")))
K = q["K"]
mf = np.array([[p["muS"], p["muY"], p["sigY"], p["sigS"]] for p in q["mean"]])
order = np.argsort(mf[:, 0]); mf = mf[order]
al = np.argmax(mf[:, 2] + mf[:, 3])

b = ax[1]
b.fill_between(mf[:, 0], mf[:, 1] - K*mf[:, 2], mf[:, 1] + K*mf[:, 2],
               color="#2166ac", alpha=0.15, label="Pareto front uncertainty")
b.plot(mf[:, 0], mf[:, 1], "-o", color="#2166ac", ms=6.17, label="mean Pareto front")
b.scatter([mf[al, 0]], [mf[al, 1]], s=320, marker="*", c="#f1a340", ec="k", zorder=5,
          label="next experiment")
b.set_xlabel("selectivity  $\\mu_S(x)$"); b.set_ylabel("yield  $\\mu_Y(x)$")
b.legend(frameon=False, loc="upper right", fontsize=16); b.grid(alpha=.25)
b.text(-0.16, 1.02, "(b)", transform=b.transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")

fig.tight_layout()
out = os.path.join(FIGS, "analytic_validation.png")
fig.savefig(out, dpi=220)
print("wrote", out)
