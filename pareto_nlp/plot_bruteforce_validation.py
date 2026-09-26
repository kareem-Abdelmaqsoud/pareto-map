"""Combined 2-panel brute-force validation figure for the Supporting Information:
(a) W-Ta-Nb, (b) W-Ta-Mo. Each panel overlays the epsilon-constraint front
(24-eval GP surrogate) against an independent brute-force Pareto front from a
66-point dense grid of real UMA evaluations (nbwta_bruteforce.py /
wtamo_bruteforce.py; run those first).
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 16, "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 11})
from paths import DATA, FIGS


def panel(ax, bf_json, front_json, label):
    bf = json.load(open(os.path.join(DATA, bf_json)))
    results = bf["results"]
    Tm = np.array([r["Tm"] for r in results])
    Pugh = np.array([r["pugh"] for r in results])
    bfx = np.array(bf["bf_front"])

    ef = json.load(open(os.path.join(DATA, front_json)))["front"]
    ef = np.array([[f["Tm"], f["pugh"]] for f in ef])
    ef = ef[np.argsort(ef[:, 0])]

    ax.scatter(Tm, Pugh, s=25, c="0.7", zorder=2, label=f"grid points (n={len(results)})")
    ax.plot(bfx[:, 0], bfx[:, 1], "-o", color="0.3", ms=5, zorder=3,
            label="brute force Pareto front")
    ax.plot(ef[:, 0], ef[:, 1], "-o", color="#2166ac", ms=4, zorder=4,
            label="$\\epsilon$-constraint front (24-eval GP)")
    ax.set_xlabel("melting temperature $T_m$ (K)")
    ax.set_ylabel("Pugh ratio $B/G$")
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    ax.text(-0.16, 1.02, label, transform=ax.transAxes, fontsize=18, fontweight="bold",
            ha="left", va="bottom")


fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
panel(ax[0], "nbwta_bruteforce_front.json", "nbwta_front.json", "(a)")
panel(ax[1], "wtamo_bruteforce_front.json", "wtamo_front.json", "(b)")
fig.tight_layout()
out = os.path.join(FIGS, "bruteforce_validation.png")
fig.savefig(out, dpi=200)
print(f"wrote {out}")
