"""Two-panel model-validity figure. (a) Calculated (uma-s-1p2) vs experimental Pugh ratio
for the four alloy-relevant pure elements W, Ta, Nb, Mo (the underlying C11/C12/C44
comparison is reported as a table in the manuscript's SI, not plotted here). (b)
Leave-one-out GP surrogate accuracy against the same UMA Pugh evaluations used to fit it
for the Nb-W-Ta system.

Experimental single-crystal C11/C12/C44 come from the classic acoustic-resonance
measurements: Nb and Ta from Bolef & Chandrasekaran (1961), Mo and W from Featherston &
Neighbours (1963). Experimental B, G are derived from those Cij with the identical VRH
formula (nbwta_uma.vrh_pugh) used for the calculated tensors, so both columns are
apples-to-apples rather than mixing conventions.

Run pure_elements.py first.
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})

import nbwta_uma as U
import nbwta_surrogate as S
from paths import DATA, FIGS

ORDER = ["W", "Mo", "Ta", "Nb"]          # group 6, 6, 5, 5 -- worst calc/expt agreement last
GCOL = {"W": "#c0502d", "Mo": "#c0502d", "Ta": "#2E74B5", "Nb": "#2E74B5"}

# experimental single-crystal Cij (GPa), room temperature (300 K).
# Nb, Ta: Bolef & Chandrasekaran (1961), J. Appl. Phys. 32, 100.
# Mo, W: Featherston & Neighbours (1963), Phys. Rev. 130, 1324, Tables III/IV,
# T=300 K row, C11/C12 columns (not the leading rho*V^2 columns, which are a
# distinct measured quantity for a different propagation direction).
EXPT_CIJ = {
    "Nb": dict(C11=246.5,  C12=134.5,  C44=28.7,   ref="bolef1961"),
    "Ta": dict(C11=267.1,  C12=161.2,  C44=82.5,   ref="bolef1961"),
    "Mo": dict(C11=440.77, C12=172.43, C44=121.65, ref="featherston1963"),
    "W":  dict(C11=523.27, C12=204.53, C44=160.72, ref="featherston1963"),
}


def cubic_tensor(C11, C12, C44):
    C = np.zeros((6, 6))
    for i in range(3):
        C[i, i] = C11
        for j in range(3):
            if i != j:
                C[i, j] = C12
    for i in range(3, 6):
        C[i, i] = C44
    return C


def expt_moduli(sym):
    c = EXPT_CIJ[sym]
    C = cubic_tensor(c["C11"], c["C12"], c["C44"])
    return U.vrh_pugh(C)


def main():
    calc = json.load(open(os.path.join(DATA, "pure_elements_cache.json")))
    x = np.arange(len(ORDER))

    B_c, B_e, G_c, G_e, P_c, P_e = [], [], [], [], [], []
    for s in ORDER:
        c = calc[s]; e = expt_moduli(s)
        B_c.append(c["B"]); B_e.append(e["B"])
        G_c.append(c["G"]); G_e.append(e["G"])
        P_c.append(c["pugh"]); P_e.append(e["pugh"])

    # leave-one-out GP surrogate accuracy (Nb-W-Ta), for panel (b)
    Xs, ys, spread, Tm, nrec, ncomp = S.load_data()
    loo = []
    for i in range(len(Xs)):
        m = np.ones(len(Xs), bool); m[i] = False
        g = S.fit_gp(Xs[m], ys[m])
        loo.append(float(g.predict(Xs[i:i+1])[0]))
    loo = np.array(loo)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].bar(x - 0.2, P_c, 0.4, label="UMA", color="#8fb8dc", ec="k", lw=.5)
    ax[0].bar(x + 0.2, P_e, 0.4, label="experiment", color="#f1a340", ec="k", lw=.5)
    ax[0].set_xticks(x); ax[0].set_xticklabels(ORDER)
    ax[0].set_ylabel("Pugh ratio $B/G$")
    ax[0].legend(frameon=False)
    ax[0].grid(alpha=.25, axis="y")
    ax[0].text(-0.16, 1.02, "(a)", transform=ax[0].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")

    lo, hi = min(ys.min(), loo.min()), max(ys.max(), loo.max())
    ax[1].plot([lo, hi], [lo, hi], "k--", lw=.8)
    ax[1].scatter(ys, loo, s=30, c="tab:blue")
    ax[1].set_xlabel("UMA Pugh ratio"); ax[1].set_ylabel("GP Surrogate Prediction")
    ax[1].grid(alpha=.3)
    ax[1].text(-0.16, 1.02, "(b)", transform=ax[1].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")

    fig.tight_layout()
    out = os.path.join(FIGS, "elastic_validation.png")
    fig.savefig(out, dpi=220)

    print(f"{'el':>3} {'B_calc':>7} {'B_expt':>7} {'G_calc':>7} {'G_expt':>7} "
          f"{'Pugh_calc':>10} {'Pugh_expt':>10}")
    for i, s in enumerate(ORDER):
        print(f"{s:>3} {B_c[i]:7.1f} {B_e[i]:7.1f} {G_c[i]:7.1f} {G_e[i]:7.1f} "
              f"{P_c[i]:10.2f} {P_e[i]:10.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
