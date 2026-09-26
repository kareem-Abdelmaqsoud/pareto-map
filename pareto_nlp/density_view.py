"""Density as a third objective: what changes when weight counts.

The two capstones score compositions on (max Tm, max Pugh). On that plane Ta
dominates Mo outright, so the Mo-Nb-Ta front collapses to the Nb-Ta edge. Ta is
also nearly twice as dense as Mo, so the dominance is an artefact of the objective
set rather than of the chemistry: adding (min density) is enough to bring Mo back.

Densities come from the relaxed UMA cells of the pure elements (pure_elements.py),
mixed Vegard-style, because the alloy caches predate volume being recorded. Falls
back to literature elemental densities if that cache is absent.

Read the counts with care: a Pareto set grows quickly with objective count, so with
~23 sampled points going from 2 to 3 objectives makes almost everything
non-dominated. The result that matters is not the total but *which* compositions
enter, and that they enter for a physical reason: the Mo-rich ones, on density.
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

import elements as E
from paths import DATA, FIGS

SYSTEMS = {
    "Nb-W-Ta":  dict(cache="nbwta_cache.json",  front="nbwta_front.json",
                     elements=("Nb", "W", "Ta")),
    "Mo-Nb-Ta": dict(cache="monbta_cache.json", front="monbta_front.json",
                     elements=("Mo", "Nb", "Ta")),
    "W-Ta-Mo":  dict(cache="wtamo_cache.json",  front="wtamo_front.json",
                     elements=("W", "Ta", "Mo")),
}


def pure_element_data():
    """UMA (uma-s-1p2) relaxed atomic volumes if available, else the literature fallback."""
    path = os.path.join(DATA, "pure_elements_cache.json")
    if os.path.exists(path):
        d = {k: v for k, v in json.load(open(path)).items() if v.get("ok")}
        if d:
            print(f"densities from relaxed UMA cells ({len(d)} elements)")
            return ({k: v["atomic_volume"] for k, v in d.items()},
                    {k: v["mass"] for k, v in d.items()}, "UMA")
    print("NOTE: no UMA pure-element cache; using literature densities "
          "(run pure_elements.py once UMA is reachable)")
    vol, mass = E.fallback_volumes()
    return vol, mass, "literature"


def load_system(spec, vol, mass):
    """-> list of (counts, Tm, pugh, density) aggregated per composition."""
    c = json.load(open(os.path.join(DATA, spec["cache"])))
    els = spec["elements"]
    by = defaultdict(list)
    for r in c.values():
        if not (r.get("ok") and r.get("stable")):
            continue
        cnt = tuple(r["counts"]) if "counts" in r else (r["nNb"], r["nW"], r["nTa"])
        by[cnt].append(r)
    rows = []
    for cnt, g in by.items():
        fr = np.array(cnt, float) / sum(cnt)
        rows.append((cnt, g[0]["Tm"], float(np.mean([x["pugh"] for x in g])),
                     E.density_vegard(fr, els, vol, mass)))
    return rows


def nondominated(rows, objs):
    """objs: [(tuple index, +1 maximize / -1 minimize)]."""
    keep = []
    for r in rows:
        if not any(all(s * o[i] >= s * r[i] for i, s in objs)
                   and any(s * o[i] > s * r[i] for i, s in objs)
                   for o in rows):
            keep.append(r)
    return keep


if __name__ == "__main__":
    vol, mass, SRC = pure_element_data()
    fig, axes = plt.subplots(1, len(SYSTEMS), figsize=(6.5 * len(SYSTEMS), 5.3))

    for ax, (name, spec) in zip(axes, SYSTEMS.items()):
        els = spec["elements"]
        rows = load_system(spec, vol, mass)
        two = nondominated(rows, [(1, +1), (2, +1)])
        three = nondominated(rows, [(1, +1), (2, +1), (3, -1)])
        added = [r for r in three if r not in two]

        Tm = np.array([r[1] for r in rows]); Pu = np.array([r[2] for r in rows])
        rho = np.array([r[3] for r in rows])

        fr = json.load(open(os.path.join(DATA, spec["front"])))["front"]
        ax.plot([f["Tm"] for f in fr], [f["pugh"] for f in fr], "-", color="0.55",
                lw=2.4, zorder=2, label="2-objective front $(T_m,\\ B/G)$")

        sc = ax.scatter(Tm, Pu, c=rho, cmap="viridis_r", s=70, ec="w", lw=.6, zorder=4)
        if added:
            ax.scatter([r[1] for r in added], [r[2] for r in added], s=210,
                       marker="o", facecolor="none", ec="#c0502d", lw=2.0, zorder=5,
                       label=f"joins front only with density (n={len(added)})")
        ax.axhline(1.75, color="0.6", lw=.8, ls=":")

        ax.set_xlabel("melting temperature  $T_m$  (K)")
        ax.set_ylabel("Pugh ratio  $B/G$")
        ax.set_title(f"{name}:  {len(two)} non-dominated on 2 objectives, "
                     f"{len(three)} on 3", fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.grid(alpha=.25)
        fig.colorbar(sc, ax=ax, label="density (g/cm$^3$), lower is better", shrink=.85)

        heavy = max(els, key=lambda e: mass[e] / vol[e])
        print(f"\n=== {name} ===")
        print(f"  {len(rows)} compositions | non-dominated: "
              f"{len(two)} on (Tm, Pugh) -> {len(three)} on (Tm, Pugh, density)")
        print(f"  densest element {heavy} ({mass[heavy]/vol[heavy]*E.AMU_PER_A3_TO_G_CM3:.2f} g/cm3)")
        for cnt, tm, pu, d in sorted(added, key=lambda r: r[1]):
            comp = "  ".join(f"{e}{n/64:.2f}" for e, n in zip(els, cnt))
            print(f"    + {comp}   Tm={tm:7.1f}  Pugh={pu:5.2f}  rho={d:6.2f}")

    fig.tight_layout()
    fig.suptitle(f"Adding density as a third objective "
                 f"(densities: {SRC})", fontsize=10, y=1.00)
    out = os.path.join(FIGS, "density_view.png")
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}")
