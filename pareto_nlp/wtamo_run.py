"""W-Ta-Mo exploratory capstone: initial space-filling design + budget-gated
active learning (uma-s-1p2). Tests whether this Nb-free ternary shows a genuine
3-way (Tm, Pugh, density) trade-off, since neither Ta nor Mo dominates the other
on (Pugh, density) alone (unlike the Nb-containing systems, where Nb dominates
that pair outright)."""
import os, json, time, numpy as np
os.environ.setdefault("UMA_DEVICE", "cuda")
from scipy.stats.qmc import LatinHypercube
import alloy_uma as A
import alloy_surrogate as S
from paths import DATA

SYS = dict(elements=("W", "Ta", "Mo"), tm={"W": 3695., "Ta": 3290., "Mo": 2896.},
           cache="wtamo_cache.json", a_bcc=3.20)
A.set_system(SYS["elements"], SYS["tm"], SYS["cache"], a_bcc=SYS["a_bcc"])
S.set_system([SYS["tm"][e] for e in SYS["elements"]], SYS["cache"], SYS["elements"])

def simplex_lhs(n, seed=1):
    """Symmetric simplex design: a 3D Latin hypercube normalized to sum to 1,
    so no coordinate is structurally over-represented (unlike a 2D-draw-plus-
    fold construction, which biases the derived third coordinate at small n)."""
    r = LatinHypercube(d=3, seed=seed).random(n)
    r = r / r.sum(axis=1, keepdims=True)
    return [tuple(row) for row in r]

corners = [(1,0,0), (0,1,0), (0,0,1)]
edges = [(0.5,0.5,0), (0.5,0,0.5), (0,0.5,0.5)]
center = [(1/3,1/3,1/3)]
comps = corners + edges + center + simplex_lhs(9, seed=1)

if __name__ == "__main__":
    print(f"[init] {len(comps)} comps; already {A.n_evals()} cached")
    for i, fr in enumerate(comps):
        r = A.evaluate_one(fr, seed=0)
        tag = "ok" if r["ok"] and r.get("stable") else ("unstable" if r["ok"] else "FAIL")
        print(f"  [{i+1:2d}/{len(comps)}] {'/'.join(map(str, r['counts']))} "
              f"Tm={r['Tm']:.0f} Pugh={r.get('pugh', float('nan')):.2f} {tag} (n={A.n_evals()})",
              flush=True)

    # ---- active learning ----
    EPS = np.linspace(2900, 3690, 20); history = []
    for rnd in range(8):
        X, y, spread, Tm, nrec, ncomp = S.load_data()
        gp = S.fit_gp(X, y); p = S.gp_params(gp)
        front = S.map_front(p, EPS)
        Xf = np.array([[f["x0"], f["x1"]] for f in front])
        _, sig = gp.predict(Xf, return_std=True)
        history.append(dict(rnd=rnd, n=nrec, ncomp=ncomp, mean_front_sigma=float(np.mean(sig)),
                            front=front))
        cache = json.load(open(A.CACHE))
        pick = None
        for idx in np.argsort(sig)[::-1]:
            x0, x1 = float(Xf[idx][0]), float(Xf[idx][1])
            c = A.counts_N((x0, x1, 1 - x0 - x1))
            if "-".join(str(c[e]) for e in A.ELEMENTS) + "_s0" not in cache:
                pick = (x0, x1, 1 - x0 - x1); break
        print(f"round {rnd}: {nrec} evals {ncomp} comps | front sigma={np.mean(sig):.3f}", flush=True)
        if pick is None: print("  front sampled — stop"); break
        if A.n_evals() >= A.MAX_EVALS - 1: print("  budget guard — stop"); break
        r = A.evaluate_one(pick, seed=0)
        print(f"  +expt {'/'.join(map(str, r['counts']))} Tm={r['Tm']:.0f} "
              f"Pugh={r.get('pugh', float('nan')):.2f} stable={r.get('stable')}", flush=True)

    json.dump(history, open(os.path.join(DATA, "wtamo_active_history.json"), "w"))
    print(f"[done] {A.n_evals()} total evals; front sigma "
          f"{history[0]['mean_front_sigma']:.3f} -> {history[-1]['mean_front_sigma']:.3f}")
