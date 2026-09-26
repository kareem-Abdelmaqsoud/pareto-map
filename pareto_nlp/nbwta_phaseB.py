"""Phase B: initial design for the Nb-W-Ta Pugh-vs-Tm study (~16 uma-s-1p2 evals).

Corners + edge midpoints + LHS interior of the composition simplex, one SQS structure
(fixed seed) each. All cached & budgeted.
"""
import os, time, numpy as np
os.environ.setdefault("UMA_DEVICE", "cuda")
from scipy.stats.qmc import LatinHypercube
import nbwta_uma as U

def simplex_lhs(n, seed=1):
    """Symmetric simplex design: a 3D Latin hypercube normalized to sum to 1,
    so no coordinate is structurally over-represented (a 2D-draw-plus-fold
    construction biases the derived third coordinate -- here Ta -- at small n)."""
    r = LatinHypercube(d=3, seed=seed).random(n)
    r = r / r.sum(axis=1, keepdims=True)
    return [tuple(row) for row in r]

corners = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
edges   = [(0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)]
center  = [(1/3, 1/3, 1/3)]
interior = simplex_lhs(9, seed=1)
comps = corners + edges + center + interior

if __name__ == "__main__":
    print(f"[phaseB] {len(comps)} compositions; "
          f"budget MAX_EVALS={U.MAX_EVALS}, already {U.n_evals()} cached")

    t0 = time.time()
    for i, (a, b, c) in enumerate(comps):
        try:
            r = U.evaluate_one(a, b, c, seed=0)
            tag = "ok" if r["ok"] and r.get("stable") else ("unstable" if r["ok"] else "FAIL")
            print(f"  [{i+1:2d}/{len(comps)}] {r['nNb']:2d}/{r['nW']:2d}/{r['nTa']:2d}  "
                  f"Tm={r['Tm']:.0f}  Pugh={r.get('pugh', float('nan')):.2f}  {tag}  "
                  f"(n_evals={U.n_evals()})", flush=True)
        except RuntimeError as e:
            print(f"  budget stop: {e}"); break

    print(f"[phaseB] done: {U.n_evals()} evals in cache, {time.time()-t0:.0f}s")
