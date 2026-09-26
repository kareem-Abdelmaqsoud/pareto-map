"""Brute-force validation: a dense barycentric grid of real UMA evaluations over the
W-Ta-Nb composition simplex, giving the best achievable approximation to the true
UMA-computed (Tm, Pugh) Pareto front within this study's own conventions (64-atom
SQS cells, clamped ions). Compared against the epsilon-constraint front already
mapped from the 24-evaluation GP surrogate (nbwta_front.json).

This is a *check on the surrogate-fitting step*, not on UMA's own fidelity to
experiment (that's Fig. 2 / SI Table S3), and not literally "the" ground truth: a
finite grid is a discrete approximation to the continuous-composition front, and
the achievable resolution is itself capped at 1/64 (~1.6%) composition steps by
the same 64-atom supercell convention the main study uses.

Deliberately NOT counted against the main study's 48-eval budget: its own cache
(nbwta_bruteforce_cache.json), never writes to nbwta_cache.json. Reuses
nbwta_cache.json entries where a grid point happens to coincide with an
already-evaluated composition (e.g. the corners/edges), to avoid wasting UMA calls.

Figure is produced separately by plot_bruteforce_validation.py.
"""
import os, json, time
import numpy as np
import nbwta_uma as U
from paths import DATA

CACHE = os.path.join(DATA, "nbwta_bruteforce_cache.json")
N_SUB = 10   # subdivisions per simplex edge -> C(N_SUB+2, 2) = 66 grid points


def simplex_grid(n):
    """Barycentric grid points (xNb, xW, xTa) with i+j+k=n, i,j,k>=0 integers."""
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            pts.append((i / n, j / n, k / n))
    return pts


def _load():
    if not os.path.exists(CACHE):
        return {}
    try:
        return json.load(open(CACHE))
    except (json.JSONDecodeError, ValueError):
        return {}


def _save(d):
    tmp = CACHE + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, CACHE)


def evaluate_grid_point(xNb, xW, xTa, seed=0):
    """One grid-point evaluation: reuse the main study's cache if this exact
    composition was already evaluated there, else reuse/extend this script's own
    cache, else run a fresh UMA evaluation -- written ONLY to this script's own
    cache, never to nbwta_cache.json (U.evaluate_one is deliberately not called
    here, since it would write fresh evals into the main study's shared cache and
    silently inflate the GP's training set beyond the reported 24 evaluations)."""
    cache = _load()
    c = U.counts_64(xNb, xW, xTa)
    key = f"{c['Nb']}-{c['W']}-{c['Ta']}_s{seed}"
    if key in cache:
        return cache[key]
    main_cache = U._load_cache()
    if key in main_cache:
        cache[key] = main_cache[key]
        _save(cache)
        return main_cache[key]
    t0 = time.time()
    rec = dict(nNb=c["Nb"], nW=c["W"], nTa=c["Ta"], seed=seed,
               xNb=c["Nb"] / 64, xW=c["W"] / 64, xTa=c["Ta"] / 64,
               Tm=U.melting_temp(c["Nb"] / 64, c["W"] / 64, c["Ta"] / 64))
    try:
        atoms, _ = U.build_alloy(xNb, xW, xTa, seed=seed)
        atoms = U.relax_cell(atoms)
        C = U.elastic_tensor(atoms)
        mod = U.vrh_pugh(C)
        rec.update(mod, stable=U.born_stable(C), ok=True, secs=round(time.time() - t0, 1))
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}",
                   secs=round(time.time() - t0, 1))
    cache[key] = rec
    _save(cache)
    return rec


def nondominated(rows):
    """rows: list of (Tm, pugh). Returns boolean mask, maximizing both."""
    pts = np.array(rows)
    keep = np.ones(len(pts), bool)
    for i in range(len(pts)):
        dominated = np.any(np.all(pts >= pts[i], axis=1) & np.any(pts > pts[i], axis=1))
        keep[i] = not dominated
    return keep


if __name__ == "__main__":
    grid = simplex_grid(N_SUB)
    print(f"[bruteforce] {len(grid)} grid points ({N_SUB} subdivisions/edge)")

    t0 = time.time()
    reused_main, reused_self, fresh = 0, 0, 0
    results = []
    for i, (xNb, xW, xTa) in enumerate(grid):
        c = U.counts_64(xNb, xW, xTa)
        key = f"{c['Nb']}-{c['W']}-{c['Ta']}_s0"
        was_cached = key in _load()
        was_in_main = key in U._load_cache()
        r = evaluate_grid_point(xNb, xW, xTa)
        if was_cached:
            reused_self += 1
        elif was_in_main:
            reused_main += 1
        else:
            fresh += 1
        tag = "ok" if r.get("ok") and r.get("stable") else ("unstable" if r.get("ok") else "FAIL")
        print(f"  [{i+1:2d}/{len(grid)}] {r.get('nNb','?')}/{r.get('nW','?')}/{r.get('nTa','?')} "
              f"Tm={r.get('Tm', float('nan')):.0f} Pugh={r.get('pugh', float('nan')):.2f} {tag}",
              flush=True)
        if r.get("ok") and r.get("stable"):
            results.append(r)

    print(f"[bruteforce] done: {fresh} fresh UMA evals, {reused_main} reused from the main "
          f"study cache, {reused_self} reused from this script's own cache "
          f"({time.time()-t0:.0f}s)")

    Tm = np.array([r["Tm"] for r in results])
    Pugh = np.array([r["pugh"] for r in results])
    mask = nondominated(np.column_stack([Tm, Pugh]))
    bf_front = np.column_stack([Tm[mask], Pugh[mask]])
    bf_front = bf_front[np.argsort(bf_front[:, 0])]
    print(f"[bruteforce] {mask.sum()} of {len(results)} stable grid points are non-dominated")

    # figure is produced by plot_bruteforce_validation.py (combined 2-panel SI figure,
    # alongside the W-Ta-Mo brute-force check); this script only evaluates + caches.
    json.dump(dict(grid_n=len(grid), n_sub=N_SUB,
                   results=[dict(Tm=r["Tm"], pugh=r["pugh"], nNb=r["nNb"], nW=r["nW"],
                                 nTa=r["nTa"]) for r in results],
                   bf_front=bf_front.tolist()),
              open(os.path.join(DATA, "nbwta_bruteforce_front.json"), "w"), indent=1)
