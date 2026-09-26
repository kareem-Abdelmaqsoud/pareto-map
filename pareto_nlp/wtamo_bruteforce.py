"""Brute-force validation: a dense barycentric grid of real UMA evaluations over the
W-Ta-Mo composition simplex, giving the best achievable approximation to the true
UMA-computed (Tm, Pugh) Pareto front within this study's own conventions (64-atom
SQS cells, clamped ions). Compared against the epsilon-constraint front already
mapped from the 24-evaluation GP surrogate (wtamo_front.json). Mirrors
nbwta_bruteforce.py for the W-Ta-Nb system -- see its docstring for the caveats
(discrete-grid resolution, UMA-relative rather than experiment-relative "truth").

Deliberately NOT counted against the main study's 48-eval budget: its own cache
(wtamo_bruteforce_cache.json), never writes to wtamo_cache.json. Reuses
wtamo_cache.json entries where a grid point happens to coincide with an
already-evaluated composition (e.g. the corners/edges).

Figure is produced separately by plot_bruteforce_validation.py.
"""
import os, json, time
import numpy as np
import alloy_uma as A
import nbwta_uma as base
from paths import DATA

SYS = dict(elements=("W", "Ta", "Mo"), tm={"W": 3695., "Ta": 3290., "Mo": 2896.},
           cache="wtamo_cache.json", a_bcc=3.20)
A.set_system(SYS["elements"], SYS["tm"], SYS["cache"], a_bcc=SYS["a_bcc"])

CACHE = os.path.join(DATA, "wtamo_bruteforce_cache.json")
N_SUB = 10   # subdivisions per simplex edge -> C(N_SUB+2, 2) = 66 grid points


def simplex_grid(n):
    """Barycentric grid points (fracs summing to 1) with i+j+k=n, i,j,k>=0 integers."""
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


def evaluate_grid_point(fracs, seed=0):
    """One grid-point evaluation: reuse the main study's cache if this exact
    composition was already evaluated there, else reuse/extend this script's own
    cache, else run a fresh UMA evaluation -- written ONLY to this script's own
    cache, never to wtamo_cache.json (A.evaluate_one is deliberately not called
    here, to avoid inflating the main study's reported 24-evaluation dataset)."""
    cache = _load()
    c = A.counts_N(fracs)
    cnt = [c[e] for e in A.ELEMENTS]
    key = "-".join(map(str, cnt)) + f"_s{seed}"
    if key in cache:
        return cache[key]
    main_cache = A._load_cache()
    if key in main_cache:
        cache[key] = main_cache[key]
        _save(cache)
        return main_cache[key]
    t0 = time.time()
    fr = [cnt[i] / 64 for i in range(3)]
    rec = dict(elements=list(A.ELEMENTS), counts=cnt, fracs=fr, seed=seed,
               Tm=A.melting_temp(fr))
    try:
        atoms, _ = A.build_alloy(fracs, seed=seed)
        atoms = base.relax_cell(atoms)
        C = base.elastic_tensor(atoms)
        mod = base.vrh_pugh(C)
        rec.update(mod, stable=base.born_stable(C), ok=True, secs=round(time.time() - t0, 1))
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}",
                   secs=round(time.time() - t0, 1))
    cache[key] = rec
    _save(cache)
    return rec


def nondominated(rows):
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
    for i, fracs in enumerate(grid):
        c = A.counts_N(fracs)
        cnt = [c[e] for e in A.ELEMENTS]
        key = "-".join(map(str, cnt)) + "_s0"
        was_cached = key in _load()
        was_in_main = key in A._load_cache()
        r = evaluate_grid_point(fracs)
        if was_cached:
            reused_self += 1
        elif was_in_main:
            reused_main += 1
        else:
            fresh += 1
        tag = "ok" if r.get("ok") and r.get("stable") else ("unstable" if r.get("ok") else "FAIL")
        print(f"  [{i+1:2d}/{len(grid)}] {'/'.join(map(str, r.get('counts', ['?','?','?'])))} "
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
    # alongside the W-Ta-Nb brute-force check); this script only evaluates + caches.
    json.dump(dict(grid_n=len(grid), n_sub=N_SUB,
                   results=[dict(Tm=r["Tm"], pugh=r["pugh"], counts=r["counts"]) for r in results],
                   bf_front=bf_front.tolist()),
              open(os.path.join(DATA, "wtamo_bruteforce_front.json"), "w"), indent=1)
