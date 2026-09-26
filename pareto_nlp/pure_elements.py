"""Pure-element BCC endpoints for the refractory design space.

Runs the identical protocol used for the alloys (64-atom BCC cell, relax, full 6x6
clamped-ion elastic tensor, VRH, Born stability) on each pure element, so the
endpoints are directly comparable to the mapped fronts. Also records the relaxed
volume, which the alloy caches predate, giving UMA-internal densities.

Mo, Nb, Ta and W are re-run as a reproduction check against the alloy caches;
Cr, Ti, Zr and Hf are the new candidates. Uses its own cache, so the 48-evaluation
alloy budget is untouched.
"""
import os, json, time
import numpy as np
from ase.build import bulk, make_supercell

import nbwta_uma as base                     # relax_cell, elastic_tensor, vrh_pugh, born_stable
import elements as E
from paths import DATA

CACHE = os.path.join(DATA, "pure_elements_cache.json")
INCUMBENTS = ["Nb", "Ta", "Mo", "W"]         # already in the two studies
CANDIDATES = ["Cr", "Ti", "Zr", "Hf"]        # new


def build_pure(sym, n_cell=(4, 4, 2)):
    """Same 64-atom supercell geometry the alloys use."""
    prim = bulk(sym, "bcc", a=E.A_BCC[sym], cubic=True)
    return make_supercell(prim, np.diag(n_cell))


def load_cache():
    if not os.path.exists(CACHE):
        return {}
    try:
        return json.load(open(CACHE))
    except (json.JSONDecodeError, ValueError):
        return {}


def save_cache(d):
    tmp = CACHE + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, CACHE)


def evaluate(sym, delta=0.01, relax_ions=False):
    cache = load_cache()
    if sym in cache:
        return cache[sym]
    t0 = time.time()
    rec = dict(element=sym, Tm=E.TM[sym], group=E.GROUP[sym], n_atoms=64)
    try:
        atoms = build_pure(sym)
        atoms = base.relax_cell(atoms)
        vol = atoms.get_volume()
        rec.update(volume=float(vol),
                   atomic_volume=float(vol / len(atoms)),
                   a_relaxed=float((vol / (len(atoms) / 2)) ** (1 / 3)),
                   mass=float(atoms.get_masses().sum() / len(atoms)),
                   density=E.density_from_cell(atoms))
        C = base.elastic_tensor(atoms, delta=delta, relax_ions=relax_ions)
        rec.update(base.vrh_pugh(C), stable=base.born_stable(C), C=C.tolist(),
                   C11=float(C[0, 0]), C12=float(C[0, 1]), C44=float(C[3, 3]),
                   Cprime=float((C[0, 0] - C[0, 1]) / 2),
                   ok=True, secs=round(time.time() - t0, 1))
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:160]}",
                   secs=round(time.time() - t0, 1))
        return rec              # never cache a failure: it would survive the fix
    cache[sym] = rec
    save_cache(cache)
    return rec


if __name__ == "__main__":
    cols = ["el", "grp", "Tm(K)", "a(A)", "rho", "C11", "C12", "C44", "C'",
            "B", "G", "Pugh"]
    widths = [3, 3, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6]
    hdr = " ".join(c.rjust(w) for c, w in zip(cols, widths)) + "  stable"
    print(hdr); print("-" * len(hdr))
    for sym in INCUMBENTS + CANDIDATES:
        r = evaluate(sym)
        if not r.get("ok"):
            print(f"{sym:>3}  FAILED: {r.get('error')}")
            continue
        print(f"{sym:>3} {r['group']:>3} {r['Tm']:>7.0f} {r['a_relaxed']:>6.3f} "
              f"{r['density']:>6.2f} {r['C11']:>6.1f} {r['C12']:>6.1f} "
              f"{r['C44']:>6.1f} {r['Cprime']:>6.1f} {r['B']:>6.1f} {r['G']:>6.1f} "
              f"{r['pugh']:>6.2f}  {'yes' if r['stable'] else 'NO (BCC unstable)'}")
    print(f"\ncached to {CACHE}")
