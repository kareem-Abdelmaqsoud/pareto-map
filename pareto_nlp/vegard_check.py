"""One-off check: does linear (Vegard-style) mixing of atomic volume predict the
actual UMA-relaxed density of real alloy compositions, or does it deviate?

Builds a handful of 64-atom BCC random solid solutions spanning near-isomorphous
(Nb-Ta) to size-mismatched (Mo-W, and full ternaries) compositions, relaxes each
with UMA (uma-s-1p2), and compares the true relaxed density to the Vegard
prediction built from the pure-element atomic volumes/masses already cached.
"""
import os, json, numpy as np
os.environ.setdefault("UMA_DEVICE", "cuda")
from ase.build import bulk, make_supercell
import nbwta_uma as base
import elements as E
from paths import DATA

pure = json.load(open(os.path.join(DATA, "pure_elements_cache.json")))
vol = {k: v["atomic_volume"] for k, v in pure.items()}
mass = {k: v["mass"] for k, v in pure.items()}

def build(elements, counts, seed=0, a_seed=3.20):
    prim = bulk(elements[0], "bcc", a=a_seed, cubic=True)
    sc = make_supercell(prim, [[4,0,0],[0,4,0],[0,0,2]])
    symbols = sum([[e]*c for e, c in zip(elements, counts)], [])
    np.random.default_rng(seed).shuffle(symbols)
    sc.set_chemical_symbols(symbols)
    return sc

CASES = [
    ("Nb50-Ta50  (near-isomorphous)", ("Nb","Ta"), (32,32)),
    ("Mo50-W50   (mismatched, both small)", ("Mo","W"), (32,32)),
    ("Nb50-W50   (mismatched, opposite ends)", ("Nb","W"), (32,32)),
    ("Nb-W-Ta equimolar", ("Nb","W","Ta"), (22,21,21)),
    ("Mo-Nb-Ta equimolar", ("Mo","Nb","Ta"), (22,21,21)),
    ("W-Mo-Nb equimolar", ("W","Mo","Nb"), (22,21,21)),
]

print(f"{'case':<38}{'rho_true':>10}{'rho_vegard':>12}{'dev%':>8}")
for label, els, counts in CASES:
    fr = np.array(counts, float) / sum(counts)
    atoms = build(els, counts, seed=0, a_seed=float(np.mean([E.A_BCC[e] for e in els])))
    atoms = base.relax_cell(atoms)
    rho_true = E.density_from_cell(atoms)
    rho_vegard = E.density_vegard(fr, els, vol, mass)
    dev = (rho_true - rho_vegard) / rho_vegard * 100
    print(f"{label:<38}{rho_true:>10.3f}{rho_vegard:>12.3f}{dev:>8.2f}")
