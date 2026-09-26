"""Element-parametric UMA evaluator for a ternary BCC refractory alloy.

Generalizes nbwta_uma.py to any 3-element BCC system. Reuses the tested, element-agnostic
physics (UMA calculator, relaxation, 6x6 stress-strain elastic tensor, VRH, Born stability,
SQS structure generation) from nbwta_uma; only the composition/melting-temperature/cache
pieces are parametrized. Call set_system(...) before use. Records use a generic schema keyed
by element order.
"""
import os, json, time, numpy as np
os.environ["TRANSFORMERS_OFFLINE"] = "0"; os.environ["HF_HUB_OFFLINE"] = "0"
import nbwta_uma as base            # uma_calc, relax_cell, elastic_tensor, vrh_pugh, born_stable, sqs_build

HERE = base.HERE
from paths import DATA
ELEMENTS = ("Mo", "Nb", "Ta")
TM = {"Mo": 2896.0, "Nb": 2750.0, "Ta": 3290.0}   # melting points (K)
A_BCC = 3.20
CACHE = os.path.join(DATA, "monbta_cache.json")
MAX_EVALS = 48

def set_system(elements, tm, cache_name, a_bcc=3.20):
    global ELEMENTS, TM, CACHE, A_BCC
    ELEMENTS = tuple(elements); TM = dict(tm)
    CACHE = os.path.join(DATA, cache_name); A_BCC = a_bcc

def melting_temp(fracs):
    return float(sum(fracs[i] * TM[ELEMENTS[i]] for i in range(3)))

def counts_N(fracs, N=64):
    raw = np.array(fracs, float) * N
    n = np.floor(raw).astype(int)
    for _ in range(N - n.sum()):
        n[np.argmax(raw - n)] += 1
    return {ELEMENTS[i]: int(n[i]) for i in range(3)}

def build_alloy(fracs, seed=0):
    c = counts_N(fracs)
    sc = base.sqs_build(list(ELEMENTS), [c[e] for e in ELEMENTS], A_BCC, seed)
    return sc, c

# ---- cache (generic schema) ----
def _load_cache():
    if not os.path.exists(CACHE): return {}
    try: return json.load(open(CACHE))
    except (json.JSONDecodeError, ValueError): return {}
def _save_cache(d):
    tmp = CACHE + ".tmp"; json.dump(d, open(tmp, "w"), indent=1); os.replace(tmp, CACHE)
def n_evals():
    return sum(1 for v in _load_cache().values() if v.get("ok"))

def evaluate_one(fracs, seed=0, delta=0.01, relax_ions=False, allow_budget=True):
    cache = _load_cache()
    c = counts_N(fracs); cnt = [c[e] for e in ELEMENTS]
    key = "-".join(map(str, cnt)) + f"_s{seed}"
    if key in cache: return cache[key]
    if allow_budget and n_evals() >= MAX_EVALS:
        raise RuntimeError(f"MAX_EVALS={MAX_EVALS} reached")
    t0 = time.time()
    fr = [cnt[i] / 64 for i in range(3)]
    rec = dict(elements=list(ELEMENTS), counts=cnt, fracs=fr, seed=seed,
               Tm=melting_temp(fr))
    try:
        atoms, _ = build_alloy(fracs, seed=seed)
        atoms = base.relax_cell(atoms)
        C = base.elastic_tensor(atoms, delta=delta, relax_ions=relax_ions)
        rec.update(base.vrh_pugh(C), stable=base.born_stable(C), C=C.tolist(),
                   ok=True, secs=round(time.time() - t0, 1))
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}",
                   secs=round(time.time() - t0, 1))
    cache[key] = rec; _save_cache(cache)
    return rec

def evaluate(fracs, n_real=1, base_seed=0, **kw):
    recs = [evaluate_one(fracs, seed=base_seed + i, **kw) for i in range(n_real)]
    ok = [r for r in recs if r.get("ok") and r.get("stable")]
    pugh = [r["pugh"] for r in ok]
    return dict(fracs=recs[0]["fracs"], Tm=recs[0]["Tm"],
                pugh_mean=float(np.mean(pugh)) if pugh else None,
                pugh_std=float(np.std(pugh)) if len(pugh) > 1 else None,
                n_ok=len(ok), recs=recs)
