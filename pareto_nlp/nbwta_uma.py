"""UMA evaluator for Nb-W-Ta refractory alloys: Pugh ratio (B/G) and melting temp.

Builds a <=64-atom SQS (icet, fixed seed) BCC solid solution at a target composition, relaxes with the
UMA MLIP (uma-s-1p2), computes the full 6x6 elastic tensor by stress-strain, Voigt-Reuss-Hill
averages to B and G, and returns the Pugh ratio B/G. Melting temperature is an exact
linear rule-of-mixtures. Every evaluation is cached to disk and counted against a hard
budget (MAX_EVALS) so a rerun never repeats a UMA call.

This is the expensive, noisy, quantized objective for the constraint-based
Pareto-front-mapping method in this directory.
"""
import os, json, time
# UMA models are gated; make sure model load is not blocked by an offline flag.
os.environ["TRANSFORMERS_OFFLINE"] = "0"; os.environ["HF_HUB_OFFLINE"] = "0"
import torch
torch.serialization.add_safe_globals([slice])   # e3nn's constants.pt needs this under torch>=2.6
import numpy as np
import ase.units
from ase.build import bulk, make_supercell
from ase.optimize import FIRE, LBFGS
from ase.filters import FrechetCellFilter

HERE = os.path.dirname(os.path.abspath(__file__))
from paths import DATA
CACHE = os.path.join(DATA, "nbwta_cache.json")
MODEL = "uma-s-1p2"
A_BCC = 3.30                       # BCC lattice parameter seed (Nb ~3.30, W ~3.16, Ta ~3.31 A)
MAX_EVALS = 48                     # hard budget on total UMA elastic evaluations
TM = {"Nb": 2750.0, "W": 3695.0, "Ta": 3290.0}   # melting points (K)

# ---------------------------------------------------------------------------
# UMA calculator (built once)
# ---------------------------------------------------------------------------
_CALC = None
_DEVICE = None
def uma_calc():
    global _CALC, _DEVICE
    if _CALC is not None:
        return _CALC
    from fairchem.core import pretrained_mlip, FAIRChemCalculator
    for dev in (os.environ.get("UMA_DEVICE"), "cuda", "cpu"):
        if not dev:
            continue
        try:
            predictor = pretrained_mlip.get_predict_unit(MODEL, device=dev)
            _CALC = FAIRChemCalculator(predictor, task_name="omat")   # omat = bulk crystals
            _DEVICE = dev
            return _CALC
        except Exception as e:
            print(f"[uma] device {dev} failed: {type(e).__name__}: {str(e)[:80]}")
    raise RuntimeError("could not initialize UMA on any device")

# ---------------------------------------------------------------------------
# melting temperature (exact, linear)
# ---------------------------------------------------------------------------
def melting_temp(xNb, xW, xTa):
    return xNb * TM["Nb"] + xW * TM["W"] + xTa * TM["Ta"]

# ---------------------------------------------------------------------------
# structure: 64-atom random BCC solid solution snapped to k/64
# ---------------------------------------------------------------------------
def counts_64(xNb, xW, xTa):
    """Integer atom counts (sum 64) closest to the target composition."""
    raw = np.array([xNb, xW, xTa]) * 64.0
    n = np.floor(raw).astype(int)
    for _ in range(64 - n.sum()):                     # distribute remainder by largest frac
        n[np.argmax(raw - n)] += 1
    return {k: int(v) for k, v in zip(["Nb", "W", "Ta"], n)}

def sqs_build(elements, counts, a_bcc, seed, n_steps=6000, cutoffs=(7.0, 4.5)):
    """Decorate a 64-atom BCC supercell as an SQS (icet), with a fixed random_seed.

    A pure element (one nonzero count) has no configurational freedom, so SQS is
    undefined there; that case is just a homogeneous cell instead.
    """
    prim = bulk(elements[0], "bcc", a=a_bcc, cubic=True)   # 2-atom conventional cubic cell
    sc = make_supercell(prim, [[4, 0, 0], [0, 4, 0], [0, 0, 2]])   # 2 * (4*4*2) = 64 atoms
    present = [e for e, n in zip(elements, counts) if n > 0]
    if len(present) == 1:
        sc.set_chemical_symbols([present[0]] * len(sc))
        return sc
    from icet import ClusterSpace
    from icet.tools.structure_generation import generate_sqs_from_supercells
    from icet.input_output.logging_tools import set_log_config
    set_log_config(level="WARNING")
    prim1 = bulk(elements[0], "bcc", a=a_bcc, cubic=False)   # 1-atom primitive, for the cluster space
    cs = ClusterSpace(prim1, cutoffs=list(cutoffs), chemical_symbols=[present])
    target = {e: n / len(sc) for e, n in zip(elements, counts) if n > 0}
    return generate_sqs_from_supercells(cluster_space=cs, supercells=[sc],
                                        target_concentrations=target,
                                        n_steps=n_steps, random_seed=seed)

def build_alloy(xNb, xW, xTa, seed=0):
    c = counts_64(xNb, xW, xTa)
    sc = sqs_build(["Nb", "W", "Ta"], [c["Nb"], c["W"], c["Ta"]], A_BCC, seed)
    return sc, c

# ---------------------------------------------------------------------------
# relaxation + elastic tensor + VRH
# ---------------------------------------------------------------------------
def relax_cell(atoms, fmax=0.01, steps=250):
    atoms.calc = uma_calc()
    opt = FIRE(FrechetCellFilter(atoms), logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return atoms

def _voigt_strain(eps):
    e1, e2, e3, e4, e5, e6 = eps                        # engineering shear for 4,5,6
    return np.array([[e1, e6 / 2, e5 / 2],
                     [e6 / 2, e2, e4 / 2],
                     [e5 / 2, e4 / 2, e3]])

def elastic_tensor(atoms0, delta=0.01, relax_ions=False, fmax=0.03):
    """Full 6x6 elastic tensor (GPa) by central-difference stress-strain."""
    calc = uma_calc()
    cell0 = atoms0.get_cell().array.copy()
    C = np.zeros((6, 6))
    for j in range(6):
        sig = {}
        for sgn in (+1, -1):
            a = atoms0.copy(); a.calc = calc
            eps = np.zeros(6); eps[j] = sgn * delta
            a.set_cell(cell0 @ (np.eye(3) + _voigt_strain(eps)), scale_atoms=True)
            if relax_ions:
                FIRE(a, logfile=None).run(fmax=fmax, steps=60)  # ions only, fixed cell
            sig[sgn] = a.get_stress(voigt=True)            # eV/A^3
        C[:, j] = (sig[+1] - sig[-1]) / (2 * delta) / ase.units.GPa
    if C[0, 0] < 0:                                        # calibrate ASE stress sign
        C = -C
    return 0.5 * (C + C.T)

def vrh_pugh(C):
    """General Voigt-Reuss-Hill B, G (GPa) and Pugh ratio B/G from a 6x6 tensor."""
    S = np.linalg.inv(C)
    tr3 = lambda M, i, j, k: M[i, i] + M[j, j] + M[k, k]
    cs, ss = tr3(C, 0, 1, 2), tr3(S, 0, 1, 2)             # C11+C22+C33 ; S..
    cx = C[0, 1] + C[1, 2] + C[0, 2]                      # C12+C23+C13
    sx = S[0, 1] + S[1, 2] + S[0, 2]
    csh = C[3, 3] + C[4, 4] + C[5, 5]                     # C44+C55+C66
    ssh = S[3, 3] + S[4, 4] + S[5, 5]
    B_V = (cs + 2 * cx) / 9;             G_V = (cs - cx + 3 * csh) / 15
    B_R = 1.0 / (ss + 2 * sx);           G_R = 15.0 / (4 * ss - 4 * sx + 3 * ssh)
    B = 0.5 * (B_V + B_R);               G = 0.5 * (G_V + G_R)
    return dict(B=float(B), G=float(G), pugh=float(B / G),
                B_V=float(B_V), B_R=float(B_R), G_V=float(G_V), G_R=float(G_R))

def born_stable(C):
    """Mechanical stability: elastic tensor positive definite."""
    return bool(np.all(np.linalg.eigvalsh(0.5 * (C + C.T)) > 0))

# ---------------------------------------------------------------------------
# cached, budgeted evaluation
# ---------------------------------------------------------------------------
def _load_cache():
    if not os.path.exists(CACHE):
        return {}
    try:
        return json.load(open(CACHE))
    except (json.JSONDecodeError, ValueError):
        return {}                                     # tolerate a partial/corrupt write
def _save_cache(d):
    tmp = CACHE + ".tmp"                               # atomic write
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, CACHE)
def n_evals():
    return sum(1 for v in _load_cache().values() if v.get("ok"))

def evaluate_one(xNb, xW, xTa, seed=0, delta=0.01, relax_ions=False, allow_budget=True):
    """One UMA elastic evaluation of one random realization; cached and budgeted."""
    cache = _load_cache()
    c = counts_64(xNb, xW, xTa)
    key = f"{c['Nb']}-{c['W']}-{c['Ta']}_s{seed}"
    if key in cache:
        return cache[key]
    if allow_budget and n_evals() >= MAX_EVALS:
        raise RuntimeError(f"MAX_EVALS={MAX_EVALS} reached (budget spent)")
    t0 = time.time()
    rec = dict(nNb=c["Nb"], nW=c["W"], nTa=c["Ta"], seed=seed,
               xNb=c["Nb"] / 64, xW=c["W"] / 64, xTa=c["Ta"] / 64,
               Tm=melting_temp(c["Nb"] / 64, c["W"] / 64, c["Ta"] / 64))
    try:
        atoms, _ = build_alloy(xNb, xW, xTa, seed=seed)
        atoms = relax_cell(atoms)
        C = elastic_tensor(atoms, delta=delta, relax_ions=relax_ions)
        mod = vrh_pugh(C)
        rec.update(mod, stable=born_stable(C), C=C.tolist(), ok=True,
                   secs=round(time.time() - t0, 1))
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:120]}",
                   secs=round(time.time() - t0, 1))
    cache[key] = rec
    _save_cache(cache)
    return rec

def evaluate(xNb, xW, xTa, n_real=1, base_seed=0, **kw):
    """Mean/spread of Pugh over n_real random realizations at a composition."""
    recs = [evaluate_one(xNb, xW, xTa, seed=base_seed + i, **kw) for i in range(n_real)]
    ok = [r for r in recs if r.get("ok") and r.get("stable")]
    pugh = [r["pugh"] for r in ok]
    return dict(xNb=recs[0]["xNb"], xW=recs[0]["xW"], xTa=recs[0]["xTa"], Tm=recs[0]["Tm"],
                pugh_mean=float(np.mean(pugh)) if pugh else None,
                pugh_std=float(np.std(pugh)) if len(pugh) > 1 else None,
                n_ok=len(ok), recs=recs)

if __name__ == "__main__":
    # tiny self-test on pure Nb (fast mode)
    r = evaluate_one(1.0, 0.0, 0.0, seed=0, relax_ions=False)
    print(r if not r["ok"] else
          f"pure Nb: B={r['B']:.0f} G={r['G']:.0f} Pugh={r['pugh']:.2f} "
          f"stable={r['stable']} ({r['secs']}s)")
