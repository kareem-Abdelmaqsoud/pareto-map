"""Phase D: budget-gated active learning on the real uma-s-1p2 evaluator.

Each round: fit GP -> map the Pugh-vs-Tm front with pounce -> pick the highest-sigma
composition ON the front that is not yet evaluated -> snap to k/64 -> run UMA -> refit.
Stops at MAX_EVALS or when the front is fully sampled / sigma plateaus.
"""
import os, json, time, numpy as np
os.environ.setdefault("UMA_DEVICE", "cuda")
import nbwta_uma as U
import nbwta_surrogate as S
from paths import DATA

EPS = np.linspace(2760, 3690, 20)
MAX_ROUNDS = 8

if __name__ == "__main__":
    history = []
    for rnd in range(MAX_ROUNDS):
        X, y, spread, Tm, nrec, ncomp = S.load_data()
        gp = S.fit_gp(X, y); p = S.gp_params(gp)
        front = S.map_front(p, EPS)
        Xf = np.array([[f["xNb"], f["xW"]] for f in front])
        _, sig = gp.predict(Xf, return_std=True)
        mean_sig = float(np.mean(sig))
        history.append(dict(rnd=rnd, n=nrec, ncomp=ncomp, mean_front_sigma=mean_sig,
                            front=front))
        # highest-sigma front composition not yet evaluated (snapped to k/64)
        cache = json.load(open(U.CACHE))
        pick = None
        for idx in np.argsort(sig)[::-1]:
            xN, xW = float(Xf[idx][0]), float(Xf[idx][1]); xT = 1 - xN - xW
            c = U.counts_64(xN, xW, xT)
            if f"{c['Nb']}-{c['W']}-{c['Ta']}_s0" not in cache:
                pick = (xN, xW, xT); break
        print(f"round {rnd}: {nrec} evals, {ncomp} comps | mean front sigma={mean_sig:.3f}", flush=True)
        if pick is None:
            print("  front fully sampled — stop"); break
        if U.n_evals() >= U.MAX_EVALS - 1:
            print(f"  budget guard ({U.n_evals()}/{U.MAX_EVALS}) — stop"); break
        try:
            r = U.evaluate_one(*pick, seed=0)
            print(f"  +expt {r['nNb']}/{r['nW']}/{r['nTa']}  Tm={r['Tm']:.0f}  "
                  f"Pugh={r.get('pugh', float('nan')):.2f}  stable={r.get('stable')}", flush=True)
        except RuntimeError as e:
            print(f"  {e} — stop"); break

    json.dump(history, open(os.path.join(DATA, "nbwta_active_history.json"), "w"))
    print(f"[phaseD] done: {U.n_evals()} total evals; front sigma "
          f"{history[0]['mean_front_sigma']:.3f} -> {history[-1]['mean_front_sigma']:.3f}")
