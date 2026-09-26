"""W-Ta-Mo: density-capped front via the paper's own ε-constraint method, extended
with a second constraint (mirrors density_capped_front.py for Mo-Nb-Ta):

    max Pugh(x)  s.t.  Tm(x) >= eps  AND  density(x) <= rho_cap  AND  x on simplex

Sweeping eps for a fixed rho_cap gives one clean (Tm, Pugh) front under a weight
budget; sweeping rho_cap shows how the ductility-optimal alloy at a given melting
point shifts toward Mo (the light element) as the budget tightens. Density enters
as an exact closed-form (Vegard) function of composition, differentiated directly
via JAX autodiff -- same mechanism pounce already uses for Tm.
"""
import os, json, numpy as np, jax.numpy as jnp
from pounce.jax import from_jax
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"axes.labelsize": 18, "axes.titlesize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 16})
import alloy_surrogate as S
import elements as E
from paths import DATA, FIGS

ELS = ("W", "Ta", "Mo")
TMv = np.array([3695., 3290., 2896.])
S.set_system(TMv, "wtamo_cache.json", ELS)
X, y, spread, Tm, nrec, ncomp = S.load_data()
gp = S.fit_gp(X, y); p = S.gp_params(gp)

# literature pure-element densities (Arblaster 2018; see elements.py), not the
# UMA-relaxed cells, so the density objective is independently citable/verifiable
vol, mass = E.fallback_volumes(); SRC = "literature (Arblaster 2018)"
MASSv = jnp.array([mass[e] for e in ELS]); VOLv = jnp.array([vol[e] for e in ELS])
AMU_A3_TO_GCM3 = 1.66053906660

def rho_jax(x):
    x0, x1 = x[0], x[1]; x2 = 1.0 - x0 - x1
    xf = jnp.array([x0, x1, x2])
    m = jnp.dot(xf, MASSv); v = jnp.dot(xf, VOLv)
    return m / v * AMU_A3_TO_GCM3

def solve_point_capped(eps_tm, rho_cap, x0):
    def f(x):
        return -S.mu_jax(x, p)
    def g(x):
        return jnp.array([S.tm_jax(x) - eps_tm,        # Tm >= eps
                          rho_cap - rho_jax(x),         # density <= cap
                          1.0 - x[0] - x[1]])            # simplex: x2 >= 0
    prob = from_jax(f, g, n=2, m=3, lb=[0.0, 0.0], ub=[1.0, 1.0],
                    cl=[0.0, 0.0, 0.0], cu=[1e19, 1e19, 1e19])
    prob.add_option("print_level", 0); prob.add_option("tol", 1e-8)
    xs, info = prob.solve(np.clip(x0, 1e-6, 1 - 1e-6))
    ok = "Succeeded" in info.get("status_msg", "")
    return (np.asarray(xs, float) if ok else None)

def map_capped_front(eps_grid, rho_cap, dedupe_tol=0.01):
    """Sweep eps, deduping consecutive solves that land on (near-)identical
    compositions -- this happens once eps drops below the cap's own achievable
    floor, where the density constraint alone determines the optimum and every
    lower eps just re-finds the same point."""
    front, x0 = [], np.array([0.05, 0.45])   # warm start from a Ta-Mo-leaning guess
    last_kept = None
    for eps in eps_grid:
        x = solve_point_capped(eps, rho_cap, x0)
        if x is None:
            continue
        x0 = x
        if last_kept is not None and np.max(np.abs(x - last_kept)) < dedupe_tol:
            continue
        last_kept = x
        front.append(dict(x0=float(x[0]), x1=float(x[1]), x2=float(1 - x[0] - x[1]),
                          Tm=float(S.tm_np(x)), pugh=float(S.mu_jax(x, p)),
                          density=float(rho_jax(jnp.array(x)))))
    return front

def tern(a, b, c): return 0.5*(2*b+c), (np.sqrt(3)/2)*c

if __name__ == "__main__":
    EPS = np.linspace(2900, 3688, 24)   # matches the grid in wtamo_analysis.py's 2-objective front
    # pure-element densities (literature, Arblaster 2018): Mo 10.223, Ta 16.678,
    # W 19.254 -- even caps, last one truly unconstrained (20.0 exceeds the
    # densest pure element, so it never binds)
    CAPS = [12.0, 14.0, 16.0, 20.0]
    fronts = {cap: map_capped_front(EPS, cap) for cap in CAPS}

    for cap, fr in fronts.items():
        if fr:
            print(f"rho<={cap:5.1f}: {len(fr)} pts, Tm {fr[0]['Tm']:.0f}->{fr[-1]['Tm']:.0f}, "
                  f"Pugh {fr[0]['pugh']:.2f}->{fr[-1]['pugh']:.2f}, "
                  f"Mo at last pt={fr[-1]['x2']:.2f}")
        else:
            print(f"rho<={cap:5.1f}: infeasible everywhere")

    json.dump({str(cap): fr for cap, fr in fronts.items()},
              open(os.path.join(DATA, "wtamo_density_capped_fronts.json"), "w"), indent=1)

    # density-constrained caps in shades of red (darkest = most restrictive), matching
    # the Pareto-path red (#b2182b) used for the composition path in Fig. 4; the
    # unconstrained case in the same blue (#2166ac) used for the plain Pareto front
    # elsewhere in the paper.
    red_cmap = plt.cm.Reds
    n_constrained = len(CAPS) - 1
    colors = [red_cmap(0.9 - 0.4 * i / (n_constrained - 1)) for i in range(n_constrained)]
    colors.append("#2166ac")

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for cap, col in zip(CAPS, colors):
        fr = fronts[cap]
        if not fr: continue
        arr = np.array([[f["Tm"], f["pugh"]] for f in fr])
        lbl = "unconstrained" if cap == CAPS[-1] else f"$\\rho \\leq {cap:.0f}$"
        ax[0].plot(arr[:,0], arr[:,1], "-o", ms=4, color=col, label=lbl)
    ax[0].set_xlabel("melting temperature $T_m$ (K)"); ax[0].set_ylabel("Pugh ratio $B/G$")
    ax[0].text(-0.16, 1.02, "(a)", transform=ax[0].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")
    ax[0].legend(frameon=False); ax[0].grid(alpha=.25)

    tri = np.array([tern(1,0,0), tern(0,1,0), tern(0,0,1), tern(1,0,0)])
    ax[1].plot(tri[:,0], tri[:,1], "k-", lw=1)
    for (a,b,c), lab in zip([(1,0,0),(0,1,0),(0,0,1)], ELS):
        tx, ty = tern(a,b,c); ax[1].text(tx, ty+(0.03 if lab==ELS[2] else -0.07), lab, ha="center", fontsize=18, fontweight="bold")
    for cap, col in zip(CAPS, colors):
        fr = fronts[cap]
        if not fr: continue
        fxy = np.array([tern(f["x0"], f["x1"], f["x2"]) for f in fr])
        ax[1].plot(fxy[:,0], fxy[:,1], "-o", ms=4, color=col)
    ax[1].margins(0.0); ax[1].set_aspect("equal", adjustable="datalim"); ax[1].axis("off")
    ax[1].text(-0.16, 1.02, "(b)", transform=ax[1].transAxes, fontsize=18, fontweight="bold", ha="left", va="bottom")

    fig.tight_layout()
    out = os.path.join(FIGS, "wtamo_density_capped_fronts.png")
    fig.savefig(out, dpi=220)
    print(f"wrote {out}")
