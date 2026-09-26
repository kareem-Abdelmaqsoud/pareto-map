# Nb–W–Ta Pugh-vs-Tm study — methods notes & decision log

Running log of methodological choices (→ becomes the manuscript **Supporting Information /
Appendix**). Every non-obvious decision and its justification is recorded here.

## Objective & framing
- Design variable: composition on the ternary simplex `x = (x_Nb, x_W)`, `x_Ta = 1−x_Nb−x_W`.
- Objective 1 — melting temperature (exact, linear rule of mixtures):
  `Tm = 2750·x_Nb + 3695·x_W + 3290·x_Ta` K → `Tm = 3290 − 540·x_Nb + 405·x_W`.
  Element melting points (K): Nb 2750, W 3695, Ta 3290 (not in the skills; standard values).
- Objective 2 — Pugh ratio `B/G` (Hill), ductility indicator; threshold 1.75 (ductile > 1.75).
  Computed from UMA elastic constants. Both objectives **maximized**.

## Interatomic potential (UMA)
- Model: **`uma-s-1p1`** (fairchem 2.12). `uma-s-1p2` (agent-recommended) is not in this
  fairchem build; available: uma-s-1, uma-s-1p1, uma-m-1p1.
- Task: `omat` (bulk crystals).
- **Device: CPU.** UMA rejects `mps` on this Apple-Silicon machine
  ("device must be either 'cpu' or 'cuda'"); no CUDA present. CPU inference is fast
  (~0.1 s for 2 atoms; ~6 s for a 64-atom elastic scan).
- **Small vs medium model:** tested `uma-m-1p1` — it did **not** fix the Nb issue (below)
  and is ~10× slower (55–80 s vs 6 s per elastic scan). Small model chosen.

## Known model limitation (documented, not hidden)
- **UMA underestimates the BCC-Nb shear constant C44.** uma-s-1p1: C44≈8 GPa;
  uma-m-1p1: C44≈11 GPa; experiment ≈28.7 GPa. Consequence: UMA over-predicts Nb
  ductility (Pugh B/G ≈ 9–11 vs experimental ≈4–5). Reproducible across strain size δ and
  relaxed/clamped ions ⇒ a genuine model error, not numerical noise.
- **Validation that the method is correct:** pure **W** matches experiment closely
  (uma-s-1p1: C11=520, C12=196, C44=144, Pugh=2.02; expt C11≈522, C12≈204, C44≈161,
  Pugh≈1.9). Pure **Ta** (uma-m) Pugh≈4.1 (expt ≈2.8, reasonable).
- Interpretation: the front is a **UMA-based screening**; the absolute Nb-corner ductility
  is model-inflated. The methodological contribution (constraint-based front mapping) is
  unaffected, and the Tm–Pugh trade-off is qualitatively correct (W = high Tm/brittle,
  Nb = low Tm/ductile).

## Structure model
- **Random solid solution**, 64-atom BCC supercell: conventional 2-atom cubic cell ×
  diag[4,4,2] = 64 atoms. Composition **snapped to k/64** via largest-remainder rounding
  (e.g. equimolar → 22/21/21). Random symbol assignment with a seeded RNG (realization seed).
- Lattice seed a = 3.30 Å; variable-cell relaxation optimizes it per composition.

## Elastic constants
- **Full 6×6 tensor by central-difference stress–strain** (self-contained; the `elastic`
  package is not installed, and the full tensor is correct for the symmetry-broken random
  alloy). 6 Voigt strains × ± δ = 12 single-point stress evaluations; C = Δσ/Δε, symmetrized.
- **δ = 0.01**; ASE stress (eV/Å³) → GPa via `/ ase.units.GPa`; ASE stress-sign
  auto-calibrated so C11 > 0.
- **Clamped-ion** (relax_ions=False). Justification: (i) equal to relaxed-ion for the pure
  elements (validated); (ii) relaxed-ion for 64-atom alloys (12 inner ion relaxations) is
  ~4 min/eval on CPU — infeasible for the 40+ eval budget; (iii) a single consistent
  convention across all compositions keeps the *relative* front valid. Caveat: clamped-ion
  omits internal-relaxation softening in alloys (slight stiffness over-estimate).
- **Relaxation:** FrechetCellFilter + FIRE, base fmax = 0.01 eV/Å (tight before elastic).
- **VRH:** general Voigt–Reuss–Hill from the full tensor; B, G Hill averages; Pugh = B/G.
- **Born stability:** elastic tensor positive-definite (eigenvalues > 0); unstable random
  decorations are dropped.

## Budget & reproducibility
- **Hard budget: < 50 total UMA elastic evaluations** (`MAX_EVALS = 48`), enforced by a
  counter over the on-disk cache (`nbwta_cache.json`, keyed by counts+seed). No call is
  ever repeated; a rerun is free.

## Surrogate & front mapping  (as executed)
- Surrogate: sklearn `GaussianProcessRegressor`, `Constant·RBF([0.3,0.3]) + WhiteKernel`,
  `normalize_y=True`, 8 restarts. Anisotropic RBF; WhiteKernel nugget absorbs k/64
  quantization + realization scatter. Fitted length scales ≈ [0.50, 0.98]; fitted noise
  σ ≈ 0.023 (matches the measured realization spread ≈ 0.03 at the repeated center point).
- Posterior mean AND std written as closed-form JAX; front solved by pounce
  `from_jax` ε-constraint: `max Pugh_GP(x) s.t. Tm(x) ≥ ε, 1−x_Nb−x_W ≥ 0, x∈[0,1]²`,
  ε swept over [2755, 3690] K, warm-started. Robust front uses `μ − 1.645σ`.

## Data budget & active learning (as executed)
- **28 total UMA evaluations** (< 48 budget): 20 in the initial design (16 compositions +
  4 anchor noise realizations) + 8 active-learning rounds. 24 distinct compositions.
- Active learning: fit GP → map front → run UMA at highest-σ front composition (snapped to
  k/64, skipping already-evaluated) → refit. It sampled the under-resolved high-Pugh Nb–Ta
  edge and corrected the front downward there; the rest stayed stable.

## Verification & headline results
- **Leave-one-out R² = 0.952** (GP vs held-out UMA Pugh) — the surrogate is faithful.
- Front: monotone from Nb-rich (Tm=2755 K, Pugh=10.2) to W (Tm=3690 K, Pugh=2.0);
  Ta-rich compositions form the efficient mid-Tm middle ground.
- **Method validation:** pure W matches experiment (Pugh 2.0). **Model caveat:** UMA Nb
  C44 soft → Nb ductility inflated (see "Known model limitation" above).
- Figures: `nbwta_front.png` (front + robust), `nbwta_ternary.png` (composition path),
  `nbwta_active_parity.png` (front refinement + LOO parity).

## Post-hoc finding (Fig 4 clarification)
- Pugh and Tm are strongly anticorrelated (**r = −0.87**): both are governed mainly by W
  content (W = most brittle AND highest melting), so the broadly sampled compositions
  project into a *narrow band* in (Tm, Pugh) whose upper edge is the front. 20/24 points lie
  within 0.3 of the front; only 3/24 are clearly dominated (>0.5 below) — the W-rich,
  Ta-poor compositions (e.g. 32Nb/32W/0Ta, 25Nb/35W/4Ta), underscoring Ta as the efficient
  route to high Tm. Fig 4 now shows initial (grey) vs active-learning (orange) points and
  the composition-simplex panel to make the broad sampling explicit.

## PathFollower continuation (added)
- Applied `pounce.jax.PathFollower` to the alloy: trace x*(ε) as the melting-temperature
  target ε rises, with the front's binding Tm written as an equality and the simplex as a
  second equality (3 composition vars, 2 equalities, box bounds — PathFollower supports
  equality + bounds only; it rejects two-sided inequalities). Interior range ε∈[3050,3360] K.
- Result: status=ok, 9 pts, 8 corrector solves; trace reproduces the ε-constraint front.
  Optimal composition trades Nb→Ta as ε rises (Ta 0.44→0.85, Nb 0.49→0.05), W enters only
  at the highest targets (→0.24). Code `nbwta_pathfollow.py`, figure `nbwta_pathfollow.png`.

## Second capstone: Mo-Nb-Ta (added)
- Generalized modules `alloy_uma.py` + `alloy_surrogate.py` (element-parametric; reuse the
  Nb-W-Ta physics and GP code). Tm: Mo 2896, Nb 2750, Ta 3290 K.
- 27 UMA evals, 23 comps, budget-gated active learning; **LOO R² = 0.996**.
- **Mo is dominated**: Ta beats Mo on both objectives (higher Tm AND higher Pugh), so every
  active-learning point landed on the Nb-Ta edge; the front collapses to the Nb-Ta binary.
  PathFollower = pure Nb→Ta swap, Mo pinned at 0. 8/23 points clearly dominated.
- **Cross-system rule**: the two fronts coincide on Nb-Ta; W extends Nb-W-Ta to Tm=3695 K at
  a ductility cost; Mo-Nb-Ta caps at Ta (3290 K). W unlocks Tm>3290; Mo adds nothing.
- UMA validation: pure Mo Pugh=2.03, C44=109 GPa — matches experiment (~2.1/109), unlike Nb.

## Tier-1 descriptor audit — methods (from cached elastic tensors; no new UMA runs)
`tier1_audit.py` derives four extra descriptors from the same cached 6x6 elastic tensor C
(GPa) and composition used for the Pugh ratio, aggregated by composition over realizations.

- **Pugh ratio** B/G (Hill averages), ductile > 1.75 (Pugh 1954; Hill 1952).
- **Cauchy pressure** = mean(C12,C13,C23) − mean(C44,C55,C66) GPa; >0 indicates metallic/
  ductile bonding (Pettifor, Mater. Sci. Technol. 8, 345 (1992)). The averaged (not the
  cubic C12−C44) form is used because the random-alloy tensor is not perfectly cubic.
- **Poisson ratio** ν = (3B−2G)/(2(3B+G)); ductile for ν ≳ 0.26 (Frantsevich rule).
- **Universal anisotropy** A^U = 5 G_V/G_R + B_V/B_R − 6, from the Voigt/Reuss B,G already
  returned by the VRH routine; A^U = 0 for an isotropic crystal (Ranganathan &
  Ostoja-Starzewski, Phys. Rev. Lett. 101, 055504 (2008)).
- **VEC (valence-electron concentration)** = Σ c_i (VEC)_i, where (VEC)_i is the number of
  (s+d) valence electrons per atom, taken as the periodic-table **group number** for a
  transition metal — the standard HEA convention (Guo & Liu, Prog. Nat. Sci. Mater. Int.
  21, 433 (2011)). Values used: **Nb 5, Ta 5, Mo 6, W 6** (Nb [Kr]4d⁴5s¹→5; Ta
  [Xe]4f¹⁴5d³6s²→5; Mo [Kr]4d⁵5s¹→6; W [Xe]4f¹⁴5d⁴6s²→6; filled 4f is core-like and not
  counted). These counts are the group numbers, encoded directly (not taken from a data
  table in the AM papers). Ductility rule of thumb VEC < 4.5 for refractory HEAs: Sheikh et
  al., J. Appl. Phys. 120, 164902 (2016) — our systems sit at VEC 5–6, so above the
  threshold (predicted brittle/borderline), though the relative trend (lower VEC → higher
  Pugh) holds within the data.

**Findings:** ν (r≈0.90), A^U (r≈0.85) and Cauchy pressure (r≈0.66–0.72) all correlate
positively with B/G — they are shear-dominated and largely *redundant* with the Pugh ratio
(and inherit the same soft-C44 Nb inflation). VEC (r≈−0.6) is the one *independent*
(composition-only) axis and collapses both systems onto one VEC–Pugh trend. The ductile
(high-B/G) alloys are the most anisotropic, a ductility-vs-isotropy tension relevant to AM
residual stress.

## Solidification freezing range — methods (open-source pycalphad; second cracking axis)
Motivation: the Pugh ratio captures *solid-state* ductility, but AM hot cracking has a
distinct *solidification* mechanism; freezing range is the single strongest predictor of
AM crack length in Kou/Clyne-type indices (JOM 2025, 10.1007/s11837-025-07552-3). No
assessed Thermo-Calc/CALPHAD database was available, so:

- **Engine:** pycalphad 0.11.1 (open-source); `scheil` package not installed, so the
  *equilibrium* (lever-rule) freezing range is used, not Scheil.
- **Database:** a minimal self-contained TDB, `refractory_ideal.tdb`, for Mo-Nb-Ta-W.
  LIQUID and BCC_A2 are (Mo,Nb,Ta,W) substitutional solutions with **ideal mixing** (no
  excess/interaction parameters — justified because these are isomorphous, near-ideal BCC
  systems with continuous solubility and no intermetallics). BCC is the reference (G=0); the
  liquid lattice stability is **linearized** from the pure-element melting point and
  enthalpy of fusion: `G(LIQUID,i) − G(BCC,i) = dHfus_i·(1 − T/Tm_i)`, equal at Tm_i.
  dHfus/Tm used: Mo 37.48 kJ/mol / 2896 K; Nb 30.00 / 2750; Ta 36.57 / 3290; W 52.31 / 3695
  (standard SGTE/CRC values). This is equivalent to an analytic ideal-solution lens; a
  fuller assessed TDB would add real excess enthalpies.
- **Calculation** (`freezing_range.py`): for each composition, `pycalphad.equilibrium` over
  T (4 K steps) between LIQUID+BCC_A2; T_liquidus = lowest fully-liquid T, T_solidus =
  highest fully-solid T; freezing range = T_liquidus − T_solidus. Pure elements → 0.

**Findings:**
- Freezing range is **nearly orthogonal to the Pugh ratio** (Pearson r ≈ −0.20 for Nb-W-Ta,
  −0.12 for Mo-Nb-Ta) — a genuinely independent second design axis, unlike the redundant
  elastic descriptors (r ≈ 0.9).
- **Nb-W-Ta spans 0–104 K** (largest in the Nb-W region, where the Tm gap is ~945 K), vs
  **Mo-Nb-Ta 0–36 K** — so W carries a *double* printability penalty (brittle AND wide
  freezing range).
- In **Mo-Nb-Ta the two printability criteria align**: the Pugh-optimal Nb-Ta edge is also
  the low-freezing-range region, so its ductile alloys are also solidification-benign. In
  **Nb-W-Ta they partly conflict**: reaching high Tm (toward W) enters both lower ductility
  and higher freezing range.

## Scheil-Gulliver Kou hot-cracking index — methods
Upgrade of the equilibrium freezing range to the literature-standard AM hot-cracking
criterion, on the same minimal ideal TDB (`refractory_ideal.tdb`).

- **Engine:** `scheil` 0.3.0 (open-source, pycalphad ecosystem) —
  `simulate_scheil_solidification`, step 4 K, on the LIQUID+BCC_A2 model. Scheil assumes
  complete liquid mixing but no solid back-diffusion (the AM-relevant limit), so the last
  liquid enriches toward the lowest-Tm component (Nb here) and solidification extends well
  below the equilibrium solidus.
- **Scheil freezing range** = T_liquidus − T(f_s = 0.99). Wider than the equilibrium range
  (Nb-W-Ta 0–394 K vs 0–104 K; Mo-Nb-Ta 0–115 K vs 0–36 K).
- **Kou index** (Kou, Acta Mater. 88, 366 (2015)): terminal steepness |dT/d(f_s^1/2)| of
  the Scheil path, the standard solidification-cracking susceptibility criterion. Computed
  as the secant of T vs f_s^1/2 over the terminal window f_s^1/2 ∈ [0.90, 0.99] (short of
  the f_s = 1 singularity, which makes a naive np.gradient diverge). Code `scheil_kou.py`,
  results cached in `scheil_kou_cache.json`.

**Findings:**
- Kou index is nearly orthogonal to the Pugh ratio (r ≈ −0.37 Nb-W-Ta, −0.22 Mo-Nb-Ta) —
  a genuinely distinct printability axis, confirming the equilibrium-range result.
- **Nb-W-Ta max Kou ≈ 5060 K is ~3.5× Mo-Nb-Ta's ≈ 1440 K**: W's high melting point makes
  a steep terminal transient (severe hot cracking), worst along the Nb-W edge/interior.
  Mo-Nb-Ta is uniformly far milder.
- In both systems the Pugh-optimal path skirts the worst hot-cracking region; for Mo-Nb-Ta
  the ductile Nb-Ta edge is *also* low-Kou (mechanisms aligned), whereas Nb-W-Ta pays a Kou
  penalty to reach high Tm toward W.
- Caveat: ideal-solution TDB (no assessed excess terms); an assessed Mo-Nb-Ta-W database
  would sharpen absolute Kou values. Rankings are robust.

## Assessed CALPHAD database (found)
Located two openly-downloadable assessed TDBs covering our systems (via GitHub code search):
- **`refractory_ammap9.tdb`** — the 9-element `CrHfMoNbTaTiVWZr_9element_Feb2023.tdb` from the
  Penn State **Phases Research Lab** (S. Lin), repo `PhasesResearchLab/AMMap`. Covers Mo, Nb,
  Ta, W (both our systems) with SGTE unaries and assessed LIQUID + BCC_A2 excess parameters
  for all six binaries (mostly negative/attractive, e.g. BCC Ta-W L0 = −54661+7.01T, Nb-W L0
  = −34343+6.07T, Mo-Ta L0 = −75129+30T). Header notes "draft version for demonstration
  only"; underlying binary assessments in its LIST_OF_REFERENCES.
- `monbta_xiong.tdb` — assessed Mo-Nb-Ta ternary (Xiong), repo
  `by-student-2017/pycalphad-v.0.10.3-examples`.
- Validated: loads in pycalphad, runs with `scheil` (~2 s/comp).

**Assessed vs ideal (Kou index):** the assessed DB *reduces the ideal model's overestimate
of W-rich hot cracking* — Nb-W 50/50 Kou 5106 (ideal) → 2681 (assessed), because the strongly
negative Nb-W mixing enthalpy lessens solidification segregation; Nb-W-Ta equimolar
3487→2661; Mo-Nb-Ta equimolar 913→1011 (≈unchanged). Nb-W-Ta liquidus 3317→3200 K. The
qualitative ranking (Nb-W-Ta > Mo-Nb-Ta; W raises hot cracking) holds but is less extreme;
the ideal-solution TDB exaggerated W's penalty.

## Follow-up plan (open items, raised 2026-07-21)

### 1. Configurational noise in the composition surrogate (open, highest priority)

**The issue.** The GP treats Pugh as a function of composition, but each evaluation is one
random 64-atom decoration. Different decorations at the same composition give different
elastic tensors, so composition → Pugh is a *distribution*, not a function. The design does
anticipate this: `load_data` averages realizations per composition, and the WhiteKernel
nugget is documented as absorbing "the k/64 quantization + random-realization scatter".

**What the data actually supports (weaker than it looks).** Of 24 Nb-W-Ta compositions only
4 are replicated, and *three of those are pure elements* (64-0-0, 0-64-0, 0-0-64), where a
random solid solution has no configurational freedom at all: every decoration is the same
structure, so their std is 0.000 by construction, not by measurement. Exactly one genuinely
disordered composition is replicated:

| system | replicated disordered comp | n | mean Pugh | std | rel |
|---|---|---|---|---|---|
| Nb-W-Ta  | 22-21-21 (equimolar) | 2 | 3.630 | 0.045 | 1.2% |
| Mo-Nb-Ta | 22-21-21 (equimolar) | 2 | 3.544 | 0.016 | 0.5% |

So the entire empirical handle on configurational scatter is two pairs of numbers, both at
the *equimolar* composition, which is the best-conditioned point in the range.

**`spread` is computed and then discarded.** `load_data` returns it and every caller unpacks
it (`nbwta_analysis`, `nbwta_fig4`, `nbwta_pathfollow`, `nbwta_phaseD`, `monbta_*`), but
nothing consumes it. `fit_gp(X, y)` fits a homoscedastic WhiteKernel and never passes
sklearn's per-point `alpha`. Refitting the published kernel gives noise_level 0.00602, i.e.
sigma 0.078 in normalized y, which is **0.14 Pugh** in physical units: about 3x the one
measured disordered scatter. The nugget is therefore a catch-all for model misfit plus k/64
quantization plus configurational scatter, not a measurement of the last of these.

**Why it matters most at the Nb corner.** Pugh is the ratio B/G, and UMA puts BCC-Nb C44 at
about 8 GPa, so G is small there and B/G is about 10.6. A given absolute uncertainty in G
produces a much larger absolute swing in Pugh where G is small, i.e. the noise is strongly
heteroscedastic and is worst exactly where the headline "ductile Nb-rich" claim sits. A
single homoscedastic nugget cannot represent that, and the one replicate we have sits at
Pugh 3.6, the least informative end.

**Plan.**
1. Replicate 3 to 5 seeds at 2 to 4 compositions spanning the simplex, weighted toward
   Nb-rich (e.g. 56-4-4, 22-21-21, 4-56-4). At about 35 s/eval this is 10 to 20 min of CPU.
   Report std against mean Pugh to test whether the 1.2% figure holds or grows at the
   ductile end. `nbwta_uma.py:175` already has a mean/spread-over-realizations helper.
2. If heteroscedastic, feed the per-composition variance into the GP via sklearn `alpha=`
   (or fit a log-variance GP) in place of the single WhiteKernel. `spread` is already
   plumbed through `load_data`, so the change is local to `fit_gp`.
3. Revisit the robust front: it currently uses mu − 1.645 sigma from the GP posterior only.
   With a configurational (aleatoric) term it should widen, most at the Nb corner.
4. Budget framing: replication spends evaluations outside the "fewer than 50 simulations"
   story. Either report it as a separate noise-characterization cost or fold it in and
   update the counts in the abstract, §3.2 and SI-7.

**Alternative considered.** SQS decorations instead of random solid solutions would *suppress*
the scatter rather than measure it (already flagged in Limitations as the structure-model
caveat). Replication tells you the size of the effect; SQS makes it smaller but leaves it
uncharacterized. Prefer replication first, since it is cheap and tells us whether SQS is
even needed.

### 2. Is Mo dominated? (interpretation confirmed, one caveat)

**Confirmed:** the optimal Mo-Nb-Ta alloys contain no Mo. But the mechanism is specifically
**Ta dominating Mo**, not "Nb and Ta" jointly. Pure-element values (the cleanest data we
have, zero configurational scatter):

| element | Tm (K) | Pugh |
|---|---|---|
| Nb | 2750 | 10.67 |
| Mo | 2896 |  2.03 |
| Ta | 3290 |  3.66 |

Ta beats Mo on *both* objectives, so any Mo can be swapped for Ta to improve both. Note that
**Nb does not dominate Mo** (Nb has the lower melting point); Nb and Mo are mutually
non-dominated as pure elements. The exclusion of Mo is Ta's doing alone.

**Evidence quality is good.** 12 of the 23 sampled compositions contain Mo, spanning Mo =
0.02 to 1.00, so the Mo region was genuinely explored by the initial space-filling design
and not merely skipped by active learning. Pugh falls monotonically with Mo content, and Tm
is exactly linear, so substituting Ta for Mo always raises Tm.

**Caveat, and it links to item 1.** Two Mo-containing compositions do appear in the empirical
non-dominated set, but only by margins at or below the noise floor: Mo 1/64 (Pugh 5.614 vs
5.745 for the Mo-free neighbour, on a 2.3 K Tm difference) and Mo 4/64 (Pugh 3.820 vs 3.812,
a 0.008 margin, against a measured configurational scatter of 0.016 to 0.045). With
replicate-based error bars these would very likely collapse onto the Nb-Ta edge as well.
Strictly, "Mo is dominated" is a surrogate-level empirical finding rather than a proof, since
Pugh over composition is nonlinear; but it is about as well supported as this design allows.

### 3. Figure 4 legend tagging (RESOLVED 2026-07-21)

`nbwta_fig4.py` tagged initial-design vs active-learning points by *reconstructing* the
Phase-B design (LHS + corners/edges, re-snapped through `counts_64`) and mis-tagged one
composition, so the legend read n=15 / n=9 against the authoritative 16 / 8. Replaced with a
read of `nbwta_active_history.json` (round 0 records `ncomp: 16`), which is valid because
`load_data` preserves cache insertion order and each round appended exactly one new
composition; added an assert that `n_init + rounds == len(X)`, and made the panel (b) title
count dynamic.

Regeneration was briefly blocked: `_pounce.abi3.so` was dated Jul 7 and lacked `print_banner`,
which `python/pounce/__init__.py` now imports (the stale-binary mode noted in §3.1). Fixed by
rebuilding with `make python-ext` (`maturin develop --release`). `nbwta_fig4.py` now prints
`initial=16 active-learning=8`, the assert passes, and the legend reads n=16 / n=8. **The
manuscript PDF still needs rebuilding to pick up the corrected figure.**

**Still to do:** `monbta_analysis.py:32` uses the *same* reconstruction approach and currently
prints n=15 / n=8, which happens to match the history (15 initial + 8 rounds = 23). It is
correct today but by the same fragile route, so it should get the same history-based
treatment.

### 4. Density as a third objective (done 2026-07-21)

Motivated by the sponsor's interest in Mo-rich alloys. Ta dominates Mo only on the
(Tm, Pugh) plane; Ta is also ~60% denser, so the dominance is an artefact of the objective
set rather than of the chemistry. Added `elements.py` (shared Tm / BCC lattice seed / group
table plus density helpers) and `density_view.py` (`figures/density_view.png`).

Result on the existing caches, no new alloy simulations: Mo-bearing non-dominated
compositions go from 2 of 13 to **12 of 23, including pure Mo**. Nb-W-Ta gains five,
all Nb-rich or W-lean.

**Read the counts with care.** A Pareto set grows quickly with objective count, so with ~23
sampled points, going from 2 to 3 objectives makes almost everything non-dominated. The
result that matters is not the total but *which* compositions enter, and that they enter for
a physical reason (Mo on density). This caveat is recorded in the script docstring too.

Densities come from the relaxed UMA cells of the pure elements, mixed Vegard-style, because
the alloy caches predate volume being recorded. A literature fallback keeps the analysis
runnable without the UMA cache; the two agree within 1-4% for the stable BCC metals
(Nb 8.43 vs 8.57, Ta 16.45 vs 16.65, Mo 10.08 vs 10.28, W 18.95 vs 19.25), and the
conclusions are identical either way. **New alloy evaluations should record cell volume** so
alloy density stops being a Vegard estimate.

### 5. Pure-element screen: V, Cr, Ti, Zr, Hf (done 2026-07-21)

`pure_elements.py` runs the identical alloy protocol (64-atom BCC cell, relax, full 6x6
clamped-ion tensor, VRH, Born stability) on nine elements, plus the relaxed volume. Uses its
own cache, so the 48-evaluation alloy budget is untouched. Figure: `element_map.png`.

| el | grp | Tm(K) | rho | C11 | C12 | C44 | C' | B | G | Pugh | stable |
|----|-----|-------|------|-------|-------|-------|-------|-------|-------|-------|--------|
| Nb | 5 | 2750 | 8.43 | 206.6 | 136.2 | 7.8 | 35.2 | 159.7 | 15.0 | 10.65 | yes |
| Ta | 5 | 3290 | 16.45 | 236.9 | 165.0 | 65.9 | 36.0 | 189.0 | 51.7 | 3.66 | yes |
| Mo | 6 | 2896 | 10.08 | 486.0 | 150.5 | 108.7 | 167.7 | 262.4 | 129.4 | 2.03 | yes |
| W | 6 | 3695 | 18.95 | 520.0 | 196.2 | 143.9 | 161.9 | 304.1 | 150.8 | 2.02 | yes |
| V | 5 | 2183 | 6.31 | 260.0 | 147.1 | 1.8 | 56.4 | 184.8 | 13.3 | 13.90 | yes |
| Cr | 6 | 2180 | 7.46 | 521.4 | 110.3 | 108.1 | 205.5 | 247.4 | 140.2 | 1.76 | yes |
| Ti | 4 | 1941 | 4.61 | 109.6 | 112.3 | 35.5 | -1.4 | 111.4 | 8.6 | - | NO |
| Zr | 4 | 2128 | 6.65 | 69.7 | 91.0 | 25.4 | -10.7 | 83.9 | -30.7 | - | NO |
| Hf | 4 | 2506 | 13.29 | 64.5 | 110.0 | 56.0 | -22.7 | 94.8 | -60.4 | - | NO |

**Pipeline revalidated.** W reproduces the manuscript exactly (520.0/196.2/143.9, Pugh 2.02
vs the recorded 520/196/144, Pugh 2.0), so the pounce rebuild perturbed nothing.

**Group 4 is out.** Ti, Zr and Hf have C' < 0: BCC is dynamically unstable for them at 0 K,
as expected, and Zr and Hf give negative G and meaningless negative Pugh. They remain valid
alloying additions in solution but cannot serve as BCC endpoints in this framework.

**Cr is out on the merits:** Pugh 1.76, essentially on the 1.75 ductile/brittle line, at
Tm 2180 K. Brittle *and* low-melting.

**V: the shear error is not an Nb problem, it is a group-5 problem.** V returns
C44 = 1.8 GPa, driving G to 13.3 and Pugh to 13.90, the highest in the set. That is not
credible for a refractory metal (it implies near-instability to shear) and is the identical
signature to Nb (C44 7.8, G 15.0, Pugh 10.65) documented in SI-2. Across group 5 the values
run V 1.8, Nb 7.8, Ta 65.9: a systematic underestimate that worsens up the column.
**Action: restate SI-2 as a group-5 caveat rather than an Nb-specific one**, since it
undermines the credibility of the entire ductile end of both fronts, not just the Nb corner.

**Where V is genuinely interesting is density:** 6.31 g/cm3, the lightest Born-stable option
(Mo 10.08, Ta 16.45, W 18.95), and it lowers VEC like Nb and Ta. So on (Tm, Pugh, density) V
is the strongest candidate on weight, but its ductility number is currently unusable. **Any
Mo-V recommendation must wait on DFT validation of V C44.**

### 7. uma-s-1p2: the group-5 error is largely a checkpoint artefact (done 2026-07-21)

Diagnosis in full is now SI-9 of the manuscript. Summary of what changed and what did not.

**The 1p1 calculation was sound.** Five checks, Mo as control throughout: tensors cleanly
cubic (0.00 spreads, no normal-shear coupling); 2-atom and 64-atom cells agree to 1%; C44
varies only 1.57-2.60 over delta 0.002-0.02 and extrapolates *down*; energy-vs-strain agrees
with stress-vs-strain to 0.8% for Mo, exonerating the stress implementation; and at the
*experimental* lattice constant the model still gives V C44 = 3.92 vs 42.6. Not a bug.

**Physical cause.** Group-5 C44 is a genuine soft mode (pressure-induced BCC->rhombohedral
distortion driven by intra-band Fermi-surface nesting, Antonangeli 2016). Our volume scan
reproduces the trend but puts the instability at ambient volume instead of 63-69 GPa. Near-
zero curvature is intrinsically hard for an MLIP, and the driver is an electronic-structure
effect a local-environment model never sees. Explains the quartic E(gamma) and the
delta-sensitivity of C44 where C' is stable.

**1p2 fixes Nb, not V** (64-atom cells): Nb C44 7.9 -> 21.2 (expt 28.7), Pugh 10.6 -> 5.25
(expt 4.48). V 1.8 -> 7.0 but **not converged**: the cell series runs 31.57 (2 atoms), 21.39
(16), 7.74 (54), 7.04 (64), 5.54 (128), still drifting 21% at the largest cell, so V is
bounded above by ~5.5 vs 42.6 expt. Mo converged throughout; Nb converged to 0.7% across the
three largest cells, and the study's 4x4x2 geometry sits on the converged value.

**Cell-size dependence is new in 1p2** (1p1 had none) and tracks *total system size*, not the
shortest axis: isotropic 3x3x3 (min axis 9-10 A) and anisotropic 4x4x2 (min axis 6.0-6.6 A)
agree closely. Any future 1p2 work needs a convergence test.

**Consequences for the results.** Nb-W-Ta front re-mapped on 1p2 (all 28 configs replayed,
same compositions and seeds, cached to `*_1p2.json`; 1p1 caches untouched): front runs
5.20 -> 1.81 in Pugh rather than 10.20 -> 2.01, correction -5.00 at the Nb corner and -0.20
at W. **The design rule is unchanged**: path still Nb-rich -> Ta-rich -> W, peak Ta 0.78 at
3378 K (was 0.84 at 3254 K), the two paths agreeing to two decimals above 3500 K.
Mo-Nb-Ta re-mapped likewise: **Mo = 0.000 at every front point under both checkpoints**, and
under 1p2 Ta (3290 K, Pugh 3.05) still dominates Mo (2896 K, Pugh 1.98). Item 2's caveat is
resolved: the two marginally-non-dominated Mo compositions no longer appear.

**Still to do:** the main text, abstract and SI-2 still quote 1p1 numbers (Pugh 10.2 at the
Nb corner, LOO R2 = 0.952, "UMA over-predicts Nb ductility ~10 vs ~4-5"). SI-9 documents the
correction but the body has not been restated. Also: `element_map.png` and `density_view.png`
were built from 1p1 pure elements and should be regenerated from
`pure_elements_1p2_cache.json`.

**GP fit note.** Both checkpoints' Mo-Nb-Ta GP fits emit sklearn ConvergenceWarnings because
`noise_level` pins to its 1e-4 lower bound: the data are smooth enough that the GP wants zero
nugget. Not new in 1p2 (1p1 gives 2 warnings, 1p2 gives 1) and not a problem for the fit
(LOO R2 = 0.996 and 0.988 respectively), but it confirms the WhiteKernel is *not* measuring
configurational scatter, which is item 1.

### 6. Structural note: why low-Tm additions cannot rescue Mo

Tm is an exact rule of mixtures and the Nb-Ta front is *highest* at low Tm (Nb corner) and
lowest at high Tm (Ta). So alloying Mo with anything melting below Mo's 2896 K drags the
composition leftward into the region where the bar is hardest to clear. Interpolating the
cache, at Mo's own melting point the Nb-Ta front sits at Pugh ~6.26 against pure Mo's 2.03.

Of the plausible additions only W (3695), Ta (3290), Re (3459) and Os (3306) melt above Mo.
W is more brittle than Mo, Ta is the element already dominating it, Os is impractical. That
leaves **Re**, the one element with a documented ductilizing effect on Mo. Two caveats: Re is
not in the AMMap TDB, so the Kou axis would need a new database; and the rhenium effect is
dislocation-mediated (solid-solution softening, screw-core structure, twinning), so an
*elastic* B/G screen may not capture it at all.

Note also that the ~6.26 bar sits in the steep Nb-rich part of the front, which is exactly
where the group-5 C44 error lives, so the barrier Mo must clear is itself overstated. Fix
item 5 before concluding Mo is hopeless.

### 7. (2026-09-04) uma-s-1p2 made the sole model; this folder created; V dropped

Resolved the "still to do" at the end of item 5: the checkpoint-dependence narrative (former
SI-2/SI-9) was distracting for a methods paper, and since `uma-s-1p2` corrects most of the
group-5 shear error, the decision was made to run the **entire** study natively on
`uma-s-1p2` rather than carry both checkpoints. Concretely:

- Created `pareto_nlp_final/` (this folder): a standalone snapshot with no import dependency
  on `pareto_nlp/`, containing only the scripts that produce something in the manuscript.
  `concept_pareto.py`, `freezing_range.py`, `rerun_1p2.py`, `robustness.py`,
  `cellsize_check.py`, and the narrative-only notebooks were dropped as exploratory/superseded.
- Re-ran `nbwta_phaseB.py` + `nbwta_phaseD.py` and `monbta_run.py` **from scratch** with
  `nbwta_uma.MODEL = "uma-s-1p2"` hardcoded (no monkeypatch) — a live, self-consistent
  active-learning loop under 1p2, not a replay of the 1p1-chosen compositions used in item 5.
  Result: Nb-W-Ta 27 evals/23 comps, front Pugh 5.20->1.82, LOO R2=1.00 (up from 1p1's 0.952);
  Mo-Nb-Ta 27 evals/23 comps, front Pugh 5.23->3.06, LOO R2=0.994. Both close to, but not
  identical to, item 5's replay-based 1p2 numbers (5.20->1.81), as expected since the active
  learning now *chooses* points under the 1p2 surrogate rather than replaying 1p1's choices.
- Added `elastic_validation.py`: calculated vs. experimental B, G, Pugh for W, Mo, Ta, Nb
  (Bolef & Chandrasekaran 1961 for Nb/Ta, Featherston & Neighbours 1963 for Mo/W — the latter
  newly cited; W's C11/C12/C44 were previously quoted inline uncited). Replaces the old
  SI-2/SI-9 diagnostic deep-dive with a single validation figure plus one calibration
  sentence (largest residual at Nb: Pugh 5.25 calc vs 4.57 expt).
- Added `stiffness_view.py` (mirrors `density_view.py`, G instead of density) to actually
  verify the manuscript's "(Tm, B/G, G) restores Mo to the front" claim, which had no
  generating script anywhere in `pareto_nlp/`. Confirmed: 9 Mo-bearing compositions (was
  quoted as "eight" without a source) join the non-dominated set, including pure Mo.
- **Vanadium is out entirely** — it's not part of either alloy system, so it no longer
  appears in the elemental screen (`pure_elements.py`'s `CANDIDATES`), Table 1, or any figure.
  Section 3.5's palette-extension screen is now four candidates (Cr, Ti, Zr, Hf), not five.
- Manuscript (`pareto_nlp/manuscript/manuscript.tex`) rewritten in place: removed SI-2 (old),
  SI-9 (old), the "Are the conclusions robust to the potential?" Discussion paragraph, and
  `robustness.png`; updated every number in Sections 3.2-3.4, the Abstract, and Conclusions to
  the fresh 1p2-native results above.
