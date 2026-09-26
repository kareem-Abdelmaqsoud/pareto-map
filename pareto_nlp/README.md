# pareto_nlp

Code that produces every figure, table, and number in `pareto_nlp/manuscript/manuscript.tex`
and its Supporting Information (`si.tex`). Every script reads/writes only within this folder
(`data/`, `figures/`, `runs/` via `paths.py`).

## Pipeline

- Alloy structures are generated as **special quasi-random structures (SQS)** via `icet`, at
  a fixed random seed per composition (`nbwta_uma.py`'s `sqs_build`, reused by `alloy_uma.py`),
  evaluated with the UMA machine-learning interatomic potential (`uma-s-1p2`).
- Two alloy case studies share the identical evaluator/surrogate/front-mapping pipeline:
  - **W-Ta-Nb** — `nbwta_uma.py`, `nbwta_phaseB.py`/`nbwta_phaseD.py` (initial design +
    active learning), `nbwta_analysis.py`, `nbwta_fig4.py`.
  - **W-Ta-Mo**, with density added as a hard constraint — `alloy_uma.py`, `wtamo_run.py`,
    `wtamo_analysis.py`, `wtamo_density_capped_front.py`.
  - `pure_elements.py` independently screens the pure elements (no decoration/SQS needed
    there) and backs `elastic_validation.py`'s experiment comparison.
- The analytic (synthetic yield-vs-selectivity) validation problem lives in `surrogate.py`,
  `gpr_pounce_front.py`, `gpr_nbi_kkt.py`; `active_learning_loop.py` (with `uq_surrogate.py`'s
  KfoldNN ensembles and pycse's `ActiveSurrogate` acquisition) runs the front-focused
  active-learning loop that backs the manuscript's front-to-truth-gap claim (Fig. 1b /
  Section 3.1) — recovered from `active_learning_loop.ipynb`, which predates this snapshot.
- No vanadium: V is not part of either alloy system and is omitted from the elemental screen
  (`pure_elements.py`'s `CANDIDATES`) and every figure.
- **Dropped** (superseded, exploratory, or unreferenced by the manuscript/SI): the random-
  decoration structure model (replaced by SQS) and its `config_noise.py`/
  `config_noise_analysis.py` scatter study; the 4 seed-reshuffle "noise anchor" evaluations
  per system (3 of 4 were no-ops on pure elements); the orphaned W-Mo-Nb pipeline
  (`wmonb_run.py`, `wmonb_analysis.py`); the Kou-hot-cracking-index scripts (`scheil_kou.py`,
  `printability_front.py`, `kou_compare.py`); and figures/scripts with no manuscript or SI
  reference (`element_map.py`, `tier1_audit.py`, `density_ternary_wtamo.py`,
  `wtamo_ternary_k2.py`, `wtamo_k2_viz.py`, `wtamo_objective_space_3d.py`,
  `nbwta_pathfollow.py`, and `nbwta_analysis.py`'s unused front/ternary panels).

## Running

Two separate environments are needed:

```bash
# 1. UMA elastic evaluations (nbwta_phaseB/D.py, wtamo_run.py, pure_elements.py) --
#    needs fairchem/ASE/torch/pounce-solver/jax/icet (structures are generated as
#    SQS via icet, fixed seed) + a HuggingFace token with access to facebook/UMA.
python -m venv uma-env && source uma-env/bin/activate
pip install fairchem-core ase torch pounce-solver jax scipy scikit-learn matplotlib icet
# torch>=2.6 needs this one-line fix before importing fairchem (e3nn's constants.pt trips
# torch.load's stricter default weights_only=True):
python -c "import torch; torch.serialization.add_safe_globals([slice])"
# (already applied inside nbwta_uma.py, so scripts that import it need no extra step)

python nbwta_phaseB.py      # W-Ta-Nb initial design (16 evals, a few minutes on GPU)
python nbwta_phaseD.py      # W-Ta-Nb active learning (8 rounds)
python wtamo_run.py         # W-Ta-Mo initial design + active learning
python pure_elements.py     # pure-element screen (8 elements)

# 2. Post-hoc analysis + figures -- needs numpy/scipy/sklearn/jax/pounce-solver/matplotlib/
#    pyomo/pycse (no UMA/fairchem; the alloy scripts read cached JSON only)
pip install pyomo pycse
python nbwta_analysis.py wtamo_analysis.py nbwta_fig4.py \
       elastic_validation.py wtamo_density_capped_front.py \
       active_learning_loop.py
```

`UMA_DEVICE=cuda` (default in the phase/run scripts here) picks a GPU if present, falling
back through `cpu`. `active_learning_loop.py`'s exact printed numbers are seeded but not
bit-reproducible across `pycse`/`flax`/`jax` versions (its `KfoldNN` ensemble training is
version-sensitive); the shape of the result (front-to-truth gap shrinking several-fold as
experiments grow from 12 to 30) is what's robust.

## Headline results (uma-s-1p2, SQS structures)

- **W-Ta-Nb**: 24 evaluations (16 initial + 8 active-learning), 24 distinct compositions.
  Front runs Pugh $5.2\to1.8$ over $T_m=2755\to3690$ K. Leave-one-out $R^2=0.995$.
- **W-Ta-Mo**: 24 evaluations, 24 distinct compositions. Front runs Pugh $3.10\to1.82$ over
  $T_m=3239\to3688$ K. LOO $R^2=0.999$. Mo is nearly excluded on $(T_m,\ \mathrm{Pugh})$ —
  present only up to 13% at the low-$T_m$ end of the front, rejoining the W-Ta edge by
  $T_m=3345$ K. A density cap brings Mo back: $73$–$76$% Mo at $\rho\le12$ g/cm$^3$.
- **Elastic-constant validation**: all four alloy-forming elements (W, Mo, Ta, Nb) agree with
  experimental $B$, $G$, Pugh to within typical MLIP accuracy; largest residual at Nb
  (Pugh $5.25$ calculated vs. $4.57$ experimental).
