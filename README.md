# Pareto-map: constraint-based Pareto-front mapping of expensive simulations

Mapping the Pareto front of an expensive multi-objective problem by **solving for** each
front point on a differentiable surrogate, rather than **sampling** it with Bayesian
optimization. Once a cheap differentiable surrogate exists, each front point is the
solution of a small constrained nonlinear program (NLP); we solve these with the
interior-point solver **pounce**, couple any ML surrogate through **JAX autodiff**, use
predictive uncertainty for robust fronts and active learning, and trace the front by
ε-constraint, Normal Boundary Intersection (even spacing), or KKT/parametric continuation.

The method is validated on an analytic (synthetic yield-vs-selectivity) problem and applied,
as two case studies, to the **Pugh-ratio (ductility) vs melting-temperature** Pareto front of
BCC refractory alloys — **W–Ta–Nb** and **W–Ta–Mo** (the latter with density added as a
design constraint) — computed with the **UMA** machine-learning interatomic potential.
Alloy structures are special quasi-random structures (SQS), generated with `icet` at a fixed
random seed.

> **Deliverable:** `pareto_nlp/manuscript/manuscript.pdf`, with Supporting Information at
> `pareto_nlp/manuscript/si.pdf`.

---

## Repository layout

```
pareto-map/
├── README.md          ← this file
├── .gitignore
└── pareto_nlp/        ← all code, figures, data, and the manuscript
    ├── README.md       ← pipeline details, what each script does, how to rerun it
    ├── data/           ← cached UMA evaluations, fronts, active-learning history
    ├── figures/        ← every figure used in the manuscript/SI
    ├── runs/           ← solver scratch files (pounce .nl/.sol/.json)
    └── manuscript/     ← manuscript.tex, si.tex, references.bib, and the built PDFs
```

See `pareto_nlp/README.md` for the full pipeline description, dependencies, how to rerun
each stage, and the current headline results.
