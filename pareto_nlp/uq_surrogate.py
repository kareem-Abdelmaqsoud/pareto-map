"""Shared UQ surrogate helpers: pycse KfoldNN ensembles -> pure-JAX mu/sigma.

Used by active_learning_loop.py.
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from pycse.sklearn.kfoldnn import KfoldNN
from surrogate import Y_true, S_true          # ground-truth toy reaction

BOUNDS = [(0.0, 1.0), (0.0, 1.0)]

def fit_uq(X, yS, yY, xtrain=0.15, seed=3, maxiter=1200):
    """Fit one KfoldNN per objective (JAX/Flax k-fold ensembles)."""
    def fit(y):
        m = KfoldNN(layers=(2, 32, 30), xtrain=xtrain, seed=seed)
        m.fit(X, y, maxiter=maxiter)
        return m
    return fit(yS), fit(yY)

def jaxify(model):
    """Return pure-JAX (mean, std) callables from a fitted KfoldNN (float64)."""
    pars = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), model.optpars_)
    apply = model.nn_.apply
    def mean(x): return apply(pars, x.reshape(1, -1))[0].mean()
    def std(x):  P = apply(pars, x.reshape(1, -1))[0]; return jnp.sqrt(P.var() + 1e-9)
    return mean, std

def sample_experiments(X, rng, noise=0.04):
    """Simulate running experiments at rows of X (ground truth + noise)."""
    return S_true(X) + rng.normal(0, noise, len(X)), Y_true(X) + rng.normal(0, noise, len(X))
