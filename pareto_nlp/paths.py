"""Canonical locations for the project's inputs, caches, and figures.

Scripts write figures to figures/ and read/write data (caches, fronts, TDB
databases) from data/. Solver scratch files stay under runs/.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FIGS = os.path.join(HERE, "figures")
RUNS = os.path.join(HERE, "runs")

for _d in (DATA, FIGS, RUNS):
    os.makedirs(_d, exist_ok=True)
