"""Elemental data for the BCC refractory design space, plus density helpers.

Melting points are the standard values already used in the Nb-W-Ta and Mo-Nb-Ta
studies (rule of mixtures). `a_bcc` is only a relaxation seed; the cell is relaxed
per composition, so a few percent error costs a couple of FIRE steps.

Group number is the Guo-Liu VEC convention used in the tier-1 descriptor audit:
group 4 (Ti, Zr, Hf), 5 (V, Nb, Ta), 6 (Cr, Mo, W).

Densities for the W-Ta-Mo density-constrained front (wtamo_density_capped_front.py)
are literature values (RHO_LIT below), not UMA-relaxed cells, so the reported
density objective is directly citable and verifiable rather than tied to this
study's own potential. pure_elements.py's UMA-relaxed cells remain the source
for the elastic-constant validation (Fig. 2 / elastic_validation.py) and are
still the general-purpose fallback path here when literature data is unavailable
for an element.
"""
import numpy as np

# symbol -> (melting point K, BCC lattice seed A, group number)
DATA = {
    "Ti": (1941.0, 3.28, 4),
    "Zr": (2128.0, 3.57, 4),
    "Hf": (2506.0, 3.50, 4),
    "V":  (2183.0, 3.03, 5),
    "Nb": (2750.0, 3.30, 5),
    "Ta": (3290.0, 3.31, 5),
    "Cr": (2180.0, 2.88, 6),
    "Mo": (2896.0, 3.15, 6),
    "W":  (3695.0, 3.16, 6),
}

TM = {k: v[0] for k, v in DATA.items()}
A_BCC = {k: v[1] for k, v in DATA.items()}
GROUP = {k: v[2] for k, v in DATA.items()}

AMU_PER_A3_TO_G_CM3 = 1.66053906660

# Standard atomic mass (g/mol) and room-temperature density (g/cm3) of the
# stable phase; note these are the *stable* phases, so for Ti, Zr and Hf they
# are HCP rather than the BCC cells UMA would relax. W, Ta, Mo densities are
# Arblaster, J.W. (2018), "Selected Values of the Crystallographic Properties
# of Elements", ASM International -- the same reference cited in the manuscript
# for these three; the rest are unchanged literature placeholders.
MASS = {"Ti": 47.867, "Zr": 91.224, "Hf": 178.49,
        "V": 50.942, "Nb": 92.906, "Ta": 180.948,
        "Cr": 51.996, "Mo": 95.95, "W": 183.84}
RHO_LIT = {"Ti": 4.506, "Zr": 6.52, "Hf": 13.31,
           "V": 6.11, "Nb": 8.57, "Ta": 16.678,
           "Cr": 7.19, "Mo": 10.223, "W": 19.254}


def fallback_volumes():
    """(atomic_volume A^3/atom, mass amu) per element from the literature table."""
    vol = {k: MASS[k] / RHO_LIT[k] * AMU_PER_A3_TO_G_CM3 for k in MASS}
    return vol, dict(MASS)


def melting_temp(fracs, elements):
    """Linear rule of mixtures (K)."""
    return float(sum(f * TM[e] for f, e in zip(fracs, elements)))


def vec(fracs, elements):
    """Valence electron concentration, Guo-Liu group-number convention."""
    return float(sum(f * GROUP[e] for f, e in zip(fracs, elements)))


def density_from_cell(atoms):
    """True density (g/cm3) of a relaxed ASE cell."""
    return float(atoms.get_masses().sum() / atoms.get_volume() * AMU_PER_A3_TO_G_CM3)


def density_vegard(fracs, elements, atomic_volume, masses):
    """Vegard-style alloy density (g/cm3) from per-element atomic volumes (A^3/atom).

    Used for the alloy records already in the caches, which predate volume being
    recorded. Total mass over total volume, both mixed linearly in composition.
    """
    m = sum(f * masses[e] for f, e in zip(fracs, elements))
    v = sum(f * atomic_volume[e] for f, e in zip(fracs, elements))
    return float(m / v * AMU_PER_A3_TO_G_CM3)
