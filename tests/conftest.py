"""Synthetic fixtures, so tests need no downloaded data."""

import numpy as np
import pandas as pd
import pytest

from brainfig import colors as C
from brainfig.atlases import Atlas


def synthetic_atlas(n=100, seed=0):
    """``n`` regions spread through a brain-shaped ellipsoid, Yeo-7 groups."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        p = rng.uniform(-1, 1, 3)
        if (p**2).sum() <= 1:
            pts.append(p)
    xyz = np.array(pts) * [60, 80, 50] + [0, -18, 15]
    groups = list(C.YEO7_MUTED)
    labels = pd.DataFrame(
        {
            "name": [f"region_{i}" for i in range(n)],
            "hemi": np.where(xyz[:, 0] < 0, "L", "R"),
            "network": [groups[i % len(groups)] for i in range(n)],
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
        }
    )
    return Atlas("synthetic", labels, dict(C.YEO7_MUTED), dict(C.YEO7_NAMES))


def synthetic_result(n=100, k=30, signed=True, seed=1):
    """A sparse 'analysis result': ``k`` positive (and ``k`` negative) edges."""
    rng = np.random.default_rng(seed)
    rows, cols = np.triu_indices(n, 1)
    pick = rng.choice(len(rows), size=2 * k, replace=False)
    w = np.concatenate([rng.uniform(0.3, 0.9, k), rng.uniform(-0.4, -0.1, k)])
    if not signed:
        w = np.abs(w)
    m = np.zeros((n, n))
    m[rows[pick], cols[pick]] = w
    return m + m.T


@pytest.fixture
def atlas():
    return synthetic_atlas()


@pytest.fixture
def signed_result():
    return synthetic_result()


@pytest.fixture
def positive_result():
    return synthetic_result(signed=False)
