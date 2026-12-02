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


def synthetic_cortex(atlas, n_lat=36, n_lon=72):
    """Two ellipsoid 'hemispheres' with region labels from the nearest
    centroid, a wavy sulcal depth and a medial-wall cap."""
    from brainfig.plots.surface import Cortex
    from brainfig.surfaces import Mesh

    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat)
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    unit = np.column_stack([np.cos(la).ravel() * np.cos(lo).ravel(),
                            np.cos(la).ravel() * np.sin(lo).ravel(),
                            np.sin(la).ravel()])
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            c, d = a + n_lon, b + n_lon
            faces += [[a, b, d], [a, d, c]]
    faces = np.array(faces)
    meshes, sulc, wall, labels = {}, {}, {}, {}
    for h, sign in (("L", -1), ("R", 1)):
        v = unit * [30, 80, 50] + [sign * 32, -18, 15]
        f = faces.copy()
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        outward = (n * (v[f].mean(1) - v.mean(0))).sum(1) > 0
        f[~outward] = f[~outward][:, ::-1]
        meshes[h] = Mesh(v, f)
        sulc[h] = 4 * np.sin(unit[:, 1] * 9) * np.cos(unit[:, 2] * 7)
        wall[h] = (sign * unit[:, 0] < -0.75) & (np.abs(unit[:, 2]) < 0.4)
        idx = np.flatnonzero(atlas.hemi == h)
        d = ((v[:, None, :] - atlas.xyz[idx][None]) ** 2).sum(-1)
        lab = idx[np.argmin(d, axis=1)] + 1
        lab[wall[h]] = 0
        labels[h] = lab
    return Cortex(meshes, sulc, wall), labels


@pytest.fixture
def cortex_and_labels(atlas):
    return synthetic_cortex(atlas)


def synthetic_template():
    """A 2 mm ellipsoid 'brain' with a T1-like gradient, MNI-like affine."""
    import nibabel as nib
    from brainfig.volumes import Template

    shape = (80, 100, 80)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-80, -118, -64]
    ijk = np.indices(shape).reshape(3, -1).T
    xyz = ijk * 2 + affine[:3, 3]
    r = ((xyz[:, 0] / 68) ** 2 + ((xyz[:, 1] + 18) / 86) ** 2 + ((xyz[:, 2] - 8) / 62) ** 2).reshape(shape)
    brain = (r <= 1).astype(np.float32)
    t1 = (np.where(r <= 1, 6000 + 3000 * np.cos(np.sqrt(r) * 9), 0)).astype(np.float32)
    return Template(nib.Nifti1Image(t1, affine), nib.Nifti1Image(brain, affine)), affine


def synthetic_stat(affine, shape=(80, 100, 80)):
    """Two blobs: z = +6 left frontal, z = -5 right parietal."""
    import nibabel as nib

    ijk = np.indices(shape).reshape(3, -1).T
    xyz = (ijk * 2 + affine[:3, 3]).reshape(shape + (3,))

    def blob(c, s):
        return np.exp(-(((xyz - c) ** 2).sum(-1)) / (2 * s**2))

    z = 6 * blob([-35, 30, 25], 10) - 5 * blob([35, -50, 40], 9)
    return nib.Nifti1Image(z.astype(np.float32), affine)


@pytest.fixture
def template_and_stat():
    template, affine = synthetic_template()
    return template, synthetic_stat(affine)


def pytest_collection_modifyitems(config, items):
    """Reference images depend on the FreeType build behind matplotlib (pip wheels
    bundle 2.6, conda uses the system's), so pixel comparisons only run where the
    baselines were made. Set BRAINFIG_SKIP_IMAGE_COMPARE=1 elsewhere (e.g. CI)."""
    import os

    if os.environ.get("BRAINFIG_SKIP_IMAGE_COMPARE") == "1":
        skip = pytest.mark.skip(reason="reference images are compared on the development machine only")
        for item in items:
            if "appearance_matches_baseline" in item.name:
                item.add_marker(skip)
