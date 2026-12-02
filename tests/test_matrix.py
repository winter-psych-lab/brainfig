import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.testing.compare import compare_images

import brainfig
from brainfig.plots import matrix as mx

BASELINE = Path(__file__).parent / "baseline"
UPDATE = os.environ.get("BRAINFIG_UPDATE_BASELINE") == "1"


def teardown_function():
    plt.close("all")


def dense(n=100, seed=2):
    rng = np.random.default_rng(seed)
    m = rng.uniform(-0.2, 0.8, (n, n))
    m = (m + m.T) / 2
    np.fill_diagonal(m, 0)
    return m


# ------------------------------------------------------------ ordering


def test_regions_grouped_by_network_left_then_right(atlas):
    idx, blocks = mx.region_order(atlas)
    assert sorted(idx) == list(range(atlas.n_regions))
    assert [g for g, _, _ in blocks] == [g for g in atlas.group_colors if g in set(atlas.networks)]
    for g, a, b in blocks:
        assert (atlas.networks[idx[a:b]] == g).all()
        hemi = atlas.hemi[idx[a:b]]
        assert list(hemi) == sorted(hemi)  # all L before R


# ------------------------------------------------------------ counts


def test_counts_cover_every_edge_once(atlas, signed_result):
    groups, P, N = mx.network_counts(signed_result, atlas)
    assert P.sum() == 30 and N.sum() == 30
    assert np.allclose(np.triu(P, 1), 0) and np.allclose(np.triu(N, 1), 0)  # lower triangle only


def test_share_divides_by_possible_pairs(atlas):
    m = np.zeros((100, 100))
    i, j = np.flatnonzero(atlas.networks == "Vis")[:2]
    m[i, j] = m[j, i] = 0.5
    groups, P, _ = mx.network_counts(m, atlas, normalise="share")
    k = groups.index("Vis")
    n = (atlas.networks == "Vis").sum()
    assert P[k, k] == pytest.approx(100 / (n * (n - 1) / 2))


# ------------------------------------------------------------ defaults


def test_sparse_results_default_to_network_level(atlas, signed_result):
    _, axes = brainfig.matrix(signed_result, atlas)
    assert isinstance(axes, list) and len(axes) == 2  # positive and negative triangles


def test_dense_matrices_default_to_region_level(atlas):
    _, ax = brainfig.matrix(dense(), atlas)
    assert ax.get_xlim() == (0, 100)


# ------------------------------------------------------------ appearance


@pytest.mark.parametrize(
    "name, data, kw",
    [
        ("network_pair", "signed", {}),
        ("network_difference", "signed", {"reduce": "difference", "level": "network"}),
        ("region_dense", "dense", {}),
    ],
)
def test_appearance_matches_baseline(name, data, kw, atlas, signed_result, tmp_path):
    """The frozen round-2 design. Regenerate with BRAINFIG_UPDATE_BASELINE=1."""
    m = signed_result if data == "signed" else dense()
    fig, _ = brainfig.matrix(m, atlas, **kw)
    baseline = BASELINE / f"matrix_{name}.png"
    actual = tmp_path / baseline.name
    brainfig.save(fig, actual, dpi=150)
    if UPDATE or not baseline.exists():
        BASELINE.mkdir(exist_ok=True)
        baseline.write_bytes(actual.read_bytes())
        pytest.skip(f"baseline written: {baseline.name}")
    diff = compare_images(str(baseline), str(actual), tol=2)
    assert diff is None, diff
