import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.testing.compare import compare_images

import brainfig
from brainfig import colors as C
from brainfig.plots import connectome as cm

BASELINE = Path(__file__).parent / "baseline"
UPDATE = os.environ.get("BRAINFIG_UPDATE_BASELINE") == "1"


def teardown_function():
    plt.close("all")


# ------------------------------------------------------------ behaviour


def test_wrong_matrix_shape_names_both_sizes(atlas):
    with pytest.raises(ValueError, match=r"\(10, 10\).*100 regions"):
        brainfig.connectome(np.zeros((10, 10)), atlas)


def test_draws_every_nonzero_edge(signed_result):
    rows, cols, w = cm.select_edges(signed_result)
    assert len(w) == 60
    assert (w > 0).sum() == 30 and (w < 0).sum() == 30


def test_dense_matrix_warns(atlas):
    dense = np.random.default_rng(0).uniform(0.1, 1, (100, 100))
    dense = (dense + dense.T) / 2
    np.fill_diagonal(dense, 0)
    with pytest.warns(UserWarning, match="Drawing all 4,950 non-zero edges"):
        brainfig.connectome(dense, atlas)


def test_no_warning_for_sparse_result(atlas, signed_result):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        brainfig.connectome(signed_result, atlas)


def test_positive_only_uses_red_ramp():
    w = np.array([0.2, 0.5, 0.9])
    t = cm._strength(w)
    rgba = cm._edge_colors(w, t, signed=False, cmap=None, alpha=(1, 1))
    np.testing.assert_allclose(rgba[:, :3], C.POSITIVE(t)[:, :3])


def test_hubs_are_exactly_five_percent_despite_ties():
    degree = np.array([3] * 40 + [1] * 60)  # 40-way tie at the top
    strength = np.linspace(0, 1, 100)
    mask = cm._highlight_mask("hubs", degree, strength)
    assert mask.sum() == 5
    assert set(np.flatnonzero(mask)) == {35, 36, 37, 38, 39}  # strongest of the tied


@pytest.mark.parametrize(
    "lo, hi, expected",
    [(0.69, 0.89, ("0.69", "0.89")), (1.4e-05, 0.063, ("0.000", "0.063")), (0.0004, 0.0021, ("0.0004", "0.0021"))],
)
def test_colorbar_ends_share_decimals(lo, hi, expected):
    assert cm._fmt_pair(lo, hi) == expected


def test_brains_do_not_grow_beyond_one_and_a_half_columns(atlas, signed_result):
    _, ax120 = brainfig.connectome(signed_result, atlas, width=brainfig.ONE_HALF)
    _, ax183 = brainfig.connectome(signed_result, atlas, width=brainfig.DOUBLE)
    w = lambda ax: ax.get_position().width * ax.figure.get_figwidth()  # noqa: E731
    assert w(ax183[0]) == pytest.approx(w(ax120[0]))
    _, ax183_free = brainfig.connectome(signed_result, atlas, width=brainfig.DOUBLE, cap_size=False)
    assert w(ax183_free[0]) > 1.4 * w(ax120[0])


# ------------------------------------------------------------ appearance


@pytest.mark.parametrize("name, result", [("signed", "signed_result"), ("positive", "positive_result")])
def test_appearance_matches_baseline(name, result, atlas, request, tmp_path):
    """The frozen round-3 design. Regenerate with BRAINFIG_UPDATE_BASELINE=1."""
    fig, _ = brainfig.connectome(request.getfixturevalue(result), atlas)
    baseline = BASELINE / f"connectome_{name}.png"
    actual = tmp_path / baseline.name
    brainfig.save(fig, actual, dpi=150)
    if UPDATE or not baseline.exists():
        BASELINE.mkdir(exist_ok=True)
        baseline.write_bytes(actual.read_bytes())
        pytest.skip(f"baseline written: {baseline.name}")
    diff = compare_images(str(baseline), str(actual), tol=2)
    assert diff is None, diff
