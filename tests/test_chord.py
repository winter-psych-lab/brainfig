import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.testing.compare import compare_images

import brainfig
from brainfig import colors as C
from brainfig.plots import chord as ch

BASELINE = Path(__file__).parent / "baseline"
UPDATE = os.environ.get("BRAINFIG_UPDATE_BASELINE") == "1"


def teardown_function():
    plt.close("all")


# ------------------------------------------------------------ layout


def test_hemispheres_on_their_side(atlas):
    angles, _ = ch.region_angles(atlas)
    x = np.cos(angles)
    assert (x[atlas.hemi == "L"] < 0).all()
    assert (x[atlas.hemi == "R"] > 0).all()


def test_groups_run_front_to_back_and_mirror(atlas):
    _, spans = ch.region_angles(atlas)
    for hemi in ("L", "R"):
        heights = [np.sin((a0 + a1) / 2) for h, g, a0, a1 in spans if h == hemi]
        assert heights == sorted(heights, reverse=True)  # top (front) to bottom (back)
    left = [g for h, g, _, _ in spans if h == "L"]
    right = [g for h, g, _, _ in spans if h == "R"]
    assert left == right


def test_fixed_group_order_is_used(atlas):
    atlas.group_order = list(C.YEO7_ORDER)
    assert ch._group_order(atlas) == C.YEO7_ORDER


def test_edges_within_one_group_are_not_bundled():
    a, b = np.array([1.0]), np.array([1.3])
    direct = ch._edge_paths(a, b)[0]
    same_group = ch._edge_paths(a, b, np.array([1.2]), np.array([1.2]))[0]
    np.testing.assert_allclose(direct, same_group)


# ------------------------------------------------------------ labels


def test_hub_labels_pick_top_regions_with_ties_broken_by_strength():
    degree = np.array([5, 5, 5, 1, 0])
    strength = np.array([0.1, 0.9, 0.5, 0.2, 0.0])
    np.testing.assert_array_equal(ch._hub_indices(2, degree, strength), [1, 2])
    assert ch._hub_indices(False, degree, strength).size == 0
    np.testing.assert_array_equal(ch._hub_indices([4, 0], degree, strength), [4, 0])


def test_short_names(atlas):
    atlas.labels.loc[0, ["name", "network"]] = ["LH_Default_PFC_5", "Default"]
    atlas.labels.loc[1, ["name", "network"]] = ["RH_Vis_3", "Vis"]
    atlas.group_abbr = dict(C.YEO7_ABBR)
    assert atlas.short_name(0) == "PFC 5"
    assert atlas.short_name(1) == "VIS 3"
    assert atlas.short_name(2) == "region_2"  # non-Schaefer names stay as they are


# ------------------------------------------------------------ network level


def test_group_counts_count_each_edge_once():
    keys = [("L", "A"), ("L", "A"), ("R", "B")]
    index = {("L", "A"): 0, ("R", "B"): 1}
    G = ch._group_counts(np.array([0, 0]), np.array([1, 2]), keys, index)
    np.testing.assert_array_equal(G, [[1, 1], [1, 0]])


# ------------------------------------------------------------ appearance


@pytest.mark.parametrize("name, kw", [("region", {}), ("network", {"level": "network", "width": brainfig.ONE_HALF})])
def test_appearance_matches_baseline(name, kw, atlas, signed_result, tmp_path):
    """The frozen round-2 design. Regenerate with BRAINFIG_UPDATE_BASELINE=1."""
    fig, _ = brainfig.chord(signed_result, atlas, **kw)
    baseline = BASELINE / f"chord_{name}.png"
    actual = tmp_path / baseline.name
    brainfig.save(fig, actual, dpi=150)
    if UPDATE or not baseline.exists():
        BASELINE.mkdir(exist_ok=True)
        baseline.write_bytes(actual.read_bytes())
        pytest.skip(f"baseline written: {baseline.name}")
    diff = compare_images(str(baseline), str(actual), tol=2)
    assert diff is None, diff
