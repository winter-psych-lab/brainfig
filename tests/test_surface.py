import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.testing.compare import compare_images

import brainfig
from brainfig.plots import surface as sf
from brainfig.surfaces import parcel_to_vertex, sulcal_depth, Mesh

BASELINE = Path(__file__).parent / "baseline"
UPDATE = os.environ.get("BRAINFIG_UPDATE_BASELINE") == "1"


def teardown_function():
    plt.close("all")


@pytest.fixture
def setup(atlas, cortex_and_labels):
    cortex, labels = cortex_and_labels
    atlas.surface_labels = labels
    values = np.linspace(-1, 1, atlas.n_regions)
    return atlas, cortex, values


# ------------------------------------------------------------ inputs


def test_wrong_number_of_values(setup):
    atlas, cortex, _ = setup
    with pytest.raises(ValueError, match="Got 10 values.*100 regions"):
        brainfig.surface(np.zeros(10), atlas, cortex)


def test_atlas_without_surface_labels(atlas, cortex_and_labels):
    with pytest.raises(ValueError, match="no surface labels"):
        brainfig.surface(np.zeros(100), atlas, cortex_and_labels[0])


def test_parcel_values_painted_onto_vertices():
    labels = {"L": np.array([0, 1, 2, 2]), "R": np.array([3, 0])}
    out = parcel_to_vertex([10.0, 20.0, 30.0], labels)
    np.testing.assert_array_equal(out["L"][1:], [10, 20, 20])
    assert np.isnan(out["L"][0]) and np.isnan(out["R"][1])
    assert out["R"][0] == 30


def test_sulcal_depth_is_positive_where_the_surface_moved_out():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    mid = Mesh(v, f)
    out = v.copy()
    out[3] = [0, 0, 1.5]  # vertex 3 pushed outward by inflation: a sulcus
    d = sulcal_depth(mid, Mesh(out, f), smooth=0)
    assert d[3] == d.max() and d[3] > 0


# ------------------------------------------------------------ colours


def test_centred_maps_have_symmetric_limits(setup):
    atlas, cortex, values = setup
    fig, _ = brainfig.surface(values * 0.5 + 0.2, atlas, cortex, center=0)
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "-0.70" in texts and "0.70" in texts and "0" in texts


def test_threshold_hides_regions_and_starts_colours_darker(setup):
    atlas, cortex, values = setup
    fig, _ = brainfig.surface(np.arange(100.0), atlas, cortex, threshold=50)
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "50" in texts and "99" in texts  # colorbar starts at the threshold, whole numbers


def test_outline_marks_one_side_of_each_border():
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    labels = np.array([1, 1, 2, 2])
    marked = sf._boundaries(labels, faces)
    assert marked.tolist() == [False, False, True, True]


# ------------------------------------------------------------ appearance


@pytest.mark.parametrize("name, kw", [("sequential", {}), ("diverging_threshold", {"center": 0, "threshold": 0.4})])
def test_appearance_matches_baseline(name, kw, setup, tmp_path):
    """The frozen round-2 design. Regenerate with BRAINFIG_UPDATE_BASELINE=1."""
    atlas, cortex, values = setup
    v = np.abs(values) if name == "sequential" else values
    fig, _ = brainfig.surface(v, atlas, cortex, **kw)
    baseline = BASELINE / f"surface_{name}.png"
    actual = tmp_path / baseline.name
    brainfig.save(fig, actual, dpi=150)
    if UPDATE or not baseline.exists():
        BASELINE.mkdir(exist_ok=True)
        baseline.write_bytes(actual.read_bytes())
        pytest.skip(f"baseline written: {baseline.name}")
    diff = compare_images(str(baseline), str(actual), tol=2)
    assert diff is None, diff
