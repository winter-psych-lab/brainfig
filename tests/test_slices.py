import os
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pytest
from matplotlib.testing.compare import compare_images

import brainfig as bf
from brainfig.plots import slices as sl
from brainfig.volumes import resample_to, signed_mip

BASELINE = Path(__file__).parent / "baseline"
UPDATE = os.environ.get("BRAINFIG_UPDATE_BASELINE") == "1"


def teardown_function():
    plt.close("all")


@pytest.mark.parametrize("x, expected", [(21.58, 22), (0.873, 0.88), (3.42, 3.5), (112, 120), (8.0, 8.0)])
def test_colour_limits_round_up_to_two_digits(x, expected):
    assert sl.nice_ceil(x) == pytest.approx(expected)


def test_symmetric_rounded_limits_unless_given():
    data = np.array([-3.1, 0.2, 5.37])
    assert sl._limits(data, 0, None, None) == (-5.4, 5.4)
    assert sl._limits(data, 0, None, 4) == (-4, 4)


def test_resampling_uses_world_coordinates(template_and_stat):
    template, stat = template_and_stat
    flipped = nib.Nifti1Image(np.asarray(stat.dataobj)[::-1].copy(),
                              np.array([[-2, 0, 0, -80 + 2 * 79], [0, 2, 0, -118], [0, 0, 2, -64], [0, 0, 0, 1.0]]))
    a, b = resample_to(stat, template), resample_to(flipped, template)
    np.testing.assert_allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-5)  # radiological storage, same map


def test_signed_projection_keeps_the_strongest_sign():
    d = np.zeros((2, 3, 1))
    d[0, :, 0] = [1.0, -4.0, 2.0]
    d[1, :, 0] = [0.5, 0.5, -0.2]
    np.testing.assert_allclose(signed_mip(d, axis=1)[:, 0], [-4.0, 0.5])


def test_overlay_hides_subthreshold_but_keeps_colour_for_smooth_edges():
    from brainfig import colors as C

    v = np.array([[-6.0, -1.0, 0.5, 7.0, np.nan]])
    rgba = sl._overlay_rgba(v, C.DIVERGING, -8, 8, 3, 0)
    assert rgba[0, :, 3].tolist() == [1, 0, 0, 1, 0]
    assert not np.allclose(rgba[0, 1, :3], 0)  # hidden pixel is not black: no dark halo


def test_coordinate_labels_and_cuts(template_and_stat):
    template, stat = template_and_stat
    fig, axes = bf.slices(stat, template, cuts=[-20, 0, 30], threshold=2, width=120)
    labels = [t.get_text() for t in fig.texts]
    assert {"z = −20", "z = 0", "z = 30"} <= set(labels)
    assert len(axes) == 3


def test_contour_mode_has_a_line_key(template_and_stat):
    template, stat = template_and_stat
    fig, _ = bf.slices(stat, template, n=3, threshold=2, contour=True, colorbar_label="z", width=120)
    texts = [t.get_text() for t in fig.texts]
    assert "z ≥ 2" in texts and "z ≤ −2" in texts


@pytest.mark.parametrize("name, kw", [("filled", {}), ("contour", {"contour": True, "view": "coronal"})])
def test_appearance_matches_baseline(name, kw, template_and_stat, tmp_path):
    """The frozen round-1 design. Regenerate with BRAINFIG_UPDATE_BASELINE=1."""
    template, stat = template_and_stat
    fig, _ = bf.slices(stat, template, n=5, threshold=2, width=150, **kw)
    baseline = BASELINE / f"slices_{name}.png"
    actual = tmp_path / baseline.name
    bf.save(fig, actual, dpi=150)
    if UPDATE or not baseline.exists():
        BASELINE.mkdir(exist_ok=True)
        baseline.write_bytes(actual.read_bytes())
        pytest.skip(f"baseline written: {baseline.name}")
    diff = compare_images(str(baseline), str(actual), tol=2)
    assert diff is None, diff
