import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.testing.compare import compare_images

import brainfig as bf
from brainfig.plots import slices as sl

BASELINE = Path(__file__).parent / "baseline"
UPDATE = os.environ.get("BRAINFIG_UPDATE_BASELINE") == "1"


def teardown_function():
    plt.close("all")


def test_projection_is_refined_for_smooth_edges(template_and_stat):
    template, stat = template_and_stat
    data = np.where(template.brain, sl.resample_to(stat, template), np.nan)
    proj, ext = sl._projection(data, template, "axial", signed=True)
    assert proj.shape == (template.shape[1] * sl.UPSAMPLE, template.shape[0] * sl.UPSAMPLE)


def test_sagittal_shows_front_on_the_left(template_and_stat):
    template, stat = template_and_stat
    data = np.where(template.brain, sl.resample_to(stat, template), np.nan)
    _, ext = sl._projection(data, template, "sagittal", signed=True)
    assert ext[0] > ext[1]  # horizontal axis runs from anterior (+y) to posterior


def test_cortex_is_drawn_under_the_clusters(template_and_stat, atlas, cortex_and_labels):
    template, stat = template_and_stat
    fig, axes = bf.glass(stat, template, cortex=cortex_and_labels[0], threshold=2)
    for ax in axes:
        ghost = [c for c in ax.collections if c.get_zorder() == 1.5]
        clusters = [im for im in ax.images if im.get_zorder() == 2]
        assert ghost and clusters


def test_outline_mode_has_a_line_key(template_and_stat):
    template, stat = template_and_stat
    fig, _ = bf.glass(stat, template, threshold=2, mode="outline", cortex=None)
    texts = [t.get_text() for t in fig.texts]
    assert "z ≥ 2" in texts and "z ≤ −2" in texts


def test_appearance_matches_baseline(template_and_stat, cortex_and_labels, tmp_path):
    """The frozen round-2 design (fill on faint cortex). Regenerate with BRAINFIG_UPDATE_BASELINE=1."""
    template, stat = template_and_stat
    fig, _ = bf.glass(stat, template, cortex=cortex_and_labels[0], threshold=2)
    baseline = BASELINE / "glass_cortex_fill.png"
    actual = tmp_path / baseline.name
    bf.save(fig, actual, dpi=150)
    if UPDATE or not baseline.exists():
        BASELINE.mkdir(exist_ok=True)
        baseline.write_bytes(actual.read_bytes())
        pytest.skip(f"baseline written: {baseline.name}")
    diff = compare_images(str(baseline), str(actual), tol=2)
    assert diff is None, diff
