import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.testing.compare import compare_images

import brainfig as bf
from brainfig import layout

BASELINE = Path(__file__).parent / "baseline"
UPDATE = os.environ.get("BRAINFIG_UPDATE_BASELINE") == "1"


def teardown_function():
    plt.close("all")


def two_rows(atlas, edges, **kw):
    fig = bf.Figure(width=bf.DOUBLE, **kw)
    fig.row(bf.panel(bf.connectome, edges, atlas, width=120), bf.panel(bf.chord, edges, atlas))
    fig.row(bf.panel(bf.matrix, edges, atlas, level="network", reduce="difference"))
    return fig


def test_one_figure_for_all_panels(atlas, signed_result):
    before = set(plt.get_fignums())
    fig = two_rows(atlas, signed_result).render()
    assert set(plt.get_fignums()) - before == {fig.number}  # measuring creates no figures
    assert fig.get_figwidth() * 25.4 == pytest.approx(bf.DOUBLE, abs=0.3)  # matplotlib rounds to whole 100-dpi pixels


def test_panel_letters_in_order(atlas, signed_result):
    fig = two_rows(atlas, signed_result).render()
    letters = [t.get_text() for t in fig.texts if t.get_fontweight() == "bold"]
    assert letters == ["a", "b", "c"]


def test_fixed_widths_must_fit(atlas, signed_result):
    fig = bf.Figure(width=bf.SINGLE)
    fig.row(bf.panel(bf.connectome, signed_result, atlas, width=100), bf.panel(bf.chord, signed_result, atlas))
    with pytest.raises(ValueError, match="leave no room"):
        fig.render()


def test_chord_shrinks_to_the_row(atlas, signed_result):
    fig = two_rows(atlas, signed_result)
    fig.render()
    row = fig.rows[0]
    assert "max_height" in row[1].kwargs  # the chord was taller than the connectome


def test_legends_off_removes_colorbars_and_space(atlas, signed_result):
    with_l, _ = bf.connectome(signed_result, atlas)
    without, _ = bf.connectome(signed_result, atlas, legends=False)
    assert len(without.axes) < len(with_l.axes)
    assert without.get_figheight() < with_l.get_figheight()
    assert layout.show_legends()  # switch is restored afterwards


def test_appearance_matches_baseline(atlas, signed_result, tmp_path):
    """The frozen round-1 design. Regenerate with BRAINFIG_UPDATE_BASELINE=1."""
    fig = two_rows(atlas, signed_result)
    baseline = BASELINE / "figure_two_rows.png"
    actual = tmp_path / baseline.name
    fig.save(actual, dpi=100)
    if UPDATE or not baseline.exists():
        BASELINE.mkdir(exist_ok=True)
        baseline.write_bytes(actual.read_bytes())
        pytest.skip(f"baseline written: {baseline.name}")
    diff = compare_images(str(baseline), str(actual), tol=2)
    assert diff is None, diff
