import re

import pytest

from brainfig import data, datasets


def test_registry_entries_have_url_and_checksum():
    reg = data.registry()
    assert len(reg) >= 50
    for key, entry in reg.items():
        assert entry["url"].startswith("https://"), key
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), key


def test_every_schaefer_variant_is_registered():
    reg = data.registry()
    for n in range(100, 1001, 100):
        for k in (7, 17):
            stem = f"schaefer/Schaefer2018_{n}Parcels_{k}Networks_order"
            assert f"{stem}_FSLMNI152_1mm.Centroid_RAS.csv" in reg
            assert f"{stem}.dlabel.nii" in reg


@pytest.mark.parametrize("name", ["shen268", "schaefer450", "schaefer400_12"])
def test_unknown_atlas_names_are_rejected_before_downloading(name):
    with pytest.raises(ValueError):
        datasets.atlas(name)


def test_unknown_data_key():
    with pytest.raises(KeyError, match="Unknown data file"):
        data.fetch("nope/file.txt")


def test_cache_dir_follows_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINFIG_DATA", str(tmp_path / "cache"))
    assert data.cache_dir() == tmp_path / "cache"
    assert (tmp_path / "cache").is_dir()


@pytest.mark.parametrize("name", ["tian_s5", "glasser400", "desikan+shen268"])
def test_more_unknown_names(name):
    with pytest.raises(ValueError):
        datasets.atlas(name)


def test_combine_keeps_order_and_offsets_surface_labels(atlas):
    import numpy as np
    import pandas as pd

    from brainfig.atlases import Atlas

    cortex = Atlas("ctx", atlas.labels.iloc[:4].reset_index(drop=True), dict(atlas.group_colors),
                   surface_labels={"L": np.array([0, 1, 2]), "R": np.array([3, 4, 0])})
    sub = Atlas("sub", pd.DataFrame({"name": ["THA-lh", "THA-rh"], "hemi": ["L", "R"], "network": ["THA"] * 2,
                                     "x": [-10.0, 10.0], "y": [-18.0, -18.0], "z": [6.0, 6.0]}), {"THA": "#8f6f5c"})
    both = datasets.combine(cortex, sub)
    assert both.n_regions == 6 and both.name == "ctx+sub"
    assert list(both.labels["name"][-2:]) == ["THA-lh", "THA-rh"]
    np.testing.assert_array_equal(both.surface_labels["L"], [0, 1, 2])  # cortex first: numbers unchanged
    assert both.group_color("THA") == "#8f6f5c"
