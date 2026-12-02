"""Atlas objects: region labels, hemispheres, groups and centroids.

Plots only rely on what is defined here (centroids, hemisphere, one group
label per region, and the group palette), so any atlas works once it is
wrapped in an ``Atlas``. Only a local-file loader exists so far; the
fetching registry comes later.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import colors as C


@dataclass
class Atlas:
    """A parcellation in MNI space.

    labels : DataFrame with columns name, hemi ("L"/"R"), network, x, y, z
        ("network" is the grouping used for colours and legends; it can
        hold lobes or any other grouping).
    group_colors : group -> colour, in legend order. Groups without a
        colour get one from a generic muted palette.
    group_names : group -> display name for legends.
    group_abbr : group -> short label (e.g. around a chord ring).
    group_order : groups front to back, for circular layouts; empty means
        "order by mean y of each group's regions".
    """

    name: str
    labels: pd.DataFrame
    group_colors: dict = field(default_factory=dict)
    group_names: dict = field(default_factory=dict)
    group_abbr: dict = field(default_factory=dict)
    group_order: list = field(default_factory=list)
    surface_labels: dict = None  # {hemi: region number per vertex (1..N, 0 = none)}

    def __post_init__(self):
        missing = [g for g in pd.unique(self.labels["network"]) if g not in self.group_colors]
        extra = dict(zip(missing, C.categorical(len(missing), skip=len(self.group_colors))))
        self.group_colors = {**self.group_colors, **extra}

    @property
    def n_regions(self):
        return len(self.labels)

    @property
    def xyz(self):
        return self.labels[["x", "y", "z"]].to_numpy(float)

    @property
    def networks(self):
        return self.labels["network"].to_numpy()

    @property
    def hemi(self):
        return self.labels["hemi"].to_numpy()

    def group_color(self, group):
        return self.group_colors.get(group, C.NODE_GREY)

    def group_name(self, group):
        return self.group_names.get(group, str(group))

    def group_short(self, group):
        return self.group_abbr.get(group, str(group))

    def short_name(self, i):
        """Compact region label without hemisphere and network, e.g.
        'LH_Default_PFC_5' -> 'PFC 5'; 'LH_Vis_3' -> 'VIS 3'."""
        name = str(self.labels["name"].iloc[i])
        parts = name.split("_")
        net = self.labels["network"].iloc[i]
        if len(parts) > 2 and parts[0] in ("LH", "RH") and parts[1] == net:
            rest = parts[2:]
            if all(p.isdigit() for p in rest):
                rest = [self.group_short(net)] + rest
            return " ".join(rest)
        if len(parts) > 1 and parts[0] in ("LH", "RH"):  # e.g. LH_superiorfrontal, LH_V1
            return "_".join(parts[1:])
        if name.endswith(("-lh", "-rh")):  # Tian
            return name[:-3]
        return name


def schaefer_from_centroid_csv(path, name=None):
    """Read a CBIG ``*.Centroid_RAS.csv`` file (e.g. Schaefer2018_400Parcels_7Networks)."""
    df = pd.read_csv(path)
    parts = df["ROI Name"].str.split("_")
    labels = pd.DataFrame(
        {
            "name": df["ROI Name"].str.replace(r"^\d+Networks_", "", regex=True),
            "hemi": parts.str[1].map({"LH": "L", "RH": "R"}),
            "network": parts.str[2],
            "x": df["R"].astype(float),
            "y": df["A"].astype(float),
            "z": df["S"].astype(float),
        }
    )
    if name is None:
        name = f"schaefer{len(labels)}"
    seven = set(labels["network"]) <= set(C.YEO7_MUTED)
    return Atlas(
        name=name,
        labels=labels,
        group_colors=dict(C.YEO7_MUTED) if seven else {},
        group_names=dict(C.YEO7_NAMES) if seven else {},
        group_abbr=dict(C.YEO7_ABBR) if seven else {},
        group_order=list(C.YEO7_ORDER) if seven else [],
    )


def resolve(atlas):
    """An ``Atlas`` as is, or an atlas name such as "schaefer400" (downloaded on first use)."""
    if isinstance(atlas, Atlas):
        return atlas
    from .datasets import atlas as by_name

    return by_name(atlas)


def check_matrix(matrix, atlas):
    matrix = np.asarray(matrix, float)
    n = atlas.n_regions
    if matrix.shape != (n, n):
        raise ValueError(
            f"Connectivity matrix has shape {matrix.shape}, but atlas '{atlas.name}' "
            f"has {n} regions; expected ({n}, {n})."
        )
    return matrix
