"""Atlas objects: region labels, hemispheres, networks and centroids.

Only a local-file loader for now; the fetching registry comes later.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Atlas:
    name: str
    labels: pd.DataFrame  # columns: name, hemi, network, x, y, z (MNI mm)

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
    return Atlas(name=name, labels=labels)


def check_matrix(matrix, atlas):
    matrix = np.asarray(matrix, float)
    n = atlas.n_regions
    if matrix.shape != (n, n):
        raise ValueError(
            f"Connectivity matrix has shape {matrix.shape}, but atlas '{atlas.name}' "
            f"has {n} regions; expected ({n}, {n})."
        )
    return matrix
