"""Matrix plot, round 1: region and network level on the stand-in results."""

from pathlib import Path

import numpy as np

from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.connectome import select_edges
from brainfig.plots.matrix import matrix
from brainfig.style import SINGLE, save

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "matrix_round1"
OUT.mkdir(exist_ok=True)

fc = np.loadtxt(DATA / "schaefer400_hcp_group_fc.csv", delimiter=",")
np.fill_diagonal(fc, 0)
atlas = schaefer_from_centroid_csv(DATA / "Schaefer2018_400Parcels_7Networks_centroids.csv")

r, c, w = select_edges(fc, per_node=1, top=150, signed=True)  # stand-in CPM result
cpm = np.zeros_like(fc)
cpm[r, c] = cpm[c, r] = w

PANELS = {
    "A_region_dense_fc": (fc, dict(layout="lower")),
    "B_region_cpm_split": (cpm, dict(layout="split")),
    "C_network_pair": (cpm, dict(level="network", layout="pair")),
    "D_network_split": (cpm, dict(level="network", layout="split", width=70)),
    "E_network_difference": (cpm, dict(level="network", reduce="difference", layout="lower", width=70)),
}

for name, (m, kw) in PANELS.items():
    fig, _ = matrix(m, atlas, **{"width": SINGLE, **kw})
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
