"""Matrix plot, round 2: standard order, hemispheres separate, share option.

Round-1 picks: region level split by sign (b) with enlarged squares and a
light network grid; network pair (c) with counts in cells and one shared
scale; signed numbers for the difference (e). Offer all three summaries,
counts or share of possible edges, Schaefer's standard order, L and R apart.
"""

from pathlib import Path

import numpy as np

from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.connectome import select_edges
from brainfig.plots.matrix import matrix
from brainfig.style import save

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "matrix_round2_final"
OUT.mkdir(exist_ok=True)


def load(n):
    fc = np.loadtxt(DATA / f"schaefer{n}_hcp_group_fc.csv", delimiter=",")
    np.fill_diagonal(fc, 0)
    atlas = schaefer_from_centroid_csv(DATA / f"Schaefer2018_{n}Parcels_7Networks_centroids.csv")
    return fc, atlas


def result(fc, **selection):
    r, c, w = select_edges(fc, **selection)
    out = np.zeros_like(fc)
    out[r, c] = out[c, r] = w
    return out


fc400, s400 = load(400)
fc100, s100 = load(100)
cpm400 = result(fc400, per_node=1, top=150, signed=True)
cpm100 = result(fc100, per_node=1, top=60, signed=True)

PANELS = {
    "A_region_cpm": (cpm400, s400, dict(level="region")),
    "B_region_dense": (fc400, s400, {}),
    "C_network_counts": (cpm400, s400, {}),
    "D_network_share": (cpm400, s400, dict(level="network", normalise="share")),
    "E_network_difference": (cpm400, s400, dict(level="network", reduce="difference")),
    "F_network_schaefer100": (cpm100, s100, {}),
}

for name, (m, atlas, kw) in PANELS.items():
    fig, _ = matrix(m, atlas, **kw)
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
