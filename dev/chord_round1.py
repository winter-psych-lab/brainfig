"""Chord plot, round 1: four styles on the same stand-in CPM result."""

from pathlib import Path

import numpy as np

from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.chord import chord
from brainfig.plots.connectome import select_edges
from brainfig.style import ONE_HALF, SINGLE, save

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "chord_round1"
OUT.mkdir(exist_ok=True)

fc = np.loadtxt(DATA / "schaefer400_hcp_group_fc.csv", delimiter=",")
np.fill_diagonal(fc, 0)
atlas = schaefer_from_centroid_csv(DATA / "Schaefer2018_400Parcels_7Networks_centroids.csv")

r, c, w = select_edges(fc, per_node=1, top=150, signed=True)  # same result as connectome round 3
result = np.zeros_like(fc)
result[r, c] = result[c, r] = w

VARIANTS = {
    "A_region_color_ring": dict(ring="color", highlight=None, bundle=False),
    "B_region_grey_ring_hubs": dict(ring="grey", highlight="hubs", bundle=False),
    "C_region_bundled": dict(ring="color", highlight=None, bundle=True),
    "D_network_level": dict(level="network", width=ONE_HALF),
}

for name, kw in VARIANTS.items():
    fig, _ = chord(result, atlas, **{"width": SINGLE, **kw})
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
