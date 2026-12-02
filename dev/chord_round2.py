"""Chord plot, round 2: the candidate default checked across atlas, sign and width.

Round-1 picks: network-coloured ring, short labels, bundled edges, grey
nodes by degree; network level as an option with ribbons coloured by network.
"""

from pathlib import Path

import numpy as np

from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.chord import chord
from brainfig.plots.connectome import select_edges
from brainfig.style import ONE_HALF, SINGLE, save

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "chord_round2"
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
signed400 = result(fc400, per_node=1, top=150, signed=True)
signed100 = result(fc100, per_node=1, top=60, signed=True)
positive400 = result(fc400, per_node=1, top=120)

PANELS = {
    "A_default_schaefer400": (signed400, s400, {}),
    "B_schaefer100": (signed100, s100, {}),
    "C_network_level": (signed400, s400, dict(level="network", width=ONE_HALF)),
    "D_positive_only": (positive400, s400, {}),
    "E_narrow_60mm": (signed400, s400, dict(width=60)),
}

for name, (matrix, atlas, kw) in PANELS.items():
    fig, _ = chord(matrix, atlas, **{"width": SINGLE, **kw})
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
