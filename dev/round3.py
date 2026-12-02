"""Round 3: the candidate design, checked across atlas size, sign and print width.

The plot draws every non-zero entry, so each panel gets an "analysis
result": a matrix that only holds the selected edges (like CPM masks).
All panels use connectome() defaults apart from the figure width.
"""

from pathlib import Path

import numpy as np

from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.connectome import connectome, select_edges
from brainfig.style import DOUBLE, ONE_HALF, SINGLE, save

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "round3"
OUT.mkdir(exist_ok=True)


def load(n):
    fc = np.loadtxt(DATA / f"schaefer{n}_hcp_group_fc.csv", delimiter=",")
    np.fill_diagonal(fc, 0)
    atlas = schaefer_from_centroid_csv(DATA / f"Schaefer2018_{n}Parcels_7Networks_centroids.csv")
    return fc, atlas


def result(fc, **selection):
    """Stand-in for an analysis result: a matrix holding only the selected edges."""
    r, c, w = select_edges(fc, **selection)
    out = np.zeros_like(fc)
    out[r, c] = out[c, r] = w
    return out


fc400, s400 = load(400)
fc100, s100 = load(100)

signed400 = result(fc400, per_node=1, top=150, signed=True)  # 75 positive + 75 negative
signed100 = result(fc100, per_node=1, top=60, signed=True)  # 30 + 30
positive400 = result(fc400, per_node=1, top=120)  # positive edges only

PANELS = {
    "A_schaefer400": (signed400, s400, {}),
    "B_schaefer100": (signed100, s100, {}),
    "C_positive_only": (positive400, s400, {}),
    "D_single_column": (signed400, s400, dict(width=SINGLE)),
    "E_double_column": (signed400, s400, dict(width=DOUBLE)),
}

for name, (matrix, atlas, kw) in PANELS.items():
    fig, _ = connectome(matrix, atlas, **{"width": ONE_HALF, **kw})
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
