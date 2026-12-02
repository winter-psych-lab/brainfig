"""Round 2 connectome variants.

Round 1 picks: three views, filled silhouette, grey nodes sized by degree,
red/blue ramps for signed edges, fewer edges, network colour only for
highlighted nodes. Round 2 varies edge count and how highlighting works,
and shows the unsigned counterpart of the same design.
"""

from pathlib import Path

import numpy as np

from brainfig import colors as C
from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.connectome import connectome
from brainfig.style import save

HERE = Path(__file__).parent
OUT = HERE / "round2"
OUT.mkdir(exist_ok=True)

fc = np.loadtxt(HERE / "data" / "schaefer400_hcp_group_fc.csv", delimiter=",")
np.fill_diagonal(fc, 0)
atlas = schaefer_from_centroid_csv(HERE / "data" / "Schaefer2018_400Parcels_7Networks_centroids.csv")

# Round-2 defaults, pinned so the images stay reproducible.
BASE = dict(signed=True, per_node=1, top=150, highlight=None, unconnected="faint")  # 75 + 75 edges

VARIANTS = {
    "A_base_150": dict(BASE),
    "B_sparse_80": dict(BASE, top=80),
    "C_hubs_highlighted": dict(BASE, highlight="hubs"),
    "D_connected_only": dict(BASE, highlight="involved", unconnected="hide"),
    "E_unsigned": dict(BASE, signed=False, edge_cmap=C.EDGES),
}

for name, kw in VARIANTS.items():
    fig, _ = connectome(fc, atlas, **kw)
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
