"""Round 1 connectome variants on HCP group FC (Schaefer-400, 7 networks)."""

from pathlib import Path

import numpy as np

from brainfig import colors as C
from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.connectome import connectome
from brainfig.style import save

HERE = Path(__file__).parent
OUT = HERE / "round1"
OUT.mkdir(exist_ok=True)

fc = np.loadtxt(HERE / "data" / "schaefer400_hcp_group_fc.csv", delimiter=",")
np.fill_diagonal(fc, 0)
atlas = schaefer_from_centroid_csv(HERE / "data" / "Schaefer2018_400Parcels_7Networks_centroids.csv")

# Settings that were defaults in round 1, pinned so the images stay reproducible.
ROUND1 = dict(per_node=1, signed=False, edge_cmap=C.EDGES, highlight=None, size_legend=False)

VARIANTS = {
    "A_vdh_axial": dict(views="axial", outline="none", node_size=1.8, unconnected="show", width=62),
    "B_glass_three_views": dict(views=("sagittal", "coronal", "axial"), outline="line", node_size=1.8, unconnected="show", width=120),
    "C_signed_cpm": dict(views=("sagittal", "coronal", "axial"), signed=True, per_node=1, top=300, node_size="degree",
                         unconnected="faint", outline="filled", width=120),
    "D_network_nodes": dict(views="axial", node_color="network", node_size=2.2,
                            edge_cmap=C.NEUTRAL_EDGE, outline="line", unconnected="show", width=62),
}

for name, kw in VARIANTS.items():
    fig, _ = connectome(fc, atlas, **{**ROUND1, **kw})
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
