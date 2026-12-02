"""Multi-panel figure, round 1: all four frozen plots in one Nature-style figure."""

from pathlib import Path

import numpy as np

import brainfig as bf
from brainfig.plots.connectome import select_edges
from brainfig.surfaces import schaefer_vertex_labels

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "figure_round1"
OUT.mkdir(exist_ok=True)

fc = np.loadtxt(DATA / "schaefer400_hcp_group_fc.csv", delimiter=",")
np.fill_diagonal(fc, 0)
atlas = bf.schaefer_from_centroid_csv(DATA / "Schaefer2018_400Parcels_7Networks_centroids.csv")
atlas.surface_labels = schaefer_vertex_labels(DATA / "fslr" / "Schaefer2018_400Parcels_7Networks_order.dlabel.nii")
cortex = bf.Cortex.from_folder(DATA / "fslr")

r, c, w = select_edges(fc, per_node=1, top=150, signed=True)  # stand-in CPM result
edges = np.zeros_like(fc)
edges[r, c] = edges[c, r] = w
pos_degree = np.bincount(np.concatenate([r[w > 0], c[w > 0]]), minlength=400).astype(float)
neg_degree = np.bincount(np.concatenate([r[w < 0], c[w < 0]]), minlength=400).astype(float)
degree_balance = pos_degree - neg_degree

# A: two rows, double column
A = bf.Figure(width=bf.DOUBLE)
A.row(bf.panel(bf.connectome, edges, atlas, width=120), bf.panel(bf.chord, edges, atlas))
A.row(bf.panel(bf.surface, degree_balance, atlas, cortex, center=0, threshold=1,
               colorbar_label="Positive − negative degree", width=120),
      bf.panel(bf.matrix, edges, atlas, level="network", reduce="difference"))
A.save(OUT / "A_two_rows.pdf")
A.save(OUT / "A_two_rows.png", dpi=600)
print("A done")

# B: three rows, double column, wide surface on top
B = bf.Figure(width=bf.DOUBLE)
B.row(bf.panel(bf.surface, degree_balance, atlas, cortex, center=0, threshold=1,
               colorbar_label="Positive − negative degree"))
B.row(bf.panel(bf.connectome, edges, atlas, width=120), bf.panel(bf.chord, edges, atlas))
B.row(bf.panel(bf.matrix, edges, atlas, width=120), bf.panel(bf.matrix, edges, atlas, level="network",
                                                             reduce="difference"))
B.save(OUT / "B_three_rows.pdf")
B.save(OUT / "B_three_rows.png", dpi=600)
print("B done")

# C: single column (89 mm), stacked
C = bf.Figure(width=bf.SINGLE)
C.row(bf.panel(bf.connectome, edges, atlas))
C.row(bf.panel(bf.chord, edges, atlas, width=50), bf.panel(bf.matrix, edges, atlas, level="network",
                                                          reduce="difference"))
C.save(OUT / "C_single_column.pdf")
C.save(OUT / "C_single_column.png", dpi=600)
print("C done")
