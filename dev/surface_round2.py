"""Surface plot, round 2: round-1 picks as defaults, more map types.

Round-1 picks: matplotlib renderer, folded (midthickness) surface, outlines
as an option, house red for sequential maps, house blue-white-red for
diverging maps, row of 4 views.
"""

from pathlib import Path

import numpy as np

from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.connectome import select_edges
from brainfig.plots.surface import Cortex, surface
from brainfig.style import SINGLE, save
from brainfig.surfaces import schaefer_vertex_labels

HERE = Path(__file__).parent
DATA = HERE / "data"
FSLR = DATA / "fslr"
OUT = HERE / "surface_round2"
OUT.mkdir(exist_ok=True)

fc = np.loadtxt(DATA / "schaefer400_hcp_group_fc.csv", delimiter=",")
np.fill_diagonal(fc, 0)
atlas = schaefer_from_centroid_csv(DATA / "Schaefer2018_400Parcels_7Networks_centroids.csv")
atlas.surface_labels = schaefer_vertex_labels(FSLR / "Schaefer2018_400Parcels_7Networks_order.dlabel.nii")


def principal_gradient(fc, keep=0.1, alpha=0.5):
    x = fc.copy()
    x[x < np.quantile(x, 1 - keep, axis=1, keepdims=True)] = 0
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    aff = (x @ x.T) / (norm @ norm.T)
    d = aff.sum(1)
    p = aff / np.outer(d**alpha, d**alpha)
    p = p / p.sum(1, keepdims=True)
    w, v = np.linalg.eig(p)
    g = v[:, np.argsort(-w.real)[1]].real
    if g[atlas.networks == "Default"].mean() < 0:
        g = -g
    return g / np.abs(g).max()


gradient = principal_gradient(fc)
strength = np.where(fc > 0, fc, 0).mean(1)
r, c, w = select_edges(fc, per_node=1, top=150, signed=True)  # stand-in CPM result
pos_degree = np.bincount(np.concatenate([r[w > 0], c[w > 0]]), minlength=atlas.n_regions).astype(float)

folded = Cortex.from_folder(FSLR)  # midthickness by default now
inflated = Cortex.from_folder(FSLR, "inflated")

PANELS = {
    "A_default_sequential": (strength, folded, dict(colorbar_label="Mean connectivity (r)")),
    "B_diverging_gradient": (gradient, folded, dict(center=0, colorbar_label="Principal gradient")),
    "C_thresholded_gradient": (gradient, folded, dict(center=0, threshold=0.5, colorbar_label="Principal gradient")),
    "D_cpm_degree": (pos_degree, folded, dict(threshold=1, colorbar_label="Positive-network degree")),
    "E_outline_option": (strength, folded, dict(outline="white", colorbar_label="Mean connectivity (r)")),
    "F_single_column": (gradient, folded, dict(center=0, width=SINGLE, colorbar_label="Principal gradient")),
    "G_inflated_option": (gradient, inflated, dict(center=0, colorbar_label="Principal gradient")),
}

for name, (values, cortex, kw) in PANELS.items():
    fig, _ = surface(values, atlas, cortex, **kw)
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
