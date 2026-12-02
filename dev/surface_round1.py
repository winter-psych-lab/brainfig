"""Surface plot, round 1: matplotlib vs pyvista renderer, inflated vs folded.

Demo maps from the HCP group connectivity (Schaefer-400):
- principal functional gradient (diffusion map; sensorimotor -> transmodal)
- mean connectivity strength per region
"""

import sys
import time
from pathlib import Path

import numpy as np

from brainfig import colors as C
from brainfig.atlases import schaefer_from_centroid_csv
from brainfig.plots.surface import Cortex, surface
from brainfig.style import save
from brainfig.surfaces import schaefer_vertex_labels

HERE = Path(__file__).parent
DATA = HERE / "data"
FSLR = DATA / "fslr"
OUT = HERE / "surface_round1"
OUT.mkdir(exist_ok=True)

fc = np.loadtxt(DATA / "schaefer400_hcp_group_fc.csv", delimiter=",")
np.fill_diagonal(fc, 0)
atlas = schaefer_from_centroid_csv(DATA / "Schaefer2018_400Parcels_7Networks_centroids.csv")
atlas.surface_labels = schaefer_vertex_labels(FSLR / "Schaefer2018_400Parcels_7Networks_order.dlabel.nii")


def principal_gradient(fc, keep=0.1, alpha=0.5):
    """Diffusion-map gradient 1 (Margulies et al. 2016 style)."""
    x = fc.copy()
    thr = np.quantile(x, 1 - keep, axis=1, keepdims=True)
    x[x < thr] = 0
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    aff = (x @ x.T) / (norm @ norm.T)  # cosine similarity
    d = aff.sum(1)
    l_alpha = aff / np.outer(d**alpha, d**alpha)
    p = l_alpha / l_alpha.sum(1, keepdims=True)
    w, v = np.linalg.eig(p)
    order = np.argsort(-w.real)
    g = v[:, order[1]].real
    # orient: transmodal (DMN) positive
    if g[atlas.networks == "Default"].mean() < 0:
        g = -g
    return g / np.abs(g).max()


gradient = principal_gradient(fc)
strength = np.where(fc > 0, fc, 0).mean(1)

inflated = Cortex.from_folder(FSLR, "inflated")
folded = Cortex.from_folder(FSLR, "midthickness")

SEQ = dict(colorbar_label="Mean connectivity (r)")
VARIANTS = {
    "A_mpl_inflated": (strength, inflated, dict(SEQ, backend="mpl")),
    "B_pyvista_inflated": (strength, inflated, dict(SEQ, backend="pyvista")),
    "C_mpl_folded": (strength, folded, dict(SEQ, backend="mpl")),
    "D_pyvista_folded": (strength, folded, dict(SEQ, backend="pyvista")),
    "E_mpl_inflated_outlines": (strength, inflated, dict(SEQ, backend="mpl", outline="white")),
    "F_mpl_gradient_tealcoral": (gradient, inflated, dict(backend="mpl", center=0, cmap=C.TEAL_CORAL,
                                                          colorbar_label="Principal gradient")),
}

only = sys.argv[1:]
for name, (values, cortex, kw) in VARIANTS.items():
    if only and not any(name.startswith(o) for o in only):
        continue
    t = time.time()
    fig, _ = surface(values, atlas, cortex, **kw)
    t_draw = time.time() - t
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(f"{name}: build {t_draw:.1f}s, total {time.time() - t:.1f}s, "
          f"pdf {(OUT / f'{name}.pdf').stat().st_size / 1e6:.1f} MB")
