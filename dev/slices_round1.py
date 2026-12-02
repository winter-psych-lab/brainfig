"""Slices and glass brain, round 1, on the HCP working-memory group z-map."""

import time
from pathlib import Path

import numpy as np

from brainfig.plots.slices import glass, slices
from brainfig.style import DOUBLE, ONE_HALF, save
from brainfig.volumes import Template

HERE = Path(__file__).parent
MNI = HERE / "data" / "mni"
OUT = HERE / "slices_round1"
OUT.mkdir(exist_ok=True)

template = Template.from_folder(MNI)
zmap = MNI / "hcp_wm_2bk-0bk_zstat.nii.gz"  # NeuroVault 3190, HCP 2-back minus 0-back
# HCP group maps (~1000 people) reach |z| > 20; threshold for display at |z| >= 8
Z = dict(threshold=8, colorbar_label="z (2-back − 0-back)")

PANELS = {
    "A_axial_white": (slices, dict(Z, view="axial", width=DOUBLE)),
    "B_axial_black": (slices, dict(Z, view="axial", background="black", width=DOUBLE)),
    "C_coronal_contours": (slices, dict(Z, view="coronal", contour=True, width=DOUBLE)),
    "D_sagittal_5": (slices, dict(Z, view="sagittal", n=5, cuts=[-48, -30, -4, 30, 48], width=ONE_HALF)),
    "E_glass_filled": (glass, dict(Z, threshold=14, width=ONE_HALF)),  # projections pile up: stricter
    "F_glass_line_positive": (glass, dict(threshold=14, center=None, vmin=14, outline="line",
                                          colorbar_label="z (2-back > 0-back)", width=ONE_HALF)),
}

for name, (fn, kw) in PANELS.items():
    t = time.time()
    fig, _ = fn(zmap, template, **kw)
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(f"{name}: {time.time() - t:.1f}s")
