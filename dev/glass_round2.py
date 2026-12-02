"""Glass brain, round 2: smoother clusters, outline-only clusters, faint cortex underneath."""

from pathlib import Path

from brainfig.plots.slices import glass
from brainfig.plots.surface import Cortex
from brainfig.style import ONE_HALF, save
from brainfig.volumes import Template

HERE = Path(__file__).parent
MNI = HERE / "data" / "mni"
OUT = HERE / "glass_round2"
OUT.mkdir(exist_ok=True)

template = Template.from_folder(MNI)
cortex = Cortex.from_folder(HERE / "data" / "fslr")
zmap = MNI / "hcp_wm_2bk-0bk_zstat.nii.gz"
Z = dict(threshold=14, colorbar_label="z (2-back − 0-back)", width=ONE_HALF)

PANELS = {
    "A_smooth_fill": dict(Z),
    "B_outline_clusters": dict(Z, mode="outline"),
    "C_ghost_cortex_fill": dict(Z, cortex=cortex),
    "D_ghost_cortex_outline": dict(Z, cortex=cortex, mode="outline"),
    "E_ghost_cortex_positive": dict(Z, cortex=cortex, center=None, vmin=14, colorbar_label="z (2-back > 0-back)"),
}

for name, kw in PANELS.items():
    fig, _ = glass(zmap, template, **kw)
    save(fig, OUT / f"{name}.pdf")
    save(fig, OUT / f"{name}.png", dpi=600)
    print(name, "done")
