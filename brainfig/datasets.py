"""Ready-to-use atlases, cortex and template, downloaded on first use.

    atlas = bf.atlas("schaefer400")      # 7 networks; "schaefer400_17" for 17
    cortex = bf.cortex()                 # folded fsLR-32k midthickness
    template = bf.template()             # MNI152NLin2009cAsym 1 mm
"""

import re
from functools import lru_cache

import nibabel as nib
import numpy as np

from . import colors as C
from .atlases import Atlas, schaefer_from_centroid_csv
from .data import cache_dir, fetch

YEO17_NAMES = {
    "VisCent": ("Visual central", "VIS-C"), "VisPeri": ("Visual peripheral", "VIS-P"),
    "SomMotA": ("Somatomotor A", "SMN-A"), "SomMotB": ("Somatomotor B", "SMN-B"),
    "DorsAttnA": ("Dorsal attention A", "DAN-A"), "DorsAttnB": ("Dorsal attention B", "DAN-B"),
    "SalVentAttnA": ("Ventral attention A", "VAN-A"), "SalVentAttnB": ("Ventral attention B", "VAN-B"),
    "LimbicA": ("Limbic A", "LIM-A"), "LimbicB": ("Limbic B", "LIM-B"),
    "ContA": ("Control A", "FPN-A"), "ContB": ("Control B", "FPN-B"), "ContC": ("Control C", "FPN-C"),
    "DefaultA": ("Default mode A", "DMN-A"), "DefaultB": ("Default mode B", "DMN-B"),
    "DefaultC": ("Default mode C", "DMN-C"), "TempPar": ("Temporal parietal", "TP"),
}


def _muted(rgb, amount=0.22):
    """Pull a saturated label colour towards the node grey, for print."""
    from matplotlib.colors import to_hex, to_rgb

    grey = np.array(to_rgb(C.NODE_GREY))
    return to_hex((1 - amount) * np.array(rgb[:3]) + amount * grey)


@lru_cache(maxsize=None)
def schaefer(n=400, networks=7):
    """Schaefer 2018 parcellation: centroids, Yeo networks and fsLR-32k labels."""
    from .surfaces import schaefer_vertex_labels

    if n not in range(100, 1001, 100) or networks not in (7, 17):
        raise ValueError(f"Schaefer atlases come in 100..1000 regions (steps of 100) with 7 or 17 networks, "
                         f"not {n} regions / {networks} networks.")
    stem = f"Schaefer2018_{n}Parcels_{networks}Networks_order"
    a = schaefer_from_centroid_csv(fetch(f"schaefer/{stem}_FSLMNI152_1mm.Centroid_RAS.csv"),
                                   name=f"schaefer{n}" + ("" if networks == 7 else "_17"))
    dlabel = fetch(f"schaefer/{stem}.dlabel.nii")
    a.surface_labels = schaefer_vertex_labels(dlabel)
    if networks == 17:
        table = nib.load(dlabel).header.get_axis(0).label[0]
        colors = {}
        for k, (name, rgba) in sorted(table.items()):
            if k > 0:
                colors.setdefault(name.split("_")[2], _muted(rgba))
        a = Atlas(a.name, a.labels, group_colors=colors,
                  group_names={g: v[0] for g, v in YEO17_NAMES.items()},
                  group_abbr={g: v[1] for g, v in YEO17_NAMES.items()},
                  surface_labels=a.surface_labels)
    return a


def atlas(name):
    """An atlas by name, e.g. "schaefer400", "schaefer200_17"."""
    if isinstance(name, Atlas):
        return name
    key = str(name).lower().replace(" ", "")
    m = re.fullmatch(r"schaefer(\d+)(?:[_-]?(7|17)(?:networks?)?)?", key)
    if m:
        return schaefer(int(m.group(1)), int(m.group(2) or 7))
    raise ValueError(f"Unknown atlas '{name}'. Available: schaefer100 ... schaefer1000 (add _17 for 17 networks).")


@lru_cache(maxsize=None)
def cortex(surface="midthickness"):
    """fsLR-32k cortex (``"midthickness"``, ``"inflated"`` or ``"veryinflated"``) with sulcal depth."""
    from .plots.surface import Cortex

    for h in ("L", "R"):
        for s in {surface, "midthickness", "inflated"}:
            fetch(f"fslr/tpl-fsLR_den-32k_hemi-{h}_{s}.surf.gii")
        fetch(f"fslr/tpl-fsLR_hemi-{h}_den-32k_desc-nomedialwall_dparc.label.gii")
    return Cortex.from_folder(cache_dir() / "fslr", surface)


@lru_cache(maxsize=None)
def template():
    """MNI152NLin2009cAsym 1 mm T1 and brain mask."""
    from .volumes import MASK, TEMPLATE, Template

    fetch(f"mni/{TEMPLATE}")
    fetch(f"mni/{MASK}")
    return Template.from_folder(cache_dir() / "mni")
