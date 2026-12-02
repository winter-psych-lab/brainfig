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
        from .surfaces import load_cifti

        table = load_cifti(dlabel).header.get_axis(0).label[0]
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
    """An atlas by name: "schaefer100".."schaefer1000" (add "_17" for 17
    networks), "tian_s1".."tian_s4", "desikan", "destrieux", "glasser";
    combine with "+", e.g. "schaefer400+tian_s2"."""
    if isinstance(name, Atlas):
        return name
    key = str(name).lower().replace(" ", "")
    if "+" in key:
        return combine(*(atlas(part) for part in key.split("+")))
    m = re.fullmatch(r"schaefer(\d+)(?:[_-]?(7|17)(?:networks?)?)?", key)
    if m:
        return schaefer(int(m.group(1)), int(m.group(2) or 7))
    m = re.fullmatch(r"tian[_-]?s?([1-4])", key)
    if m:
        return tian(int(m.group(1)))
    if key in ("desikan", "dk", "aparc", "desikan-killiany"):
        return desikan()
    if key in ("destrieux", "a2009s", "aparc.a2009s"):
        return destrieux()
    if key in ("glasser", "hcpmmp", "hcp-mmp", "mmp"):
        return glasser()
    raise ValueError(f"Unknown atlas '{name}'. Available: schaefer100 ... schaefer1000 (add _17 for 17 "
                     f"networks), tian_s1 ... tian_s4, desikan, destrieux, glasser; combine with '+'.")


# ---------------------------------------------------------------- surface atlases

LOBES = {
    "frontal": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal",
                "precentral", "paracentral", "frontalpole"],
    "insula": ["insula"],
    "cingulate": ["rostralanteriorcingulate", "caudalanteriorcingulate", "posteriorcingulate", "isthmuscingulate"],
    "temporal": ["superiortemporal", "middletemporal", "inferiortemporal", "bankssts", "fusiform",
                 "transversetemporal", "entorhinal", "temporalpole", "parahippocampal"],
    "parietal": ["superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"],
    "occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
}
LOBE_COLORS = {"frontal": "#c4505c", "insula": "#c37ad3", "cingulate": "#df9a3e", "temporal": "#3d8a57",
               "parietal": "#5a8fbd", "occipital": "#8759a3"}
LOBE_ABBR = {"frontal": "FRO", "insula": "INS", "cingulate": "CIN", "temporal": "TEM", "parietal": "PAR",
             "occipital": "OCC"}


def _fsaverage_on_fslr(key):
    """Per-vertex labels of an fsaverage-164k atlas moved onto fsLR-32k
    (nearest vertex on the registered spheres), plus its label names."""
    from scipy.spatial import cKDTree

    out, names = {}, {}
    for h in ("L", "R"):
        src = nib.load(fetch(f"fsaverage/tpl-fsaverage_hemi-{h}_den-164k_sphere.surf.gii")).darrays[0].data
        dst = nib.load(fetch(f"fslr/tpl-fsLR_space-fsaverage_hemi-{h}_den-32k_sphere.surf.gii")).darrays[0].data
        g = nib.load(fetch(f"fsaverage/tpl-fsaverage_hemi-{h}_den-164k_atlas-{key}_dseg.label.gii"))
        labels = np.asarray(g.darrays[0].data).astype(int)
        _, nearest = cKDTree(src).query(dst)
        out[h] = labels[nearest]
        names.update(g.labeltable.get_labels_as_dict())
    return out, names


def _centroids(vertex_labels, n):
    """Mean midthickness position (MNI mm) of each region's vertices."""
    mids = {h: nib.load(fetch(f"fslr/tpl-fsLR_den-32k_hemi-{h}_midthickness.surf.gii")).darrays[0].data
            for h in ("L", "R")}
    xyz = np.full((n, 3), np.nan)
    for h, lab in vertex_labels.items():
        for r in np.unique(lab[lab > 0]):
            xyz[r - 1] = mids[h][lab == r].mean(0)
    return xyz


def _surface_atlas(name, raw, raw_names, group_of, colors, names, abbr, order):
    """Number regions 1..N (left then right) from per-hemisphere raw labels."""
    import pandas as pd

    rows, surface_labels = [], {}
    for h in ("L", "R"):
        lab = raw[h]
        present = [k for k in sorted(raw_names) if k > 0 and (lab == k).any()]
        new = np.zeros_like(lab)
        for k in present:
            rows.append((raw_names[k], h, group_of(raw_names[k])))
            new[lab == k] = len(rows)
        surface_labels[h] = new
    xyz = _centroids(surface_labels, len(rows))
    labels = pd.DataFrame({"name": [f"{'LH' if h == 'L' else 'RH'}_{n}" for n, h, _ in rows],
                           "hemi": [h for _, h, _ in rows], "network": [g for _, _, g in rows],
                           "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]})
    return Atlas(name, labels, group_colors=colors, group_names=names, group_abbr=abbr, group_order=order,
                 surface_labels=surface_labels)


@lru_cache(maxsize=None)
def desikan():
    """Desikan-Killiany (FreeSurfer aparc, 68 regions) on fsLR-32k, grouped by lobe."""
    lobe_of = {r: lobe for lobe, rs in LOBES.items() for r in rs}
    raw, raw_names = _fsaverage_on_fslr("Desikan2006_seg-aparc_desc-curated")
    return _surface_atlas("desikan", raw, raw_names, lambda r: lobe_of.get(r, "other"), dict(LOBE_COLORS),
                          {k: k.capitalize() for k in LOBES}, dict(LOBE_ABBR), list(LOBES))


@lru_cache(maxsize=None)
def destrieux():
    """Destrieux 2009 (FreeSurfer aparc.a2009s, 148 regions) on fsLR-32k; each
    region gets the lobe of the Desikan-Killiany regions it overlaps most."""
    raw, raw_names = _fsaverage_on_fslr("Destrieux2009")
    dk = desikan()
    lobe_votes = {}
    for h in ("L", "R"):
        dk_lobe = np.array([""] + list(dk.labels["network"]), dtype=object)[dk.surface_labels[h]]
        for k in np.unique(raw[h][raw[h] > 0]):
            v = dk_lobe[(raw[h] == k) & (dk_lobe != "")]
            if len(v):
                vals, counts = np.unique(v, return_counts=True)
                lobe_votes.setdefault(raw_names[k], []).append(vals[counts.argmax()])
    lobe_of = {r: max(set(v), key=v.count) for r, v in lobe_votes.items()}
    return _surface_atlas("destrieux", raw, raw_names, lambda r: lobe_of.get(r, "other"), dict(LOBE_COLORS),
                          {k: k.capitalize() for k in LOBES}, dict(LOBE_ABBR), list(LOBES))


CAB_ABBR = {"Visual1": "VIS1", "Visual2": "VIS2", "Somatomotor": "SMN", "Cingulo-Opercular": "CON",
            "Dorsal-attention": "DAN", "Language": "LAN", "Frontoparietal": "FPN", "Auditory": "AUD",
            "Default": "DMN", "Posterior-Multimodal": "PMM", "Ventral-Multimodal": "VMM", "Orbito-Affective": "ORA"}


@lru_cache(maxsize=None)
def glasser():
    """Glasser HCP-MMP1.0 (360 regions) with the Cole-Anticevic network partition.

    Files come from github.com/ColeLab/ColeAnticevicNetPartition (non-commercial
    license; they are downloaded, never redistributed by brainfig)."""
    import pandas as pd
    from matplotlib.colors import to_hex

    key = pd.read_csv(fetch("glasser/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt"),
                      sep="\t")
    key = key[key["LABEL"].str.contains("Ctx")].sort_values("KEYVALUE")
    lines = fetch("glasser/network_labelfile.txt").read_text().split("\n")
    net_rgb = {}
    for nm, vals in zip(lines[0::2], lines[1::2]):
        if nm.strip():
            parts = vals.split()
            net_rgb[nm.strip()] = (int(parts[0]), to_hex([int(c) / 255 for c in parts[1:4]]))
    order = sorted(net_rgb, key=lambda n: net_rgb[n][0])
    canonical = {n.lower(): n for n in order}  # the two files differ in case ("Dorsal-Attention")
    key["NETWORK"] = [canonical.get(n.lower(), n) for n in key["NETWORK"]]
    from .surfaces import load_cifti

    img = load_cifti(fetch("glasser/CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR.dlabel.nii"))
    data = np.asarray(img.dataobj)[0].astype(int)
    surface_labels = {}
    for nm, slc, bm in img.header.get_axis(1).iter_structures():
        if nm in ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT"):
            lab = np.zeros(bm.nvertices[nm], int)
            lab[bm.vertex] = data[slc]
            lab[lab > 360] = 0
            surface_labels["L" if nm.endswith("LEFT") else "R"] = lab
    xyz = _centroids(surface_labels, 360)
    labels = pd.DataFrame({
        "name": [f"{h}H_{g.split('_', 1)[1].replace('_ROI', '')}" for h, g in zip(key["HEMISPHERE"], key["GLASSERLABELNAME"])],
        "hemi": key["HEMISPHERE"].to_numpy(), "network": key["NETWORK"].to_numpy(),
        "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]})
    return Atlas("glasser", labels, group_colors={n: _muted(np.array([int(net_rgb[n][1][i:i + 2], 16) / 255 for i in (1, 3, 5)]))
                                                  for n in order},
                 group_names={n: n.replace("-", " ") for n in order}, group_abbr=dict(CAB_ABBR),
                 surface_labels=surface_labels)


# ---------------------------------------------------------------- subcortex

TIAN_STRUCTURES = {"HIP": "Hippocampus", "AMY": "Amygdala", "THA": "Thalamus", "NAc": "Nucleus accumbens",
                   "GP": "Globus pallidus", "PUT": "Putamen", "CAU": "Caudate"}
TIAN_COLORS = {"THA": "#8f6f5c", "CAU": "#5a8fbd", "PUT": "#4fa3a5", "GP": "#7f8c3a", "NAc": "#df9a3e",
               "HIP": "#c4505c", "AMY": "#8759a3"}


@lru_cache(maxsize=None)
def tian(scale=2):
    """Tian 2020 subcortex atlas, scale 1-4 (16, 32, 50 or 54 regions), grouped by structure."""
    import pandas as pd

    if scale not in (1, 2, 3, 4):
        raise ValueError(f"Tian subcortex scales are 1-4, not {scale}.")
    names = fetch(f"tian/Tian_Subcortex_S{scale}_3T_label.txt").read_text().split()
    cog = np.loadtxt(fetch(f"tian/Tian_Subcortex_S{scale}_3T_COG.txt"))
    structure = [re.sub(r"^[a-z]+", "", n).split("-")[0] for n in names]
    labels = pd.DataFrame({"name": names, "hemi": ["L" if n.endswith("-lh") else "R" for n in names],
                           "network": structure, "x": cog[:, 0], "y": cog[:, 1], "z": cog[:, 2]})
    present = [g for g in TIAN_COLORS if g in set(structure)]
    return Atlas(f"tian_s{scale}", labels, group_colors={g: TIAN_COLORS[g] for g in present},
                 group_names={g: TIAN_STRUCTURES[g] for g in present}, group_abbr={g: g.upper() for g in present},
                 group_order=["CAU", "NAc", "PUT", "GP", "AMY", "THA", "HIP"])


def combine(*atlases):
    """Concatenate atlases in order (e.g. cortex then subcortex): regions,
    group colours and surface labels; region numbers keep their position."""
    import pandas as pd

    labels = pd.concat([a.labels for a in atlases], ignore_index=True)
    colors, names, abbr, order = {}, {}, {}, []
    surface_labels, offset = None, 0
    for a in atlases:
        colors.update(a.group_colors)
        names.update(a.group_names)
        abbr.update(a.group_abbr)
        order += a.group_order or [g for g in a.group_colors if g not in order]
        if a.surface_labels is not None:
            if surface_labels is None:
                surface_labels = {h: np.zeros_like(v) for h, v in a.surface_labels.items()}
            for h, v in a.surface_labels.items():
                surface_labels[h] = np.where(v > 0, v + offset, surface_labels[h])
        offset += a.n_regions
    return Atlas("+".join(a.name for a in atlases), labels, group_colors=colors, group_names=names,
                 group_abbr=abbr, group_order=order, surface_labels=surface_labels)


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


# ---------------------------------------------------------------- demo data


def demo_connectivity():
    """HCP group-average functional connectivity on Schaefer-400 (7 networks),
    400 x 400, diagonal set to 0 (from BrainSpace)."""
    m = np.loadtxt(fetch("demo/schaefer_400_mean_connectivity_matrix.csv"), delimiter=",")
    np.fill_diagonal(m, 0)
    return m


def demo_edges(top=150):
    """A CPM-like result on Schaefer-400: each region's strongest positive and
    negative connection, then the ``top // 2`` strongest of each sign."""
    from .plots.connectome import select_edges

    fc = demo_connectivity()
    r, c, w = select_edges(fc, per_node=1, top=top, signed=True)
    out = np.zeros_like(fc)
    out[r, c] = out[c, r] = w
    return out


def demo_stat_map():
    """HCP working memory group z-map, 2-back minus 0-back (NeuroVault image 3190)."""
    return fetch("demo/hcp_wm_2bk-0bk_zstat.nii.gz")
