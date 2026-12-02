"""Build brainfig/data/registry.json: download every fetchable file once and
record its SHA-256. Re-run when adding data sources.

    .venv/bin/python dev/build_registry.py
"""

import json
from pathlib import Path

from brainfig.data import cache_dir, download, sha256

CBIG = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
        "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations")
TF = "https://templateflow.s3.amazonaws.com"

SOURCES = {}

# MNI152NLin2009cAsym template (TemplateFlow)
for name in ("tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz", "tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz"):
    SOURCES[f"mni/{name}"] = f"{TF}/tpl-MNI152NLin2009cAsym/{name}"

# fsLR-32k surfaces and medial-wall masks (TemplateFlow)
for h in ("L", "R"):
    for surf in ("inflated", "midthickness", "veryinflated"):
        name = f"tpl-fsLR_den-32k_hemi-{h}_{surf}.surf.gii"
        SOURCES[f"fslr/{name}"] = f"{TF}/tpl-fsLR/{name}"
    name = f"tpl-fsLR_hemi-{h}_den-32k_desc-nomedialwall_dparc.label.gii"
    SOURCES[f"fslr/{name}"] = f"{TF}/tpl-fsLR/{name}"

# Schaefer 2018: centroids (FSL MNI152 1 mm) and fsLR-32k labels (CBIG)
for n in range(100, 1001, 100):
    for k in (7, 17):
        c = f"Schaefer2018_{n}Parcels_{k}Networks_order_FSLMNI152_1mm.Centroid_RAS.csv"
        SOURCES[f"schaefer/{c}"] = f"{CBIG}/MNI/Centroid_coordinates/{c}"
        d = f"Schaefer2018_{n}Parcels_{k}Networks_order.dlabel.nii"
        SOURCES[f"schaefer/{d}"] = f"{CBIG}/HCP/fslr32k/cifti/{d}"

# Spheres for moving fsaverage labels onto fsLR-32k (TemplateFlow)
for h in ("L", "R"):
    name = f"tpl-fsLR_space-fsaverage_hemi-{h}_den-32k_sphere.surf.gii"
    SOURCES[f"fslr/{name}"] = f"{TF}/tpl-fsLR/{name}"
    name = f"tpl-fsaverage_hemi-{h}_den-164k_sphere.surf.gii"
    SOURCES[f"fsaverage/{name}"] = f"{TF}/tpl-fsaverage/{name}"
    # Desikan-Killiany (curated aparc) and Destrieux 2009 on fsaverage (TemplateFlow)
    for atlas in ("Desikan2006_seg-aparc_desc-curated", "Destrieux2009"):
        name = f"tpl-fsaverage_hemi-{h}_den-164k_atlas-{atlas}_dseg.label.gii"
        SOURCES[f"fsaverage/{name}"] = f"{TF}/tpl-fsaverage/{name}"

# Glasser HCP-MMP1.0 with Cole-Anticevic networks (ColeLab; non-commercial license)
COLE = "https://raw.githubusercontent.com/ColeLab/ColeAnticevicNetPartition/master"
for name in ("CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR.dlabel.nii",
             "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR_LabelKey.txt",
             "network_labelfile.txt", "LICENSE"):
    SOURCES[f"glasser/{name}"] = f"{COLE}/{name}"

# Tian subcortex S1-S4 (yetianmed/subcortex)
TIAN = "https://raw.githubusercontent.com/yetianmed/subcortex/master/Group-Parcellation/3T/Subcortex-Only"
for k in (1, 2, 3, 4):
    for suffix in ("2009cAsym.nii.gz", "label.txt", "COG.txt"):
        name = f"Tian_Subcortex_S{k}_3T_{suffix}"
        SOURCES[f"tian/{name}"] = f"{TIAN}/{name}"

# Demo data for the examples and the gallery
SOURCES["demo/schaefer_400_mean_connectivity_matrix.csv"] = (
    "https://raw.githubusercontent.com/MICA-MNI/BrainSpace/master/brainspace/datasets/matrices/main_group/"
    "schaefer_400_mean_connectivity_matrix.csv")  # HCP group-average functional connectivity (BrainSpace, BSD)
SOURCES["demo/hcp_wm_2bk-0bk_zstat.nii.gz"] = (
    "https://neurovault.org/media/images/457/tfMRI_WM_2BK-0BK_zstat1.nii.gz")  # NeuroVault image 3190 (CC0)


def main():
    out = Path(__file__).parents[1] / "brainfig" / "data" / "registry.json"
    reg = json.loads(out.read_text()) if out.exists() else {}
    total = 0
    for key, url in SOURCES.items():
        path = cache_dir() / key
        if not (path.exists() and key in reg and reg[key]["url"] == url and sha256(path) == reg[key]["sha256"]):
            print("downloading", key)
            download(url, path)
        reg[key] = {"url": url, "sha256": sha256(path)}
        total += path.stat().st_size
    out.write_text(json.dumps(dict(sorted(reg.items())), indent=1) + "\n")
    print(f"{len(reg)} files, {total / 1e6:.1f} MB in {cache_dir()}")


if __name__ == "__main__":
    main()
