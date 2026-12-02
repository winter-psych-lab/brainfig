# Atlases and data

Every atlas is addressed by name and downloaded on first use. Region data
can be an array in atlas order; plots check the length and say what is
missing.

| Atlas | Name | Regions | Groups | Source |
|---|---|---|---|---|
| Schaefer 2018 | `"schaefer100"` … `"schaefer1000"`, add `_17` for 17 networks | 100–1000 | Yeo 7 / 17 networks | [CBIG](https://github.com/ThomasYeoLab/CBIG) |
| Tian 2020 subcortex | `"tian_s1"` … `"tian_s4"` | 16–54 | structures | [yetianmed/subcortex](https://github.com/yetianmed/subcortex) |
| Desikan-Killiany | `"desikan"` | 68 | lobes | [TemplateFlow](https://www.templateflow.org) fsaverage, moved to fsLR-32k |
| Destrieux 2009 | `"destrieux"` | 148 | lobes | TemplateFlow fsaverage, moved to fsLR-32k |
| Glasser HCP-MMP1.0 | `"glasser"` | 360 | Cole-Anticevic networks | [ColeLab](https://github.com/ColeLab/ColeAnticevicNetPartition) |

Combine atlases with `+`, e.g. `"schaefer400+tian_s2"` (cortex first).
Your own atlas: build a `bf.Atlas` from a table with `name`, `hemi`,
`network`, `x`, `y`, `z` (MNI mm).

!!! note "Licenses"
    brainfig downloads these files for you; it does not redistribute them.
    The Glasser files from ColeLab are licensed for **non-commercial use**.
    Please cite the atlases you use.

## Surfaces and template

- Cortex: fsLR-32k midthickness (folded, default), inflated and very
  inflated surfaces from TemplateFlow `tpl-fsLR`; sulcal depth is computed
  from the midthickness-to-inflated displacement.
- Template: MNI152NLin2009cAsym 1 mm T1 and brain mask from TemplateFlow.
- Desikan-Killiany and Destrieux are moved from fsaverage to fsLR-32k by
  nearest vertex on the registered spheres; region centroids are mean
  midthickness positions.

## Demo data

- `bf.datasets.demo_connectivity()`: HCP group-average functional
  connectivity on Schaefer-400, from [BrainSpace](https://github.com/MICA-MNI/BrainSpace).
- `bf.datasets.demo_edges()`: a CPM-like result derived from it (each
  region's strongest positive and negative connection, 75 + 75 edges).
- `bf.datasets.demo_stat_map()`: HCP working memory 2-back minus 0-back
  group z-map ([NeuroVault 3190](https://neurovault.org/images/3190/)).

## Citations

- Schaefer A et al. (2018) Cerebral Cortex 28:3095–3114.
- Yeo BTT et al. (2011) Journal of Neurophysiology 106:1125–1165.
- Tian Y et al. (2020) Nature Neuroscience 23:1421–1432.
- Desikan RS et al. (2006) NeuroImage 31:968–980.
- Destrieux C et al. (2010) NeuroImage 53:1–15.
- Glasser MF et al. (2016) Nature 536:171–178.
- Ji JL et al. (2019) NeuroImage 185:35–57 (Cole-Anticevic networks).
- Ciric R et al. (2022) Nature Methods 19:1568–1571 (TemplateFlow).
