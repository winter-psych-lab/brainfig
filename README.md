# brainfig

Publication-quality brain plots with minimal code: print sizes in mm,
5–7 pt Lato, editable text in PDFs, and one visual language across
connectomes, chord plots, matrices, cortical maps, slices and glass brains.

**Documentation and gallery:** https://winter-psych-lab.github.io/brainfig/

```bash
pip install git+https://github.com/winter-psych-lab/brainfig
```

| Plot | Status |
|---|---|
| `connectome`, `chord`, `matrix` | frozen |
| `surface`, `slices`, `glass` | frozen |
| multi-panel `Figure` | frozen |

Every plot was designed in rounds of rendered variants on real data until it
looked right, then frozen with reference-image tests.

## Quick start

Atlases, the cortex and the MNI template are downloaded on first use,
checked against stored checksums, and cached in `~/.cache/brainfig`
(set `BRAINFIG_DATA` to use another folder).

```python
import brainfig as bf

bf.connectome(edges, "schaefer400")          # (400, 400) edges, e.g. CPM masks x weights
bf.chord(edges, "schaefer400")
bf.matrix(edges, "schaefer400")
bf.surface(values, "schaefer400")            # one value per region
bf.slices("zstat.nii.gz", threshold=3.1)     # any MNI-space stat map
bf.glass("zstat.nii.gz", threshold=3.1)
```

| Atlas | Name | Regions | Groups | Source |
|---|---|---|---|---|
| Schaefer 2018 | `"schaefer100"` … `"schaefer1000"`, `_17` for 17 networks | 100–1000 | Yeo 7 / 17 networks | CBIG |
| Tian 2020 subcortex | `"tian_s1"` … `"tian_s4"` | 16–54 | structures | yetianmed/subcortex |
| Desikan-Killiany | `"desikan"` | 68 | lobes | TemplateFlow fsaverage, moved to fsLR |
| Destrieux 2009 | `"destrieux"` | 148 | lobes | TemplateFlow fsaverage, moved to fsLR |
| Glasser HCP-MMP1.0 | `"glasser"` | 360 | Cole-Anticevic networks | ColeLab (non-commercial license) |

Combine atlases with `+`, e.g. `"schaefer400+tian_s2"` (432 regions, cortex
first). Your own atlas works too: wrap it in `bf.Atlas`.

## Connectome

Pass the edges your analysis selected, e.g. CPM positive/negative masks
multiplied by their weights. Every non-zero entry is drawn.

```python
import numpy as np
import brainfig as bf

atlas = bf.schaefer_from_centroid_csv(
    "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_1mm.Centroid_RAS.csv"
)
edges = pos_mask * weights - neg_mask * weights  # (400, 400), symmetric

fig, axes = bf.connectome(edges, atlas)               # 120 mm, three views
bf.save(fig, "connectome.pdf")
bf.save(fig, "connectome.png", dpi=600)
```

Defaults:

- **Views:** sagittal, coronal and axial at one shared scale, on a filled
  MNI silhouette.
- **Colours:** positive edges on a white→red ramp, negative edges on
  white→blue; red always means positive. Weak edges fade and strong edges
  are drawn on top.
- **Nodes:** grey and sized by degree. The hubs (top 5% by degree) take
  their network colour, and regions without edges are hidden.
- **Sizing:** brains never grow beyond their 120 mm size; wider figures get
  margins. Use `width=bf.SINGLE` (89 mm), `bf.ONE_HALF` (120 mm) or
  `bf.DOUBLE` (183 mm).

## Chord

The CPM circle plot. Like the connectome, it draws every non-zero entry.

```python
fig, ax = bf.chord(edges, atlas)                       # 89 mm, region level
fig, axes = bf.chord(edges, atlas, level="network",    # one circle per sign
                     width=bf.ONE_HALF)
```

Defaults:

- **Layout:** left hemisphere on the left, right mirrored, front of the
  brain at the top. Networks run front to back (a fixed order for Yeo-7),
  on a ring in network colours with short labels.
- **Edges:** red/blue ramps as in the connectome. Long edges are bundled
  by network; short ones arc along the rim.
- **Nodes:** grey and sized by degree. The 5 regions with the most edges
  are named (`hub_labels=`).
- **Network level:** one ribbon per network pair, coloured by its busier
  network. Ribbon width is the number of edges, on one scale for both
  circles.

## Matrix

```python
fig, axes = bf.matrix(edges, atlas)                    # sparse result: network counts
fig, ax = bf.matrix(fc, atlas)                         # dense matrix: region level
fig, ax = bf.matrix(edges, atlas, reduce="difference", level="network")
fig, axes = bf.matrix(edges, atlas, normalise="share")
```

Defaults:

- **Order:** networks in the atlas' standard order (Schaefer: VIS … DMN),
  with both hemispheres together. Network colour strips and short labels
  run along the edges.
- **Sparse results** (e.g. CPM edges): one lower triangle per sign at
  network level, with edge counts in the cells and one shared scale.
  `reduce="difference"` gives positive minus negative in one triangle.
  `normalise="share"` gives the percentage of possible region pairs, so
  large networks are not favoured.
- **Dense matrices:** the region level, lower triangle, on a diverging
  red/blue scale centred at 0.

## Surface

One value per region, painted onto the folded fsLR-32k cortex in a row of
four views (left lateral, left medial, right medial, right lateral).

```python
from brainfig.surfaces import schaefer_vertex_labels

atlas.surface_labels = schaefer_vertex_labels("Schaefer2018_400Parcels_7Networks_order.dlabel.nii")
cortex = bf.Cortex.from_folder("fslr/")                  # folded midthickness
fig, axes = bf.surface(values, atlas, cortex)            # sequential: house red
fig, axes = bf.surface(gradient, atlas, cortex, center=0, threshold=0.5)
```

Defaults:

- **Rendering:** pure matplotlib with matte lighting, on a two-tone grey
  base from sulcal depth. The brains are rasterized at 600 dpi inside a
  vector PDF.
- **Colours:** house red for sequential maps and blue–white–red with
  `center=`.
- **Threshold:** `threshold=` keeps regions grey and greys out the same band
  in the colorbar. Thresholded sequential maps start darker, so they
  stand out from the grey brain.
- **Options:** `outline="white"` draws region borders.
  `Cortex.from_folder(..., "inflated")` gives the inflated surface.

The surface files are TemplateFlow's `tpl-fsLR` (`*_den-32k_*` surfaces and
`desc-nomedialwall` masks). The Schaefer labels are CBIG's fsLR-32k `.dlabel.nii`.
Automatic download comes later.

## Multi-panel figures

```python
fig = bf.Figure(width=bf.DOUBLE)
fig.row(bf.panel(bf.connectome, edges, atlas, width=120),
        bf.panel(bf.chord, edges, atlas, legends=False))
fig.row(bf.panel(bf.surface, values, atlas, cortex, width=120),
        bf.panel(bf.matrix, edges, atlas))
fig.save("figure2.pdf")
```

- **Layout:** each panel is measured first, then drawn into its own
  rectangle of one shared figure. Panels are top-aligned within a row and
  get bold lowercase letters (8 pt). Every plot keeps its print sizes.
- **Widths:** fixed (`width=` in mm), or the remaining space of a row is
  shared evenly.
- **Height matching:** a chord next to a shorter panel shrinks to the same
  height, down to a 34 mm circle. Below 40 mm it drops its hub labels.
- **`legends=False`:** works on any plot and removes its colorbars and
  legends, plus the space they took. Use it to avoid repeating a legend
  that another panel already shows.

## Slices

A row of template slices with a voxel-wise stat map on top.

```python
template = bf.Template.from_folder("mni/")             # MNI152NLin2009cAsym 1 mm
fig, axes = bf.slices("zstat.nii.gz", template, threshold=3.1)             # 7 axial slices
fig, axes = bf.slices("zstat.nii.gz", template, view="coronal", contour=True)
fig, axes = bf.slices("zstat.nii.gz", template, view="sagittal", cuts=[-40, -4, 40])
```

Defaults:

- **Resampling:** any MNI-space image is resampled smoothly onto the 1 mm
  template, so it never looks blocky, and cropped to the brain (no skull).
- **Display:** a soft-grey template on white, with the coordinate under
  each slice.
- **Colours:** house blue–white–red centred at 0, with a greyed threshold
  band in the colorbar; `center=None` gives one-sided maps on the red
  ramp. Colorbar ends are rounded outward to two digits (±21.58 → ±22).
- **Outlines:** `contour=True` draws cluster outlines with a small line key
  instead of filled colour.

The template files are TemplateFlow's `tpl-MNI152NLin2009cAsym`
(`res-01_T1w` and `res-01_desc-brain_mask`).

## Glass brain

The strongest voxel along each line of sight, on the connectome's brain
silhouettes.

```python
fig, axes = bf.glass("zstat.nii.gz", template, threshold=3.1, cortex=cortex)
```

- **Cortex:** with `cortex=` (recommended) a very faint folded surface sits
  under the clusters, showing which gyrus each one is on.
- **Signs:** signed maps keep the sign of the strongest voxel; `center=None`
  gives one-sided maps on the red ramp.
- **Edges:** cluster edges are refined to 1/3 mm, so they are smooth.
- **Outlines:** `mode="outline"` draws cluster outlines with a line key.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest                     # behaviour tests + reference images
.venv/bin/python docs/build.py && .venv/bin/mkdocs serve   # gallery + docs
.venv/bin/python -m build && .venv/bin/twine check dist/*  # package
```

Reference images live in `tests/baseline/`. They depend on the FreeType
build behind matplotlib, so they are compared on the development machine;
GitHub Actions runs every other test with `BRAINFIG_SKIP_IMAGE_COMPARE=1`.
Regenerate them with `BRAINFIG_UPDATE_BASELINE=1` after an intended visual
change. `dev/build_registry.py` refreshes the download registry, and the
`dev/*round*.py` scripts re-create the design rounds.

## License

BSD-3-Clause. The bundled Lato font is under the SIL Open Font License.
Atlases and templates are downloaded from their sources, not redistributed;
see [Atlases and data](https://winter-psych-lab.github.io/brainfig/atlases/)
for their licenses and citations (the Glasser / Cole-Anticevic files are
non-commercial).
