# brainfig

Publication-quality brain plots with minimal code: print sizes in mm,
5–7 pt Lato, editable text in PDFs, and one visual language across plots.

Early development. Each plot is designed in rounds of rendered variants
until it looks right, then frozen:

| Plot | Status |
|---|---|
| `connectome` | frozen (design rounds 1–3) |
| `chord` | in design |
| `matrix`, `surface` | planned |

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

## Development

```bash
python -m venv --system-site-packages .venv
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
```

Reference images live in `tests/baseline/`. Regenerate them with
`BRAINFIG_UPDATE_BASELINE=1` after an intended visual change. The
`dev/round*.py` scripts re-create the design rounds; they need the HCP group
connectivity and Schaefer centroid files in `dev/data/` (not in the repo).
