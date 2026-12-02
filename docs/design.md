# Design

brainfig was designed plot by plot: each plot was rendered in several
versions on real data, rated, refined over two to three rounds, and then
frozen with reference-image tests, so later changes cannot alter it by
accident.

## Shared rules

- **Print first.** Widths in mm (`bf.SINGLE` 89, `bf.ONE_HALF` 120,
  `bf.DOUBLE` 183), Lato 5–6 pt, lines 0.15–0.9 pt. Text stays editable in
  PDFs; dense brains are rasterized at 600 dpi inside the vector file.
- **Red means positive.** Positive values use a white-to-red ramp, negative
  values white-to-blue; diverging maps join them through white at 0.
- **Weak fades, strong stands out.** Edges are drawn weakest first, with
  width and opacity growing with strength.
- **Thresholds are visible.** Hidden values stay grey, and colorbars grey
  out the same band.
- **The data decide what is shown.** Connectome, chord and matrix draw
  exactly the non-zero entries you pass; the analysis selects edges, not the
  plot.
- **One look across plots.** The same network colours, grey nodes sized by
  degree, colorbars and legends everywhere.

## Per plot

| Plot | Defaults |
|---|---|
| `connectome` | three views on filled MNI silhouettes; hubs (top 5% by degree) in network colour; unconnected regions hidden; brains no larger than at 120 mm |
| `chord` | left hemisphere left, right mirrored, front at the top; network-coloured ring; long edges bundled; 5 hubs named |
| `matrix` | sparse results: edge counts per network pair, one triangle per sign; dense matrices: lower triangle, diverging |
| `surface` | folded fsLR midthickness, matte lighting, two-tone grey from sulcal depth, four views |
| `slices` | white background, soft-grey template cropped to the brain, coordinates under each slice |
| `glass` | strongest voxel per line of sight on a faint folded cortex, smooth cluster edges |
