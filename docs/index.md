# brainfig

Publication-quality brain plots with minimal code. One line per plot, sized
for print (mm, 5–7 pt Lato, editable text in PDFs), and one visual language
across connectomes, chord plots, matrices, cortical maps, slices and glass
brains.

![A complete figure](gallery/images/14_figure.png)

## Install

```bash
pip install git+https://github.com/winter-psych-lab/brainfig
```

Python 3.10 or newer. Atlases, the cortex and the MNI template are
downloaded on first use (checksummed, cached in `~/.cache/brainfig`; set
`BRAINFIG_DATA` to use another folder).

## Quick start

```python
import brainfig as bf

edges = ...                                   # (400, 400): e.g. CPM masks x weights
bf.connectome(edges, "schaefer400")
bf.chord(edges, "schaefer400")
bf.matrix(edges, "schaefer400")
bf.surface(values, "schaefer400")             # one value per region
bf.slices("zstat.nii.gz", threshold=3.1)      # any MNI-space stat map
bf.glass("zstat.nii.gz", threshold=3.1)

fig, axes = bf.connectome(edges, "schaefer400")
bf.save(fig, "figure.pdf")                    # vector PDF, brains rasterized at 600 dpi
```

Combine plots into one figure with panel letters:

```python
fig = bf.Figure(width=bf.DOUBLE)              # 183 mm
fig.row(bf.panel(bf.connectome, edges, "schaefer400", width=120),
        bf.panel(bf.chord, edges, "schaefer400", legends=False))
fig.save("figure2.pdf")
```

See the [gallery](gallery/index.md) for every plot with its code.
