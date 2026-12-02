"""Cortex and subcortex together

Combine atlases with "+": Schaefer-400 cortex and the Tian subcortex
(432 regions). Subcortical structures join the chord ring and the legend.
"""
import numpy as np

import brainfig as bf
from brainfig.plots.connectome import select_edges

rng = np.random.default_rng(0)
m = rng.normal(size=(432, 432))
m = (m + m.T) / 2
rows, cols, w = select_edges(m, top=120, signed=True)
edges = np.zeros_like(m)
edges[rows, cols] = edges[cols, rows] = w

fig = bf.Figure(width=bf.DOUBLE)
fig.row(bf.panel(bf.connectome, edges, "schaefer400+tian_s2", width=120),
        bf.panel(bf.chord, edges, "schaefer400+tian_s2", legends=False))
fig = fig.render()
