"""Thresholded diverging map

Centred at 0 with blue-white-red; regions within the threshold stay grey,
and the colorbar greys out the same band.
"""
import numpy as np

import brainfig as bf

edges = bf.datasets.demo_edges()
balance = (edges > 0).sum(1) - (edges < 0).sum(1)  # positive minus negative degree
fig, axes = bf.surface(balance.astype(float), "schaefer400", center=0, threshold=1,
                       colorbar_label="Positive − negative degree")
