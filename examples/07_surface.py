"""Cortical surface map

One value per region painted onto the folded cortex, four views. Here: the
mean positive connectivity of each Schaefer region.
"""
import numpy as np

import brainfig as bf

fc = bf.datasets.demo_connectivity()
strength = np.where(fc > 0, fc, 0).mean(1)
fig, axes = bf.surface(strength, "schaefer400", colorbar_label="Mean connectivity (r)")
