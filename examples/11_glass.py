"""Glass brain

The strongest voxel along each line of sight, on a faint folded cortex
that shows which gyrus each cluster sits on.
"""
import brainfig as bf

zmap = bf.datasets.demo_stat_map()
fig, axes = bf.glass(zmap, threshold=14, colorbar_label="z")
