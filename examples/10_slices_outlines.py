"""Slices with cluster outlines

contour=True outlines the clusters so the anatomy underneath stays visible.
"""
import brainfig as bf

zmap = bf.datasets.demo_stat_map()
fig, axes = bf.slices(zmap, view="coronal", threshold=8, contour=True, colorbar_label="z")
