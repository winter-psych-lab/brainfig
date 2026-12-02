"""Slices

A voxel-wise stat map on template slices: resampled smoothly to 1 mm,
cropped to the brain, coordinates under each slice.
"""
import brainfig as bf

zmap = bf.datasets.demo_stat_map()  # HCP working memory, 2-back minus 0-back
fig, axes = bf.slices(zmap, threshold=8, colorbar_label="z")
