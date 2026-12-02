"""Network edge counts

For a sparse result, matrix() counts edges per pair of networks: one lower
triangle per sign, one shared scale.
"""
import brainfig as bf

edges = bf.datasets.demo_edges()
fig, axes = bf.matrix(edges, "schaefer400")
