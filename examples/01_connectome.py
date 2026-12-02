"""Connectome

Positive (red) and negative (blue) edges of a CPM-like result on three
views. Grey nodes are sized by degree; the hubs carry their network colour.
"""
import brainfig as bf

edges = bf.datasets.demo_edges()  # (400, 400), non-zero = selected edges
fig, axes = bf.connectome(edges, "schaefer400")
