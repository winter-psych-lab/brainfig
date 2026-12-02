"""Positive minus negative edges

Rosenberg-style summary: one triangle of positive minus negative edge
counts per network pair.
"""
import brainfig as bf

edges = bf.datasets.demo_edges()
fig, ax = bf.matrix(edges, "schaefer400", level="network", reduce="difference")
