"""Chord plot

The same edges as a circle: left hemisphere on the left, right mirrored,
front of the brain at the top. Long edges are bundled by network; the five
regions with the most edges are named.
"""
import brainfig as bf

edges = bf.datasets.demo_edges()
fig, ax = bf.chord(edges, "schaefer400")
