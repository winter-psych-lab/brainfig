"""Chord plot, network level

One ribbon per pair of networks, one circle per sign. Ribbon width is the
number of edges, on the same scale in both circles.
"""
import brainfig as bf

edges = bf.datasets.demo_edges()
fig, axes = bf.chord(edges, "schaefer400", level="network", width=bf.ONE_HALF)
