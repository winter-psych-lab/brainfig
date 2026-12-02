"""Connectivity matrix

A dense matrix (HCP group connectivity) at region level, ordered by
network, lower triangle on a diverging scale centred at 0.
"""
import brainfig as bf

fc = bf.datasets.demo_connectivity()
fig, ax = bf.matrix(fc, "schaefer400")
