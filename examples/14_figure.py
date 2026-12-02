"""A complete figure

Four plots of one result in a double-column figure with panel letters.
legends=False avoids repeating a legend another panel already shows.
"""
import brainfig as bf

edges = bf.datasets.demo_edges()
balance = ((edges > 0).sum(1) - (edges < 0).sum(1)).astype(float)

fig = bf.Figure(width=bf.DOUBLE)
fig.row(bf.panel(bf.connectome, edges, "schaefer400", width=120),
        bf.panel(bf.chord, edges, "schaefer400", legends=False))
fig.row(bf.panel(bf.surface, balance, "schaefer400", center=0, threshold=1,
                 colorbar_label="Positive − negative degree", width=120),
        bf.panel(bf.matrix, edges, "schaefer400", level="network", reduce="difference"))
fig = fig.render()
