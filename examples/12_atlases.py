"""Other atlases

The same plots work with every built-in atlas. Here the front-to-back
position of each region, on Desikan-Killiany, Destrieux and Glasser.
"""
import brainfig as bf

fig = bf.Figure(width=bf.DOUBLE)
for name in ["desikan", "destrieux", "glasser"]:
    atlas = bf.atlas(name)
    fig.row(bf.panel(bf.surface, atlas.xyz[:, 1], atlas, colorbar_label=f"{name}: y (mm)"))
fig = fig.render()
