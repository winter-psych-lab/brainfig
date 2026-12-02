"""Mesh rendering for surface plots, in pure matplotlib.

Orthographic camera, back-face culling, faces drawn back to front with flat
colours from per-vertex lighting, rasterized inside a vector figure.
Lighting is matte on purpose (no specular highlights). A pyvista/VTK
renderer was compared in surface round 1 and dropped: no visible difference
at print size, 538 MB of extra dependencies.
"""

import numpy as np

# view -> (camera direction the brain is seen from, up vector), per hemisphere
VIEWS = {
    ("L", "lateral"): ((-1, 0, 0), (0, 0, 1)),
    ("L", "medial"): ((1, 0, 0), (0, 0, 1)),
    ("R", "lateral"): ((1, 0, 0), (0, 0, 1)),
    ("R", "medial"): ((-1, 0, 0), (0, 0, 1)),
    ("L", "dorsal"): ((0, 0, 1), (0, 1, 0)),
    ("R", "dorsal"): ((0, 0, 1), (0, 1, 0)),
}

AMBIENT = 0.45
DIFFUSE = 0.62


def _basis(view_dir, up):
    d = np.asarray(view_dir, float)
    d /= np.linalg.norm(d)
    u = np.asarray(up, float)
    r = np.cross(u, d)  # screen x (right)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)  # screen y (up)
    return r, u, d


def shade(normals, view_dir, up, ambient=AMBIENT, diffuse=DIFFUSE):
    """Matte lighting per vertex: a key light from the viewer, slightly
    above and left, plus ambient. Returns a brightness factor."""
    r, u, d = _basis(view_dir, up)
    key = d + 0.35 * u - 0.25 * r
    key /= np.linalg.norm(key)
    lam = np.clip(normals @ key, 0, 1)
    return ambient + diffuse * lam


def render_mpl(mesh, vertex_rgb, view_dir, up, size_px=900, lighting=True, ax=None):
    """Draw directly into ``ax`` (data coords = screen mm). Returns extent."""
    from matplotlib.collections import PolyCollection

    v, f = mesh.vertices, mesh.faces
    r, u, d = _basis(view_dir, up)
    xy = np.column_stack([v @ r, v @ u])
    depth = v @ d
    rgb = vertex_rgb.copy()
    if lighting:
        rgb = np.clip(rgb * shade(mesh.vertex_normals, view_dir, up)[:, None], 0, 1)
    # back-face culling: keep faces whose normal points to the viewer
    p = xy[f]
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    keep = area > 0
    f, p = f[keep], p[keep]
    order = np.argsort(depth[f].mean(1))  # far first
    face_rgb = rgb[f].mean(1)
    pc = PolyCollection(p[order], facecolors=face_rgb[order], edgecolors=face_rgb[order],
                        linewidths=0.15, antialiaseds=False, rasterized=True)
    ax.add_collection(pc)
    return xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()

