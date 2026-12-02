"""Mesh rendering for surface plots.

Both backends take the same inputs and return an RGBA image of one view, so
the plot layer does not depend on how the brain is drawn:

- "mpl": pure matplotlib. Orthographic camera, back-face culling, faces
  drawn back to front with flat colours from per-vertex lighting.
- "pyvista": VTK off-screen render with smooth (Phong) shading.

Lighting is matte on purpose (no specular highlights).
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


def render_pyvista(mesh, vertex_rgb, view_dir, up, size_px=900, lighting=True):
    """Off-screen VTK render; returns (RGBA image, extent in screen mm)."""
    import pyvista as pv

    v, f = mesh.vertices, mesh.faces
    poly = pv.PolyData(v, np.column_stack([np.full(len(f), 3), f]).ravel())
    poly.point_data["rgb"] = (np.clip(vertex_rgb, 0, 1) * 255).astype(np.uint8)
    r, u, d = _basis(view_dir, up)
    xy = np.column_stack([v @ r, v @ u])
    x0, x1, y0, y1 = xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()
    w, h = x1 - x0, y1 - y0
    px_w = size_px
    px_h = int(round(size_px * h / w))

    pl = pv.Plotter(off_screen=True, window_size=(px_w, px_h))
    pl.set_background("white")
    pl.add_mesh(poly, scalars="rgb", rgb=True, smooth_shading=True, lighting=lighting,
                ambient=AMBIENT, diffuse=DIFFUSE, specular=0.0)
    pl.remove_all_lights()
    if lighting:
        key = d + 0.35 * u - 0.25 * r
        center = v.mean(0)
        pl.add_light(pv.Light(position=tuple(center + key * 1000), focal_point=tuple(center),
                              light_type="scene light", intensity=1.0))
    pl.enable_parallel_projection()
    center = np.array([((x0 + x1) / 2) * r + ((y0 + y1) / 2) * u]).ravel() + d * (v @ d).mean()
    pl.camera.position = tuple(center + d * 500)
    pl.camera.focal_point = tuple(center)
    pl.camera.up = tuple(u)
    pl.camera.parallel_scale = h / 2
    pl.enable_anti_aliasing("ssaa")
    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    return img, (x0, x1, y0, y1)
