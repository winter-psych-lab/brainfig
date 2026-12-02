"""Cortical surface maps: one value per region painted onto fsLR-32k."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from .. import colors as C
from .. import layout as page, render, style
from ..surfaces import HEMIS, parcel_to_vertex, sulcal_depth
from .connectome import _colorbar, _mm_axes

PAD_MM = 1.5
THRESHOLD_START = 0.3  # thresholded sequential maps skip the palest 30% of the ramp
GAP_MM = 1.5
BOTTOM_MM = 9.0
LAYOUTS = {
    "row": [("L", "lateral"), ("L", "medial"), ("R", "medial"), ("R", "lateral")],
    "lateral": [("L", "lateral"), ("R", "lateral")],
}


class Cortex:
    """Surfaces, sulcal depth and medial wall for one surface type."""

    def __init__(self, meshes, sulc, wall):
        self.meshes, self.sulc, self.wall = meshes, sulc, wall

    @classmethod
    def from_folder(cls, folder, surface="midthickness"):
        from ..surfaces import load_fslr, medial_wall

        meshes = load_fslr(folder, surface)
        mid = meshes if surface == "midthickness" else load_fslr(folder, "midthickness")
        inflated = meshes if surface == "inflated" else load_fslr(folder, "inflated")
        sulc = {h: sulcal_depth(mid[h], inflated[h]) for h in HEMIS}
        return cls(meshes, sulc, medial_wall(folder))


def _base_rgb(sulc, wall):
    """Two-tone grey from sulcal depth: gyri light, sulci darker."""
    t = 1 / (1 + np.exp(-sulc / 2.5))
    g, s = np.array(to_rgb(C.SURFACE_GYRUS)), np.array(to_rgb(C.SURFACE_SULCUS))
    rgb = (1 - t)[:, None] * g + t[:, None] * s
    rgb[wall] = to_rgb(C.SURFACE_WALL)
    return rgb


def _boundaries(labels, faces):
    """Vertices on a region border (one side only, so outlines stay thin)."""
    a, b = labels[faces], labels[np.roll(faces, 1, axis=1)]
    edge = (a != b) & (a > 0) & (b > 0)
    mark = np.zeros(len(labels), bool)
    hi = np.where(a > b, faces, np.roll(faces, 1, axis=1))  # the side with the larger label
    mark[hi[edge]] = True
    return mark


@page.legend_switch
def surface(
    values,
    atlas,
    cortex=None,
    *,
    layout="row",
    cmap=None,
    vmin=None,
    vmax=None,
    center=None,
    threshold=None,
    outline=None,
    colorbar_label="",
    width=style.ONE_HALF,
):
    """Paint one value per region (atlas order) onto the cortex.

    atlas : an ``Atlas`` or a name such as "schaefer400"
    cortex : Cortex (surfaces + sulcal depth); default: the folded fsLR
        midthickness (downloaded on first use); ``bf.cortex("inflated")`` for
        the inflated surface
    center : value at the middle of a diverging colormap (symmetric limits).
        Colours: house red ramp without ``center``, blue-white-red with it.
    threshold : regions below it stay grey (with ``center``: within
        ``threshold`` of the centre, greyed out in the colorbar too). For
        sequential maps the colours start at the threshold and skip the
        palest part of the ramp, so they stand out from the grey brain.
    outline : None, or a colour for thin region borders (e.g. "white")
    """
    from ..atlases import resolve
    from ..datasets import cortex as default_cortex

    atlas = resolve(atlas)
    cortex = cortex if cortex is not None else default_cortex()
    values = np.asarray(values, float)
    if len(values) != atlas.n_regions:
        raise ValueError(f"Got {len(values)} values, but atlas '{atlas.name}' has {atlas.n_regions} regions.")
    if atlas.surface_labels is None:
        raise ValueError(f"Atlas '{atlas.name}' has no surface labels.")
    if center is not None:
        span = np.nanmax(np.abs(values - center))
        vmin, vmax = center - span, center + span
    if vmin is None and threshold is not None and center is None:
        vmin = threshold  # colours start where regions start being shown
    vmin = np.nanmin(values) if vmin is None else vmin
    vmax = np.nanmax(values) if vmax is None else vmax
    cmap = cmap or (C.DIVERGING if center is not None else C.POSITIVE)
    if threshold is not None and center is None:
        # the palest colours would blend into the grey brain next to hidden regions
        base_cmap = cmap

        def cmap(t, base_cmap=base_cmap):
            return base_cmap(THRESHOLD_START + (1 - THRESHOLD_START) * np.asarray(t))
    shown = np.isfinite(values)
    if threshold is not None:
        shown &= (np.abs(values - center) >= threshold) if center is not None else (values >= threshold)
    integer = bool(np.all(np.mod(values[np.isfinite(values)], 1) == 0))
    per_vertex = parcel_to_vertex(np.where(shown, values, np.nan), atlas.surface_labels)

    views = LAYOUTS[layout]
    with style.context():
        # project every view once to get extents at a common scale
        rgb, ext = {}, []
        for h in HEMIS:
            base = _base_rgb(cortex.sulc[h], cortex.wall[h])
            v = per_vertex[h]
            m = np.isfinite(v) & ~cortex.wall[h]
            base[m] = cmap((v[m] - vmin) / (vmax - vmin))[:, :3]
            if outline is not None:
                b = _boundaries(atlas.surface_labels[h], cortex.meshes[h].faces) & m
                base[b] = 0.6 * base[b] + 0.4 * np.array(to_rgb(outline))
            rgb[h] = base
        for h, view in views:
            r, u, _ = render._basis(*render.VIEWS[(h, view)])
            xy = np.column_stack([cortex.meshes[h].vertices @ r, cortex.meshes[h].vertices @ u])
            ext.append((xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()))
        spans = np.array([[x1 - x0, y1 - y0] for x0, x1, y0, y1 in ext])
        scale = (width - 2 * PAD_MM - GAP_MM * (len(views) - 1)) / spans[:, 0].sum()
        brain_h = spans[:, 1].max() * scale
        height = PAD_MM + brain_h + page.band(BOTTOM_MM)
        fig, size_mm = page.canvas(width, height)
        axes, x = [], PAD_MM
        for (h, view), (x0, x1, y0, y1), (w, hh) in zip(views, ext, spans):
            aw, ah = w * scale, hh * scale
            ax = _mm_axes(fig, size_mm, x, page.band(BOTTOM_MM) + (brain_h - ah) / 2, aw, ah)
            ax.set_axis_off()
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            view_dir, up = render.VIEWS[(h, view)]
            render.render_mpl(cortex.meshes[h], rgb[h], view_dir, up, ax=ax)
            axes.append(ax)
            x += aw + GAP_MM
        bar = cmap
        if threshold is not None and center is not None:  # grey out the hidden band
            lo, hi = (center - threshold - vmin) / (vmax - vmin), (center + threshold - vmin) / (vmax - vmin)
            grey = np.array([*to_rgb(C.SURFACE_GYRUS), 1.0])

            def bar(t, cmap=cmap):
                rgba = np.array(cmap(t))
                rgba[(t > lo) & (t < hi)] = grey
                return rgba
        whole = float(vmin).is_integer() and float(vmax).is_integer()
        _colorbar(fig, size_mm, width - PAD_MM - 16, 5.6, bar, (1, 1), vmin, vmax, colorbar_label,
                  mid=None if center is None else f"{center:g}", integer=integer or whole)
    return fig, axes
