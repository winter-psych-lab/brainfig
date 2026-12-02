"""Stat maps on template slices, and glass-brain projections."""

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon

from .. import colors as C
from .. import geometry, layout, style
from ..volumes import resample_to, signed_mip
from .connectome import _colorbar, _layout, _mm_axes

PAD_MM = 1.5
GAP_MM = 1.0
BOTTOM_MM = 9.0
LABEL_MM = 3.0  # coordinate labels under the slices
AXES = {"sagittal": 0, "coronal": 1, "axial": 2}
LETTER = {"sagittal": "x", "coronal": "y", "axial": "z"}
MINUS = "−"


def _limits(data, center, vmin, vmax):
    finite = data[np.isfinite(data)]
    if center is not None:
        span = np.max(np.abs(finite - center)) if vmax is None else max(abs(vmax - center), abs((vmin or center) - center))
        return center - span, center + span
    return (finite.min() if vmin is None else vmin), (finite.max() if vmax is None else vmax)


def _overlay_rgba(values, cmap, vmin, vmax, threshold, center, background=(1, 1, 1)):
    """Colour per pixel; hidden pixels keep their colour (or the background)
    with alpha 0, so smooth interpolation fades edges instead of drawing a
    dark halo around every cluster."""
    finite = np.isfinite(values)
    t = np.clip((np.where(finite, values, vmin) - vmin) / (vmax - vmin), 0, 1)
    rgba = np.array(cmap(t))
    rgba[~finite, :3] = background
    ok = finite.copy()
    if threshold is not None:
        ok &= (np.abs(values - center) >= threshold) if center is not None else (values >= threshold)
    rgba[..., 3] = ok
    return rgba


def _plane(vol, axis, k):
    """2D slice with axes (horizontal, vertical) in neurological display order."""
    sl = np.take(vol, k, axis=axis)
    return sl.T  # rows = second remaining axis (vertical), cols = first (horizontal)


def _extent(template, axis):
    """World extent (mm) of a slice through ``axis`` cropped to the brain."""
    rest = [a for a in (0, 1, 2) if a != axis]
    any_brain = template.brain.any(axis=axis)
    lo, hi = [], []
    for k, a in enumerate(rest):
        idx = np.flatnonzero(any_brain.any(axis=1 - k))
        lo.append(template.world(a, idx[0] - 2))
        hi.append(template.world(a, idx[-1] + 2))
    return lo, hi


def _auto_cuts(template, axis, n):
    idx = np.flatnonzero(template.brain.any(axis=tuple(a for a in (0, 1, 2) if a != axis)))
    lo, hi = idx[0], idx[-1]
    span = hi - lo
    ks = np.linspace(lo + 0.15 * span, hi - 0.12 * span, n)
    return [round(template.world(axis, k)) for k in ks]


def _t1_rgba(template, axis, k, background):
    t1 = _plane(template.data, axis, k)
    brain = _plane(template.brain, axis, k)
    lo, hi = np.percentile(template.data[template.brain], [2, 99])
    g = np.clip((t1 - lo) / (hi - lo), 0, 1)
    if background == "white":
        g = 0.22 + 0.72 * g  # soft greys; skull and outside the brain stay white
        bg = 1.0
    else:
        g = 0.05 + 0.85 * g
        bg = 0.0
    rgb = np.where(brain[..., None], g[..., None] * np.ones(3), bg)
    return np.dstack([rgb, np.ones(brain.shape)])


@layout.legend_switch
def slices(
    img,
    template,
    *,
    view="axial",
    cuts=None,
    n=7,
    threshold=None,
    center=0,
    cmap=None,
    vmin=None,
    vmax=None,
    contour=False,
    background="white",
    colorbar_label="z",
    width=style.DOUBLE,
):
    """A row of template slices with a stat map on top.

    img : NIfTI path or image in MNI space (any resolution / orientation)
    view : "axial", "coronal" or "sagittal"; cuts : coordinates in mm
        (default: ``n`` evenly spaced through the brain)
    threshold : hide values within ``threshold`` of ``center`` (or below it
        when ``center=None``)
    contour : draw cluster outlines instead of filled colour
    background : "white" (default) or "black"
    """
    data = resample_to(img, template)
    axis = AXES[view]
    cuts = list(cuts) if cuts is not None else _auto_cuts(template, axis, n)
    lo, hi = _limits(np.where(template.brain, data, np.nan), center, vmin, vmax)
    cmap = cmap or (C.DIVERGING if center is not None else C.POSITIVE)
    (x0, y0), (x1, y1) = _extent(template, axis)
    w_mm, h_mm = x1 - x0, y1 - y0
    scale = (width - 2 * PAD_MM - GAP_MM * (len(cuts) - 1)) / (w_mm * len(cuts))
    sw, sh = w_mm * scale, h_mm * scale
    bottom = layout.band(BOTTOM_MM)
    height = PAD_MM + sh + LABEL_MM + bottom
    ink = "white" if background == "black" else style.INK

    with style.context():
        fig, frame = layout.canvas(width, height)
        if background == "black":
            bg_ax = _mm_axes(fig, frame, 0, bottom, width, sh + LABEL_MM + PAD_MM)
            bg_ax.set_facecolor("black")
            bg_ax.set_xticks([]), bg_ax.set_yticks([])
            for s in bg_ax.spines.values():
                s.set_visible(False)
        axes = []
        for i, c in enumerate(cuts):
            k = template.index(axis, c)
            ax = _mm_axes(fig, frame, PAD_MM + i * (sw + GAP_MM), bottom + LABEL_MM, sw, sh)
            ax.set_axis_off()
            rest = [a for a in (0, 1, 2) if a != axis]
            ext = (template.world(rest[0], -0.5), template.world(rest[0], template.shape[rest[0]] - 0.5),
                   template.world(rest[1], -0.5), template.world(rest[1], template.shape[rest[1]] - 0.5))
            ax.imshow(_t1_rgba(template, axis, k, background), origin="lower", extent=ext,
                      interpolation="bilinear", rasterized=True, zorder=1)
            vals = _plane(np.where(template.brain, data, np.nan), axis, k)
            if contour:
                show = np.isfinite(vals) & ((np.abs(vals - center) >= (threshold or 0)) if center is not None
                                            else (vals >= (threshold or -np.inf)))
                X = np.linspace(ext[0], ext[1], vals.shape[1])
                Y = np.linspace(ext[2], ext[3], vals.shape[0])
                v = np.nan_to_num(vals)
                if center is not None:
                    ax.contour(X, Y, v, levels=[center + threshold], colors=[C.POSITIVE(0.85)], linewidths=0.5,
                               linestyles="solid")
                    ax.contour(X, Y, v, levels=[center - threshold], colors=[C.NEGATIVE(0.85)], linewidths=0.5,
                               linestyles="solid")
                else:
                    ax.contour(X, Y, show.astype(float), levels=[0.5], colors=[C.POSITIVE(0.85)], linewidths=0.5,
                               linestyles="solid")
            else:
                bg = (0, 0, 0) if background == "black" else (1, 1, 1)
                ax.imshow(_overlay_rgba(vals, cmap, lo, hi, threshold, center, bg), origin="lower", extent=ext,
                          interpolation="bilinear", rasterized=True, zorder=2)
            if view == "sagittal":  # anterior to the left, as in the connectome views
                ax.set_xlim(x1, x0)
            else:
                ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            label = f"{LETTER[view]} = {c:g}".replace("-", MINUS)
            layout.text(fig, frame, PAD_MM + i * (sw + GAP_MM) + sw / 2, bottom + LABEL_MM - 0.6, label,
                        fontsize=5, ha="center", va="top", color=ink if background == "black" else style.INK_MUTED)
            axes.append(ax)
        if view in ("axial", "coronal"):
            kw = dict(fontsize=5, va="top", color=ink if background == "black" else style.INK_MUTED)
            layout.text(fig, frame, PAD_MM, bottom + LABEL_MM + sh, "L", ha="left", **kw)
            layout.text(fig, frame, PAD_MM + sw, bottom + LABEL_MM + sh, "R", ha="right", **kw)
        if not contour:
            _colorbar(fig, frame, width - PAD_MM - 16, 5.6, _band_cmap(cmap, lo, hi, threshold, center), (1, 1),
                      lo, hi, colorbar_label, mid=None if center is None else f"{center:g}",
                      integer=float(lo).is_integer() and float(hi).is_integer())
    return fig, axes


def _band_cmap(cmap, lo, hi, threshold, center):
    if threshold is None or center is None:
        return cmap
    a, b = (center - threshold - lo) / (hi - lo), (center + threshold - lo) / (hi - lo)
    grey = np.array([*to_rgb(C.SURFACE_GYRUS), 1.0])

    def bar(t):
        rgba = np.array(cmap(t))
        rgba[(t > a) & (t < b)] = grey
        return rgba

    return bar


# ---------------------------------------------------------------- glass brain


@layout.legend_switch
def glass(
    img,
    template,
    *,
    views=("sagittal", "coronal", "axial"),
    threshold=None,
    center=0,
    cmap=None,
    vmin=None,
    vmax=None,
    outline="filled",
    colorbar_label="z",
    width=None,
):
    """Maximum-intensity projections on brain silhouettes (as in ``connectome``).

    Signed maps keep the sign of the strongest voxel along each line of sight.
    """
    views = [views] if isinstance(views, str) else list(views)
    width = width or 40 * len(views)
    data = np.where(template.brain, resample_to(img, template), np.nan)
    lo, hi = _limits(data, center, vmin, vmax)
    cmap = cmap or (C.DIVERGING if center is not None else C.POSITIVE)

    with style.context():
        fig, axes, frame, (left, right) = _layout(views, width)
        for ax, view in zip(axes, views):
            ax.set_axis_off()
            ax.set_aspect("equal")
            sil = geometry.silhouette(view)
            if outline == "filled":
                ax.add_patch(Polygon(sil, closed=True, fc=C.SILHOUETTE_FILL, ec="#cdcdcd", lw=0.35, zorder=1))
            elif outline == "line":
                ax.add_patch(Polygon(sil, closed=True, fill=False, ec=C.SILHOUETTE_LINE, lw=0.4, zorder=1))
            axis = AXES[view]
            mip = signed_mip(data, axis) if center is not None else np.nanmax(np.where(np.isfinite(data), data, -np.inf), axis=axis)
            rest = [a for a in (0, 1, 2) if a != axis]
            ext = [template.world(rest[0], -0.5), template.world(rest[0], template.shape[rest[0]] - 0.5),
                   template.world(rest[1], -0.5), template.world(rest[1], template.shape[rest[1]] - 0.5)]
            img2d = mip.T
            if view == "sagittal":  # horizontal = -y (anterior to the left)
                ext[0], ext[1] = -ext[0], -ext[1]
            ax.imshow(_overlay_rgba(img2d, cmap, lo, hi, threshold, center, to_rgb(C.SILHOUETTE_FILL)),
                      origin="lower", extent=ext,
                      interpolation="bilinear", rasterized=True, zorder=2)
            if view in ("axial", "coronal"):
                (x0, y1), x1 = (sil[:, 0].min(), sil[:, 1].max()), sil[:, 0].max()
                kw = dict(fontsize=5, color=style.INK_MUTED, va="top")
                ax.text(x0, y1, "L", ha="left", **kw)
                ax.text(x1, y1, "R", ha="right", **kw)
        _colorbar(fig, frame, right - 16, 5.6, _band_cmap(cmap, lo, hi, threshold, center), (1, 1), lo, hi,
                  colorbar_label, mid=None if center is None else f"{center:g}")
    return fig, axes
