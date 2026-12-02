"""Connectome plot: nodes and edges projected onto one or more brain views."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba_array
from matplotlib.patches import Polygon

from .. import colors as C
from .. import geometry, layout, style
from ..atlases import check_matrix, resolve

VIEW_MARGIN = 3.0  # brain-space mm around each silhouette
VIEW_GAP_MM = 2.5  # print mm between views
FIG_PAD_MM = 1.5
BOTTOM_MM = 9.0  # room for colorbar / legend
CHAR_MM = 0.92  # approximate width of one 5 pt character
MANY_EDGES = 2000  # warn above this when drawing every non-zero entry


# ---------------------------------------------------------------- edges


def _per_node(matrix, k, sign):
    """Upper-triangle mask of each node's ``k`` strongest edges of one sign."""
    m = sign * np.where(np.isfinite(matrix), matrix, 0.0)
    np.fill_diagonal(m, 0)
    m[m <= 0] = -np.inf
    idx = np.argpartition(-m, kth=k - 1, axis=1)[:, :k]
    mask = np.zeros(m.shape, bool)
    np.put_along_axis(mask, idx, True, axis=1)
    mask &= np.isfinite(m)
    return np.triu(mask | mask.T, 1)


def select_edges(matrix, *, top=None, density=None, threshold=None, per_node=None, signed=False):
    """Pick edges from the upper triangle. Returns row, col, weight arrays.

    - ``top`` / ``density``: the strongest edges overall. With ``signed=True``
      half of them positive and half negative.
    - ``per_node``: every region's ``k`` strongest edges (a backbone that
      covers the whole brain; per sign when ``signed=True``).
    - ``threshold``: all edges with (absolute) weight above the threshold.

    ``per_node`` can be combined with the others: it picks the candidates,
    the others then thin them out.
    """
    n = len(matrix)
    if per_node is not None:
        mask = _per_node(matrix, per_node, +1)
        if signed:
            mask |= _per_node(matrix, per_node, -1)
        rows, cols = np.nonzero(mask)
        if top is None and density is None and threshold is None:
            return rows, cols, matrix[rows, cols]
    else:
        rows, cols = np.triu_indices(n, 1)
    w = matrix[rows, cols]
    keep = np.isfinite(w) & (w != 0)
    rows, cols, w = rows[keep], cols[keep], w[keep]

    if threshold is not None:
        m = np.abs(w) >= threshold if signed else w >= threshold
        return rows[m], cols[m], w[m]
    if density is not None:
        top = int(round(density * n * (n - 1) / 2))
    if top is None:
        return rows, cols, w

    if signed:
        k = top // 2
        pos = np.flatnonzero(w > 0)
        neg = np.flatnonzero(w < 0)
        pos = pos[np.argsort(-w[pos])[:k]]
        neg = neg[np.argsort(w[neg])[:k]]
        idx = np.concatenate([pos, neg])
    else:
        idx = np.argsort(-w)[:top]
        idx = idx[w[idx] > 0]
    return rows[idx], cols[idx], w[idx]


def _strength(w):
    """Map |w| to [0, 1] separately for each sign."""
    t = np.ones_like(w)
    for mask in (w > 0, w < 0):
        if mask.any():
            a = np.abs(w[mask])
            span = a.max() - a.min()
            t[mask] = (a - a.min()) / span if span > 0 else 1.0
    return t


def _edge_colors(w, t, signed, cmap, alpha):
    if signed:
        rgba = np.where((w > 0)[:, None], C.POSITIVE(t), C.NEGATIVE(t))
    else:
        rgba = (cmap or C.POSITIVE)(t)  # red always means positive
    rgba = np.array(rgba)
    rgba[:, 3] = alpha[0] + (alpha[1] - alpha[0]) * t
    return rgba


# ---------------------------------------------------------------- nodes


def _node_colors(node_color, atlas):
    n = atlas.n_regions
    if isinstance(node_color, str) and node_color == "network":
        return to_rgba_array([atlas.group_color(g) for g in atlas.networks])
    if isinstance(node_color, str) and node_color == "grey":
        return to_rgba_array([C.NODE_GREY] * n)
    return to_rgba_array(node_color if len(np.shape(node_color)) else [node_color] * n)


DEGREE_SIZE = (1.2, 3.4)  # marker diameter (pt) for degree 1 and the maximum degree
UNCONNECTED_SIZE = 0.9


def _degree_to_size(d, max_degree):
    lo, hi = DEGREE_SIZE
    if max_degree <= 1:
        return np.full(np.shape(d), hi)
    s = np.sqrt((np.asarray(d, float) - 1) / (max_degree - 1))
    return lo + (hi - lo) * s


def _node_sizes(node_size, degree):
    """Marker diameters in points."""
    if isinstance(node_size, str) and node_size == "degree":
        d = np.full(len(degree), UNCONNECTED_SIZE)
        involved = degree > 0
        if involved.any():
            d[involved] = _degree_to_size(degree[involved], degree.max())
        return d
    return np.full(len(degree), float(node_size))


HUB_FRACTION = 0.05


def _highlight_mask(highlight, degree, strength):
    n = len(degree)
    if highlight is None:
        return np.zeros(n, bool)
    if isinstance(highlight, str):
        if highlight == "involved":
            return degree > 0
        if highlight == "hubs":  # top 5% of regions by degree, ties broken by strength
            k = max(1, int(round(HUB_FRACTION * n)))
            top = np.lexsort((strength, degree))[::-1][:k]
            mask = np.zeros(n, bool)
            mask[top] = True
            return mask & (degree > 0)
        raise ValueError(f"highlight must be 'involved', 'hubs', indices or a mask, not {highlight!r}")
    highlight = np.asarray(highlight)
    if highlight.dtype == bool:
        return highlight
    mask = np.zeros(n, bool)
    mask[highlight] = True
    return mask


# ---------------------------------------------------------------- layout


def _extent(view):
    pts = geometry.silhouette(view)
    lo = pts.min(0) - VIEW_MARGIN
    hi = pts.max(0) + VIEW_MARGIN
    return lo, hi


def _fit_scale(views, width_mm):
    """Print mm per brain mm when ``views`` fill ``width_mm``."""
    spans = np.array([hi - lo for lo, hi in map(_extent, views)])
    usable = width_mm - 2 * FIG_PAD_MM - VIEW_GAP_MM * (len(views) - 1)
    return usable / spans[:, 0].sum()


# Brains are never drawn larger than in the three-view figure at 1.5 columns
# (120 mm); wider figures keep that size and get margins instead.
MAX_SCALE = _fit_scale(("sagittal", "coronal", "axial"), style.ONE_HALF)


def _layout(views, width_mm, bottom_mm=None, cap_size=True):
    bottom_mm = layout.band(BOTTOM_MM) if bottom_mm is None else bottom_mm
    """Place views side by side at one common scale, centred.

    Returns fig, axes, figure size (mm) and the x-range (mm) the views occupy.
    """
    ext = [_extent(v) for v in views]
    spans = np.array([hi - lo for lo, hi in ext])  # brain mm (w, h)
    scale = _fit_scale(views, width_mm)
    if cap_size:
        scale = min(scale, MAX_SCALE)
    block_w = spans[:, 0].sum() * scale + VIEW_GAP_MM * (len(views) - 1)
    brain_h = spans[:, 1].max() * scale
    height_mm = FIG_PAD_MM + brain_h + bottom_mm
    fig, frame = layout.canvas(width_mm, height_mm)

    axes = []
    x0 = (width_mm - block_w) / 2
    x = x0
    for (lo, hi), (w, h) in zip(ext, spans):
        aw, ah = w * scale, h * scale
        y = bottom_mm + (brain_h - ah) / 2
        ax = layout.mm_axes(fig, frame, x, y, aw, ah)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        axes.append(ax)
        x += aw + VIEW_GAP_MM
    return fig, axes, frame, (x0, x0 + block_w)


def _mm_axes(fig, size_mm, x, y, w, h):
    return layout.mm_axes(fig, size_mm, x, y, w, h)


# ---------------------------------------------------------------- legends


def _fmt_pair(lo, hi):
    """Both colorbar ends with the same decimals; enough to give ``hi`` two
    significant digits (0.000 / 0.063, not 0.00 / 0.06 or 1.4e-05)."""
    top = max(abs(lo), abs(hi))
    d = 2 if top == 0 or top >= 0.1 else int(np.ceil(-np.log10(top))) + 1
    return f"{lo:.{d}f}", f"{hi:.{d}f}"


def _over_white(rgba):
    rgba = np.asarray(rgba, float)
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + (1 - a)


def _colorbar(fig, size_mm, x, y, cmap, alpha, lo, hi, label, integer=False, mid=None, decimals=None):
    """Thin horizontal colorbar with end values (and an optional middle value)
    and a label underneath."""
    if not layout.show_legends():
        return None
    ax = _mm_axes(fig, size_mm, x, y, 16, 1.2)
    t = np.linspace(0, 1, 256)
    rgba = cmap(t)
    rgba[:, 3] = alpha[0] + (alpha[1] - alpha[0]) * t
    ax.imshow(_over_white(rgba)[None], aspect="auto", extent=(0, 1, 0, 1))
    ax.set_axis_off()
    kw = dict(fontsize=5, va="top", transform=ax.transAxes)
    if decimals is not None:
        lo_s, hi_s = f"{lo:.{decimals}f}", f"{hi:.{decimals}f}"
    elif integer:
        lo_s, hi_s = f"{lo:.0f}", f"{hi:.0f}"
    else:
        lo_s, hi_s = _fmt_pair(lo, hi)
    ax.text(0, -0.5, lo_s, ha="left", **kw)
    ax.text(1, -0.5, hi_s, ha="right", **kw)
    if mid is not None:
        ax.text(0.5, -0.5, mid, ha="center", **kw)
    if label:
        # centred under the bar, unless that would run past the plot's right edge
        half = len(label) * CHAR_MM / 2
        overflow = x + 8 + half > size_mm[0]
        ax.text(1 if overflow else 0.5, -2.3, label, ha="right" if overflow else "center",
                color=style.INK_MUTED, **kw)
    return ax


def _size_legend(fig, size_mm, x, y, max_degree):
    """Three example node sizes with their degree, 'Degree' underneath."""
    if not layout.show_legends():
        return None
    ax = _mm_axes(fig, size_mm, x, y - 1.0, 16, 3.2)
    ax.set_axis_off()
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 3.2)
    values = sorted({1, int(round((1 + max_degree) / 2)), int(max_degree)})
    xs = np.linspace(1.5, 14.5, len(values)) if len(values) > 1 else [8.0]
    for x_, v in zip(xs, values):
        d = _degree_to_size(v, max_degree)
        ax.scatter([x_], [2.2], s=d**2, c=C.NODE_GREY, edgecolors="white", linewidths=0.2, clip_on=False)
        ax.text(x_, 0.9, str(v), fontsize=5, ha="center", va="top")
    ax.text(8, -1.25, "Degree", fontsize=5, ha="center", va="top", color=style.INK_MUTED)
    return ax


LEGEND_COL_MM = 19.0
LEGEND_ROW_MM = 2.4


def _legend_rows(n_items, width_mm):
    ncol = max(1, int(width_mm // LEGEND_COL_MM))
    return ncol, int(np.ceil(n_items / ncol))


def _network_legend(fig, size_mm, x, top_y, atlas, groups, width_mm):
    """Dot + name grid in the atlas' group order, top edge at ``top_y`` (mm)."""
    if not layout.show_legends():
        return None
    present = set(groups)
    items = [g for g in atlas.group_colors if g in present]
    ncol, nrow = _legend_rows(len(items), width_mm)
    h = nrow * LEGEND_ROW_MM
    ax = _mm_axes(fig, size_mm, x, top_y - h, width_mm, h)
    ax.set_axis_off()
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, h)
    for k, net in enumerate(items):
        r, c = divmod(k, ncol)
        cx = 0.8 + c * LEGEND_COL_MM
        cy = h - (r + 0.5) * LEGEND_ROW_MM
        ax.scatter([cx], [cy], s=6, color=atlas.group_color(net), linewidths=0, clip_on=False)
        ax.text(cx + 1.2, cy, atlas.group_name(net), fontsize=5, va="center", ha="left")
    return ax


# ---------------------------------------------------------------- main


@layout.legend_switch
def connectome(
    matrix,
    atlas,
    *,
    views=("sagittal", "coronal", "axial"),
    top=None,
    density=None,
    threshold=None,
    per_node=None,
    signed=None,
    edge_cmap=None,
    edge_width=(0.15, 0.9),
    edge_alpha=(0.35, 1.0),
    node_color="grey",
    node_size="degree",
    highlight="hubs",
    unconnected="hide",
    outline="filled",
    orientation_labels=True,
    colorbar=True,
    colorbar_label="Connectivity (r)",
    size_legend=None,
    width=None,
    cap_size=True,
):
    """Draw a connectome on one or more MNI views.

    Parameters
    ----------
    matrix : (N, N) array
        Symmetric matrix in the atlas' region order. By default every
        non-zero entry is drawn, so pass the edges your analysis selected
        (e.g. CPM positive/negative masks times their weights).
    atlas : brainfig.atlases.Atlas
    views : sequence of {"axial", "sagittal", "coronal"}
    top, density, threshold, per_node : optional edge selection on top of
        that (see ``select_edges``)
    signed : positive edges red, negative edges blue, each with its own
        ramp; default: on whenever the matrix has negative entries. Without
        negative entries edges use the red ramp.
    node_color : "grey", "network", a colour, or one colour per region
    node_size : marker diameter in points, or "degree"
    highlight : "involved", "hubs", region indices or a boolean mask; these
        nodes are coloured by network (with a legend), all others stay grey
    unconnected : "faint", "hide" or "show" nodes without any selected edge
    outline : "none", "line" or "filled" brain silhouette
    size_legend : show the degree legend (default: when ``node_size="degree"``)
    width : figure width in mm (defaults to 40 mm per view)
    cap_size : never draw brains larger than in the three-view figure at
        120 mm; wider figures keep that size, centred. False lets the brains
        fill the full width.
    """
    atlas = resolve(atlas)
    matrix = check_matrix(matrix, atlas)
    views = [views] if isinstance(views, str) else list(views)
    width = width or 40 * len(views)
    by_degree = isinstance(node_size, str) and node_size == "degree"
    if size_legend is None:
        size_legend = by_degree

    if signed is None:
        signed = bool(np.nanmin(matrix) < 0)
    rows, cols, w = select_edges(
        matrix, top=top, density=density, threshold=threshold, per_node=per_node, signed=signed
    )
    if len(w) > MANY_EDGES and top is None and density is None and threshold is None and per_node is None:
        warnings.warn(
            f"Drawing all {len(w):,} non-zero edges. Pass the edges your analysis selected, "
            "or thin them with top=, threshold= or per_node=.",
            stacklevel=2,
        )
    t = _strength(w)
    rgba = _edge_colors(w, t, signed, edge_cmap, edge_alpha)
    lw = edge_width[0] + (edge_width[1] - edge_width[0]) * t**1.5
    order = np.argsort(t, kind="stable")  # strongest edges on top

    degree = np.bincount(np.concatenate([rows, cols]), minlength=atlas.n_regions)
    ncol = _node_colors(node_color, atlas)
    nsize = _node_sizes(node_size, degree)
    strength = np.bincount(np.concatenate([rows, cols]), weights=np.abs(np.concatenate([w, w])), minlength=atlas.n_regions)
    hl = _highlight_mask(highlight, degree, strength)
    if hl.any():
        ncol[hl] = _node_colors("network", atlas)[hl]
    show = np.ones(atlas.n_regions, bool)
    if unconnected == "faint":
        ncol[degree == 0] = to_rgba_array([C.NODE_FAINT])[0]
        nsize[degree == 0] = UNCONNECTED_SIZE
    elif unconnected == "hide":
        show = degree > 0

    network_legend = (isinstance(node_color, str) and node_color == "network") or hl.any()
    legend_networks = atlas.networks[hl] if hl.any() else atlas.networks

    # bottom band: [network legend] ............ [degree legend] [colorbars]
    right_block = 0.0
    if colorbar and len(w):
        right_block += 36.0 if signed and (w < 0).any() and (w > 0).any() else 16.0
    if size_legend and by_degree and degree.max() > 0:
        right_block += 21.0
    scale = _fit_scale(views, width)
    if cap_size:
        scale = min(scale, MAX_SCALE)
    block_w = sum(hi[0] - lo[0] for lo, hi in map(_extent, views)) * scale + VIEW_GAP_MM * (len(views) - 1)
    legend_width = block_w - right_block - 4
    bottom = layout.band(BOTTOM_MM)
    if network_legend and layout.show_legends():
        _, nrow = _legend_rows(len(set(legend_networks)), legend_width)
        bottom = max(layout.band(BOTTOM_MM), 3.0 + nrow * LEGEND_ROW_MM)

    with style.context():
        fig, axes, size_mm, (left, right) = _layout(views, width, bottom, cap_size)
        for ax, view in zip(axes, views):
            ax.set_axis_off()
            ax.set_aspect("equal")
            sil = geometry.silhouette(view)
            if outline == "line":
                ax.add_patch(Polygon(sil, closed=True, fill=False, ec=C.SILHOUETTE_LINE, lw=0.4, zorder=1))
            elif outline == "filled":
                ax.add_patch(Polygon(sil, closed=True, fc=C.SILHOUETTE_FILL, ec="#cdcdcd", lw=0.35, zorder=1))

            xy, depth = geometry.project(atlas.xyz, view)
            segs = np.stack([xy[rows], xy[cols]], axis=1)[order]
            ax.add_collection(
                LineCollection(segs, colors=rgba[order], linewidths=lw[order], capstyle="round", zorder=2)
            )
            # far nodes first; highlighted nodes on top of grey ones
            nodes = np.lexsort((depth, hl))
            nodes = nodes[show[nodes]]
            ax.scatter(
                xy[nodes, 0], xy[nodes, 1], s=nsize[nodes] ** 2, c=ncol[nodes],
                edgecolors="white", linewidths=0.2, zorder=3,
            )
            if orientation_labels and view in ("axial", "coronal"):
                # at the top corners of the brain itself, not of the axes
                (x0, y1), x1 = (sil[:, 0].min(), sil[:, 1].max()), sil[:, 0].max()
                kw = dict(fontsize=5, color=style.INK_MUTED, va="top")
                ax.text(x0, y1, "L", ha="left", **kw)
                ax.text(x1, y1, "R", ha="right", **kw)

        # legends span the same x-range as the brains
        x = right
        if colorbar and len(w):
            if signed:
                bars = [(w < 0, C.NEGATIVE, "Negative"), (w > 0, C.POSITIVE, "Positive")]  # placed right to left
                for mask, cmap, name in bars:
                    if mask.any():
                        x -= 16
                        a = np.abs(w[mask])
                        _colorbar(fig, size_mm, x, 5.6, cmap, edge_alpha, a.min(), a.max(), name)
                        x -= 4
            else:
                x -= 16
                _colorbar(fig, size_mm, x, 5.6, edge_cmap or C.POSITIVE, edge_alpha, w.min(), w.max(), colorbar_label)
                x -= 4
        if size_legend and by_degree and degree.max() > 0:
            x -= 17
            _size_legend(fig, size_mm, x, 5.6, degree.max())
        if network_legend:
            _network_legend(fig, size_mm, left, bottom - 1.0, atlas, legend_networks, legend_width)
    return fig, axes
