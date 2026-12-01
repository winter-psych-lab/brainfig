"""Connectome plot: nodes and edges projected onto one or more brain views."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba_array
from matplotlib.patches import Polygon

from .. import colors as C
from .. import geometry, style
from ..atlases import check_matrix

VIEW_MARGIN = 3.0  # brain-space mm around each silhouette
VIEW_GAP_MM = 2.5  # print mm between views
FIG_PAD_MM = 1.5
BOTTOM_MM = 9.0  # room for colorbar / legend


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
        rgba = (cmap or C.EDGES)(t)
    rgba = np.array(rgba)
    rgba[:, 3] = alpha[0] + (alpha[1] - alpha[0]) * t
    return rgba


# ---------------------------------------------------------------- nodes


def _node_colors(node_color, atlas):
    n = atlas.n_regions
    if isinstance(node_color, str) and node_color == "network":
        palette = C.YEO7_MUTED
        return to_rgba_array([palette.get(net, C.NODE_GREY) for net in atlas.networks])
    if isinstance(node_color, str) and node_color == "grey":
        return to_rgba_array([C.NODE_GREY] * n)
    return to_rgba_array(node_color if len(np.shape(node_color)) else [node_color] * n)


def _node_sizes(node_size, degree):
    """Marker diameters in points."""
    if isinstance(node_size, str) and node_size == "degree":
        d = np.zeros_like(degree, float)
        involved = degree > 0
        if involved.any():
            s = np.sqrt(degree[involved] / degree.max())
            d[involved] = 1.2 + 2.0 * s
        d[~involved] = 0.9
        return d
    return np.full(len(degree), float(node_size))


# ---------------------------------------------------------------- layout


def _extent(view):
    pts = geometry.silhouette(view)
    lo = pts.min(0) - VIEW_MARGIN
    hi = pts.max(0) + VIEW_MARGIN
    return lo, hi


def _layout(views, width_mm, bottom_mm=BOTTOM_MM):
    """Place views side by side at one common scale. Returns fig and axes."""
    ext = [_extent(v) for v in views]
    spans = np.array([hi - lo for lo, hi in ext])  # brain mm (w, h)
    usable = width_mm - 2 * FIG_PAD_MM - VIEW_GAP_MM * (len(views) - 1)
    scale = usable / spans[:, 0].sum()  # print mm per brain mm
    brain_h = spans[:, 1].max() * scale
    height_mm = FIG_PAD_MM + brain_h + bottom_mm
    fig = plt.figure(figsize=style.mm(width_mm, height_mm))

    axes = []
    x = FIG_PAD_MM
    for (lo, hi), (w, h) in zip(ext, spans):
        aw, ah = w * scale, h * scale
        y = bottom_mm + (brain_h - ah) / 2
        ax = fig.add_axes([x / width_mm, y / height_mm, aw / width_mm, ah / height_mm])
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        axes.append(ax)
        x += aw + VIEW_GAP_MM
    return fig, axes, (width_mm, height_mm)


def _mm_axes(fig, size_mm, x, y, w, h):
    W, H = size_mm
    return fig.add_axes([x / W, y / H, w / W, h / H])


# ---------------------------------------------------------------- legends


def _over_white(rgba):
    rgba = np.asarray(rgba, float)
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + (1 - a)


def _colorbar(fig, size_mm, x, y, cmap, alpha, lo, hi, label):
    """Thin horizontal colorbar with end values and a label underneath."""
    ax = _mm_axes(fig, size_mm, x, y, 16, 1.2)
    t = np.linspace(0, 1, 256)
    rgba = cmap(t)
    rgba[:, 3] = alpha[0] + (alpha[1] - alpha[0]) * t
    ax.imshow(_over_white(rgba)[None], aspect="auto", extent=(0, 1, 0, 1))
    ax.set_axis_off()
    kw = dict(fontsize=5, va="top", transform=ax.transAxes)
    ax.text(0, -0.5, f"{lo:.2f}", ha="left", **kw)
    ax.text(1, -0.5, f"{hi:.2f}", ha="right", **kw)
    if label:
        ax.text(0.5, -2.3, label, ha="center", color=style.INK_MUTED, **kw)
    return ax


LEGEND_COL_MM = 19.0
LEGEND_ROW_MM = 2.4


def _legend_rows(n_items, width_mm):
    ncol = max(1, int(width_mm // LEGEND_COL_MM))
    return ncol, int(np.ceil(n_items / ncol))


def _network_legend(fig, size_mm, x, top_y, networks, width_mm):
    """Dot + name grid, filled row by row, top edge at ``top_y`` (mm)."""
    items = [n for n in C.YEO7_MUTED if n in set(networks)]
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
        ax.scatter([cx], [cy], s=6, color=C.YEO7_MUTED[net], linewidths=0, clip_on=False)
        ax.text(cx + 1.2, cy, C.YEO7_NAMES.get(net, net), fontsize=5, va="center", ha="left")
    return ax


# ---------------------------------------------------------------- main


def connectome(
    matrix,
    atlas,
    *,
    views=("axial",),
    top=None,
    density=None,
    threshold=None,
    per_node=None,
    signed=False,
    edge_cmap=None,
    edge_width=(0.15, 0.9),
    edge_alpha=(0.35, 1.0),
    node_color="grey",
    node_size=1.8,
    outline="none",
    orientation_labels=True,
    colorbar=True,
    colorbar_label="Connectivity (r)",
    width=None,
):
    """Draw a connectome on one or more MNI views.

    Parameters
    ----------
    matrix : (N, N) array
        Symmetric connectivity matrix in the atlas' region order.
    atlas : brainfig.atlases.Atlas
    views : sequence of {"axial", "sagittal", "coronal"}
    top, density, threshold, per_node : edge selection (see ``select_edges``);
        defaults to each region's strongest edge
    signed : draw positive and negative edges with separate colour ramps
    node_color : "grey", "network", a colour, or one colour per region
    node_size : marker diameter in points, or "degree"
    outline : "none", "line" or "filled" brain silhouette
    width : figure width in mm (defaults to 60 mm per view)
    """
    matrix = check_matrix(matrix, atlas)
    views = [views] if isinstance(views, str) else list(views)
    width = width or 60 * len(views)

    if top is None and density is None and threshold is None and per_node is None:
        per_node = 1
    rows, cols, w = select_edges(
        matrix, top=top, density=density, threshold=threshold, per_node=per_node, signed=signed
    )
    t = _strength(w)
    rgba = _edge_colors(w, t, signed, edge_cmap, edge_alpha)
    lw = edge_width[0] + (edge_width[1] - edge_width[0]) * t**1.5
    order = np.argsort(t, kind="stable")  # strongest edges on top

    degree = np.bincount(np.concatenate([rows, cols]), minlength=atlas.n_regions)
    ncol = _node_colors(node_color, atlas)
    nsize = _node_sizes(node_size, degree)
    if isinstance(node_size, str) and node_size == "degree":
        ncol[degree == 0] = to_rgba_array([C.NODE_FAINT])[0]

    network_legend = isinstance(node_color, str) and node_color == "network"
    bottom = BOTTOM_MM
    if network_legend:
        _, nrow = _legend_rows(len(set(atlas.networks)), width - 2 * FIG_PAD_MM)
        bottom = 3.0 + nrow * LEGEND_ROW_MM

    with style.context():
        fig, axes, size_mm = _layout(views, width, bottom)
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
            nodes = np.argsort(depth)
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

        W, H = size_mm
        right = W - FIG_PAD_MM - 16
        if colorbar and len(w) and not network_legend:
            if signed:
                bars = ((w > 0, C.POSITIVE, "Positive"), (w < 0, C.NEGATIVE, "Negative"))
                for k, (mask, cmap, name) in enumerate(bars):
                    if mask.any():
                        a = np.abs(w[mask])
                        _colorbar(fig, size_mm, right - k * 20, 5.6, cmap, edge_alpha, a.min(), a.max(), name)
            else:
                _colorbar(fig, size_mm, right, 5.6, edge_cmap or C.EDGES, edge_alpha, w.min(), w.max(), colorbar_label)
        if network_legend:
            _network_legend(fig, size_mm, FIG_PAD_MM, bottom - 1.0, atlas.networks, W - 2 * FIG_PAD_MM)
    return fig, axes
