"""Connectivity matrices at region level and network level.

Regions are ordered network by network (the same front-to-back order as the
chord plot), left then right hemisphere within each network. Network colour
strips and short labels run along the edges.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Rectangle

from .. import colors as C
from .. import style
from ..atlases import check_matrix
from .chord import _group_order
from .connectome import _colorbar, _edge_colors, _mm_axes, _over_white, _strength, select_edges

PAD_MM = 1.5
BOTTOM_MM = 9.0
LABEL_MM = 6.0  # strip + short labels on each labelled side
STRIP_MM = 1.0
GAP_MM = 0.4
SPARSE_BELOW = 0.05  # draw entries as markers when fewer than 5% are non-zero
GRID = "#d9d9d9"


# ---------------------------------------------------------------- ordering


def region_order(atlas):
    """Region indices network by network (L then R, front to back within),
    and the blocks as ``(group, start, stop)``."""
    lab = atlas.labels
    idx, blocks = [], []
    for g in _group_order(atlas):
        start = len(idx)
        for h in ("L", "R"):
            m = lab.index[(lab["network"] == g) & (lab["hemi"] == h)].to_numpy()
            idx.extend(m[np.argsort(-lab.loc[m, "y"].to_numpy())])
        rest = lab.index[(lab["network"] == g) & ~lab["hemi"].isin(["L", "R"])].to_numpy()
        idx.extend(rest)
        blocks.append((g, start, len(idx)))
    return np.array(idx), blocks


# ---------------------------------------------------------------- figure frame


def _frame(width_mm, side_mm, left_labels, bottom_labels, top_labels, bottom_band=BOTTOM_MM):
    """Square matrix axes of ``side_mm`` centred in a figure ``width_mm`` wide."""
    lab_l = LABEL_MM if left_labels else 0
    lab_b = LABEL_MM if bottom_labels else 0
    lab_t = LABEL_MM if top_labels else 0
    height = PAD_MM + lab_t + side_mm + lab_b + bottom_band
    fig = plt.figure(figsize=style.mm(width_mm, height))
    x0 = (width_mm - side_mm - lab_l) / 2 + lab_l
    ax = _mm_axes(fig, (width_mm, height), x0, bottom_band + lab_b, side_mm, side_mm)
    ax.set_axis_off()
    return fig, ax, (width_mm, height), (x0, x0 + side_mm)


def _strips_and_labels(ax, atlas, blocks, n, side_mm, sides):
    """Network colour strips with short labels along the given sides."""
    unit = n / side_mm  # data units per mm
    s, gap = STRIP_MM * unit, GAP_MM * unit
    for g, a, b in blocks:
        color = atlas.group_color(g)
        mid = (a + b) / 2
        label = atlas.group_short(g)
        if "left" in sides:
            ax.add_patch(Rectangle((-gap - s, a), s, b - a, fc=color, ec="none", clip_on=False))
            ax.text(-2 * gap - s, mid, label, fontsize=5, ha="right", va="center", clip_on=False)
        if "bottom" in sides:
            ax.add_patch(Rectangle((a, n + gap), b - a, s, fc=color, ec="none", clip_on=False))
            ax.text(mid, n + 2 * gap + s, label, fontsize=5, ha="center", va="top", clip_on=False)
        if "top" in sides:
            ax.add_patch(Rectangle((a, -gap - s), b - a, s, fc=color, ec="none", clip_on=False))
            ax.text(mid, -2 * gap - s, label, fontsize=5, ha="center", va="bottom", clip_on=False)


def _block_lines(ax, blocks, n, layout, color, lw):
    bounds = [b for _, _, b in blocks[:-1]]
    segs = []
    for b in bounds:
        if layout == "lower":
            segs += [[(b, b), (b, n)], [(0, b), (b, b)]]
        else:
            segs += [[(b, 0), (b, n)], [(0, b), (n, b)]]
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=3))


def _outline(ax, n, layout):
    if layout == "lower":
        pts = [(0, 0), (0, n), (n, n)]
        ax.add_patch(Polygon(pts, closed=True, fill=False, ec="#bdbdbd", lw=0.35, zorder=4))
    else:
        ax.add_patch(Rectangle((0, 0), n, n, fill=False, ec="#bdbdbd", lw=0.35, zorder=4))


# ---------------------------------------------------------------- region level


def _region(matrix, atlas, *, layout, signed, width, edge_alpha=(0.35, 1.0)):
    idx, blocks = region_order(atlas)
    R = matrix[np.ix_(idx, idx)]
    n = len(R)
    off = ~np.eye(n, dtype=bool)
    sparse = np.count_nonzero(R[off]) / off.sum() < SPARSE_BELOW
    side = min(width - 2 * PAD_MM - LABEL_MM, 62.0)
    top = layout != "lower"

    with style.context():
        fig, ax, size_mm, (left, right) = _frame(width, side, True, layout == "lower", top)
        ax.set_xlim(0, n)
        ax.set_ylim(n, 0)
        ax.set_aspect("equal")

        if sparse:
            rows, cols = np.nonzero(np.triu(R, 1))
            w = R[rows, cols]
            t = _strength(w)
            rgba = _over_white(_edge_colors(w, t, signed, None, edge_alpha))
            if layout == "split":  # positive below the diagonal, negative above
                r_, c_ = np.where(w > 0, cols, rows), np.where(w > 0, rows, cols)
            elif layout == "lower":
                r_, c_ = cols, rows
            else:
                r_, c_ = np.concatenate([rows, cols]), np.concatenate([cols, rows])
                rgba, t = np.vstack([rgba, rgba]), np.concatenate([t, t])
            order = np.argsort(t, kind="stable")
            cell_pt = side / n / 25.4 * 72
            size = max(cell_pt, 1.4)
            ax.scatter(c_[order] + 0.5, r_[order] + 0.5, s=size**2, marker="s", c=rgba[order],
                       linewidths=0, zorder=2)
            _block_lines(ax, blocks, n, layout, GRID, 0.3)
        else:
            A = R.astype(float).copy()
            np.fill_diagonal(A, np.nan)
            if layout == "lower":
                A[np.triu_indices(n, 0)] = np.nan
            vmax = np.nanmax(np.abs(A))
            rgba = C.DIVERGING((A + vmax) / (2 * vmax))
            rgba[np.isnan(A)] = (1, 1, 1, 0)
            ax.imshow(rgba, extent=(0, n, n, 0), interpolation="nearest", zorder=1, rasterized=True)
            _block_lines(ax, blocks, n, layout, "white", 0.4)
        _outline(ax, n, layout)
        _strips_and_labels(ax, atlas, blocks, n, side, {"left", "bottom" if layout == "lower" else "top"})

        x = right
        if sparse:
            rows, cols = np.nonzero(np.triu(R, 1))
            w = R[rows, cols]
            where = {"Negative": " · above diagonal", "Positive": " · below diagonal"} if layout == "split" else {}
            for mask, cmap, name in ((w < 0, C.NEGATIVE, "Negative"), (w > 0, C.POSITIVE, "Positive")):
                if mask.any():
                    x -= 16
                    a = np.abs(w[mask])
                    _colorbar(fig, size_mm, x, 5.6, cmap, edge_alpha, a.min(), a.max(), name + where.get(name, ""))
                    x -= 4
        else:
            _colorbar(fig, size_mm, x - 16, 5.6, C.DIVERGING, (1, 1), -vmax, vmax, "Connectivity (r)", mid="0")
    return fig, ax


# ---------------------------------------------------------------- network level


def network_counts(matrix, atlas):
    """Edges per pair of groups, separately for positive and negative edges.

    Returns ``groups`` and two (k, k) arrays filled in the lower triangle
    (row >= column); within-group counts sit on the diagonal.
    """
    groups = _group_order(atlas)
    gi = {g: k for k, g in enumerate(groups)}
    rows, cols, w = select_edges(matrix)
    P = np.zeros((len(groups), len(groups)))
    N = np.zeros_like(P)
    for i, j, x in zip(rows, cols, w):
        a, b = gi[atlas.networks[i]], gi[atlas.networks[j]]
        lo, hi = max(a, b), min(a, b)
        (P if x > 0 else N)[lo, hi] += 1
    return groups, P, N


def _cell_text(ax, x, y, value, t, size=5):
    if value:
        ax.text(x, y, f"{value:.0f}", fontsize=size, ha="center", va="center",
                color="white" if t > 0.55 else style.INK, zorder=5)


def _network_axes(fig, size_mm, x0, y0, k, cell):
    ax = _mm_axes(fig, size_mm, x0, y0, k * cell, k * cell)
    ax.set_xlim(0, k)
    ax.set_ylim(k, 0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return ax


def _network_labels(ax, atlas, groups, k, cell, sides):
    unit = 1 / cell
    for r, g in enumerate(groups):
        color = atlas.group_color(g)
        if "left" in sides:
            ax.scatter([-1.0 * unit * 1.2], [r + 0.5], s=5, color=color, linewidths=0, clip_on=False)
            ax.text(-2.2 * unit, r + 0.5, atlas.group_short(g), fontsize=5, ha="right", va="center")
        if "bottom" in sides:
            ax.scatter([r + 0.5], [k + 1.2 * unit], s=5, color=color, linewidths=0, clip_on=False)
            ax.text(r + 0.5, k + 2.2 * unit, atlas.group_short(g), fontsize=5, ha="center", va="top")


def _grid(ax, k, layout):
    """A thin border around every shown cell (lower triangle incl. diagonal, or all)."""
    edges = set()
    for r in range(k):
        for c in range(k):
            if layout == "lower" and c > r:
                continue
            edges |= {((c, r), (c + 1, r)), ((c, r + 1), (c + 1, r + 1)),
                      ((c, r), (c, r + 1)), ((c + 1, r), (c + 1, r + 1))}
    ax.add_collection(LineCollection([list(e) for e in edges], colors=GRID, linewidths=0.3, zorder=4))


def _network(matrix, atlas, *, layout, reduce, width, annotate=True):
    groups, P, N = network_counts(matrix, atlas)
    k = len(groups)
    lower = np.tril(np.ones((k, k), bool))

    with style.context():
        if layout == "pair":
            panels = [(P, C.POSITIVE, "Positive"), (N, C.NEGATIVE, "Negative")]
            panels = [p for p in panels if p[0].any()]
            vmax = max(p[0].max() for p in panels)
            cell = min((width - 2 * PAD_MM - len(panels) * LABEL_MM - 4 * (len(panels) - 1)) / (k * len(panels)), 6.0)
            block = k * cell + LABEL_MM
            height = PAD_MM + 4.5 + k * cell + LABEL_MM + BOTTOM_MM
            fig = plt.figure(figsize=style.mm(width, height))
            size_mm = (width, height)
            x0 = (width - (len(panels) * block + 4 * (len(panels) - 1))) / 2
            for m, (M, cmap, name) in enumerate(panels):
                ax = _network_axes(fig, size_mm, x0 + m * (block + 4) + LABEL_MM, BOTTOM_MM + LABEL_MM, k, cell)
                for r in range(k):
                    for c in range(r + 1):
                        t = M[r, c] / vmax if vmax else 0
                        if M[r, c]:
                            ax.add_patch(Rectangle((c, r), 1, 1, fc=cmap(t), ec="none", zorder=2))
                        if annotate:
                            _cell_text(ax, c + 0.5, r + 0.5, M[r, c], t)
                _grid(ax, k, "lower")
                _network_labels(ax, atlas, groups, k, cell, {"left", "bottom"})
                ax.text(k / 2, -0.6, f"{name} · {int(M.sum())} edges", fontsize=6, ha="center", va="bottom")
            right = x0 + len(panels) * block + 4 * (len(panels) - 1)
            x = right
            for M, cmap, name in panels[::-1]:
                x -= 16
                _colorbar(fig, size_mm, x, 5.6, cmap, (1, 1), 0, vmax, f"{name} edges", integer=True)
                x -= 4
            return fig, fig.axes

        cell = min((width - 2 * PAD_MM - LABEL_MM) / k, 6.5)
        side = k * cell
        fig, ax, size_mm, (left, right) = _frame(width, side, True, True, False)
        ax.set_xlim(0, k)
        ax.set_ylim(k, 0)
        ax.set_aspect("equal")

        if reduce == "difference":
            D = P - N
            vmax = np.abs(D).max() or 1
            for r in range(k):
                for c in range(r + 1):
                    t = (D[r, c] + vmax) / (2 * vmax)
                    if D[r, c]:
                        ax.add_patch(Rectangle((c, r), 1, 1, fc=C.DIVERGING(t), ec="none", zorder=2))
                    if annotate and D[r, c]:
                        ax.text(c + 0.5, r + 0.5, f"{D[r, c]:+.0f}", fontsize=5, ha="center", va="center",
                                color="white" if abs(t - 0.5) > 0.3 else style.INK, zorder=5)
            _grid(ax, k, "lower")
            _network_labels(ax, atlas, groups, k, cell, {"left", "bottom"})
            _colorbar(fig, size_mm, right - 16, 5.6, C.DIVERGING, (1, 1), -vmax, vmax,
                      "Positive − negative edges", integer=True, mid="0")
            return fig, ax

        # split: positive below the diagonal, negative above, diagonal cells halved
        vmax = max(P.max(), N.max()) or 1
        for r in range(k):
            for c in range(k):
                if r > c:
                    val, cmap = P[r, c], C.POSITIVE
                elif r < c:
                    val, cmap = N[c, r], C.NEGATIVE
                else:
                    continue
                t = val / vmax
                if val:
                    ax.add_patch(Rectangle((c, r), 1, 1, fc=cmap(t), ec="none", zorder=2))
                if annotate:
                    _cell_text(ax, c + 0.5, r + 0.5, val, t)
        for d in range(k):  # diagonal: lower-left triangle positive, upper-right negative
            for val, cmap, tri, pos in ((P[d, d], C.POSITIVE, [(d, d), (d, d + 1), (d + 1, d + 1)], (0.3, 0.7)),
                                        (N[d, d], C.NEGATIVE, [(d, d), (d + 1, d), (d + 1, d + 1)], (0.7, 0.3))):
                t = val / vmax
                if val:
                    ax.add_patch(Polygon(tri, closed=True, fc=cmap(t), ec="none", zorder=2))
                if annotate:
                    _cell_text(ax, d + pos[0], d + pos[1], val, t, size=4.2)
        segs = [[(d, d), (d + 1, d + 1)] for d in range(k)]
        ax.add_collection(LineCollection(segs, colors=GRID, linewidths=0.3, zorder=4))
        _grid(ax, k, "full")
        _network_labels(ax, atlas, groups, k, cell, {"left", "bottom"})
        x = right
        for cmap, name in ((C.NEGATIVE, "Negative · above"), (C.POSITIVE, "Positive · below")):
            x -= 16
            _colorbar(fig, size_mm, x, 5.6, cmap, (1, 1), 0, vmax, name, integer=True)
            x -= 4
    return fig, ax


# ---------------------------------------------------------------- public


def matrix(matrix, atlas, *, level="region", layout=None, reduce="count", signed=None, annotate=True,
           width=style.SINGLE):
    """Connectivity matrix ordered network by network.

    level : "region" (every region pair) or "network" (edges counted per
        pair of networks, as in CPM summaries)
    layout : region level: "lower" triangle, "full", or "split" (positive
        below the diagonal, negative above); network level: "split", "pair"
        (one triangle per sign, side by side) or, with ``reduce="difference"``,
        one lower triangle of positive minus negative counts.
        Default: "split" for signed data, "lower" otherwise.
    """
    matrix = check_matrix(matrix, atlas)
    if signed is None:
        signed = bool(np.nanmin(matrix) < 0)
    if layout is None:
        layout = "split" if signed else "lower"
    if level == "network":
        return _network(matrix, atlas, layout=layout, reduce=reduce, width=width, annotate=annotate)
    return _region(matrix, atlas, layout=layout, signed=signed, width=width)
