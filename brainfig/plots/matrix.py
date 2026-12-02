"""Connectivity matrices at region level and network level.

Order: the atlas' standard order, hemisphere by hemisphere (for Schaefer:
left VIS ... DMN, then right VIS ... DMN, exactly as in the atlas files).
Network colour strips with short labels and L / R markers run along the
edges; network-level matrices keep the hemispheres apart (14 x 14 for Yeo-7).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon, Rectangle

from .. import colors as C
from .. import style
from ..atlases import check_matrix
from .connectome import _colorbar, _edge_colors, _mm_axes, _over_white, _strength, select_edges

PAD_MM = 1.5
BOTTOM_MM = 9.0
LABEL_MM = 9.0  # strip + short labels + L/R marker on each labelled side
STRIP_MM = 1.0
GAP_MM = 0.4
SPARSE_BELOW = 0.05  # draw entries as markers when fewer than 5% are non-zero
GRID = "#d9d9d9"
HEMI_LINE = "#9e9e9e"
HEMIS = ("L", "R")


# ---------------------------------------------------------------- ordering


def _groups(atlas):
    """Groups in the atlas' standard (legend) order, e.g. Yeo-7 VIS ... DMN."""
    present = set(atlas.networks)
    return [g for g in atlas.group_colors if g in present]


def region_order(atlas):
    """Region indices hemisphere by hemisphere, groups in standard order,
    regions in atlas order within; blocks as ``(hemi, group, start, stop)``."""
    lab = atlas.labels
    idx, blocks = [], []
    for h in HEMIS:
        for g in _groups(atlas):
            m = np.flatnonzero((lab["hemi"] == h).to_numpy() & (lab["network"] == g).to_numpy())
            if len(m):
                blocks.append((h, g, len(idx), len(idx) + len(m)))
                idx.extend(m)
    return np.array(idx), blocks


def network_blocks(atlas):
    """(hemi, group) pairs in matrix order, as one-cell blocks."""
    keys = [(h, g) for h in HEMIS for g in _groups(atlas)
            if ((atlas.hemi == h) & (atlas.networks == g)).any()]
    return keys, [(h, g, k, k + 1) for k, (h, g) in enumerate(keys)]


# ---------------------------------------------------------------- frame and labels


def _frame(width_mm, side_mm, top_labels, bottom_band=BOTTOM_MM, title_mm=0.0):
    """Square axes of ``side_mm``, labels on the left and on top or bottom."""
    height = PAD_MM + title_mm + LABEL_MM + side_mm + bottom_band
    fig = plt.figure(figsize=style.mm(width_mm, height))
    x0 = (width_mm - side_mm - LABEL_MM) / 2 + LABEL_MM
    y0 = bottom_band + (0 if top_labels else LABEL_MM)
    ax = _mm_axes(fig, (width_mm, height), x0, y0, side_mm, side_mm)
    ax.set_axis_off()
    return fig, ax, (width_mm, height), (x0, x0 + side_mm)


def _labels(ax, atlas, blocks, n, side_mm, col_side, dots=False):
    """Network strips (or dots) with short labels, and L / R markers, on the
    left and on ``col_side`` ("top" or "bottom")."""
    unit = n / side_mm  # data units per mm
    s, gap = STRIP_MM * unit, GAP_MM * unit
    narrow = min(b - a for _, _, a, b in blocks) / unit < 4.4  # mm: rotate column labels
    for h, g, a, b in blocks:
        color, mid, text = atlas.group_color(g), (a + b) / 2, atlas.group_short(g)
        # rows (left)
        if dots:
            ax.scatter([-gap - s / 2], [mid], s=5, color=color, linewidths=0, clip_on=False)
        else:
            ax.add_patch(Rectangle((-gap - s, a), s, b - a, fc=color, ec="none", clip_on=False))
        ax.text(-2 * gap - s, mid, text, fontsize=5, ha="right", va="center", clip_on=False)
        # columns
        y_strip = n + gap if col_side == "bottom" else -gap - s
        y_text = n + 2 * gap + s if col_side == "bottom" else -2 * gap - s
        if dots:
            ax.scatter([mid], [y_strip + s / 2], s=5, color=color, linewidths=0, clip_on=False)
        else:
            ax.add_patch(Rectangle((a, y_strip), b - a, s, fc=color, ec="none", clip_on=False))
        va = "top" if col_side == "bottom" else "bottom"
        ax.text(mid, y_text, text, fontsize=5, ha="center", va=va, rotation=90 if narrow else 0,
                clip_on=False)
    # L / R markers outside the labels, centred on each hemisphere
    reach = (LABEL_MM - 1.0) * unit
    for h in HEMIS:
        span = [(a, b) for hh, _, a, b in blocks if hh == h]
        if not span:
            continue
        lo, hi = span[0][0], span[-1][1]
        kw = dict(fontsize=5, color=style.INK_MUTED, clip_on=False)
        ax.text(-reach, (lo + hi) / 2, h, ha="center", va="center", **kw)
        y = n + reach if col_side == "bottom" else -reach
        ax.text((lo + hi) / 2, y, h, ha="center", va="center", **kw)


def _separators(ax, blocks, n, layout, color, lw, hemi_color, hemi_lw):
    """Lines between networks, and a stronger one between the hemispheres."""
    net, hemi = [], []
    for (h0, _, _, b), (h1, _, _, _) in zip(blocks[:-1], blocks[1:]):
        if layout == "lower":
            seg = [[(b, b), (b, n)], [(0, b), (b, b)]]
        else:
            seg = [[(b, 0), (b, n)], [(0, b), (n, b)]]
        (hemi if h0 != h1 else net).extend(seg)
    ax.add_collection(LineCollection(net, colors=color, linewidths=lw, zorder=3))
    ax.add_collection(LineCollection(hemi, colors=hemi_color, linewidths=hemi_lw, zorder=3))


def _outline(ax, n, layout):
    if layout == "lower":
        ax.add_patch(Polygon([(0, 0), (0, n), (n, n)], closed=True, fill=False, ec="#bdbdbd", lw=0.35, zorder=4))
    else:
        ax.add_patch(Rectangle((0, 0), n, n, fill=False, ec="#bdbdbd", lw=0.35, zorder=4))


def _equal_axes(ax, n):
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")


# ---------------------------------------------------------------- region level


def _region(matrix, atlas, *, layout, signed, width, edge_alpha=(0.35, 1.0)):
    idx, blocks = region_order(atlas)
    R = matrix[np.ix_(idx, idx)]
    n = len(R)
    off = ~np.eye(n, dtype=bool)
    sparse = np.count_nonzero(R[off]) / off.sum() < SPARSE_BELOW
    side = min(width - 2 * PAD_MM - LABEL_MM, 62.0)
    col_side = "bottom" if layout == "lower" else "top"

    with style.context():
        fig, ax, size_mm, (left, right) = _frame(width, side, col_side == "top")
        _equal_axes(ax, n)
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
            size = max(side / n / 25.4 * 72, 1.4)  # points; at least 1.4 pt
            ax.scatter(c_[order] + 0.5, r_[order] + 0.5, s=size**2, marker="s", c=rgba[order],
                       linewidths=0, zorder=2)
            _separators(ax, blocks, n, layout, GRID, 0.3, HEMI_LINE, 0.45)
        else:
            A = R.astype(float).copy()
            np.fill_diagonal(A, np.nan)
            if layout == "lower":
                A[np.triu_indices(n, 0)] = np.nan
            vmax = np.nanmax(np.abs(A))
            rgba = C.DIVERGING((A + vmax) / (2 * vmax))
            rgba[np.isnan(A)] = (1, 1, 1, 0)
            ax.imshow(rgba, extent=(0, n, n, 0), interpolation="nearest", zorder=1, rasterized=True)
            _separators(ax, blocks, n, layout, "white", 0.4, "white", 0.9)
        _outline(ax, n, layout)
        _labels(ax, atlas, blocks, n, side, col_side)

        x = right
        if sparse:
            where = {"Negative": " · above", "Positive": " · below"} if layout == "split" else {}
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


def network_counts(matrix, atlas, normalise=None):
    """Edges per pair of (hemisphere, group), separately for positive and
    negative edges, in the lower triangle (row >= column).

    ``normalise="share"`` divides by the number of possible region pairs, so
    large networks are not favoured; values are then percentages.
    """
    keys, _ = network_blocks(atlas)
    index = {k: i for i, k in enumerate(keys)}
    member = [index[(h, g)] for h, g in zip(atlas.hemi, atlas.networks)]
    rows, cols, w = select_edges(matrix)
    P = np.zeros((len(keys), len(keys)))
    N = np.zeros_like(P)
    for i, j, x in zip(rows, cols, w):
        a, b = member[i], member[j]
        (P if x > 0 else N)[max(a, b), min(a, b)] += 1
    if normalise == "share":
        size = np.bincount(member, minlength=len(keys)).astype(float)
        possible = np.outer(size, size)
        np.fill_diagonal(possible, size * (size - 1) / 2)
        P, N = 100 * P / possible, 100 * N / possible
    return keys, P, N


def _fmt_cell(v, share):
    if share:
        return f"{v:.1f}" if v < 10 else f"{v:.0f}"
    return f"{v:.0f}"


def _cells(ax, M, k, cmap, vmax, share, annotate, signed_text=False):
    for r in range(k):
        for c in range(r + 1):
            v = M[r, c]
            if not v:
                continue
            t = (v + vmax) / (2 * vmax) if signed_text else v / vmax
            ax.add_patch(Rectangle((c, r), 1, 1, fc=cmap(t), ec="none", zorder=2))
            if annotate:
                dark = abs(t - 0.5) > 0.3 if signed_text else t > 0.55
                text = ("+" if v > 0 else "") + _fmt_cell(v, share) if signed_text else _fmt_cell(v, share)
                ax.text(c + 0.5, r + 0.5, text, fontsize=5 if k <= 8 else 4.5, ha="center", va="center",
                        color="white" if dark else style.INK, zorder=5)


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


def _hemi_split(ax, blocks, k, layout):
    """Stronger line between left and right hemisphere in a network matrix."""
    b = next((a for (h, _, a, _) in blocks if h == "R"), None)
    if b:
        segs = [[(b, b), (b, k)], [(0, b), (b, b)]] if layout == "lower" else [[(b, 0), (b, k)], [(0, b), (k, b)]]
        ax.add_collection(LineCollection(segs, colors=HEMI_LINE, linewidths=0.5, zorder=4.5))


def _network(matrix, atlas, *, layout, reduce, normalise, width, annotate=True):
    keys, blocks = network_blocks(atlas)
    _, P, N = network_counts(matrix, atlas, normalise)
    k = len(keys)
    share = normalise == "share"
    unit_label = "(%)" if share else "edges"  # share: % of possible region pairs
    num = dict(decimals=1) if share else dict(integer=True)

    with style.context():
        if reduce == "difference":
            D = P - N
            vmax = np.abs(D).max() or 1
            cell = min((width - 2 * PAD_MM - LABEL_MM) / k, 5.0)
            fig, ax, size_mm, (left, right) = _frame(width, k * cell, False)
            _equal_axes(ax, k)
            _cells(ax, D, k, C.DIVERGING, vmax, share, annotate, signed_text=True)
            _grid(ax, k, "lower")
            _hemi_split(ax, blocks, k, "lower")
            _labels(ax, atlas, blocks, k, k * cell, "bottom", dots=True)
            _colorbar(fig, size_mm, right - 16, 5.6, C.DIVERGING, (1, 1), -vmax, vmax,
                      f"Positive − negative {unit_label}", mid="0", **num)
            return fig, ax

        if layout == "split":  # one matrix: positive below the diagonal, negative above
            vmax = max(P.max(), N.max()) or 1
            cell = min((width - 2 * PAD_MM - LABEL_MM) / k, 5.0)
            fig, ax, size_mm, (left, right) = _frame(width, k * cell, False)
            _equal_axes(ax, k)
            Poff = P.copy()
            np.fill_diagonal(Poff, 0)
            _cells(ax, Poff, k, C.POSITIVE, vmax, share, annotate)
            for d in range(k):  # diagonal holds both signs: lower-left positive, upper-right negative
                for v, cmap, tri, pos in ((P[d, d], C.POSITIVE, [(d, d), (d, d + 1), (d + 1, d + 1)], (0.3, 0.7)),
                                          (N[d, d], C.NEGATIVE, [(d, d), (d + 1, d), (d + 1, d + 1)], (0.7, 0.3))):
                    if v:
                        t = v / vmax
                        ax.add_patch(Polygon(tri, closed=True, fc=cmap(t), ec="none", zorder=2))
                        if annotate:
                            ax.text(d + pos[0], d + pos[1], _fmt_cell(v, share), fontsize=3.8, ha="center",
                                    va="center", color="white" if t > 0.55 else style.INK, zorder=5)
            ax.add_collection(LineCollection([[(d, d), (d + 1, d + 1)] for d in range(k)], colors=GRID,
                                             linewidths=0.3, zorder=4))
            for r in range(k):
                for c in range(r):
                    v = N[r, c]
                    if v:
                        t = v / vmax
                        ax.add_patch(Rectangle((r, c), 1, 1, fc=C.NEGATIVE(t), ec="none", zorder=2))
                        if annotate:
                            ax.text(r + 0.5, c + 0.5, _fmt_cell(v, share), fontsize=4.5, ha="center",
                                    va="center", color="white" if t > 0.55 else style.INK, zorder=5)
            _grid(ax, k, "full")
            _hemi_split(ax, blocks, k, "full")
            _labels(ax, atlas, blocks, k, k * cell, "bottom", dots=True)
            x = right
            for cmap, name in ((C.NEGATIVE, "Negative · above"), (C.POSITIVE, "Positive · below")):
                x -= 16
                _colorbar(fig, size_mm, x, 5.6, cmap, (1, 1), 0, vmax, name, **num)
                x -= 4
            return fig, ax

        # pair: one lower triangle per sign, side by side, one shared scale
        panels = [(M, cmap, name) for M, cmap, name in ((P, C.POSITIVE, "Positive"), (N, C.NEGATIVE, "Negative"))
                  if M.any()]
        vmax = max(M.max() for M, _, _ in panels)
        gap = 4.0
        cell = min((width - 2 * PAD_MM - len(panels) * LABEL_MM - gap * (len(panels) - 1)) / (k * len(panels)), 6.0)
        block = k * cell + LABEL_MM
        title = 4.5
        height = PAD_MM + title + k * cell + LABEL_MM + BOTTOM_MM
        fig = plt.figure(figsize=style.mm(width, height))
        size_mm = (width, height)
        x0 = (width - (len(panels) * block + gap * (len(panels) - 1))) / 2
        _, counts_P, counts_N = network_counts(matrix, atlas)
        totals = {"Positive": int(counts_P.sum()), "Negative": int(counts_N.sum())}
        axes = []
        for m, (M, cmap, name) in enumerate(panels):
            ax = _mm_axes(fig, size_mm, x0 + m * (block + gap) + LABEL_MM, BOTTOM_MM + LABEL_MM, k * cell, k * cell)
            ax.set_axis_off()
            _equal_axes(ax, k)
            _cells(ax, M, k, cmap, vmax, share, annotate)
            _grid(ax, k, "lower")
            _hemi_split(ax, blocks, k, "lower")
            _labels(ax, atlas, blocks, k, k * cell, "bottom", dots=True)
            ax.text(k / 2, -0.6, f"{name} · {totals[name]} edges", fontsize=6, ha="center", va="bottom")
            axes.append(ax)
        x = x0 + len(panels) * block + gap * (len(panels) - 1)
        for M, cmap, name in panels[::-1]:
            x -= 16
            _colorbar(fig, size_mm, x, 5.6, cmap, (1, 1), 0, vmax, f"{name} {unit_label}", **num)
            x -= 4
        return fig, axes


# ---------------------------------------------------------------- public


def matrix(matrix, atlas, *, level="region", layout=None, reduce="count", normalise=None, signed=None,
           annotate=True, width=None):
    """Connectivity matrix in the atlas' standard order, hemisphere by hemisphere.

    level : "region" (every region pair) or "network" (edges counted per pair
        of networks, hemispheres separate)
    layout : region level: "lower" triangle, "full", or "split" (positive
        below the diagonal, negative above); default "split" for sparse
        signed results (e.g. CPM edges), "lower" for dense matrices. Network level: "pair" (one triangle per
        sign, side by side; default) or "split" (one matrix).
    reduce : network level: "count" (default) or "difference" (positive
        minus negative, one triangle)
    normalise : network level: None (edge counts) or "share" (percent of the
        possible region pairs, so large networks are not favoured)
    width : figure width in mm; default 89 (region level), 120 (network pair)
    """
    matrix = check_matrix(matrix, atlas)
    if signed is None:
        signed = bool(np.nanmin(matrix) < 0)
    if level == "network":
        layout = layout or "pair"
        width = width or (style.ONE_HALF if layout == "pair" and reduce != "difference" else style.SINGLE)
        return _network(matrix, atlas, layout=layout, reduce=reduce, normalise=normalise, width=width,
                        annotate=annotate)
    if layout is None:
        off = ~np.eye(len(matrix), dtype=bool)
        sparse = np.count_nonzero(matrix[off]) / off.sum() < SPARSE_BELOW
        layout = "split" if signed and sparse else "lower"
    return _region(matrix, atlas, layout=layout, signed=signed, width=width or style.SINGLE)
