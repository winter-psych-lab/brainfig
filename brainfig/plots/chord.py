"""Chord (circle) plot of connections between regions or groups.

Layout follows the classic CPM circle plot: left hemisphere on the left
half, right hemisphere mirrored on the right, anterior at the top. Groups
(networks or lobes) are ordered front to back by their mean y coordinate,
and regions within a group likewise.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba_array
from matplotlib.patches import Wedge

from .. import colors as C
from .. import layout, style
from ..atlases import check_matrix, resolve
from .connectome import (
    _colorbar,
    _edge_colors,
    _highlight_mask,
    _mm_axes,
    _node_sizes,
    _size_legend,
    _strength,
    select_edges,
)

R_NODE = 1.0  # nodes / edge ends
R_RING = (1.05, 1.11)  # group band
R_LABEL = 1.17
R_HUB_LABEL = 0.95  # hub names just inside the nodes
MIN_SIDE_MM = 34.0  # smallest circle; below ~40 mm hub labels are left out
HUB_LABEL_MIN_MM = 40.0
HEMI_GAP_DEG = 10.0  # gap at top and bottom between hemispheres
GROUP_GAP = 1.5  # gap between groups, in region slots
PAD_MM = 1.5
BOTTOM_MM = 9.0


# ---------------------------------------------------------------- layout


def _group_order(atlas):
    """Groups front (top of the circle) to back: the atlas' fixed order if it
    has one, otherwise by the mean y of each group's regions."""
    present = set(atlas.networks)
    if atlas.group_order:
        fixed = [g for g in atlas.group_order if g in present]
        return fixed + sorted(present - set(fixed))
    y = atlas.labels.groupby("network")["y"].mean()
    return list(y.sort_values(ascending=False).index)


def region_angles(atlas):
    """Angle (radians) for every region and the angular span of each group.

    Returns ``angles`` (N,) and a list of ``(hemi, group, theta_start, theta_end)``.
    """
    lab = atlas.labels
    groups = _group_order(atlas)
    angles = np.full(len(lab), np.nan)
    spans = []
    half = np.pi - np.radians(HEMI_GAP_DEG)
    for hemi, sign in (("L", +1), ("R", -1)):  # L counter-clockwise, R clockwise from the top
        members = [
            lab.index[(lab["hemi"] == hemi) & (lab["network"] == g)].to_numpy() for g in groups
        ]
        members = [m[np.argsort(-lab.loc[m, "y"].to_numpy())] for m in members if len(m)]
        if not members:
            continue
        n_slots = sum(len(m) for m in members) + GROUP_GAP * (len(members) - 1)
        step = half / n_slots
        theta = np.pi / 2 + sign * np.radians(HEMI_GAP_DEG) / 2
        for m in members:
            start = theta
            for i in m:
                angles[i] = theta + sign * step / 2
                theta += sign * step
            spans.append((hemi, lab.loc[m[0], "network"], start, theta))
            theta += sign * GROUP_GAP * step
    return angles, spans


def _unit(theta):
    return np.column_stack([np.cos(theta), np.sin(theta)])


def _bezier(p0, p1, p2, p3, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def _pull(d):
    """Control-point radius for ends ``d`` radians apart: neighbours stay
    near the rim (no hooks), opposite ends pass close to the centre."""
    return 0.92 * (1 - d / np.pi) ** 1.5


def _angdist(a, b):
    return np.abs(np.angle(np.exp(1j * (a - b))))


def _edge_paths(ai, aj, bundle_i=None, bundle_j=None):
    """Cubic Bézier per edge. With ``bundle_*`` (group mid-angles) the control
    points sit on the groups, so edges between the same two groups run
    together; edges within one group are not bundled."""
    paths = []
    for k in range(len(ai)):
        d = _angdist(ai[k], aj[k])
        th_i, th_j, r = ai[k], aj[k], _pull(d)
        if bundle_i is not None and bundle_i[k] != bundle_j[k]:
            # bundle long edges only: short ones (neighbouring groups) would loop
            s_ = np.clip((d - 0.6) / 1.2, 0, 1)
            th_i += s_ * np.angle(np.exp(1j * (bundle_i[k] - ai[k])))
            th_j += s_ * np.angle(np.exp(1j * (bundle_j[k] - aj[k])))
            r = (1 - s_) * r + s_ * max(0.25, _pull(_angdist(bundle_i[k], bundle_j[k])))
        u_i, u_j = _unit(np.array([ai[k], aj[k]]))
        c_i, c_j = _unit(np.array([th_i, th_j])) * r
        paths.append(_bezier(u_i * R_NODE, c_i, c_j, u_j * R_NODE))
    return paths


MIN_LABEL_DEG = 7.0  # ring labels of shorter arcs are left out (they would collide)


def _ring(ax, atlas, spans, ring):
    for hemi, group, a0, a1 in spans:
        lo, hi = sorted(np.degrees([a0, a1]))
        color = atlas.group_color(group) if ring == "color" else "#d6d6d6"
        ax.add_patch(Wedge((0, 0), R_RING[1], lo, hi, width=R_RING[1] - R_RING[0], fc=color, ec="none", zorder=1))
        if hi - lo < MIN_LABEL_DEG:
            continue
        mid = np.radians((lo + hi) / 2)
        x, y = np.cos(mid) * R_LABEL, np.sin(mid) * R_LABEL
        ha = "center" if abs(np.cos(mid)) < 0.15 else ("left" if x > 0 else "right")
        ax.text(x, y, atlas.group_short(group), fontsize=5, ha=ha, va="center",
                color=style.INK if ring == "color" else style.INK_MUTED)


def _hemisphere_labels(ax):
    kw = dict(fontsize=5, color=style.INK_MUTED, ha="center", va="bottom")
    ax.text(-0.38, 1.27, "L", **kw)
    ax.text(0.38, 1.27, "R", **kw)


def _square_figure(width_mm, bottom_mm=None, side_max=66.0, max_height=None):
    bottom_mm = layout.band(BOTTOM_MM) if bottom_mm is None else bottom_mm
    side = min(width_mm - 2 * PAD_MM, side_max)
    if max_height is not None:  # shrink the circle so the whole plot fits
        side = max(min(side, max_height - PAD_MM - bottom_mm), MIN_SIDE_MM)
    height = PAD_MM + side + bottom_mm
    fig, frame = layout.canvas(width_mm, height)
    x0 = (width_mm - side) / 2
    ax = _mm_axes(fig, frame, x0, bottom_mm, side, side)
    lim = 1.42
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig, ax, frame, (x0, x0 + side)


# ---------------------------------------------------------------- region level


@layout.legend_switch
def chord(
    matrix,
    atlas,
    *,
    level="region",
    signed=None,
    ring="color",
    bundle=True,
    highlight=None,
    node_size="degree",
    edge_width=(0.15, 0.9),
    edge_alpha=(0.35, 1.0),
    colorbar=True,
    size_legend=True,
    hub_labels=5,
    width=style.SINGLE,
    max_height=None,
):
    """Circle plot of the non-zero entries of ``matrix``.

    level : "region" draws every edge between regions; "network" draws one
        ribbon per pair of groups (per hemisphere), its width = number of edges.
    ring : "color" (group colours) or "grey" band around the circle
    bundle : route region-level edges through their groups, so edges between
        the same two groups run together (default); False draws direct curves
    highlight : as in ``connectome``; default None keeps all nodes grey, since
        the ring already shows the networks
    hub_labels : name the regions with the most edges: a number (default 5,
        ties broken by strength), a list of region indices, or False
    max_height : total height limit in mm; the circle shrinks to fit (used by
        ``Figure`` to match the other panels in a row)
    legends : False drops colorbars and the degree legend (and their space)
    """
    atlas = resolve(atlas)
    matrix = check_matrix(matrix, atlas)
    if signed is None:
        signed = bool(np.nanmin(matrix) < 0)
    if level == "network":
        return _network_chord(matrix, atlas, signed=signed, width=width)

    rows, cols, w = select_edges(matrix)
    t = _strength(w)
    rgba = _edge_colors(w, t, signed, None, edge_alpha)
    lw = edge_width[0] + (edge_width[1] - edge_width[0]) * t**1.5
    order = np.argsort(t, kind="stable")

    angles, spans = region_angles(atlas)
    degree = np.bincount(np.concatenate([rows, cols]), minlength=atlas.n_regions)
    strength = np.bincount(np.concatenate([rows, cols]), weights=np.abs(np.concatenate([w, w])),
                           minlength=atlas.n_regions)
    nsize = _node_sizes(node_size, degree)
    ncol = to_rgba_array([C.NODE_GREY] * atlas.n_regions)
    hl = _highlight_mask(highlight, degree, strength)
    if hl.any():
        ncol[hl] = to_rgba_array([atlas.group_color(g) for g in atlas.networks[hl]])

    bundle_i = bundle_j = None
    if bundle:
        mid = {(h, g): (a0 + a1) / 2 for h, g, a0, a1 in spans}
        key = list(zip(atlas.hemi, atlas.networks))
        bundle_i = np.array([mid[key[i]] for i in rows])
        bundle_j = np.array([mid[key[j]] for j in cols])

    with style.context():
        n_bars = 2 if signed and (w < 0).any() and (w > 0).any() else 1
        legend_w = 20 * n_bars * bool(colorbar and len(w)) + 17 * bool(size_legend and degree.max() > 0)
        # too narrow: degree legend on a row of its own
        stack = layout.show_legends() and legend_w > width - 2 * PAD_MM
        fig, ax, size_mm, (left, right) = _square_figure(width, layout.band(BOTTOM_MM) + (7.0 if stack else 0.0),
                                                         max_height=max_height)
        _ring(ax, atlas, spans, ring)
        _hemisphere_labels(ax)
        paths = _edge_paths(angles[rows], angles[cols],
                            None if bundle_i is None else bundle_i, None if bundle_j is None else bundle_j)
        ax.add_collection(LineCollection([paths[k] for k in order], colors=rgba[order],
                                         linewidths=lw[order], capstyle="round", zorder=2))
        show = np.flatnonzero(degree > 0)
        show = show[np.argsort(hl[show], kind="stable")]  # coloured hubs on top
        xy = _unit(angles[show]) * R_NODE
        ax.scatter(xy[:, 0], xy[:, 1], s=nsize[show] ** 2, c=ncol[show],
                   edgecolors="white", linewidths=0.2, zorder=3)
        side_mm = ax.get_position().width * fig.get_figwidth() * 25.4
        if side_mm >= HUB_LABEL_MIN_MM:
            _label_hubs(ax, atlas, angles, _hub_indices(hub_labels, degree, strength))

        x = right
        if colorbar and len(w):
            if signed:
                for mask, cmap, name in ((w < 0, C.NEGATIVE, "Negative"), (w > 0, C.POSITIVE, "Positive")):
                    if mask.any():
                        x -= 16
                        a = np.abs(w[mask])
                        _colorbar(fig, size_mm, x, 5.6, cmap, edge_alpha, a.min(), a.max(), name)
                        x -= 4
            else:
                x -= 16
                _colorbar(fig, size_mm, x, 5.6, C.POSITIVE, edge_alpha, w.min(), w.max(), "Connectivity (r)")
                x -= 4
        if size_legend and isinstance(node_size, str) and degree.max() > 0:
            if stack:
                _size_legend(fig, size_mm, right - 17, 12.6, degree.max())
            else:
                x -= 17
                _size_legend(fig, size_mm, x, 5.6, degree.max())
    return fig, ax


def _hub_indices(hub_labels, degree, strength):
    if hub_labels is None or hub_labels is False:
        return np.array([], int)
    if isinstance(hub_labels, (int, np.integer)) and not isinstance(hub_labels, bool):
        top = np.lexsort((strength, degree))[::-1][:hub_labels]
        return top[degree[top] > 0]
    return np.asarray(hub_labels, int)


def _label_hubs(ax, atlas, angles, idx):
    """Region names along the radius, ending just inside their node."""
    halo = [patheffects.withStroke(linewidth=1.6, foreground="white")]
    for i in idx:
        th = angles[i]
        x, y = np.cos(th) * R_HUB_LABEL, np.sin(th) * R_HUB_LABEL
        right_side = np.cos(th) >= 0
        rot = np.degrees(th) if right_side else np.degrees(th) + 180
        ax.text(x, y, atlas.short_name(i), fontsize=5, rotation=rot, rotation_mode="anchor",
                ha="right" if right_side else "left", va="center", zorder=4, path_effects=halo)


# ---------------------------------------------------------------- network level


def _group_counts(rows, cols, keys, index):
    n = len(index)
    G = np.zeros((n, n))
    for i, j in zip(rows, cols):
        a, b = index[keys[i]], index[keys[j]]
        G[a, b] += 1
        if a != b:
            G[b, a] += 1
    return G


def _arc(a0, a1, r, n=24):
    th = np.linspace(a0, a1, n)
    return np.column_stack([np.cos(th), np.sin(th)]) * r


def _ribbon(a0, a1, b0, b1, r):
    """Polygon of a chord ribbon between arc [a0, a1] and arc [b0, b1]."""
    pa = _arc(a0, a1, r)
    pb = _arc(b0, b1, r)
    to_b = _bezier(pa[-1], pa[-1] * 0.15, pb[0] * 0.15, pb[0], n=30)
    to_a = _bezier(pb[-1], pb[-1] * 0.15, pa[0] * 0.15, pa[0], n=30)
    return np.vstack([pa, to_b, pb, to_a])


NET_GAP = np.radians(2.5)


def _network_arcs(nodes):
    """Equal, fixed arc per (hemisphere, group): L counter-clockwise from the
    top, R mirrored, so every panel has the same layout."""
    hemi_gap = np.radians(HEMI_GAP_DEG)
    order = [k for k, (h, _) in enumerate(nodes) if h == "L"] + \
            [k for k, (h, _) in enumerate(nodes) if h == "R"][::-1]
    n_gaps = len(order) - 2
    arc = (2 * np.pi - 2 * hemi_gap - NET_GAP * n_gaps) / len(order)
    start, theta, prev = {}, np.pi / 2 + hemi_gap / 2, "L"
    for k in order:
        if nodes[k][0] != prev:
            theta += hemi_gap - NET_GAP
            prev = nodes[k][0]
        start[k] = (theta, theta + arc)
        theta += arc + NET_GAP
    return order, start, arc


def _network_panel(ax, atlas, G, nodes, unit):
    """One chord circle: fixed group arcs, a ribbon per group pair (width = edge count * unit).

    A ribbon takes the colour of its busier end (the network with more edges
    in this circle), so a widely connected network shows as one colour fanning out.
    """
    order, start, arc = _network_arcs(nodes)
    total = G.sum(1) + np.diag(G)  # self-pairs use two ends
    # centre each group's ribbons within its arc
    cursor = {k: start[k][0] + (arc - total[k] * unit) / 2 for k in start}
    polys, colors, widths = [], [], []
    pos = {k: i for i, k in enumerate(order)}
    for a in order:
        partners = sorted(range(len(nodes)), key=lambda b: (pos[b] - pos[a]) % len(order))
        for b in partners:
            if G[a, b] == 0 or (b in pos and pos[b] < pos[a]):
                continue
            wa = G[a, b] * unit
            a0 = cursor[a]
            cursor[a] += wa
            if a == b:
                b0 = cursor[a]
                cursor[a] += wa
            else:
                b0 = cursor[b]
                cursor[b] += wa
            polys.append(_ribbon(a0, a0 + wa, b0, b0 + wa, R_RING[0] - 0.01))
            owner = a if total[a] >= total[b] else b
            colors.append(atlas.group_color(nodes[owner][1]))
            widths.append(wa)
    draw = np.argsort(widths)[::-1]  # wide ribbons first, thin ones stay visible on top
    ax.add_collection(PolyCollection([polys[i] for i in draw], facecolors=[colors[i] for i in draw],
                                     edgecolors="white", linewidths=0.2, alpha=0.7, zorder=2))

    for k, (hemi, group) in enumerate(nodes):
        a0, a1 = start[k]
        lo, hi = np.degrees([a0, a1])
        ax.add_patch(Wedge((0, 0), R_RING[1], lo, hi, width=R_RING[1] - R_RING[0],
                           fc=atlas.group_color(group), ec="none", zorder=1))
        mid = (a0 + a1) / 2
        x, y = np.cos(mid) * R_LABEL, np.sin(mid) * R_LABEL
        ha = "center" if abs(np.cos(mid)) < 0.15 else ("left" if x > 0 else "right")
        ax.text(x, y, atlas.group_short(group), fontsize=5, ha=ha, va="center")
    _hemisphere_labels(ax)


def _network_chord(matrix, atlas, *, signed, width):
    rows, cols, w = select_edges(matrix)
    groups = _group_order(atlas)
    nodes = [(h, g) for h in ("L", "R") for g in groups
             if ((atlas.hemi == h) & (atlas.networks == g)).any()]
    index = {n: k for k, n in enumerate(nodes)}
    keys = list(zip(atlas.hemi, atlas.networks))
    panels = [(w > 0, None, "Positive")]
    if signed and (w < 0).any():
        panels.append((w < 0, None, "Negative"))
    counts = [_group_counts(rows[m], cols[m], keys, index) for m, _, _ in panels]
    # one ribbon scale for all panels: the busiest group fills 92% of its arc
    busiest = max((G.sum(1) + np.diag(G)).max() for G in counts)
    unit = 0.92 * _network_arcs(nodes)[2] / max(busiest, 1)

    with style.context():
        n = len(panels)
        side = min((width - 2 * PAD_MM - 4 * (n - 1)) / n, 66.0)
        height = PAD_MM + side + 5.0
        fig, frame = layout.canvas(width, height)
        x0 = (width - (n * side + 4 * (n - 1))) / 2
        axes = []
        for k, (mask, _, name) in enumerate(panels):
            ax = _mm_axes(fig, frame, x0 + k * (side + 4), 5.0, side, side)
            ax.set_xlim(-1.42, 1.42)
            ax.set_ylim(-1.42, 1.42)
            ax.set_aspect("equal")
            ax.set_axis_off()
            _network_panel(ax, atlas, counts[k], nodes, unit)
            ax.text(0, -1.42, f"{name} · {int(mask.sum())} edges", fontsize=6, ha="center", va="top")
            axes.append(ax)
        layout.text(fig, frame, width / 2, 0.01 * height, "Ribbon width: number of edges between two networks",
                    fontsize=5, ha="center", va="bottom", color=style.INK_MUTED)
    return fig, axes
