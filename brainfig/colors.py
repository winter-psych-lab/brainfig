"""Colormaps and palettes.

Edge colormaps start close to the paper colour, so weak connections recede
and only strong ones carry visual weight.
"""

from matplotlib.colors import LinearSegmentedColormap


def ramp(name, colors, n=256):
    return LinearSegmentedColormap.from_list(name, colors, N=n)


# Pale yellow -> teal -> navy (YlGnBu-like), as in de Lange et al. 2019.
EDGES = ramp("bf_edges", ["#eeeec4", "#c2e3b3", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#172f73"])

# Signed networks (e.g. CPM positive / negative): two one-sided ramps
# instead of one diverging map, so each sign fades out on its own.
POSITIVE = ramp("bf_positive", ["#f2d3c9", "#e29a82", "#c65a43", "#8e1f1d"])
NEGATIVE = ramp("bf_negative", ["#d2dcee", "#8ea8d4", "#3f66ae", "#1b2d6b"])

# Matrices: the two edge ramps joined through white, so a matrix and a
# connectome of the same data use the same reds and blues.
DIVERGING = ramp("bf_diverging", ["#1b2d6b", "#3f66ae", "#8ea8d4", "#d2dcee", "#ffffff",
                                  "#f2d3c9", "#e29a82", "#c65a43", "#8e1f1d"])

# Surface maps. Sequential: cream -> coral -> plum (no white end, so low
# values never read as missing data on a grey brain). Diverging alternative
# in teal-cream-coral for maps without a natural red/blue meaning.
SEQUENTIAL = ramp("bf_sequential", ["#f3e6c8", "#efc08f", "#e38a68", "#c4524f", "#8e2a45", "#4f1a3c"])
TEAL_CORAL = ramp("bf_teal_coral", ["#1f5f5b", "#4f9a91", "#a9d3c8", "#f4eddc", "#f1b48d", "#dd7356", "#9c3524"])

SURFACE_GYRUS = "#dcdcdc"
SURFACE_SULCUS = "#a9a9a9"
SURFACE_WALL = "#d4d4d4"

NEUTRAL_EDGE = ramp("bf_neutral_edge", ["#dcdcdc", "#a6a6a6", "#595959"])

NODE_GREY = "#9b9b9b"
NODE_FAINT = "#d4d4d4"

SILHOUETTE_LINE = "#bdbdbd"
SILHOUETTE_FILL = "#f3f3f3"

# Yeo et al. 2011 7-network colours (official) and a muted variant that
# sits better next to grey edges and in print.
YEO7 = {
    "Vis": "#781286",
    "SomMot": "#4682b4",
    "DorsAttn": "#00760e",
    "SalVentAttn": "#c43afa",
    "Limbic": "#dcf8a4",
    "Cont": "#e69422",
    "Default": "#cd3e4e",
}
YEO7_MUTED = {
    "Vis": "#8759a3",
    "SomMot": "#5a8fbd",
    "DorsAttn": "#3d8a57",
    "SalVentAttn": "#c37ad3",
    "Limbic": "#a9b85e",
    "Cont": "#df9a3e",
    "Default": "#c4505c",
}
CATEGORICAL_MUTED = [
    "#5a8fbd", "#c4505c", "#3d8a57", "#df9a3e", "#8759a3", "#4fa3a5",
    "#b5674d", "#7f8c3a", "#c37ad3", "#6b6b9e", "#a08c5b", "#4d7f8c",
]


def categorical(n, skip=0):
    """``n`` muted categorical colours (cycled), starting after ``skip``."""
    return [CATEGORICAL_MUTED[(skip + i) % len(CATEGORICAL_MUTED)] for i in range(n)]


# Front-to-back order (mean y of Schaefer-400 parcels), fixed so chord plots
# of different Schaefer resolutions share one layout.
YEO7_ORDER = ["Limbic", "Cont", "Default", "SalVentAttn", "SomMot", "DorsAttn", "Vis"]

YEO7_ABBR = {
    "Vis": "VIS",
    "SomMot": "SMN",
    "DorsAttn": "DAN",
    "SalVentAttn": "VAN",
    "Limbic": "LIM",
    "Cont": "FPN",
    "Default": "DMN",
}
YEO7_NAMES = {
    "Vis": "Visual",
    "SomMot": "Somatomotor",
    "DorsAttn": "Dorsal attention",
    "SalVentAttn": "Ventral attention",
    "Limbic": "Limbic",
    "Cont": "Control",
    "Default": "Default mode",
}
