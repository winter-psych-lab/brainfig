"""brainfig: publication-quality brain plots with minimal code."""

from .atlases import Atlas, schaefer_from_centroid_csv
from .layout import Figure, panel
from .plots.chord import chord
from .plots.connectome import connectome
from .plots.matrix import matrix
from .plots.surface import Cortex, surface
from .style import DOUBLE, ONE_HALF, SINGLE, context, save

__all__ = [
    "Atlas",
    "schaefer_from_centroid_csv",
    "connectome",
    "chord",
    "matrix",
    "surface",
    "Cortex",
    "Figure",
    "panel",
    "context",
    "save",
    "SINGLE",
    "ONE_HALF",
    "DOUBLE",
]
