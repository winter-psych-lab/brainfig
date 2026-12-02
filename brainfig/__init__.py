"""brainfig: publication-quality brain plots with minimal code."""

__version__ = "0.1.0"

from .atlases import Atlas, schaefer_from_centroid_csv
from .datasets import atlas, cortex, template
from .layout import Figure, panel
from .volumes import Template
from .plots.chord import chord
from .plots.connectome import connectome
from .plots.matrix import matrix
from .plots.slices import glass, slices
from .plots.surface import Cortex, surface
from .style import DOUBLE, ONE_HALF, SINGLE, context, save

__all__ = [
    "atlas",
    "cortex",
    "template",
    "Atlas",
    "schaefer_from_centroid_csv",
    "connectome",
    "chord",
    "matrix",
    "surface",
    "Cortex",
    "slices",
    "glass",
    "Template",
    "Figure",
    "panel",
    "context",
    "save",
    "SINGLE",
    "ONE_HALF",
    "DOUBLE",
]
