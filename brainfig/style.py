"""House style: typography, line weights and figure sizing.

All sizes are print sizes. Figures are specified in millimetres so that
5-7 pt text and 0.25-0.75 pt lines come out right at the final column width.
"""

from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

MM = 1 / 25.4  # inches per millimetre

# Nature column widths (mm)
SINGLE = 89
ONE_HALF = 120
DOUBLE = 183

INK = "#262626"
INK_MUTED = "#8a8a8a"

_FONT_DIR = Path(__file__).parent / "fonts"
_fonts_registered = False

RC = {
    # Explicit family names (not "sans-serif"), so text keeps the house font
    # even when the figure is drawn or saved outside ``context()``.
    "font.family": ["Lato", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6,
    "axes.titlesize": 6,
    "axes.labelsize": 6,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "legend.fontsize": 5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.5,
    "lines.linewidth": 0.5,
    "patch.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 600,
}


def _register_fonts():
    global _fonts_registered
    if not _fonts_registered:
        for f in _FONT_DIR.glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
        _fonts_registered = True


@contextmanager
def context():
    """Apply the house style inside a ``with`` block."""
    _register_fonts()
    with mpl.rc_context(RC):
        yield


def mm(*values):
    """Convert millimetres to inches (for ``figsize``)."""
    return tuple(v * MM for v in values)


def save(fig, path, **kwargs):
    """Save with the house settings (embedded, editable fonts; 600 dpi raster)."""
    with context():
        fig.savefig(path, **kwargs)
