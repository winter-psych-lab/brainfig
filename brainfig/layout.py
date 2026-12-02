"""Where a plot draws: its own figure, or a panel inside a multi-panel figure.

Every plot asks ``canvas(width_mm, height_mm)`` for somewhere to draw and
places axes with ``mm_axes``. Normally that is a new figure of that size.
Inside ``Figure`` (multi-panel) the same calls first only measure the panel
and then draw into a reserved rectangle of the shared figure, so plot code
does not need to know whether it is a panel.
"""

import inspect
from contextlib import contextmanager
from contextvars import ContextVar

import matplotlib.pyplot as plt

from . import style


class Frame(tuple):
    """(width_mm, height_mm) of a plot, plus where it sits in its figure."""

    def __new__(cls, w, h, ox=0.0, oy=0.0, fig_w=None, fig_h=None):
        self = super().__new__(cls, (w, h))
        self.ox, self.oy = ox, oy
        self.fig_w = w if fig_w is None else fig_w
        self.fig_h = h if fig_h is None else fig_h
        return self


class Measured(Exception):
    def __init__(self, w, h):
        super().__init__(f"{w:.1f} x {h:.1f} mm")
        self.w, self.h = w, h


_target = ContextVar("brainfig_target", default=None)
_legends = ContextVar("brainfig_legends", default=True)
NO_LEGEND_MM = 1.5  # bottom margin of a plot drawn without legends


def show_legends():
    return _legends.get()


def band(mm):
    """Height of a plot's legend band: ``mm``, or a small margin without legends."""
    return mm if _legends.get() else NO_LEGEND_MM


@contextmanager
def legends(on=True):
    """Plots drawn inside skip colorbars and legends when ``on`` is False."""
    token = _legends.set(bool(on))
    try:
        yield
    finally:
        _legends.reset(token)


def canvas(width_mm, height_mm):
    """Return (figure, frame) to draw a plot of this size into."""
    t = _target.get()
    if t is None:
        return plt.figure(figsize=style.mm(width_mm, height_mm)), Frame(width_mm, height_mm)
    if t == "measure":
        raise Measured(width_mm, height_mm)
    fig, ox, oy, fig_w, fig_h = t
    return fig, Frame(width_mm, height_mm, ox, oy, fig_w, fig_h)


def mm_axes(fig, frame, x, y, w, h):
    """Axes at (x, y) mm from the frame's lower-left corner, w x h mm."""
    if not isinstance(frame, Frame):
        frame = Frame(*frame)
    W, H = frame.fig_w, frame.fig_h
    return fig.add_axes([(frame.ox + x) / W, (frame.oy + y) / H, w / W, h / H])


def text(fig, frame, x, y, s, **kw):
    """Figure text at (x, y) mm within the frame."""
    if not isinstance(frame, Frame):
        frame = Frame(*frame)
    return fig.text((frame.ox + x) / frame.fig_w, (frame.oy + y) / frame.fig_h, s, **kw)


def legend_switch(fn):
    """Give a plot function a ``legends=True`` argument (False: no colorbars,
    no legends, no space reserved for them)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, legends=True, **kwargs):
        with globals()["legends"](legends):
            return fn(*args, **kwargs)

    return wrapper


@contextmanager
def _drawing_into(target):
    token = _target.set(target)
    try:
        yield
    finally:
        _target.reset(token)


# ---------------------------------------------------------------- multi-panel


class Panel:
    def __init__(self, fn, *args, width=None, **kwargs):
        self.fn, self.args, self.kwargs, self.width = fn, args, kwargs, width
        self.result = None

    def call(self, width):
        return self.fn(*self.args, **{**self.kwargs, "width": width})


def panel(fn, *args, width=None, **kwargs):
    """A plot call to place in a ``Figure``: ``panel(bf.chord, edges, atlas)``.
    ``width`` (mm) fixes the panel width; otherwise the row is shared evenly."""
    return Panel(fn, *args, width=width, **kwargs)


LETTER_MM = 3.2  # space above each row for panel letters
GAP_MM = 5.0  # between panels in a row
ROW_GAP_MM = 3.0  # between rows (on top of the letter space)


class Figure:
    """A multi-panel figure built row by row, with panel letters a, b, c ...

        fig = bf.Figure(width=bf.DOUBLE)
        fig.row(bf.panel(bf.connectome, edges, atlas), bf.panel(bf.chord, edges, atlas))
        fig.row(bf.panel(bf.surface, values, atlas, cortex), bf.panel(bf.matrix, edges, atlas))
        fig.save("figure2.pdf")
    """

    def __init__(self, width=style.DOUBLE, letters=True, gap=GAP_MM, row_gap=ROW_GAP_MM):
        self.width, self.letters, self.gap, self.row_gap = width, letters, gap, row_gap
        self.rows = []
        self._fig = None

    def row(self, *panels):
        self.rows.append(list(panels))
        return self

    def _widths(self, panels):
        fixed = sum(p.width for p in panels if p.width)
        free = [p for p in panels if not p.width]
        rest = self.width - fixed - self.gap * (len(panels) - 1)
        if free and rest <= 0:
            raise ValueError(f"Fixed panel widths ({fixed:g} mm) leave no room in a {self.width:g} mm figure.")
        share = rest / len(free) if free else 0
        return [p.width or share for p in panels]

    def render(self):
        """Measure every panel, then draw them all into one figure."""
        if self._fig is not None:
            return self._fig
        layout = []  # per row: list of (panel, width, height)
        for panels in self.rows:
            row = [(p, w, self._measure(p, w)) for p, w in zip(panels, self._widths(panels))]
            # panels that can shrink (e.g. chord) match the tallest other panel in their row
            for i, (p, w, h) in enumerate(row):
                others = [hh for j, (_, _, hh) in enumerate(row) if j != i]
                if others and h > max(others) and "max_height" in inspect.signature(p.fn).parameters:
                    p.kwargs.setdefault("max_height", max(others))
                    row[i] = (p, w, self._measure(p, w))
            layout.append(row)
        heights = [max(h for _, _, h in row) for row in layout]
        letter = LETTER_MM if self.letters else 0
        total_h = sum(heights) + len(heights) * letter + self.row_gap * (len(heights) - 1)

        with style.context():
            fig = plt.figure(figsize=style.mm(self.width, total_h))
            top = total_h
            k = 0
            for row, row_h in zip(layout, heights):
                top -= letter
                x = 0.0
                for p, w, h in row:
                    oy = top - h  # panels are top-aligned within a row
                    with _drawing_into((fig, x, oy, self.width, total_h)):
                        p.result = p.call(w)
                    if self.letters:
                        fig.text(x / self.width, (top + letter - 0.4) / total_h, "abcdefghijklmnopqrstuvwxyz"[k],
                                 fontsize=8, fontweight="bold", ha="left", va="top")
                    k += 1
                    x += w + self.gap
                top -= row_h + self.row_gap
        self._fig = fig
        return fig

    @staticmethod
    def _measure(p, w):
        with _drawing_into("measure"):
            try:
                p.call(w)
            except Measured as m:
                return m.h
        raise RuntimeError(f"{p.fn.__name__} did not use brainfig.layout.canvas")

    def save(self, path, **kwargs):
        style.save(self.render(), path, **kwargs)
