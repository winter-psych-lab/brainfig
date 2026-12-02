"""Build the docs content: run every example, save its figure, and write the
gallery and API pages. Then `mkdocs build` turns docs/ into the site.

    python docs/build.py && mkdocs build
"""

import ast
import inspect
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import brainfig as bf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DOCS = ROOT / "docs"
GALLERY = DOCS / "gallery"
IMAGES = GALLERY / "images"


def split_docstring(path):
    tree = ast.parse(path.read_text())
    doc = ast.get_docstring(tree) or path.stem
    title, _, text = doc.partition("\n")
    code = path.read_text()
    first = tree.body[0]
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
        code = "\n".join(code.splitlines()[first.end_lineno:]).strip() + "\n"
    return title.strip(), text.strip(), code


def build_gallery():
    IMAGES.mkdir(parents=True, exist_ok=True)
    cards, failed = [], []
    for path in sorted(EXAMPLES.glob("*.py")):
        title, text, code = split_docstring(path)
        t = time.time()
        try:
            ns = runpy.run_path(str(path), run_name="__main__")
        except Exception:
            failed.append(path.name)
            report_failure(path, traceback.format_exc())
            continue
        fig = ns["fig"]
        png = IMAGES / f"{path.stem}.png"
        bf.save(fig, png, dpi=300)
        bf.save(fig, IMAGES / f"{path.stem}.pdf")
        plt.close("all")
        print(f"{path.name}: {time.time() - t:.1f}s")
        (GALLERY / f"{path.stem}.md").write_text(
            f"# {title}\n\n{text}\n\n![{title}](images/{path.stem}.png)\n\n"
            f"[PDF](images/{path.stem}.pdf) · [{path.name}](https://github.com/winter-psych-lab/brainfig/blob/main/examples/{path.name})\n\n"
            f"```python\n{code}```\n")
        cards.append(f'<a class="bf-card" href="{path.stem}/"><img src="images/{path.stem}.png" alt="{title}">'
                     f'<span>{title}</span></a>')
    if failed:
        raise SystemExit(f"{len(failed)} example(s) failed: {', '.join(failed)}")
    (GALLERY / "index.md").write_text(
        "# Gallery\n\nEvery figure below is made by the script on its page, with the package defaults. "
        "Click a figure for its code. Data are downloaded on first use.\n\n"
        '<div class="bf-grid">\n' + "\n".join(cards) + "\n</div>\n")


def report_failure(path, tb):
    """Print the traceback; on GitHub Actions also as an annotation, which is
    readable on the run page (and via the API) without admin rights."""
    print(tb, file=sys.stderr)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        msg = tb.strip().replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        print(f"::error file=examples/{path.name},title={path.name} failed::{msg}")


def print_versions():
    import matplotlib
    import nibabel
    import numpy
    import pandas
    import scipy

    print(f"python {sys.version.split()[0]} numpy {numpy.__version__} scipy {scipy.__version__} "
          f"matplotlib {matplotlib.__version__} pandas {pandas.__version__} nibabel {nibabel.__version__}")


API = [
    ("Plots", ["connectome", "chord", "matrix", "surface", "slices", "glass"]),
    ("Figures", ["Figure", "panel", "save"]),
    ("Data", ["atlas", "cortex", "template", "Atlas"]),
]


def build_api():
    out = ["# API\n", "All plots return matplotlib objects (`fig, axes`) and accept `legends=False`.\n"]
    for section, names in API:
        out.append(f"\n## {section}\n")
        for name in names:
            obj = getattr(bf, name)
            target = obj.__init__ if inspect.isclass(obj) and name != "Atlas" else obj
            try:
                sig = str(inspect.signature(target)).replace("(self, ", "(").replace("(self)", "()")
            except (TypeError, ValueError):
                sig = "(...)"
            doc = inspect.getdoc(obj) or ""
            out.append(f"\n### `bf.{name}`\n\n```python\nbf.{name}{sig}\n```\n\n{doc}\n")
    (DOCS / "api.md").write_text("".join(out))


if __name__ == "__main__":
    print_versions()
    build_api()
    if "--api-only" not in sys.argv:
        build_gallery()
