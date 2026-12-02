"""Cortical surfaces (fsLR-32k) and per-vertex data.

Files are read from a local folder for now (TemplateFlow tpl-fsLR names);
fetching and caching come with the atlas registry.
"""

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

HEMIS = ("L", "R")


@dataclass
class Mesh:
    vertices: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F, 3)

    @property
    def vertex_normals(self):
        v, f = self.vertices, self.faces
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, f[:, k], fn)
        return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def load_fslr(folder, surface="inflated"):
    """{hemi: Mesh} for ``surface`` in {"inflated", "veryinflated", "midthickness"}."""
    folder = Path(folder)
    out = {}
    for h in HEMIS:
        g = nib.load(folder / f"tpl-fsLR_den-32k_hemi-{h}_{surface}.surf.gii")
        v, f = (a.data for a in g.darrays)
        out[h] = Mesh(np.asarray(v, float), np.asarray(f, int))
    return out


def medial_wall(folder):
    """{hemi: bool array}, True on the medial wall (no cortex)."""
    folder = Path(folder)
    return {h: nib.load(folder / f"tpl-fsLR_hemi-{h}_den-32k_desc-nomedialwall_dparc.label.gii")
            .darrays[0].data < 0.5 for h in HEMIS}


def sulcal_depth(mid, inflated, smooth=2):
    """Approximate FreeSurfer 'sulc': how far each vertex moved along the
    normal when the surface was inflated (positive in sulci, negative on
    gyral crowns), in mm, mean zero."""
    xm = mid.vertices - mid.vertices.mean(0)
    xi = inflated.vertices - inflated.vertices.mean(0)
    n = inflated.vertex_normals
    a, b = (xm * n).sum(1), (xi * n).sum(1)
    s = a.sum() / b.sum()  # bring the inflated surface to the same size
    d = s * b - a
    return _smooth(d - d.mean(), inflated.faces, smooth)


def _smooth(x, faces, steps):
    """Average each vertex with its neighbours ``steps`` times."""
    if steps <= 0:
        return x
    n = len(x)
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    deg = np.bincount(i, minlength=n) + 1.0
    for _ in range(steps):
        x = (np.bincount(i, weights=x[j], minlength=n) + x) / deg
    return x


def load_cifti(path):
    """Read a CIFTI-2 file (e.g. .dlabel.nii) as an object with ``header``
    (a ``Cifti2Header``, so ``header.get_axis(i)`` works) and ``dataobj``.

    Parsed directly from the NIfTI-2 header, the CIFTI XML extension and the
    data block instead of ``nib.load``: CIFTI headers have no voxel sizes
    (pixdim = 0), which some nibabel / numpy combinations reject while
    building the image ("zooms must be positive").
    """
    from types import SimpleNamespace

    import nibabel.cifti2  # noqa: F401  (registers the CIFTI extension type)
    from nibabel.nifti2 import Nifti2Header

    with open(path, "rb") as f:
        hdr = Nifti2Header.from_fileobj(f, check=False)
        ext = next((e for e in hdr.extensions if e.get_code() == 32), None)
        if ext is None:
            raise ValueError(f"{path} has no CIFTI-2 extension.")
        ndim = int(hdr["dim"][0])
        shape = tuple(int(d) for d in hdr["dim"][5:ndim + 1])  # CIFTI rows x columns
        f.seek(int(hdr["vox_offset"]))
        data = np.frombuffer(f.read(), dtype=hdr.get_data_dtype(), count=int(np.prod(shape)))
    return SimpleNamespace(header=ext.get_content(), dataobj=data.reshape(shape, order="F"))


def schaefer_vertex_labels(dlabel_path):
    """{hemi: int array} with the Schaefer region number (1..N) per vertex,
    0 on the medial wall; numbering matches the centroid CSV / atlas order."""
    img = load_cifti(dlabel_path)
    data = np.asarray(img.dataobj)[0].astype(int)
    out = {}
    for name, slc, bm in img.header.get_axis(1).iter_structures():
        h = "L" if name.endswith("LEFT") else "R"
        lab = np.zeros(bm.nvertices[name], int)
        lab[bm.vertex] = data[slc]
        out[h] = lab
    return out


def parcel_to_vertex(values, vertex_labels):
    """Paint one value per region (atlas order) onto vertices; NaN where unlabeled."""
    values = np.asarray(values, float)
    out = {}
    for h, lab in vertex_labels.items():
        v = np.full(len(lab), np.nan)
        m = lab > 0
        v[m] = values[lab[m] - 1]
        out[h] = v
    return out
