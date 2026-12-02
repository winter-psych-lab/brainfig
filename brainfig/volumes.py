"""Volumes in MNI space: template, resampling and projections.

Stat maps may come at any resolution or orientation (e.g. FSL's 2 mm
radiological grid); everything is resampled through world coordinates onto
the 1 mm template grid, with linear interpolation, so slices look smooth
rather than blocky.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

TEMPLATE = "tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
MASK = "tpl-MNI152NLin2009cAsym_res-01_desc-brain_mask.nii.gz"


class Template:
    """T1 image and brain mask on the 1 mm MNI152NLin2009cAsym grid."""

    def __init__(self, t1, mask):
        self.t1, self.mask = t1, mask
        self.affine = t1.affine
        self.data = np.asarray(t1.dataobj, float)
        self.brain = np.asarray(mask.dataobj) > 0.5

    @classmethod
    def from_folder(cls, folder):
        folder = Path(folder)
        return cls(nib.load(folder / TEMPLATE), nib.load(folder / MASK))

    @property
    def shape(self):
        return self.data.shape

    def world(self, axis, index):
        """World coordinate (mm) of voxel ``index`` along ``axis``."""
        ijk = np.zeros(4)
        ijk[axis] = index
        ijk[3] = 1
        return (self.affine @ ijk)[axis]

    def index(self, axis, mm):
        """Nearest voxel index along ``axis`` for world coordinate ``mm``."""
        return int(round((mm - self.affine[axis, 3]) / self.affine[axis, axis]))


def resample_to(img, template, order=1):
    """Resample ``img`` onto the template grid (NaN outside the image)."""
    if isinstance(img, (str, Path)):
        img = nib.load(img)
    src = np.asarray(img.dataobj, float)
    shape = template.shape
    ijk = np.indices(shape, dtype=float).reshape(3, -1)
    world = template.affine @ np.vstack([ijk, np.ones(ijk.shape[1])])
    src_ijk = np.linalg.inv(img.affine) @ world
    out = map_coordinates(src, src_ijk[:3], order=order, mode="constant", cval=np.nan)
    return out.reshape(shape)


def parcels_to_volume(values, atlas_img, template):
    """Paint one value per region (1..N labels) into a volume on the template grid."""
    if isinstance(atlas_img, (str, Path)):
        atlas_img = nib.load(atlas_img)
    lab = np.rint(resample_to(atlas_img, template, order=0)).astype(int)
    values = np.asarray(values, float)
    out = np.full(lab.shape, np.nan)
    m = (lab > 0) & (lab <= len(values))
    out[m] = values[lab[m] - 1]
    return out


def signed_mip(data, axis):
    """Maximum-intensity projection keeping the sign of the largest |value|."""
    d = np.where(np.isfinite(data), data, 0.0)
    idx = np.abs(d).argmax(axis=axis)
    return np.take_along_axis(d, np.expand_dims(idx, axis), axis=axis).squeeze(axis)
