"""View projections and brain silhouettes in MNI space.

Conventions (neurological, as seen by the reader):
- axial: seen from above, left hemisphere on the left, anterior up
- sagittal: seen from the left, anterior to the left
- coronal: seen from behind, left hemisphere on the left
"""

from pathlib import Path

import numpy as np

# For each view: (horizontal axis, sign), (vertical axis, sign), (depth axis, sign).
# Depth grows towards the viewer, so larger depth is drawn later.
VIEWS = {
    "axial": ((0, 1), (1, 1), (2, 1)),
    "sagittal": ((1, -1), (2, 1), (0, -1)),
    "coronal": ((0, 1), (2, 1), (1, -1)),
}

_SILHOUETTE_FILE = Path(__file__).parent / "data" / "silhouettes_mni152nlin2009casym.npz"


def project(xyz, view):
    """Project (N, 3) MNI coordinates to (N, 2) view coordinates and (N,) depth."""
    (h, hs), (v, vs), (d, ds) = VIEWS[view]
    xyz = np.asarray(xyz, float)
    return np.column_stack([hs * xyz[:, h], vs * xyz[:, v]]), ds * xyz[:, d]


def build_silhouettes(mask_img, threshold=0.5, sigma_mm=1.5):
    """Outer brain contours for each view from a (probabilistic) brain mask image."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import find_contours

    data = np.asarray(mask_img.dataobj, float) > threshold
    affine = mask_img.affine
    vox = np.abs(np.diag(affine)[:3])
    out = {}
    for view, ((h, hs), (v, vs), _) in VIEWS.items():
        axis = ({0, 1, 2} - {h, v}).pop()
        proj = data.any(axis=axis).astype(float)
        # remaining axes stay in (h, v) order after removing `axis`
        remaining = [a for a in (0, 1, 2) if a != axis]
        if remaining != sorted([h, v]):
            raise RuntimeError("unexpected axis order")
        sig = [sigma_mm / vox[a] for a in remaining]
        proj = gaussian_filter(proj, sig)
        contours = find_contours(proj, 0.5)
        contour = max(contours, key=len)  # outer outline
        ijk = np.zeros((len(contour), 4))
        ijk[:, remaining[0]] = contour[:, 0]
        ijk[:, remaining[1]] = contour[:, 1]
        ijk[:, 3] = 1
        mni = (affine @ ijk.T).T[:, :3]
        pts, _ = project(mni, view)
        out[view] = pts
    return out


def save_silhouettes(silhouettes, path=_SILHOUETTE_FILE):
    np.savez_compressed(path, **silhouettes)


def silhouette(view):
    """Outer outline of the MNI152NLin2009cAsym brain (incl. cerebellum) for ``view``."""
    with np.load(_SILHOUETTE_FILE) as f:
        return f[view]
