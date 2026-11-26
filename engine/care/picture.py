"""Classic picture measures for two icons (shown for reference, not used to decide).

Both icons are first prepared the same way as for the model
(preprocess.normalise: grey, cropped to the ink, centred, 64x64, ink = 1),
then compared directly, trying small shifts of up to 2 px and keeping the best:

    pixel_correlation  normalised cross-correlation of the two pictures, -1..1
    ssim               structural similarity (Wang et al., 2004), Gaussian 7x7 window, -1..1

The app's MATCHED / WRONG decision uses the model's fingerprint similarity
(verify.py). On the evaluation these measures separated look-alike icons much
worse (ROC AUC about 0.66-0.70 vs 0.998), because they react to drawing style
and hardly to the small dots, bars and digits that carry the meaning.
"""

from __future__ import annotations

import cv2
import numpy as np

from .preprocess import normalise


def _shifts(a: np.ndarray):
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            yield np.roll(np.roll(a, dy, 0), dx, 1)


def pixel_correlation_norm(a: np.ndarray, b: np.ndarray) -> float:
    """On pictures already normalised to 64x64 (ink = 1)."""
    bb = b - b.mean()
    bb /= np.linalg.norm(bb) + 1e-6
    best = -1.0
    for s in _shifts(a):
        s = s - s.mean()
        s /= np.linalg.norm(s) + 1e-6
        best = max(best, float((s * bb).sum()))
    return best


def ssim_norm(a: np.ndarray, b: np.ndarray) -> float:
    """On pictures already normalised to 64x64 (ink = 1)."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    c1, c2 = 0.01 ** 2, 0.03 ** 2

    def g(x):
        return cv2.GaussianBlur(x, (7, 7), 1.5)

    mb = g(b)
    sbb = g(b * b) - mb * mb
    best = -1.0
    for s in _shifts(a):
        ma = g(s)
        saa = g(s * s) - ma * ma
        sab = g(s * b) - ma * mb
        m = ((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma * ma + mb * mb + c1) * (saa + sbb + c2))
        best = max(best, float(m.mean()))
    return best


def pixel_correlation(img_a: np.ndarray, img_b: np.ndarray) -> float:
    return pixel_correlation_norm(normalise(img_a), normalise(img_b))


def ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    return ssim_norm(normalise(img_a), normalise(img_b))
