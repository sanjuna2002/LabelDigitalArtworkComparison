"""One icon image -> normalised model input.

Used by both training (care_icons/) and the app, so the model always sees
icons prepared the same way: grey, ink white on black, contrast-stretched (paper white, ink full), cropped to the ink,
centred in a square with a small margin, resized to SIZE x SIZE.
"""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 64
MARGIN = 0.08  # share of the side left empty around the ink


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def ink_mask(gray: np.ndarray, thresh: int = 160) -> np.ndarray:
    return gray < thresh


def normalise(img: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Return float32 array (size, size) in 0..1, ink = 1."""
    gray = to_gray(img).astype(np.float32)
    # contrast stretch: paper -> 0, darkest ink -> 255 (any paper tone or ink grey)
    paper = float(np.percentile(gray, 90))
    darkest = float(gray.min())
    if paper - darkest < 40:  # blank or almost blank
        paper, darkest = 255.0, 0.0
    ink = np.clip((paper - gray) / (paper - darkest) * 255.0, 0, 255)
    mask = ink > 95
    if mask.any():
        ys, xs = np.nonzero(mask)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        ink = ink[y0:y1, x0:x1]
    h, w = ink.shape
    side = int(max(h, w) / (1 - 2 * MARGIN)) + 1
    canvas = np.zeros((side, side), np.float32)
    oy, ox = (side - h) // 2, (side - w) // 2
    canvas[oy:oy + h, ox:ox + w] = ink
    out = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return np.clip(out / 255.0, 0, 1).astype(np.float32)
