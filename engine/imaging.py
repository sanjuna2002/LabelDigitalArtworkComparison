"""Image processing with OpenCV.

* render_page / render_clip: PDF -> numpy image
* find_ink_regions: raster fallback to locate labels when the artwork has
  no vector outlines
* preprocess_for_ocr: clean a label crop before sending it to OCR.space
  (remove coloured guide lines and long rules, pad, upscale, size-limit)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

MM = 72 / 25.4
OCR_MAX_BYTES = 1_000_000  # OCR.space free tier limit is 1 MB per file


def _pix_to_bgr(pix: pymupdf.Pixmap) -> np.ndarray:
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if pix.n == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def render_page(page: pymupdf.Page, dpi: int) -> np.ndarray:
    return _pix_to_bgr(page.get_pixmap(dpi=dpi, alpha=False))


def render_clip(page: pymupdf.Page, bbox, dpi: int, pad_mm: float = 1.0) -> tuple[np.ndarray, tuple]:
    """Render part of the page. Returns (image, clip rect actually used)."""
    pad = pad_mm * MM
    clip = pymupdf.Rect(bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad) & page.rect
    pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
    return _pix_to_bgr(pix), (clip.x0, clip.y0, clip.x1, clip.y1)


def save_png(img: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return str(path)


def remove_coloured(img: np.ndarray, aggressive: bool = False) -> np.ndarray:
    """Turn coloured pixels white; keep black/grey ink.

    Default: only bright saturated colours (cyan/magenta guides, dimension
    lines), so coloured label print survives for OCR. `aggressive` also
    removes dark colours (navy logos) and is used only to locate labels.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 60)
    if aggressive:
        spread = img.max(axis=2).astype(int) - img.min(axis=2).astype(int)
        mask |= spread > 40
    out = img.copy()
    out[mask] = 255
    return out


def remove_long_lines(gray: np.ndarray, min_frac: float = 0.5) -> np.ndarray:
    """Erase straight rules longer than `min_frac` of the crop (outlines, folds)."""
    inv = 255 - gray
    _, bw = cv2.threshold(inv, 60, 255, cv2.THRESH_BINARY)
    h, w = bw.shape
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(w * min_frac)), 1)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(h * min_frac)))))
    lines = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    out = gray.copy()
    out[lines > 0] = 255
    return out


def preprocess_for_ocr(img: np.ndarray, min_height: int = 600, max_side: int = 5000):
    """Clean a crop for OCR.

    Returns (grayscale image, scale applied, padding in px) so OCR pixel
    positions can be mapped back: crop_x = (x - pad) / scale.
    """
    img = remove_coloured(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = remove_long_lines(gray)
    # gentle contrast stretch; hard binarisation hurts thin CJK strokes
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    h, w = gray.shape[:2]
    scale = 1.0
    if h < min_height:
        scale = min_height / max(h, 1)
    if max(h, w) * scale > max_side:  # very long labels: keep within the service's size limits
        scale = max_side / max(h, w)
    if scale != 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    pad = max(20, gray.shape[0] // 20)
    return cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), scale, pad


def encode_for_upload(img: np.ndarray, max_bytes: int = OCR_MAX_BYTES) -> tuple[bytes, float]:
    """PNG-encode, shrinking until under `max_bytes`. Returns (bytes, scale applied)."""
    scale = 1.0
    while True:
        work = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", work, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if ok and (len(buf) <= max_bytes or scale < 0.3):
            return buf.tobytes(), scale
        scale *= 0.8


def find_ink_regions(page: pymupdf.Page, mask_boxes=(), annotation_lines=(), dpi: int = 100) -> list:
    """Raster fallback: cluster dark ink into label-sized blobs.

    Coloured guides are removed, annotation text/boxes are masked, then the
    remaining ink is dilated so each label becomes one blob.
    """
    img = remove_coloured(render_page(page, dpi), aggressive=True)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = dpi / 72
    for b in list(mask_boxes) + [l.bbox for l in annotation_lines]:
        x0, y0, x1, y1 = (int(b[0] * s) - 2, int(b[1] * s) - 2, int(b[2] * s) + 2, int(b[3] * s) + 2)
        gray[max(0, y0):y1, max(0, x0):x1] = 255
    # mask annotation tables (stroked boxes holding proof-sheet wording) from the caller
    _, ink = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY_INV)
    k = max(3, int(2.5 * MM * s))
    ky = max(3, int(4 * MM * s))  # lines of one label are further apart vertically
    blob = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (k, ky)))
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        bw, bh = w / s, h / s
        if bw < 12 * MM or bh < 8 * MM or bw > page.rect.width * 0.75:
            continue
        px, py = k / 2 - 1.5 * MM * s, ky / 2 - 1.5 * MM * s  # undo dilation, keep a 1.5 mm margin
        boxes.append(((x + px) / s, (y + py) / s, (x + w - px) / s, (y + h - py) / s))
    return sorted(boxes, key=lambda b: (round(b[1] / 5), b[0]))
