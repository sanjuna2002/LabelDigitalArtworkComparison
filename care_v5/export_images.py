"""Save every v5 synthetic picture as a PNG, sorted by split and symbol.

    .venv-train\\Scripts\\python -m care_v5.export_images

care_v5/data/synthetic_images/
    train/<NN>_<name>/<name>_0001.png ...      (30,080)
    validation/<NN>_<name>/...                 ( 3,760)
    test/<NN>_<name>/...                       ( 3,760)
    unseen_marks/unseen_0001.png ...           ( 1,200, rejection test only)
    _overview/<NN>_<name>.png                  (100 training examples per class)
    index.csv                                  (class, meaning, images per split)

Pictures are saved as black ink on white, like a printed label. The model
gets the same picture with ink as 1 and paper as 0 (engine/care/preprocess.py).
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from engine.care.names import BY_NAME
from care_v5.synth import build, unseen_marks
from care_v5.vocab import CLASSES

OUT = Path(__file__).parent / "data" / "synthetic_images"
SPLITS = {0: "train", 1: "validation", 2: "test"}


def main():
    x, y, kind, split = build()
    rows = []
    (OUT / "_overview").mkdir(parents=True, exist_ok=True)
    for c, name in enumerate(CLASSES):
        folder = f"{c:02d}_{name}"
        counts = {}
        for s, sname in SPLITS.items():
            d = OUT / sname / folder
            d.mkdir(parents=True, exist_ok=True)
            idx = np.nonzero((y == c) & (split == s))[0]
            for k, i in enumerate(idx, 1):
                tag = f"_{kind[i]}" if name == "_other" else ""
                cv2.imwrite(str(d / f"{name}{tag}_{k:04d}.png"), 255 - x[i])
            counts[sname] = len(idx)
        idx = np.nonzero((y == c) & (split == 0))[0][:100]
        tiles = [cv2.copyMakeBorder(cv2.resize(255 - x[i], (128, 128), interpolation=cv2.INTER_NEAREST),
                                    3, 3, 3, 3, cv2.BORDER_CONSTANT, value=190) for i in idx]
        grid = np.vstack([np.hstack(tiles[r:r + 10]) for r in range(0, len(tiles), 10)])
        head = np.full((50, grid.shape[1]), 255, np.uint8)
        cv2.putText(head, f"{name} - first 100 of {counts['train']} training pictures", (8, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
        cv2.imwrite(str(OUT / "_overview" / f"{folder}.png"), np.vstack([head, grid]))
        s = BY_NAME.get(name)
        rows.append({"class_no": c, "folder": folder, "symbol_name": name,
                     "category": s.category if s else "other",
                     "meaning": s.text if name != "_other" else "Not a care icon (letters, pictograms, broken icons, scribbles)",
                     **counts, "total": sum(counts.values())})
        print(folder, counts)
    um = OUT / "unseen_marks"
    um.mkdir(exist_ok=True)
    for k, img in enumerate(unseen_marks(), 1):
        cv2.imwrite(str(um / f"unseen_{k:04d}.png"), 255 - img)
    with open(OUT / "index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("total", sum(r["total"] for r in rows), "+ 1200 unseen marks ->", OUT)


if __name__ == "__main__":
    main()
