"""Step B: cut every real care icon out of the sample work orders and artworks.

Writes care_icons/data/real/<kind>/<file>.png and a contact sheet per kind.
Real icons come from customer samples, so data/ is git-ignored.
"""
import glob, sys
from pathlib import Path
import cv2, numpy as np
from engine.care.extract import work_order_icons, artwork_icons
from engine.care.preprocess import normalise

OUT = Path(__file__).parent / "data" / "real"

def sheet(paths, out, cols=15):
    tiles = []
    for p in paths:
        t = (normalise(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) * 255).astype(np.uint8)
        t = cv2.copyMakeBorder(255 - t, 2, 14, 2, 2, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(t, str(len(tiles)), (2, t.shape[0] - 3), cv2.FONT_HERSHEY_PLAIN, 0.7, 0, 1)
        tiles.append(t)
    while len(tiles) % cols: tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.vstack(rows))

def main():
    for kind in ("wo", "art_font", "art_drawn"): (OUT / kind).mkdir(parents=True, exist_ok=True)
    wos = sorted(glob.glob("*/Work Order*/*.pdf")); arts = sorted(glob.glob("*/Artwork/*.pdf"))
    for f in wos:
        wo = Path(f).stem[:11]
        for bi, b in enumerate(work_order_icons(f)):
            print("WO", wo, b.label, [len(r) for r in b.rows])
            for ic in b.icons:
                cv2.imwrite(str(OUT / "wo" / f"{wo}_s{bi}_r{ic.row}_c{ic.col}_{ic.system}.png"), ic.image)
    for f in arts:
        wo = Path(f).stem[:11]
        blocks = artwork_icons(f)
        print("ART", wo, [(b.source, [len(r) for r in b.rows]) for b in blocks])
        for bi, b in enumerate(blocks):
            kind = "art_font" if b.source == "font" else "art_drawn"
            for ic in b.icons:
                ch = ic.font_char.replace(":", "-") or "draw"
                cv2.imwrite(str(OUT / kind / f"{wo}_b{bi}_r{ic.row}_c{ic.col}_{ic.system}_{ch}.png"), ic.image)
    for kind in ("wo", "art_font", "art_drawn"):
        ps = sorted((OUT / kind).glob("*.png"))
        print(kind, len(ps))
        if ps: sheet(ps, OUT / f"sheet_{kind}.png")

if __name__ == "__main__":
    main()
