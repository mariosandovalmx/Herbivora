"""Side-by-side sheets: python compare.py <photo_dir> <run_dir> <out_dir> A,B,S2_gate

Each cell shows the photo pixels the mask keeps, with everything else pure white, cropped to the leaf.
A thin magenta line marks the mask outline so white holes are visible.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from image_io import load_bgr

src, run, out, methods = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split(",")
out.mkdir(parents=True, exist_ok=True)
CELL = 620


def sheet(p):
    im = load_bgr(p)
    ms = {m: cv2.imread(str(run / m / "masks" / f"{p.stem}_mask.png"), 0) > 0 for m in methods}
    ref = np.zeros(im.shape[:2], np.uint8)
    for m in ms.values():
        if 0.005 < m.mean() < 0.6:
            ref |= m.astype(np.uint8)
    ys, xs = np.nonzero(ref)
    y1, y2, x1, x2 = max(0, ys.min() - 60), ys.max() + 60, max(0, xs.min() - 60), xs.max() + 60
    s = min(CELL / (y2 - y1), CELL / (x2 - x1), 1)
    cells = []
    for name, m in [("photo", None), *ms.items()]:
        c = im[y1:y2, x1:x2].copy()
        if m is not None:
            mc = m[y1:y2, x1:x2]
            c[~mc] = 255
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if m is not None:
            small = cv2.resize(mc.astype(np.uint8), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(small, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(c, cs, -1, (255, 0, 255), 1)
        c = cv2.copyMakeBorder(c, 26, CELL - c.shape[0] + 4, 4, CELL - c.shape[1] + 4, cv2.BORDER_CONSTANT, value=(225, 225, 225))
        cv2.putText(c, name, (6, 19), 0, .6, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(c)
    cols = 3 if len(cells) in (3, 5, 6) else 4
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 225))
    cv2.imwrite(str(out / f"{p.stem}.jpg"), np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]), [1, 88])


with ThreadPoolExecutor(6) as ex:
    list(ex.map(sheet, sorted(q for q in src.iterdir() if q.is_file())))
