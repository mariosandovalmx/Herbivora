"""Native-resolution crops with mask outlines: python zoom.py <run_dir> <out.jpg> methods stem:x,y,size ..."""
import sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from image_io import load_bgr
run, out, methods = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
src = ROOT / "test_imgs - Mixed batch"; rows = []; T = 430
for spec in sys.argv[4:]:
    stem, r = spec.rsplit(":", 1); x, y, s = map(int, r.split(","))
    im = load_bgr(next(src.glob(glob_ := "*" + stem.replace("[", "") + ".jpg")))
    full = next(src.glob(glob_)).stem
    c = im[y:y + s, x:x + s]; cells = []
    for m in (None, *methods):
        v = cv2.resize(c, (T, T), interpolation=cv2.INTER_AREA if s > T else cv2.INTER_NEAREST)
        if m:
            k = cv2.imread(str(run / m / "masks" / f"{full}_mask.png"), 0)[y:y + s, x:x + s]
            k = cv2.resize(k, (T, T), interpolation=cv2.INTER_NEAREST) > 0
            v[~k] = (v[~k] * .25 + np.array([255, 120, 255]) * .75).astype(np.uint8)
        cv2.putText(v, m or stem[-9:], (5, 16), 0, .5, (0, 0, 255), 1, cv2.LINE_AA)
        cells.append(cv2.copyMakeBorder(v, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    rows.append(np.hstack(cells))
cv2.imwrite(out, np.vstack(rows), [1, 90])
