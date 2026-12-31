"""Pre-mask = only the scale circle, on every photo with a labelled circle (center from probes.json)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import strategies as st
from image_io import load_bgr
E = Path(__file__).parent; FN = getattr(st, sys.argv[-1]) if len(sys.argv) > 1 and sys.argv[-1].startswith("s") else st.s5_fuse; TAG = "" if FN is st.s5_fuse else "_" + sys.argv[-1]; M = st.Models(); P = json.loads((E / "probes.json").read_text()); rows = []
for p in sorted((st.ROOT / "test_imgs - Mixed batch").iterdir()):
    if "circle" not in P[p.stem]: continue
    im = load_bgr(p); k = np.zeros(im.shape[:2], np.uint8)
    cv2.circle(k, tuple(P[p.stem]["circle"][0]), int(.026 * max(im.shape[:2])), 1, -1)
    out, info = FN(M, p.stem, im, k > 0)
    ref = cv2.imread(str(E / "round2/S5_fuse/masks" / f"{p.stem}_mask.png"), 0) > 0
    rows.append(dict(photo=p.stem, iou_with_normal=round(st.mask_iou(out, ref), 3), flags=info["flags"])); print(rows[-1])
(E / f"corrupt_circle{TAG}.json").write_text(json.dumps(rows, indent=1))
