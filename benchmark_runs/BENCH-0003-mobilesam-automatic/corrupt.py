"""Give S5 a deliberately wrong pre-mask. Is the result unchanged, flagged, or silently wrong?
Reference is S5's own normal output, so this tests robustness and not correctness.
python corrupt.py <shard 0..2>"""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import strategies as st
from image_io import load_bgr
sh = int(sys.argv[1]); E = Path(__file__).parent; FN = getattr(st, sys.argv[-1]) if len(sys.argv) > 1 and sys.argv[-1].startswith("s") else st.s5_fuse; TAG = "" if FN is st.s5_fuse else "_" + sys.argv[-1]; M = st.Models(); rows = []
for p in sorted((st.ROOT / "test_imgs - Mixed batch").iterdir())[sh::3]:
    im = load_bgr(p); h, w = im.shape[:2]; pre = st.premask(im); x1, y1, x2, y2 = st.bbox(st.largest_component(pre))
    ref = cv2.imread(str(E / "round2/S5_fuse/masks" / f"{p.stem}_mask.png"), 0) > 0
    bad = {}
    half = pre.copy(); half[:, (x1 + x2) // 2:] = False; bad["half_leaf_missing"] = half
    bad["holes_filled_and_dilated"] = cv2.dilate(st.fill_holes(pre).astype(np.uint8), st.disk(40)) > 0
    r = np.zeros_like(pre); r[int(.02*h):int(.14*h), int(.3*w):int(.5*w)] = True; bad["blank_paper"] = r & ~pre
    c = st.find_circle(im)
    if c["found"] and st._circle_is_blue(im, c):
        k = np.zeros((h, w), np.uint8); cv2.circle(k, tuple(int(v) for v in c["center_px"]), int(c["diameter_px"] / 2), 1, -1); bad["scale_circle"] = k > 0
    bad["empty"] = np.zeros_like(pre)
    for k, m in bad.items():
        out, info = FN(M, p.stem, im, m)
        iou = st.mask_iou(out, ref)
        rows.append(dict(photo=p.stem, corruption=k, iou_with_normal=round(iou, 4), flags=info["flags"],
                         outcome="unchanged" if iou > .98 else "flagged" if info["flags"] else "SILENT"))
(E / f"corrupt_{sh}{TAG}.json").write_text(json.dumps(rows, indent=1))
