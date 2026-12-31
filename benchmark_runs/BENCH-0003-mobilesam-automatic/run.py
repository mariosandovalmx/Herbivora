"""Run BENCH-0003 strategies on a photo folder. Writes only below --out.

python run.py --input "test_imgs - Mixed batch" --out <dir> --device cuda [--repeats 3] [--only A,B]
Times are warm: models are loaded and one discarded pass is made first. Reading the photo
and writing files are outside the timed section for every method.
"""
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--only", default="")
ap.add_argument("--probes", default="")
ap.add_argument("--no-images", action="store_true", help="timing runs: do not write masks")
ap.add_argument("--tag", default="")
args = ap.parse_args()
os.environ["HERBIVORA_DEVICE"] = args.device

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import strategies as st  # noqa: E402
from image_io import load_bgr  # noqa: E402

names = args.only.split(",") if args.only else list(st.STRATEGIES)
out = Path(args.out)
photos = sorted(p for p in Path(args.input).iterdir() if p.is_file())
probes = json.loads(Path(args.probes).read_text()) if args.probes else {}
models = st.Models()
load = {}
if any(n.startswith("S") or n == "A_legacy" for n in names):
    t = time.perf_counter(); models.predictor; load["mobilesam_s"] = round(time.perf_counter() - t, 2)
if {"A_legacy", "S3_crop", "S4_cascade", "S5_birefnet"} & set(names):
    t = time.perf_counter(); models.birefnet; load["birefnet_s"] = round(time.perf_counter() - t, 2)


def sync():
    if args.device == "cuda":
        torch.cuda.synchronize()


def probe(mask, pts, want):
    ok = []
    for x, y in pts:
        win = mask[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
        ok.append(bool((win.mean() > 0.5) == want))
    return ok


warm = load_bgr(photos[0])
for n in names:
    models.forget_image(); st.STRATEGIES[n](models, "warm", warm)

rows = []
for p in photos:
    bgr = load_bgr(p)
    for n in names:
        times = []
        for _ in range(args.repeats):
            models.forget_image(); sync(); t = time.perf_counter()
            try:
                mask, info = st.STRATEGIES[n](models, p.stem, bgr)
            except Exception as exc:  # a crash is a counted failure
                mask, info = np.zeros(bgr.shape[:2], bool), {"flags": ["exception"], "error": repr(exc)}
            sync(); times.append(time.perf_counter() - t)
        if not args.no_images:
            d = out / n; (d / "masks").mkdir(parents=True, exist_ok=True); (d / "white_bg").mkdir(exist_ok=True)
            cv2.imwrite(str(d / "masks" / f"{p.stem}_mask.png"), mask.astype(np.uint8) * 255, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            wb = bgr.copy(); wb[~mask] = 255
            cv2.imwrite(str(d / "white_bg" / f"{p.stem}.png"), wb, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        row = dict(photo=p.stem, method=n, seconds=round(float(np.median(times)), 3), area_px=int(mask.sum()), **info)
        for kind, pts in probes.get(p.stem, {}).items():
            row["probe_" + kind] = probe(mask, pts, kind in ("tissue", "discolored"))
        rows.append(row)
    print(p.name, flush=True)

meta = dict(device=args.device, gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
            threads=torch.get_num_threads(), torch=torch.__version__, repeats=args.repeats, model_load=load,
            peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20) if args.device == "cuda" else None)
out.mkdir(parents=True, exist_ok=True)
(out / f"results_{args.device}{args.tag}.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))

print(json.dumps(meta))
kinds = ("tissue", "discolored", "hole", "circle", "shadow", "background")
print(f"{'method':11}" + "".join(f"{k:>12}" for k in kinds) + f"{'flagged':>9}{'median_s':>10}{'max_s':>8}")
for n in names:
    r = [x for x in rows if x["method"] == n]
    line = f"{n:11}"
    for k in kinds:
        v = [b for x in r for b in x.get("probe_" + k, [])]
        line += f"{sum(v)}/{len(v)}".rjust(12)
    print(line + f"{sum(bool(x['flags']) for x in r):>9}{np.median([x['seconds'] for x in r]):>10.2f}{max(x['seconds'] for x in r):>8.2f}")
