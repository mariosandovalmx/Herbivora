import argparse
import collections
import cProfile
import faulthandler
from functools import wraps
import json
from pathlib import Path
import pstats
import sys
from threading import Event, Thread
from time import perf_counter

parser=argparse.ArgumentParser()
parser.add_argument("repository",type=Path)
parser.add_argument("input",type=Path)
parser.add_argument("output",type=Path)
parser.add_argument("--names",nargs="+",default=["PXL_20260810_235721011.png","bicho_mineiro208.png"])
parser.add_argument("--device",default="auto")
parser.add_argument("--timeout", type=float, default=150)
args=parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
faulthandler.dump_traceback_later(args.timeout, exit=True)
sys.path.insert(0,str(args.repository))
start=perf_counter()
import cv2
import psutil
import torch
from contour.inference import gui_batch as b, mask_refine as m
from torch_device import preferred_torch_device_name

device=torch.device(preferred_torch_device_name() if args.device=="auto" else args.device)
print("runtime",device,"torch threads",torch.get_num_threads(),"cv2 threads",cv2.getNumThreads(),flush=True)
timings=collections.defaultdict(list)
stop=Event()
process=psutil.Process()
rss=[]
def sample():
    while not stop.is_set():
        rss.append(process.memory_info().rss)
        stop.wait(.05)
Thread(target=sample,daemon=True).start()
def instrument(owner,name,stage):
    fn=getattr(owner,name)
    @wraps(fn)
    def wrapped(*a,**k):
        if device.type=="cuda": torch.cuda.synchronize()
        t=perf_counter()
        try:
            return fn(*a,**k)
        finally:
            if device.type=="cuda": torch.cuda.synchronize()
            elapsed=perf_counter()-t
            timings[stage].append(elapsed)
            print(f"{stage} {elapsed:.4f}s",flush=True)
    setattr(owner,name,wrapped)
for owner,name,stage in (
    (b,"load_bgr","decode"),(b,"extract_partial_mask","initial_mask"),
    (b,"load_unet_shape","load_weights"),(b,"overlay_leaf","overlay"),
    (b,"reconstruct_mask","reconstruct_total"),
    (m,"refine_unet_mask","refine"),(m,"bridge_exterior_gaps","bridge"),
    (m,"_bite_like_hull_gaps","hull_gaps"),(m,"_fill_lobed_margin_bites","lobed"),
):
    instrument(owner,name,stage)
original=b.load_unet_shape
def model_load(*a,**k):
    model=original(*a,**k)
    instrument(model,"forward","inference")
    return model
b.load_unet_shape=model_load
profile=cProfile.Profile()
if device.type=="cuda": torch.cuda.reset_peak_memory_stats()
t=perf_counter()
try:
    names=set(args.names)
    src=args.output/"fixture"
    (src/"white_bg").mkdir(parents=True,exist_ok=True)
    (src/"visible_masks").mkdir(exist_ok=True)
    import shutil
    for path in args.input.glob("*.png"):
        if path.name in names:
            shutil.copy2(path,src/"white_bg"/path.name)
            mask=args.input.parent/"visible_masks"/f"{path.stem}_mask.png"
            if mask.is_file(): shutil.copy2(mask,src/"visible_masks"/mask.name)
    assert len(list((src/"white_bg").glob("*.png")))==len(names)
    t=perf_counter()
    ok=profile.runcall(b.process_folder,src/"white_bg",args.output/"contour",
        default_checkpoint=b.DEFAULT_UNET_SHAPE_MODEL,encoder="resnet34",device=device,
        img_size=512,threshold=.5,white_thresh=240,refine=True,bridge_max_growth=.08,morphology="auto")
    assert ok==len(names)
finally:
    total=perf_counter()-t
    stop.set()
    faulthandler.cancel_dump_traceback_later()
    with (args.output/"profile.txt").open("w") as f:
        pstats.Stats(profile,stream=f).sort_stats("cumulative").print_stats(50)
    (args.output/"timings.json").write_text(json.dumps(
        dict(total_s=total,startup_s=t-start,device=str(device),stages=timings,
        rss_peak_mib=max(rss,default=0)/2**20,
        gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else None),indent=2))
