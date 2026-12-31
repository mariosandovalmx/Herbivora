# BENCH-0003 Automatic MobileSAM segmentation

- Experiment ID: BENCH-0003
- Date: 2026-12-31
- Final status: PARTIAL. A strategy is recommended for approval. No reference masks exist, so accuracy is not measured. Nothing was integrated in the GUI at that point. Update, same day: the user approved S7, which is integrated in [DEV-0008](../DEV-0008-mobilesam-automatic.md). That record also corrects the scope of the method A failure on `Leaf_Hole (1)`.
- Related entries: [BUG-0001, VAL-0001](../SCIENTIFIC_DEVELOPMENT_LOG.md), [run folder](../../benchmark_runs/BENCH-0003-mobilesam-automatic/)

## Question and design

Can MobileSAM segment one leaf per photo without clicks, keep necrotic tissue, and keep holes open, better or more practically than methods A and B? The [criteria](../../benchmark_runs/BENCH-0003-mobilesam-automatic/CRITERIA.md) were written before any mask was made. This is a visual comparison. Agreement with method A is never scored.

Evidence came from 197 probe points placed by eye before any mask existed (one was later removed as mislabelled), native-resolution inspection, and side-by-side sheets. The assistant placed the probes. A botanist has not checked them.

## Strategies

| Name | Design | Outcome |
|---|---|---|
| A | Current method A. On these photos it is the local paper mask, and no network runs | Baseline |
| B | Current Otsu + LAB | Baseline |
| A_legacy | BiRefNet and MobileSAM fusion that A uses for ambiguous photos | Rejected: lost most of one leaf (`235044007`), filled small holes |
| S1_center, S1_color | MobileSAM alone, prompted by position, or by color and position | Rejected: background or a fragment selected on 2 photos (center), half a leaf lost on 1 and the circle included on 1 (color). Small holes filled |
| S2_full, S2_crop | Pre-mask prompts with negative points in holes, raw MobileSAM mask | Rejected: negative points made MobileSAM collapse into checkerboards or invert the leaf |
| S2_gate | Pre-mask pixels, MobileSAM as object gate | Rejected: inherits the vein loss and shadow of B |
| S3_crop | BiRefNet location, raw MobileSAM mask | Rejected: rounds teeth, drops necrotic strands, false holes on `234036988` |
| S4_cascade | S2_gate, then BiRefNet when flagged | Rejected: cleared flags on photos that were still wrong |
| S5_fuse | Box and positive points only. MobileSAM decides ambiguous pixels. Clear paper color opens holes and clear tissue color restores margins | Best single pass. Lost lesions on an unseen photo, and flagged it |
| S5_nosam | S5 without MobileSAM | Ablation: shadow enters holes (64 of 69 hole probes) |
| S5_birefnet | S5 located by BiRefNet on every photo | Equal masks, slower |
| S6_fuse | S5 with a redness rule for brown tissue | Rejected: recovers only part of the lesions |
| **S7_cascade** | S5, then the same fusion located by BiRefNet only when S5 is flagged. Stays flagged if the passes differ by over 5 % | **Recommended** |

## Results on the 13 photos

| Method | Tissue | Discolored | Holes | Circle | Severe failures | Flagged | GPU s, median (max) | CPU s, median (max) |
|---|---|---|---|---|---|---|---|---|
| A | 60/63 | 16/23 | 47/69 | 15/15 | 1, flagged | 4 | 5.4 (6.7) | 4.7 (5.8) |
| B | 63/63 | 23/23 | 67/69 | 15/15 | 1, flagged | 13 | 0.6 (1.1) | 0.7 (0.9) |
| S5_nosam | 63/63 | 23/23 | 64/69 | 15/15 | 0 | 4 | not timed alone | not timed |
| S7_cascade | 63/63 | 23/23 | 68/69 | 15/15 | 0 | 2 | 2.9 (12.3) | 3.5 (26.1) |

Probe columns are passes over probes. They are not accuracy. All methods passed the 26 background probes and the shadow probe outside the leaf. One run per photo, warm MobileSAM. The S7 maximum includes the one-time BiRefNet load. Later flagged photos took about 4 s on GPU and 17 to 21 s on CPU. Whole batch: 44 s GPU, 96 s CPU. Peak GPU memory 1.7 GB. RTX 3060 Laptop, Ryzen 9 5900HS, torch 2.16.0+cu132.

What the images show:

- **A** returns no mask for `Leaf_Hole (1)`, fills most small holes on `234036988` and `234116142`, keeps shadow inside holes, and cuts a square where a hole was mistaken for the scale circle on `Leaf_Hole (367)`. Its output was confirmed against `process_image` on three photos.
- **B** removes bright veins and nearby lamina, about 14 % of the leaf on `044825577`, keeps shadow inside holes, and flags every photo.
- **S7** opens the small holes, removes most hole shadow, and keeps veins, teeth and necrotic strands.

[Overview](../../benchmark_runs/BENCH-0003-mobilesam-automatic/final/overview.jpg), [per-photo sheets](../../benchmark_runs/BENCH-0003-mobilesam-automatic/final/side_by_side/), [holes and shadow](../../benchmark_runs/BENCH-0003-mobilesam-automatic/zooms/holes_shadow.jpg), [necrosis and margin](../../benchmark_runs/BENCH-0003-mobilesam-automatic/zooms/necrosis_margin.jpg), [veins and small holes](../../benchmark_runs/BENCH-0003-mobilesam-automatic/zooms/veins_smallholes.jpg).

## Robustness checks

- **Wrong pre-mask.** Half a leaf, filled and dilated holes, blank paper and an empty mask on 13 photos, and the scale circle alone on 10. S5 was never silently wrong. S7 returned its normal mask in every case (IoU above 0.98). The reference is the strategy's own normal output, so this tests robustness and not correctness.
- **Three photos not used for tuning.** S5 failed on `bicho_mineiro208` (brown lesions removed) and on `tomato__LM (108)` (black background), and flagged both. S7 recovered both and left them flagged. S7 matched the visible leaf on `bicho_mineiro221`. [Sheets](../../benchmark_runs/BENCH-0003-mobilesam-automatic/unseen/side_by_side/).

## Errors that remain in S7

- A deep-shadow strip stays in one hole of `Leaf_Hole (367)` and part of a second hole stays filled (flagged).
- A sliver of shadow stays in one hole of `Leaf_Hole (194)`, which is not flagged. It is close to the 0.1 % limit in the criteria and was not measured exactly.
- One 20 px hole on `044825577` is missed. A thin paper rim of a few pixels stays around some small holes.
- A detached-looking brown thread is shortened on `234924825`, and a pale fragment at the tip of `Leaf_Hole (367)` is lost.
- Glare on glossy leaves can open small false holes, as on `bicho_mineiro208`.

## Limitations

- Color thresholds were read from the probes of these 13 photos. The probe totals for S5 and S7 are therefore optimistic.
- S7 was designed after the unseen photos were viewed. They are no longer independent for it.
- Sixteen photos, mostly backlit or on plain paper. Textured or field backgrounds, touching leaves and pale necrosis against white paper are not tested.
- If S5 is wrong without raising a flag, BiRefNet is not called. This was not seen here and cannot be excluded.

## Recommended next steps

1. Decide whether to integrate S7 as method D.
2. Annotate independent masks for a small mixed-damage set before making any accuracy claim.
3. Investigate the method A failures listed above as a separate issue.

## Reproduce

The input folder was later removed. The same 13 photos are in `sample_runs/mixed/` (see [DEV-0009](../DEV-0009-samples-and-enter.md)). Use that folder as `--input`.

```shell
python benchmark_runs/BENCH-0003-mobilesam-automatic/run.py --input "test_imgs - Mixed batch" --out <dir> --device cuda --only A,B,S7_cascade --probes benchmark_runs/BENCH-0003-mobilesam-automatic/probes.json
```

Code state: commit 0c2c14b with uncommitted changes. MobileSAM SHA-256 starts with 6DBB9052. Input MD5 values are in `input_md5.txt`. No random seeds are used.
