# BUG-0002. Analysis left white openings unclassified

- **Status:** PARTIAL. Corrected on the seven `sample_runs/blue` photos. No independent field accuracy estimate.
- **Date:** 2026-12-30
- **Checkpoint:** `models/best_model.pth`, SHA-256 `f379bd0863f6…`, analysis-v6, epoch 17 of `entrenamiento_herbivora_v2`.

## Finding

Segmentation and Contour were adequate on visual inspection. The saved results (15:51) matched the network prediction alone in every ROI pixel. `reconcile_tissue_loss` was added to `analyze_leaves.py` at 15:59, after that run.

The network assigned 24–91% of the pixels in the missing regions to background. Two causes are consistent with the evidence:

1. In manual training images, missing tissue keeps the color of the photographed substrate while everything outside the ROI is pure white. Herbivora supplies both as pure white. Painting the openings white in real validation images lowered loss IoU from 0.936 to 0.799 (Mimosa, n = 12) and from 0.929 to 0.885 (Cornell, n = 6).
2. With a white opening on a white exterior, the image does not show where the expected margin was. Only the contour mask holds that information, and the network does not receive it.

## Change

- Tissue loss comes from contour minus visible tissue. Openings connected to the exterior are marginal, enclosed ones are lamina. The network still supplies necrosis and frass.
- Thin branches attached to an opening are treated as whitened veins and returned to undamaged leaf. Compact small holes and narrow bite entrances are kept. The width limit, 0.4% of the square root of the ROI area, was set by reasoning and inspection of these photos.
- Without a saved visible mask, pure-white pixels are used only if at least 95% of the exterior is pure white.
- The cache key changed to `tissue_loss_v2`, so saved Analysis results are recomputed.

## Results on blue (herbivory, %)

| Photo | Network alone | Before vein rule | Current |
|---|---:|---:|---:|
| 20260525_234036988 | 1.11 | 2.77 | 2.70 |
| 20260525_234116142 | 1.27 | 9.47 | 7.42 |
| 20260525_234924825 | 0.04 | 15.04 | 14.96 |
| 20260525_235044007 | 2.08 | 6.30 | 6.28 |
| 20260525_235435985 | 0.07 | 4.43 | 4.44 |
| 20260525_235442773 | 6.59 | 10.14 | 9.85 |
| 20260810_235721011 | 0.85 | 8.56 | 8.50 |

These photos have no manual reference, so the table shows change, not accuracy.

## Other checks

- Applying the rule to the manual loss masks available locally (90 train and validation images) retained at least 99.9% of annotated loss on average. The largest omission was 0.08 percentage points. Margin/lamina agreement by pixel was 98.5% for Cornell and 85.9% for Mimosa. This tests the rule with a perfect contour and tissue mask, not the full pipeline.
- Necrosis on real validation images: mean IoU 0.938 (n = 31), mean absolute error 0.61 percentage points.
- The internal test set and the Rose reserve were not opened.

## Limitations

- Marginal loss is only as good as the reconstructed contour. Straight closures in the smooth mode can underestimate a bite on a convex margin.
- Some veins remain whitened in the segmentation output. They no longer count as herbivory unless wider than the limit.
- An elongated enclosed slit narrower than the limit is read as a vein.

Regression tests: [test_analysis_v6_schema.py](../tests/test_analysis_v6_schema.py).
