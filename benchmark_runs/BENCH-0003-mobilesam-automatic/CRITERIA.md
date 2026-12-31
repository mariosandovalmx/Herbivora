# BENCH-0003 selection criteria

Written 2026-12-31, before any strategy or baseline was run and before any mask was viewed.
Corrections are added at the end with a date. The criteria above them are not edited.

## Target

A binary mask of physically present leaf tissue on the original pixel grid. Necrotic and discolored tissue is foreground. Holes and missing margins are background. The scale circle, shadows and other objects are background. One leaf per photo.

## What this comparison can and cannot show

There are no reference masks. Results are a visual comparison with descriptive measurements. They are not accuracy. Agreement with method A, or with any other method, is reported only as a difference to look at and is never scored.

## Evidence, in the order collected

1. Probe points. Before any mask is produced, points are placed on the original photos and labelled tissue, discolored tissue, hole or missing margin, shadow, circle, or background. Points that cannot be labelled confidently from the photo are left out. A method passes a probe when the mask has the expected value at that point. The labels are made by the assistant by eye, not by a botanist.
2. Disagreement regions. Every connected region above 0.05 % of leaf area where methods differ is ranked by size, and the largest are inspected at native resolution and assigned to missed tissue, filled hole, false hole, shadow, or undecidable.
3. Side-by-side images of every photo.

## Gates, in priority order

| Priority | Criterion | Rule |
|---|---|---|
| 1a | Tissue retention | No visible loss of lamina or necrotic tissue above 0.5 % of leaf area on any accepted photo. |
| 1b | Hole and margin fidelity | No clearly visible real hole or missing margin filled above 0.1 % of leaf area on any accepted photo. |
| 1c | Contamination | No scale circle, detached object or cast shadow above 0.5 % of leaf area on any accepted photo. |
| 2a | Failure rate | Severe failures (wrong object, over 5 % of the leaf area wrong) are counted for all photos. |
| 2b | Silent failure | Severe failures that the strategy does not flag must be zero. |
| 2c | Review burden | Among strategies equal so far, prefer fewer unnecessary flags. |
| 3 | Speed and hardware | Median warm time per photo on CPU and on GPU, model load time, and whether BiRefNet is needed. Used only to separate strategies that are equal on 1 and 2. |

## Decision rule

- A new method is recommended only if it is no worse than both baselines A and B on every priority 1 gate, and is better than both on at least one of: priority 1 fidelity, failures, or practicality (time, hardware).
- MobileSAM must contribute. If removing MobileSAM from a strategy gives equal or better masks, that strategy is not evidence for a MobileSAM method.
- If no strategy meets this, the recommendation is to add nothing.
- Thresholds chosen while looking at these 13 photos are tuned on them. Any such tuning is reported.

## Corrections

- 2026-12-31, after round 1. One tissue probe on `PXL_20260525_234116142` at native (1224, 3808) was off the leaf by eye and was removed. Every method "failed" it, so removing it changes no ranking.
- 2026-12-31, after round 1. The probes do not cover bright veins. Method B lost a vein network of about 14 % of the leaf on `PXL_20261209_044825577` with no probe failing. Regional inspection (evidence item 2) therefore weighs more than probe totals.
