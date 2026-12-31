# DEV-0008 Method D, MobileSAM automatic

- Date: 2026-12-31
- Status: PARTIAL. Integration checks passed on Windows. Accuracy is not measured, and other platforms and the packaged application are untested.
- Decision: the user approved the S7 cascade recommended in [BENCH-0003](benchmarks/BENCH-0003-mobilesam-automatic.md).
- Source: working tree based on 0c2c14b with uncommitted changes. Python 3.12.13, torch 2.16.0+cu132, RTX 3060 Laptop, Ryzen 9 5900HS.

## Change

**2. Segmentation** offers **D. MobileSAM automatic**. Method A remains the default. The [engine](../segmentation/mobilesam_auto.py) keeps the benchmark rules and thresholds.

- **Outputs.** `process_image` accepts an optional `segmenter`. Method D uses it, so files, metadata, scale handling and the native image grid match method A. The interior-tissue recovery of method A is skipped, because the benchmark selected the mask without it.
- **Batch.** Method D uses the method A batch loop, journal, cancellation and resume. The journal signature holds the engine version, so changing method reprocesses the photos.
- **Review.** Uncertain photos have status Review with a readable reason. The log directs the user to **Re-analyze this photo** and method C.
- **Models.** Each model loads once per session, on first use. BiRefNet loads only for a photo that needs the second pass. If it cannot load, the first mask is kept and flagged, and loading is not retried in that batch.

## Checks

| Check | Result |
|---|---|
| Method D through the application batch code against the BENCH-0003 masks, 13 photos, CUDA | PASSED, 0 different pixels |
| Method A against its BENCH-0003 masks, 13 photos | PASSED, 0 different pixels on 12. `Leaf_Hole (1)` again has no mask |
| [Focused tests](../tests/test_mobilesam_auto.py), 13 tests, no weights needed | PASSED |
| Existing unit tests | PASSED, 76 run with 5 optional skips. The 5 optional live tests passed separately with CUDA |
| `tests/test_leaf_evidence.py`, 7 tests | PASSED with a stand-in for `jsonschema`, which the project environment lacks. These tests do not use it |
| `test_wp1_damage_classes.py`, 12 tests | PASSED |
| No scale (3), Blue circle (7) and Mixed batch (13) in the real window: Segmentation, Contour, Analysis, batch review | PASSED, all photos reached Analysis |
| Re-analyze this photo with method D, one photo in the No scale and Blue circle sets | PASSED, same mask, other photos untouched |
| CPU against CUDA, 3 photos | PASSED, IoU 0.9999 or higher |
| MD5 of all original sample photos before and after | PASSED, unchanged |
| Packaged application, macOS, Linux, Apple Metal | NOT RUN |

Physical areas were calibrated for all seven Blue circle photos. In the Mixed batch, the three `Leaf_Hole` photos reported percentages only.

The longest pause of the window during method D was 1.1 s, while models or results loaded. Method A paused for 0.5 s on the three No scale photos, against 0.5 and 1.1 s in two runs of method D. These are single observations.

In the first attempt on the No scale set the test window was destroyed after segmentation. The cause was not recorded. It did not recur in a traced repeat of the same steps.

## Grouped method menus

Added on the user's request. Both method menus show **Auto** (A, B, D) and **Manual** (C). The headings cannot be selected. Method keys and saved settings are unchanged. The [menu helper](../gui/widgets/grouped_menu.py) replaces two private CustomTkinter members (`_dropdown_menu`, `_add_menu_commands`), so check the menus after upgrading that package.

PASSED on Windows: screenshots of both menus, selection of each method from both, and the multiple-leaves lock, which leaves only **Manual**. NOT RUN: macOS and Linux.

## Correction to BENCH-0003

Method A returned no mask for `Leaf_Hole (1)` only with circle detection enabled, as in the benchmark and in Mixed batch. In No scale mode it accepted that photo. The method A defect therefore depends on the scale mode.

## Limitations

The errors listed in BENCH-0003 also apply to method D. A photo with status Done can still have small errors, such as the shadow sliver in `Leaf_Hole (194)`. Thresholds come from 13 photos. Textured backgrounds, touching leaves and pale necrosis on white paper are untested. `herbivora_batch.py` does not offer method D.

## Next step

Annotate independent masks for a mixed-damage set before making an accuracy claim or changing the default.
