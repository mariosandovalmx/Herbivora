# Resubmission workflows

Contour selection and the damage-v2 schema are part of this release. An output
manifest fingerprints the exact source and weights used; it does not certify
performance on an independent test.

## Headless workflow

From the repository root, install the normal runtime requirements and obtain the
published baseline weights with `python download_models.py`. Then run:

```shell
python herbivora_batch.py --input photos --out runs/auto --segmentation hybrid --contour-mode auto --device cuda
python herbivora_batch.py --input photos --out runs/legacy --segmentation hybrid --contour-mode auto_legacy --device cuda
python herbivora_batch.py --input crops --out runs/compound --segmentation prepared --contour-mode compound --through contour
```

`prepared` uses the pixels of the supplied white-background crops directly.
`otsu` uses the classical route. `multi` uses connected components followed by
MobileSAM; use the interactive GUI when the foreground model merges touching
leaves. The `touching_detected_neighbor` field only records adjacency or overlap
between *detected* masks, not a diagnosis that a single component contains one
or more leaves. `leaf_bbox_xyxy` is in the source image, with exclusive right and
bottom endpoints. `--through segmentation` and `--through contour` stop early.

Each run uses its own output directory and produces `run_manifest.json` with
image/model/source hashes, stage commands, stage times, coverage and errors.
`leaf_roi_preview/metadata` records each contour selection; a review flag is a
workflow cue, not a calibrated probability. Auto selects a candidate whose
added pixels agree with other available candidates and flags major disagreements.
The general checkpoint is included as one candidate. If no specialist is available,
Auto uses the legacy shape heuristic and flags the fallback.

With `--spatial-exports`, hybrid/multi runs also write an original-resolution
visible mask and projected contour/damage masks, indexed in `spatial_predictions.json`.
Transfer those paths into the independent validation manifest; the generic
`reported_damage_union` output does not establish a class-specific prediction.
Projection cannot recover areas outside the segmentation crop. For a prespecified
test of severe edge loss, select `--crop-padding` on development data and record
it explicitly; changing crop scale can affect every downstream stage.

## Guided shape reconstruction and natural openings

The GUI Contour tab chooses Auto or one leaf type. Use
`--reference-manifest references.json` in the headless workflow. The manifest
maps exact crop stems to one or more intact binary masks, with two matching
landmarks (`[x,y]` in pixels). In the absence of a pre-damage image, use a
separately collected intact reference from the same species and comparable
developmental stage. Choose homologous points that are still visible, such as a
petiole insertion and a point on the midrib. Do not select by looking at test
reference answers. Registration is a similarity transform; pose, curling, or
shape variation can make it unsuitable. Inspect the overlay and review flag.

```json
{
  "schema_version": 1,
  "leaves": {
    "specimen_leaf_1": {
      "target_landmarks": [[205, 748], [423, 525]],
      "references": [
        {"mask": "intact/species1.png", "landmarks": [[192, 720], [405, 512]]}
      ],
      "exclude_mask": "apertures/specimen_leaf_1.png"
    }
  }
}
```

White pixels in `exclude_mask` mark verified natural apertures or interleaflet
spaces on the **target crop's** grid. They are excluded from both the damage
numerator and lamina denominator, even when other enclosed holes are filled.
Omit `references` for exclusion-only inputs. An explicit reference overrides
the chosen model for that crop; unmatched crops keep the chosen contour mode.
An apparent hole in a heavily damaged photograph is not sufficient to identify
a natural aperture. Bipinnate crops can retain separated leaflets at inference,
but uncertain gaps should be inspected or explicitly marked. For a peltate
leaf use the internal petiole insertion and a second homologous point on a
visible major vein; for a missing drip tip, choose two surviving landmarks,
not the missing tip. These workflows do not establish reconstruction accuracy
for those morphologies.

## Analysis retraining

The six-class damage retraining lives in `analysis_model_retraining/`. Its commands, source paths, and annotation stop conditions are in `analysis_model_retraining/RUN_COMMANDS.md`. It reuses the contour partition audit and the validation lineage and spatial metrics. It does not replace the published four-class weights.

## Training and evaluation

For future contour training, set `data.split_manifest` in the training YAML.
Its CSV fields are `split,dataset_id,plant_id,original_leaf_id,original_sha256,damaged_mask,intact_mask`.
Mask paths are relative to the CSV. Assign original leaves and plants before
deriving variants. Use `train`, `tune` and `test` as split names. Train and tune
may belong to the same dataset but must not share original leaves, plants or
exact mask hashes; a test dataset must also be distinct. The `test` pairs are
never added to the training/tuning loaders. For a held-out source, run a separate
training configuration with that source assigned to `test` from the start and
avoid unknown warm-start ancestry. Use:

```shell
python benchmark/audit_split.py pairs.csv --out split_audit.json
python contour/training/train_unet.py --config config.yaml --audit-only
python -m validation audit external_validation_manifest.json
python -m validation evaluate external_validation_manifest.json --split test
```

Checkpoint selection, when an explicit partition is supplied, maximizes the
mean of leaf-wise IoU on the tuning set. Exact equality checks do not detect
renamed and altered derivatives without accurate lineage IDs. For the historical
baseline, `audit_historical_contour.py` inventories archived manifests and
source hashes; it cannot assign a historical IoU to a checkpoint without the
original split and run records.

The separate `damage-v2` endpoint requires a matching, trained seven-class
checkpoint from `train_damage.py`. Use `--damage-schema damage-v2 --damage-weights
PATH` when one is available. `--include-mines` adds diagnostic mines to the
combined endpoint. `--include-necrosis` and `--include-tears` add these classes
to an all-cause damage measurement, not an herbivory measurement. All classes
are exported separately and `model_primary_included_classes` identifies which
classes were combined. The default remains compatible
with the published four-class weights. No new class performance is asserted.

## Timing and comparison

```shell
python benchmark/repeat_batch.py --out timings/gpu --repeats 3 -- --input photos --segmentation hybrid --device cuda
python benchmark/repeat_batch.py --out timings/cpu --repeats 3 -- --input photos --segmentation hybrid --device cpu
python benchmark/compare_contours.py --annotations manual --run auto=runs/auto --run legacy=runs/legacy --out timing-independent-contours
```

Run timing jobs sequentially on an idle system; separate machine time, human
interaction and corrections, and report throughput together with failure rate
and accuracy. Headless runs start a new process per stage. Do not equate
these times to a GUI session with models in memory, or compare them to assisted
mobile workflows without recording what was provided and timed. The contour
comparison requires already registered masks and is descriptive when the
intact contour was reconstructed manually from a damaged image.
