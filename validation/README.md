# Herbivora scientific validation (WP2/WP4)

This directory evaluates exported predictions against independent spatial reference masks. It does not run Herbivora, modify its outputs, download data, or infer ground truth from predictions. The 30 Mimosa leaves already available are a manual reference set, not evidence of an independent spatial holdout. The checks shipped here use generated fixtures only.

## Run from the repository root
Install the benchmark-only dependencies with `python -m pip install -r validation/requirements.txt`. No GPU or model weights are required to audit or score existing exports.

```shell
python -m validation hash data/capture.png
python -m validation audit data/manifest.json --output lineage.json
python -m validation evaluate data/manifest.json --split test --output benchmark.json
python -m validation fixture data/intact.png data/loss_fixture --seed 42
python -B -m unittest discover -s validation/tests -v
```

Paths in the manifest are relative to its directory unless `--asset-root` is given. Output defaults to stdout and `--output` requires a new file. Exit codes: `0` audit passed or results produced (results may include model failures), `1` lineage audit failed, `2` invalid inputs or execution error. Audit the full inventory before freezing the split, not merely the subset being scored.

## Inventory and exports
[`manifest.schema.json`](manifest.schema.json) is the versioned schema. Below is a structural example; the zeros stand for verified image SHA-256 values, and the paths are illustrative. A real manifest also contains the development inventory (`train`, `tune`), including every known original underlying training or tuning derivatives. `reference` is a separate descriptive partition for specimens whose evaluation is not claimed to be independent.

```json
{
  "schema_version": 1,
  "run_id": "frozen-auto-run-1",
  "damage_fraction_classes": ["marginal_loss"],
  "samples": [
    {
      "id": "siteb-scene-1",
      "dataset_id": "new-collection-b",
      "kind": "real",
      "damage_origin": "physical_experimental",
      "split": "test",
      "background": "controlled_white",
      "image": {"path": "post/scene-1.png", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"},
      "leaves": [
        {
          "original_leaf_id": "siteb-leaf-001",
          "plant_id": "siteb-plant-01",
          "source_dataset_id": "new-collection-b",
          "original": {"path": "pre/scene-1.png", "sha256": "0000000000000000000000000000000000000000000000000000000000000000"},
          "morphology": "compound",
          "intensity_pct": 35.1,
          "reference": {
            "isolation": "reference/scene-1_leaf-001_visible.png",
            "reconstruction": "reference/scene-1_leaf-001_intact_aligned.png",
            "damage": {"marginal_loss": "reference/scene-1_leaf-001_margin.png"},
            "damage_ignore": "reference/scene-1_leaf-001_uncertain.png"
          }
        }
      ],
      "predictions": [
        {
          "id": "detection-01",
          "isolation": "exports/scene-1_detection-01_visible.png",
          "reconstruction": "exports/scene-1_detection-01_intact.png",
          "damage": {"marginal_loss": "exports/scene-1_detection-01_margin.png"}
        }
      ]
    }
  ]
}
```

- `dataset_id` names an actual collection/source and `source_dataset_id` identifies the original leaf's source, including for crops, multiple captures and synthetic derivatives. Reuse global `plant_id` and `original_leaf_id` across every derivative, with stable IDs for the same organism even if it appears in more than one collection. Use the same `original` capture for each occurrence of a leaf; for paired specimens this is normally the pre-damage image. Without a pre-damage capture, use the earliest available source image and omit the intact reference.
- The audit rejects a dataset (including an ancestral source dataset), plant, leaf, declared/verified binary image digest, or exact decoded RGB image digest occurring in more than one split. It also rejects duplicate sample/leaf IDs within their required scope, conflicting original leaf provenance, unavailable source/input images and digest mismatches. Within-split reuse is expected for repeated views and derivatives. Cropping, resizing and lossy alteration may change both hashes, so correct provenance is still required. An audit pass certifies only the supplied inventory, not hidden pretraining overlap or external independence.
- Normalize image orientation before inventorying. Export every mask for a sample at its input image's full raster size and coordinate origin; paste crops back with the recorded transform. The evaluator does not resize, register or threshold masks. Masks must be opaque single-frame grayscale/bilevel PNGs with values `0`, `1`, or `255`. Reference isolation must be nonempty and cover only the remaining visible lamina; the optional intact reconstruction must be nonempty and contain the visible reference. Annotate every visible leaf in an evaluated scene; partial instance inventories invalidate count errors.
- Provide one binary mask per independently annotated class and leave unannotated classes absent. A provided zero mask means *verified absence*. Class names are study-defined, e.g. `internal_loss`, `marginal_loss`, `superficial_damage`, or `frass`. If present, `damage_ignore` marks unscorable pixels and applies to all damage classes and the derived damage fraction; it does not affect isolation or reconstruction. Do not silently use `undamaged` or artifact/frass classes in the damage-fraction union. Define the class mapping before testing and do not infer subtype masks from a generic prediction unless the mapping was frozen and independently justified.
- `predictions: []` means a completed run emitted no objects. Omit predictions when exports are unavailable; use `prediction_failure` for scene-level failures and `predictions[].failures` for stage failures. Export each candidate instance including duplicates and unmatched candidates; supplying only successful/matched candidates biases the benchmark. Use distinct `run_id` values and manifests for automatic and human-edited outputs, with the same frozen reference.

## Metrics and failure interpretation
- Match by isolated visible masks at IoU ≥ 0.50 by default, using one-to-one assignment that maximizes eligible matches before total IoU. The same match is used downstream. Image results report matched and unmatched counts, candidate and valid-mask count errors (predicted minus reference), invalid outputs, and declared stage failures. Multi-leaf images have a separate summary. Merges and splits appear as unmatched instances even when a raw count is accidentally correct. The tool does not evaluate empty scenes or recover stage-only predictions from an unmatched object.
- Isolation, reconstructed intact ROI and annotated damage classes report IoU, Dice, area error and FP/FN pixels. The boundary F1 default is a 2 px tolerance; HD95 is the maximum of the two directional 95th-percentile nearest boundary distances. Boundaries use a one-pixel, four-connected rim; ignored pixels and their immediate four-neighbors do not contribute boundary points. Use a standard image scale or predeclared pixel tolerance to compare boundary distances. A valid pair of empty class masks yields IoU/Dice 1 and no boundary F1 or HD95; a one-sided boundary has F1 0 and no HD95.
- Annotated misses, unreadable/absent outputs and reported stage failures count as zero in the end-to-end overlap summary, including for a verified negative class. The successful-only and reference-present overlap summaries and all denominators are also reported. Area and distance are summarized where computable, with their own `n`; missing outputs are not silently assigned zero pixels. Empty reconstruction predictions are flagged. Missing reference masks are not scored. A malformed reference invalidates the run.
- When `damage_fraction_classes` is configured, the union of those masks is divided by the intact ROI area, separately for the reference and for the prediction. All listed classes and an intact ROI must be annotated for the reference denominator; predictions require all corresponding successful outputs and a nonempty evaluable ROI. The fraction error is in percentage points; class area error can also be expressed relative to the reference ROI. For intensity strata, provide an independent reference percentage for the prespecified damage endpoint, with bands `[0,10)`, `[10,30)`, `[30,50)`, `[50,70)` and `[70,100]`. Missing intensity is reported as unknown.
- Summaries never pool real and synthetic data. Within each kind, rows are stratified by background, morphology, reference intensity band and damage origin when applicable, and report leaf, plant and dataset counts for interpretation. Row means are descriptive: several photographs or synthetic severities from the same leaf are not independent replicates. For inference, predeclare the independent sampling unit and analysis (e.g. intervals resampled by independent plant or dataset when sufficiently replicated). Pixel-space summaries are not claims about physical-area calibration.

The fixture generator is a mask-only software control. Each 30/50/70% variant removes the nearest integer number of intact pixels using the same seed-derived edge direction, so the loss masks are nested. The saved fixture metadata gives the algorithm, seed, source mask hash and realized percentages. It does not generate convincing photographs, train a model, verify natural damage, or test all lesion geometries. If used to build model input composites, retain biological source/leaf/plant identifiers and `kind: synthetic`; keep the composites and their results separate from real photographs.

See the [collection and blinded annotation guide](ANNOTATION.md) for what is still required before reporting WP2/WP4 empirical performance.
