# Benchmark comparison records

Use a BENCH identifier and link each comparison from the [main log](../SCIENTIFIC_DEVELOPMENT_LOG.md). Use the [headless workflows](../../benchmark/README.md) to record manifests and the [spatial evaluator](../../validation/README.md) to score registered references.

Compare BiRefNet + MobileSAM, Otsu + LAB, MobileSAM interactive segmentation, and U-Net or other trained models on the same eligible specimens and grid. Specify each model's role, since visible-tissue segmentation, contour reconstruction and damage classification use different targets. Record source and checkpoint fingerprints, method settings, hardware, split lineage and coverage. For interactive review, predefine the operator, time or prompt budget, access to reference data and stopping rule.

Report metrics with definitions, units, denominators and exclusions. Include failures and abstentions in coverage. Use a frozen independent split when claiming generalization, and report synthetic and descriptive reference results separately. Define acceptance thresholds before evaluation and report sampling uncertainty by plant or original leaf as appropriate.

| Metric | What to record |
|---|---|
| IoU, Dice, precision, recall | Pixel scores for the named target on the same registered grid. |
| Boundary accuracy | Boundary F-score or distance, with tolerance and units. |
| Necrotic tissue retention | Fraction of annotated physically present necrotic tissue retained. |
| Genuine perforation preservation | Fraction of reference perforations preserved, with an explicit overlap or area criterion. |
| False internal holes | Count and area of enclosed exclusions over reference tissue, with connectivity and minimum size. |
| Herbivory percentage error | Signed and absolute percentage-point error against a reference with the same class policy. |
| Species and lab/field performance | Per-stratum metrics and sample counts, including unknown conditions. |
| Operational performance | Runtime, memory, operator time, coverage and review rate. |

Retain per-image scores and manifests with the detailed record. A smoke test or completed export is evidence of execution.
