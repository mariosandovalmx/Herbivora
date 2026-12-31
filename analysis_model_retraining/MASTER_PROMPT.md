# Prompt for the six-class Analysis retraining

Use `D:\Mega\GitHub\Herbivora\analysis_model_retraining`. Keep the published four-class checkpoint and the seven-class `damage-v2` contract unchanged. The new schema is `analysis-v6`: background, marginal damage, lamina damage, necrotic damage, frass/dirt, and undamaged leaf. Do not infer marginal, lamina, or necrotic labels from a generic damage polygon.

Before changing a library call, open its installed signature. The preflight command records the versions and the parameters used for PyTorch, segmentation-models-pytorch, NumPy, SciPy, and OpenCV. Stop if a parameter is absent.

## Source paths

- Flavia: `D:\Herbivory_software\Photos_datasets_online\Leaves`
- Real maize photographs: `D:\Herbivory_software\Anylabeling- labeled_leaves&software\train`
- JP: `D:\Herbivory_software\Anylabeling- labeled_leaves&software\train_herbivorymodel2_JP`
- CornellBG: `D:\Herbivory_software\Anylabeling- labeled_leaves&software\train_herbivorymodel3_CornellBG`
- Clemence maize: `D:\Herbivory_software\Anylabeling- labeled_leaves&software\train_herbivorymodel4_ClemenceMaiz`
- Locked Mimosa: `D:\Herbivory_software\Anylabeling- labeled_leaves&software\anylabeling_ground-truth`

Do not use `train\output`, the 34 JP `*_sXX` Flavia derivatives, unannotated Cornell `PXL_*` photographs, unannotated Clemence scans, historical `damage_unet_dataset`, pseudo-labels, or F2LSM. Those exclusions are applied by `curate` and written to `audit\curation_manifest.csv`. Original files are not edited.

## Stop conditions

Stop, without fitting, when any of these is true:

- a source path does not exist;
- curation did not write `locks\annotation_gate.json` with status `COMPLETE`;
- a real annotation uses a generic damage label or lacks one of the five biological classes;
- fewer than three independent human groups contain each required class;
- Flavia exclusions are silent, or Mimosa is reduced below 30 images to force a count;
- a leaf, plant, session, group, hash, parent, or near duplicate crosses splits;
- a Mimosa hash or normalized name appears in a trainable source;
- `locks\leakage_audit.json` is missing or its status is not `PASS` (`SOURCE_PASS` is not enough);
- CUDA was requested and is unavailable;
- evaluation of the external benchmark was opened for the same `run_id`.

## Authorized order

Run the commands in `RUN_COMMANDS.md` from the beginning. `curate` may stage files and write tasks. `audit-source-leakage` may pass at file-identity level. `train` must still stop until the annotation tasks in `audit\annotation_tasks.csv` have been completed by a person and the gate has been changed to `COMPLETE` by a new audit. Do not copy a metric into the manuscript unless `evaluation\metrics.json` has status `COMPLETE`.
