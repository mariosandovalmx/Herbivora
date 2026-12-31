# Commands for the six-class retraining

Run these commands from PowerShell, one at a time. A command that prints `STOPPED` has found a required blocker. Do not start the next training stage after that stop.

```powershell
cd D:\Mega\GitHub\Herbivora
$env:PYTHONPATH = (Get-Location).Path + ";D:\Mega\GitHub\Herbivora\analysis_model_retraining"
python -m analysis_retrain.cli preflight
python -m analysis_retrain.cli curate
python -m analysis_retrain.cli audit-source-leakage
```

`curate` hard-links accepted images under `analysis_model_retraining\outputs\analysis_v6_grouped\data_curated` and writes `configs\config.curated.yaml`. It does not change the original folders. Read `audit\curation_manifest.csv` and `audit\annotation_tasks.csv`.

Continue with the curated paths:

```powershell
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml inventory
```

Complete `outputs\analysis_v6_grouped\audit\metadata.csv` from the template. For Flavia, set `group_id`, `plant_id`, and `session_id` equal to `leaf_id` only as an explicit decision. For real photographs, use the plant or the photo session. Do not infer a binomial species from a file name unless you write that decision yourself.

```powershell
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml validate-metadata
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml audit-annotations
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml make-splits
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml generate-synthetic
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml audit-leakage
```

`audit-annotations` stops while generic `damaged` polygons remain. That stop is correct. After the human labels follow `ANNOTATION_PROTOCOL.md`, rerun curation and the audit. Change the annotation gate to `COMPLETE` only when the audit itself reports every required class; do not edit that status by hand to bypass the check.

Only a leakage audit with status `PASS`, plus an annotation gate with status `COMPLETE`, allows training:

```powershell
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml train --stage pretrain
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml train --stage finetune
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml evaluate
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml make-figures
python -m analysis_retrain.cli --config D:\Mega\GitHub\Herbivora\analysis_model_retraining\configs\config.curated.yaml write-methods
```

Checks that do not need the image folders:

```powershell
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s validation\tests -v
python -B test_wp1_damage_classes.py
python -B -m unittest discover -s analysis_model_retraining\tests -v
```

If CUDA is unavailable, set `device: cpu` in the curated config before `train`. If GPU memory is insufficient, lower `batch_size` and raise `grad_accumulation`. Do not change `image_size`.
