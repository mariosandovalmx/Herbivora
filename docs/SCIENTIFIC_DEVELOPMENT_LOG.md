# Herbivora scientific development log

Herbivora isolates visible leaf tissue, reconstructs the leaf contour, and quantifies damage. This index records the evidence behind development and scientific decisions. The [user guide](../USER_GUIDE.md) describes operation, and the [changelog](../CHANGELOG.md) records release changes.

## Evidence index

| ID | Status | Finding and scope | Detailed evidence |
|---|---|---|---|
| BUG-0001 | SUCCESS | Area-based component selection corrected an Otsu + LAB failure in which a detached petiole could outrank brown lamina. Regression coverage is synthetic. | [Changelog](../CHANGELOG.md#unreleased), [regression tests](../tests/test_segment_intact.py) |
| BUG-0002 | PARTIAL | Analysis left white openings unclassified because it relied on the network alone. Tissue loss now comes from contour minus visible tissue, excluding whitened veins. Checked on seven photos without manual reference. | [Investigation](BUG-0002-analysis-tissue-loss.md) |
| VAL-0001 | PARTIAL | Interior-tissue recovery has regression checks for preserved openings, RGB and ambiguous gaps. No independent field accuracy estimate is recorded here. | [Regression tests](../tests/test_enclosed_leaf_tissue.py), [tissue-mask guidance](../USER_GUIDE.md#checking-tissue-masks-after-automatic-segmentation) |
| VAL-0002 | PARTIAL | The repository documents independent spatial evaluation and uses generated fixtures to check the evaluator. The 30 Mimosa reference leaves do not establish an independent spatial holdout. | [Validation protocol](../validation/README.md), [annotation guide](../validation/ANNOTATION.md) |
| BENCH-0001 | NOT TESTED | Headless comparison procedure and run manifests are documented. This index has no independently scored comparison for the requested methods. | [Benchmark workflows](../benchmark/README.md) |
| EXP-0001 | NOT TESTED | The pre-training plan records dataset gates, split rules and checkpoint selection. Its historical decisions alone do not establish whether training occurred elsewhere. | [Retraining decisions](../analysis_model_retraining/DECISIONS.md), [retraining documentation](../analysis_model_retraining/README.md) |
| DEV-0001 | SUCCESS | Run Contour streams subprocess progress and optimizes full-size refinement. | [Development record](DEV-0001-run-contour.md) |
| BENCH-0002 | PARTIAL | Two matched photos processed faster on CPU and CUDA. Cold GPU initialization remains measurable. | [Contour timing](benchmarks/BENCH-0002-contour.md) |
| VAL-0003 | SUCCESS | Selected masks matched on both devices in the two-photo test. GUI navigation, cancellation and Analysis handoff passed within the tested scope. | [Contour validation](validation/VAL-0003-contour.md) |
| DEV-0002 | SUCCESS | Segmentation shows Correct scale and enables manual circle drawing only in Blue circle/scale projects. | [Segmentation UI](../gui/tabs/segment_tab.py) |
| DEV-0003 | PARTIAL | Project offers three independent sample sets. Windows GUI and installer compilation verified. Other platform builds remain untested. | [Sample selection and packaging](DEV-0003-sample-datasets.md) |
| DEV-0004 | PARTIAL | Increased interface scaling by 25% and enlarged native menu and table fonts. The sample menu entries now use 18 points. Six sample tests passed after that adjustment. Visual checks remain pending. | [GUI setup](../gui/app.py) |
| DEV-0005 | PARTIAL | The 460 × 340 startup screen centered correctly on the tested Windows monitor and closed as the main window opened. Other display configurations remain untested. | [Startup validation](DEV-0005-startup-screen.md) |
| DEV-0006 | PARTIAL | Documented on-demand startup, batch controls, Analysis views, readable exports and measurement persistence. Installed GUI checks remain pending. | [Workflow and Analysis](DEV-0006-analysis-and-workflow.md) |
| DEV-0007 | PARTIAL | The toolbar copies citations for the installed version and omits release-specific metadata when CFF and VERSION differ. | [Citation implementation](../gui/citation.py) |
| BENCH-0003 | PARTIAL | Automatic MobileSAM compared with methods A and B on 13 photos without reference masks. A fast MobileSAM and color fusion with BiRefNet only for flagged photos is recommended. Raw MobileSAM masks failed. Integrated later in DEV-0008. Method A returned no mask on one photo and filled small holes. | [Comparison](benchmarks/BENCH-0003-mobilesam-automatic.md) |
| DEV-0008 | PARTIAL | Segmentation offers D. MobileSAM automatic. Its masks match BENCH-0003 exactly and the three sample sets completed through Analysis on Windows. Uncertain photos are flagged for review. Accuracy and other platforms remain untested. | [Development record](DEV-0008-mobilesam-automatic.md) |
| DEV-0009 | PARTIAL | Sample and test photos now come from `sample_runs/`, and Enter accepts a mask in the interactive review. Sample photos are untracked and must be committed before a release. | [Development record](DEV-0009-samples-and-enter.md) |

## Release preparation

[Changes since v1.4.5](RELEASE_NOTES_UNRELEASED.md) tracks pending release evidence and files that need review before tagging.

## Decisions and open questions

- **Supported approaches.** Keep visible-tissue masks distinct from reconstructed contours. Use native-grid comparisons and audit source lineage before evaluating a frozen split.
- **Failed approach.** Area multiplied by greenness could demote dry lamina below a detached green component. See BUG-0001.
- **Inconclusive observations.** Synthetic recovery checks support behavior on controlled fixtures. Generalization to field backgrounds and pale necrosis remains unmeasured in this index.
- **Known limitations.** A shadow connected to a leaf can survive Otsu segmentation. Near-matching tissue and substrate can require interactive review.
- **Open scientific questions.** How often do adjacent necrosis and perforations cause false holes? Do errors differ by species, illumination and lab/field setting?
- **Next evidence to collect.** Annotate independent mixed-damage specimens, audit their plant and leaf lineage, then score segmentation, reconstruction and herbivory separately.

## Recording future work

Use the [documentation guidelines](DOCUMENTATION_GUIDELINES.md), [experiment index](experiments/README.md), [benchmark protocol](benchmarks/README.md) and [validation index](validation/README.md). Evidence without a durable repository record or verified artifact is an unverified lead. Add it only with that qualification and a verification step.
