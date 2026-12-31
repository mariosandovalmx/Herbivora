# Scientific documentation guidelines

## Before a task

Read the [main log](SCIENTIFIC_DEVELOPMENT_LOG.md) and follow the relevant records. Identify supported approaches, failed attempts and open limitations. Repeat prior work only when a changed input, method, reference or reproducibility question justifies it.

## During a task

Record decisions, changes, controls, failed attempts and their impact. Capture dataset and split identity, source and checkpoint versions, commands, parameters, seeds and environment. Preserve references and run artifacts in their existing locations. Summarize terminal output and link the full evidence when available.

## After a task

Write the detailed result using the [experiment](experiments/EXPERIMENT_TEMPLATE.md) or [validation](validation/VALIDATION_TEMPLATE.md) template. Record successes, failures, inconclusive evidence and untested cases. Link evidence and unresolved work from the main log. Reuse existing technical documentation where it already contains the detail. Use relative Markdown links and verify them.

## Identifiers and status

Assign the next unused number within each prefix and check the main log and record directories before assigning it. Use EXP for scientific experiments, DEV for software development, BUG for investigations, VAL for validation and BENCH for comparisons. Use four digits such as EXP-0001. Keep identifiers stable.

| Status | Meaning |
|---|---|
| SUCCESS | The stated acceptance criteria passed within the recorded scope. |
| FAILED | Evidence shows that one or more required criteria failed. |
| PARTIAL | Some criteria passed and others remain unmet or untested. |
| INCONCLUSIVE | Evidence was collected and cannot resolve the question. |
| NOT TESTED | The relevant evaluation has yet to run or lacks usable evidence. |
| SUPERSEDED | A newer linked record replaces the decision or interpretation. |

Script completion establishes execution. Scientific SUCCESS requires evidence against the recorded acceptance criteria. Retain failed experiments and their evidence. Correct a historical error by adding a dated record that cites the original and explains the correction. Keep detailed records separate from the searchable main log.
