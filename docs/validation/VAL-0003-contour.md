# VAL-0003 Contour output and UI regression

**Status SUCCESS within the stated checks.** Related [DEV-0001](../DEV-0001-run-contour.md) and [BENCH-0002](../benchmarks/BENCH-0002-contour.md).

## Acceptance criteria

Compare the selected full-size masks, review decisions and overlays to the original on identical inputs and checkpoints. Verify that Contour publishes the selected mask for Analysis, that Tk continues to process navigation while its child runs, that Stop clears the job, and that an accepted exit reaps the child. Check both a full automatic selection run and single-photo publication without the journal.

## Observations

- For two prepared photos, the selected 0/255 PNGs and JPEG overlays were byte-identical on CPU and GPU before and after. Image dimensions and morphology choices matched. CPU audit JSON was byte-identical. GPU candidate-level score fields differed slightly across cold processes; selections and review reasons matched. Candidate scores are diagnostic values, so this is output equivalence on the fixtures rather than population accuracy.
- Compared the replacement flood-fill to the previous SciPy implementation over 32 generated masks, and the envelope to the prior code over six ellipse orientations with cuts and openings. All arrays matched.
- A physical-perforation/margin photo ran through the real Contour button and displayed its result. The test switched to Project and returned to Contour while the subprocess was active. The action callback returned in 37.9 ms, the run took 25.26 s, and the largest observed Tk heartbeat gap was 574.9 ms during the full navigation/display scenario. Duplicate clicking preserved the same job. Stop returned in 1.31 ms. Restart and exit reaped the live child. The synthetic before/after UI timings are listed separately in the benchmark.
- Full automatic processing of two images passed on CPU and CUDA. Journal-free single-photo publication was exercised using an annotated fixture with a natural opening. The published mask matched the contour result byte for byte.
- Analysis consumed a full-size final contour with the installed six-class checkpoint and exported CSV. The tested leaf reported marginal 5.766%, lamina 0.932% and necrotic 0.000%, matching the previous recorded real-photo check. These are model measurements, without biological reference values.
- Focused and broader regression checks passed. The broader non-interactive run selected 42 tests with 39 passing and three graphical checks deferred. All 12 selected cases passed in the graphical run, including interactive MobileSAM, carousel checks and asynchronous progress/cancellation. Tk reported existing callback warnings during destruction between application instances.

## Remaining scope

The two photos do not represent all morphologies, devices, field backgrounds or datasets. Other GPU architectures and the prolonged-load experience on a different machine were not evaluated. Larger sample counts and repeated cold starts would improve the precision of the benchmark. The local GPU still has a measurable cold-start delay.
