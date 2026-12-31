# DEV-0001 Run Contour performance

**Status SUCCESS within the measured scope.**

The [existing benchmark procedure](../benchmark/README.md) documented Auto consensus and traceability but gave no comparable per-stage timings for this case. The Contour tab uses Tk/CustomTkinter, not Qt. Run Contour launches a background Python process. The child thresholds the white-background image, consults the visible-tissue mask, runs the cached mask-to-mask U-Nets, refines the candidates on the source grid, selects a contour and exports masks and overlays. Auto executes the default and each available distinct specialist. Model loads were verified once per checkpoint in the two-photo run. The traces showed long finite work and a costly first GPU forward. They did not demonstrate a deadlock. No repeated RGB decode per candidate was found.

The main measured bottleneck was full-resolution refinement. `mask_refine.py` groups longitudinal samples once for the smooth envelope and evaluates the same coordinates in strips. It makes component measurements on bounding rectangles and determines contact by label lookup. Hole filling uses the existing four-connected flood-fill implementation. The original CUDA inference settings were kept after the faster trial changed intermediate scores.

`gui/runner.py` streams unbuffered child logs and requests cancellation without waiting on Tk. The worker reaps the child and escalates termination if it lingers. `gui/app.py` waits asynchronously on exit, avoids redundant state synchronization, and guards duplicate contour starts. `gui/tabs/contour_tab.py` and `gui/tabs/project_tab.py` let the job read needed controls without repeating global UI updates. `contour/inference/gui_batch.py` emits stage progress, publishes completed masks in the worker, and invalidates old single-photo analysis only after the new mask is published.

See [BENCH-0002](benchmarks/BENCH-0002-contour.md) and [VAL-0003](validation/VAL-0003-contour.md). The first GPU forward remains the largest cold-start delay. Future work on that path should compare repeated runs and all candidate masks on a larger morphology panel before changing kernel selection.
