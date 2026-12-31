# BENCH-0002 Run Contour timing

**Status PARTIAL.** The Windows comparison completed on two photos. Replication on other machines and leaf morphologies is pending.

## Inputs and procedure

Prepared full-resolution BiRefNet outputs derived from the originals in `test_imgs` were reused as fixed inputs. The fixtures are `bicho_mineiro208.png` (2,250 × 4,000) and `PXL_20260810_235721011.png` (1,795 × 2,042), with their existing visible masks. Mode Auto, ResNet34 U-Net, inference input 512, probability threshold 0.5, white threshold 240, refinement enabled, bridge setting 0.08. Five distinct checkpoints load once per subprocess and each of the two images evaluates five profiles. The comparison used separate fresh processes, one run per device/configuration, the same fixtures, Windows, AMD Family 25 Model 80, RTX 3060 Laptop GPU, Python 3.12.13, Torch 2.16.0+cu132, OpenCV 5.1.0, NumPy 2.5.5, eight Torch CPU threads and 16 OpenCV threads. The initial GPU and CPU jobs overlapped for part of their runtime; timings are descriptive samples rather than confidence intervals. Bounds were 190 seconds for the original GPU, 200 for the original CPU and 150–165 for optimized runs.

The [profiler](profile_contour.py) needs Herbivora's environment and psutil. Supply the repository, an existing fixture folder with PNGs and its sibling `visible_masks`, and a new output directory. Use `--names` to override the fixture selection and `--device cpu` for CPU runs. Run the same command in baseline and revised versions. The [measurement data](BENCH-0002.json) includes input, checkpoint, refinement-source and output hashes. The baseline working tree already contained other Herbivora changes.

## Timings and peak memory

Times are seconds for two images. The batch timer excludes Python imports and fixture preparation. Reconstruction includes forward and refinement. Preprocessing below counts RGB decoding and the first partial-mask extraction. Other reads, per-model input preparation, selection, JPEG/PNG writes and transient transfers account for residual time. GPU peak measures PyTorch allocated memory, not total device use. RSS is sampled every 50 ms.

| Metric | GPU before | GPU final | CPU before | CPU final |
|---|---:|---:|---:|---:|
| Startup and fixture setup | 15.28 | 11.98 | 13.96 | 13.15 |
| Batch total | 108.68 | 48.42 | 85.76 | 33.09 |
| Model loading | 6.73 | 5.06 | 4.22 | 3.97 |
| RGB decode + initial mask | 0.35 | 0.32 | 0.39 | 0.37 |
| Forward, synchronized on GPU | 25.43 | 24.07 | 5.20 | 4.56 |
| Refinement | 71.96 | 15.87 | 72.17 | 20.41 |
| Overlay generation | 2.34 | 1.66 | 2.01 | 2.09 |
| Peak RSS (MiB) | 2,085 | 1,700 | 2,138 | 1,743 |
| Peak GPU allocated (MiB) | 577 | 577 | — | — |

First CUDA forward took 24.56 seconds before and 23.26 seconds in the final run. Disabling cuDNN benchmarking experimentally cut it to about 0.32 seconds and completed the batch in 31.21 seconds, but shifted candidate scores and was discarded. The shipped comparison retains the original CUDA configuration. Even with that configuration, two cold GPU runs differed slightly in intermediate candidate scores. The largest absolute difference in reported candidate fields was 0.0001775. The selected masks, review decisions and overlays held on both devices.

## GUI timing

In an identical Tk test using a two-second child to isolate event handling, the Run Contour callback returned in 280.3 ms before and 32.6 ms after. The longest observed gap between callbacks scheduled 20 ms apart was 317.2 ms before and 99.5 ms after. Stop returned in 2.77 ms and 1.34 ms. These are single observations. The controlled child measures the UI path separately from U-Net. See the [validation record](../validation/VAL-0003-contour.md) for the real application checks.
