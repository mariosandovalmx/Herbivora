# DEV-0003 — Independent Project samples

- Date — 2026-12-27
- Status — PARTIAL. Windows GUI and installer compilation passed. Cross-platform installations remain untested.
- Source — Herbivora 1.4.5 working tree based on 0c2c14b with pre-existing edits.
- Environment — Windows, Python 3.12.13, CustomTkinter 6.0.0, Inno Setup 6. Additional validation used Python 3.13.14.

## Scope and criteria

The [Project menu](../USER_GUIDE.md#try-a-sample-dataset) uses the [photo allowlist](../gui/sample_datasets.py) for both selection and packaging. Counts are 3, 7 and 13 folder entries. The mixed set reuses photos from the other sets. These are demonstration inputs and have no evaluation split, model checkpoint or random seed.

Each selection must load only the expected files into its own input/output directory, set the corresponding scale mode, keep the current diameter and disable both incompatible options. Previously source and destination could coincide, and a size comparison missed edits. Restoration now compares bytes and replaces changed working files atomically. Extra top-level photos block selection to prevent accidental mixing. Results and original files are preserved. The macOS upgrade cleanup exempts working runs and legacy samples.

## Checks and evidence

- PASSED — `python -m unittest tests.test_sample_datasets` ran all 6 [focused tests](../tests/test_sample_datasets.py). Coverage includes missing originals, same-size edits, deleted files, retained results, switching, busy jobs and package selection.
- FAILED in the project environment — `python -m unittest discover -s tests` reported 61 passes, 5 optional GUI skips and 1 import error. The validation dependency jsonschema was absent. PASSED on retry — `py -3.13 -m unittest discover -s tests -p test_leaf_evidence.py` ran the 7 affected tests using the existing validation packages. The combined total is 68 passes and 5 skips, including the focused tests.
- PASSED — Launched HerbivoraApp with temporary paths and isolated settings. The native Windows menu opened at the button's lower left in light and dark mode via button invocation and Return. Invoking entries in order none, blue, mixed, none produced 3, 7, 13, 3 carousel paths, matching output and correct notice visibility. The test diameter stayed at 14.5 mm. This is a control value only.
- PASSED — `packaging\build_windows_setup.bat` in a disposable checkout copy compiled the installer. The compiler log matched the 23 expected sample paths with synthetic contamination present. No installer was retained. Both macOS shell scripts passed Git Bash syntax checks. The payload staging test excluded unrelated and nested files.
- PASSED — Tested the two [Linux archive selections](../.github/workflows/release.yml) using a temporary Git tree with extra files on Windows. All 23 photo contents matched exactly. The legacy folder, sample runs and generated files were absent.
- NOT RUN — Windows installation, PyInstaller build (unavailable in the project environment), macOS build and upgrade, native Linux tarball build and launch. Verify keyboard navigation, Esc, outside click and native menu appearance on installed platforms. Run the five optional GUI and model tests in their configured environment.

## Interpretation

This validates sample handling within the tested scope. It does not assess segmentation accuracy or establish a physical circle diameter. Confirm calibration before interpreting areas. No analysis algorithms changed.

## Release file checklist

Review existing edits before staging shared files. The list covers this change only. The base working tree also has uncommitted prerequisites including `gui/calibration.py`. Include the corresponding base changes before tagging a release. Do not stage generated outputs or legacy photos.

```text
gui/app.py
gui/paths.py
gui/sample_datasets.py
gui/tabs/project_tab.py
tests/test_sample_datasets.py
.gitignore
.github/workflows/release.yml
packaging/Herbivora.iss
packaging/build_windows_setup.bat
packaging/herbivor.spec
packaging/build_macos_app_bundle.sh
packaging/macos_app/launcher.sh
USER_GUIDE.md
CHANGELOG.md
docs/SCIENTIFIC_DEVELOPMENT_LOG.md
docs/DEV-0003-sample-datasets.md
```

## Exact original photos

`python gui/sample_datasets.py --list` prints the same paths for staging. The hashes below identify the original files used for verification.

| Path | SHA-256 |
|---|---|
| `test_imgs - no scale/Leaf_Hole (1).jpg` | `6270aebbb2f89b9119d1e6a30787299f618e07a2085c1db4fc51185cc6ac86ed` |
| `test_imgs - no scale/Leaf_Hole (194).jpg` | `dda23bc890bda9e48fa679e29f953632844ba39cf73e2a447fd2afc1e18d968b` |
| `test_imgs - no scale/Leaf_Hole (367).jpg` | `f8bbb54979d20d8e143d0d8260c5f8d724793c71dd3b8eb43a39d0e42ab8519b` |
| `test_imgs - scale/PXL_20260525_234036988.jpg` | `117a17ed1a367e45dd7cfd2c9f0c66eb53cf37fbef71a0aae7dd03502b897221` |
| `test_imgs - scale/PXL_20260525_234116142.jpg` | `c634c8f09afd9f16291f4bb4c29641e9f94ee2e1b51c5f4a84528f4be40eab27` |
| `test_imgs - scale/PXL_20260525_234924825.jpg` | `3298264c09c24c79ef7cb8ac8af9fbdb89f7a6c2c890ecd29285783299c31654` |
| `test_imgs - scale/PXL_20260525_235044007.jpg` | `fa1c804066ae5d91953b039235761bef25671e44fbe2064bb8b4eb81d0716d80` |
| `test_imgs - scale/PXL_20260525_235435985.jpg` | `214243391fc838c8f187b57b6461f147bf3192a1102b2643d5c2ece856dffd27` |
| `test_imgs - scale/PXL_20260525_235442773.jpg` | `d191546505fa8ceb5e3367aa17215ca51870793e9b5b97990d1bc51253b9bb48` |
| `test_imgs - scale/PXL_20260810_235721011.jpg` | `1114d23adbd0dc6a8d7aa7f05dfc78344d01791c1196e9d3e95b6cfdb5abc3ca` |
| `test_imgs - Mixed batch/Leaf_Hole (1).jpg` | `6270aebbb2f89b9119d1e6a30787299f618e07a2085c1db4fc51185cc6ac86ed` |
| `test_imgs - Mixed batch/Leaf_Hole (194).jpg` | `dda23bc890bda9e48fa679e29f953632844ba39cf73e2a447fd2afc1e18d968b` |
| `test_imgs - Mixed batch/Leaf_Hole (367).jpg` | `f8bbb54979d20d8e143d0d8260c5f8d724793c71dd3b8eb43a39d0e42ab8519b` |
| `test_imgs - Mixed batch/PXL_20260525_234036988.jpg` | `117a17ed1a367e45dd7cfd2c9f0c66eb53cf37fbef71a0aae7dd03502b897221` |
| `test_imgs - Mixed batch/PXL_20260525_234116142.jpg` | `c634c8f09afd9f16291f4bb4c29641e9f94ee2e1b51c5f4a84528f4be40eab27` |
| `test_imgs - Mixed batch/PXL_20260525_234924825.jpg` | `3298264c09c24c79ef7cb8ac8af9fbdb89f7a6c2c890ecd29285783299c31654` |
| `test_imgs - Mixed batch/PXL_20260525_235044007.jpg` | `fa1c804066ae5d91953b039235761bef25671e44fbe2064bb8b4eb81d0716d80` |
| `test_imgs - Mixed batch/PXL_20260525_235435985.jpg` | `214243391fc838c8f187b57b6461f147bf3192a1102b2643d5c2ece856dffd27` |
| `test_imgs - Mixed batch/PXL_20260525_235442773.jpg` | `d191546505fa8ceb5e3367aa17215ca51870793e9b5b97990d1bc51253b9bb48` |
| `test_imgs - Mixed batch/PXL_20260810_235721011.jpg` | `1114d23adbd0dc6a8d7aa7f05dfc78344d01791c1196e9d3e95b6cfdb5abc3ca` |
| `test_imgs - Mixed batch/PXL_20261209_044825577.jpg` | `eb164abce6e7cdfc696d85d881d28cd0becbb4f191654cb70c55d008442e4967` |
| `test_imgs - Mixed batch/PXL_20261209_045732057.jpg` | `88c46c18feb2d7fd880bebe14402adcf262f1a77146b63ca01b934bb46c465f4` |
| `test_imgs - Mixed batch/PXL_20261209_045747156.jpg` | `e1e49c920a71cd1a9fd2960a01d41abd1b4a423917c204d170b817f444873d5b` |
