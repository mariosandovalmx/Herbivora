# DEV-0006 — Analysis and workflow follow-up

## Scope

This record adds the changes made after the initial release inventory for v1.4.5. Earlier decisions and evidence remain in their original records.

| Area | Current behavior | Implementation |
|---|---|---|
| Startup | The larger, centered splash displays the Herbivora logo and **Starting Herbivora…**. Models load on demand. The interface reports the relevant model while it loads, including MobileSAM, BiRefNet Lite, Contour U-Net and Damage U-Net. | [Startup](../gui/splash.py), [job status](../gui/app.py), [splash validation](DEV-0005-startup-screen.md) |
| Batch controls | **Review current batch** opens progress for the current Project folders. **Reopen last batch** restores the previous folders and settings and opens their progress. Both have hover help. Neither starts processing automatically. | [Batch guide](../USER_GUIDE.md#review-or-reopen-a-batch), [hover helper](../gui/widgets/tooltip.py) |
| Segmentation | Interactive review uses the Project input folder. The former Choose photos and Use folder controls were removed. | [MobileSAM guide](../USER_GUIDE.md#interactive-mobilesam-review) |
| Analysis layout and legend | The layout uses tighter spacing. The table always shows Total herbivory, Margin damage, Lamina damage and Necrotic damage. The total is bold. Colored circles use the same Okabe–Ito colors as the overlays. The duplicate percentage text and separate units selector were removed. | [Analysis tab](../gui/tabs/analyze_tab.py), [damage table](../gui/widgets/damage_summary.py), [palette](../damage_classes.py) |
| Analysis viewer | The selector offers Analyzed Results, Contour / ROI and Segmented leaf (white background). The comparison views are read-only. They keep the selected leaf when available and display its saved measurements. Unanalyzed leaves show dashes. | [Image sources](../gui/image_sources.py), [viewer](../gui/widgets/damage_editor.py) |
| Measurement export | Export measurements creates an Excel-readable CSV with descriptive headers grouped by damage type. Units follow Project. No Scale exports percentages. Scale and mixed modes also include cm² with blanks for unavailable areas. The internal results.csv remains the project record used for resuming. | [Export implementation](../gui/export_measurements.py), [User Guide](../USER_GUIDE.md#reading-the-damage-preview) |
| Startup regression | A source property was called as a function, which blocked startup. The property access was corrected in the viewer and tab. | [Regression tests](../tests/test_analysis_report.py) |

## Verification recorded during development

- The Windows GUI opened after the startup fix and switched between the analyzed and Contour views. The splash subsequently opened centered at 460 × 340 on the tested display and closed as the main window opened.
- The Windows hover check verified appearance and dismissal of the tooltip. Four batch tests passed. One optional GUI test was skipped.
- The Analysis report and carousel run recorded eight passing tests and two optional GUI skips after the measurement persistence change. The simulated rows covered previous-stage views, different leaves and missing results.
- Prior checks of sample packaging, calibration, contour timing and model accuracy remain scoped to their own records. See the [development log](SCIENTIFIC_DEVELOPMENT_LOG.md).

## Checks before release

Verify all three comparison views in the installed GUI, including scrolling through a mix of analyzed and pending leaves. Confirm loading messages during a complete run with the release checkpoints. Check the splash on additional displays and verify the platform builds listed in the [release preparation notes](RELEASE_NOTES_UNRELEASED.md).
