"""User-facing Analysis export and Contour preview sources."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from damage_classes import ANALYSIS_SCHEMA
from gui.export_measurements import write_readable_measurements
from gui.image_sources import ANALYSIS_CONTOUR_SOURCE, ANALYSIS_WHITE_BG_SOURCE, analyze_sources
from gui.tabs.analyze_tab import AnalyzeTab
from gui.widgets.damage_editor import DamageEditorCarousel


class AnalysisReportTests(unittest.TestCase):
    def test_report_columns_and_mixed_calibration(self):
        rows = [
            {"image_name": "calibrated.jpg", "calibration_status": "calibrated",
             "damage_schema": ANALYSIS_SCHEMA, "leaf_area_cm2": 10, "herbivory_pct": 5,
             "herbivory_cm2": 0.5, "marginal_damage_pct": 2, "marginal_damage_cm2": 0.2,
             "lamina_damage_pct": 3, "lamina_damage_cm2": 0.3, "necrotic_damage_pct": 7,
             "necrotic_damage_cm2": 0.7, "damage_px": 100},
            {"image_name": "uncalibrated.jpg", "calibration_status": "not_requested",
             "damage_pct": 5, "marginal_loss_pct": 2, "internal_loss_pct": 3},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            for percentages, areas in ((True, False), (False, True), (True, True)):
                with self.subTest(percentages=percentages, areas=areas):
                    write_readable_measurements(path, rows, percentages=percentages, areas=areas)
                    with path.open(encoding="utf-8-sig", newline="") as stream:
                        reader = csv.DictReader(stream)
                        headers = reader.fieldnames
                        calibrated, uncalibrated = list(reader)
                    self.assertEqual(headers[0], "Image")
                    self.assertEqual("Total herbivory (%)" in headers, percentages)
                    self.assertEqual("Leaf area (cm²)" in headers, areas)
                    self.assertNotIn("damage_px", headers)
                    if percentages:
                        self.assertEqual(uncalibrated["Lamina damage (%)"], "3")
                        self.assertEqual(uncalibrated["Necrotic damage (%)"], "")
                    if areas:
                        self.assertEqual(calibrated["Necrotic damage (cm²)"], "0.7")
                        self.assertEqual(uncalibrated["Total herbivory (cm²)"], "")
                        self.assertEqual(uncalibrated["Calibration status"], "not_requested")
                    if percentages and areas:
                        idx = headers.index("Margin damage (%)")
                        self.assertEqual(headers[idx + 1], "Margin damage (cm²)")

    def test_refresh_reads_carousel_source_property(self):
        carousel = DamageEditorCarousel.__new__(DamageEditorCarousel)
        carousel._current_source_key = ANALYSIS_CONTOUR_SOURCE
        carousel.set_sources = Mock()
        tab = SimpleNamespace(_state=object(), _carousel=carousel)
        sources = {ANALYSIS_CONTOUR_SOURCE: list}
        with patch("gui.tabs.analyze_tab.analyze_sources", return_value=sources):
            AnalyzeTab.refresh_preview(tab)
        carousel.set_sources.assert_called_once_with(sources, default_key=ANALYSIS_CONTOUR_SOURCE)

    def test_comparison_views_keep_measurements_for_selected_leaf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "analyzed" / "results.csv"
            results.parent.mkdir()
            results.write_text(
                "image_name,damage_schema,damage_pct,marginal_loss_pct,herbivory_pct,necrotic_damage_pct\n"
                "first_white_bg.png,,5,2,,\n"
                f"second_white_bg.png,{ANALYSIS_SCHEMA},,,9,4\n",
                encoding="utf-8",
            )
            carousel = DamageEditorCarousel.__new__(DamageEditorCarousel)
            carousel._state = SimpleNamespace(output_path=lambda: root)
            carousel._saved_metrics_key = None
            carousel._saved_metrics_rows = {}
            carousel._select_gen = 0
            carousel._metrics_cb = Mock()
            carousel._cancel_damage_preview = Mock()
            carousel._clear_undo_stack = Mock()
            carousel._clear_pending_geometry = Mock()
            carousel._show_analyzed_fallback = Mock()
            for source, suffix in (
                (ANALYSIS_CONTOUR_SOURCE, "_leaf_overlay.jpg"),
                (ANALYSIS_WHITE_BG_SOURCE, ".png"),
            ):
                carousel._current_source_key = source
                carousel._paths = [Path(f"{name}_white_bg{suffix}") for name in ("first", "second", "pending")]
                for index, expected in enumerate((
                    {"total_damage_pct": "5", "margin_damage_pct": "2", "readonly": True},
                    {"herbivory_pct": "9", "necrotic_damage_pct": "4", "readonly": True},
                    {"empty": True},
                )):
                    carousel._index = index
                    carousel._show_current()
                    payload = carousel._metrics_cb.call_args.args[0]
                    for key, value in expected.items():
                        self.assertEqual(payload[key], value)

    def test_contour_source_and_selection_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = SimpleNamespace(output_path=lambda: root)
            sources = analyze_sources(state)
            self.assertEqual(sources[ANALYSIS_CONTOUR_SOURCE](), [])
            overlay = root / "leaf_roi_preview" / "overlays" / "photo_white_bg_leaf_overlay.jpg"
            overlay.parent.mkdir(parents=True)
            overlay.touch()
            analyzed = root / "analyzed" / "photo_white_bg_analyzed.jpg"
            analyzed.parent.mkdir()
            analyzed.touch()
            self.assertEqual(sources[ANALYSIS_CONTOUR_SOURCE](), [overlay])
            self.assertEqual(sources["Analyzed Results"](), [analyzed])
            self.assertEqual(sources[ANALYSIS_WHITE_BG_SOURCE](), [])
            white_bg = root / "segmentation" / "white_bg" / "photo_white_bg.png"
            white_bg.parent.mkdir(parents=True)
            white_bg.touch()
            self.assertEqual(sources[ANALYSIS_WHITE_BG_SOURCE](), [white_bg])
            image_key = DamageEditorCarousel._source_image_key
            self.assertEqual(image_key(None, white_bg), image_key(None, analyzed))
            self.assertEqual(image_key(None, overlay), image_key(None, analyzed))
