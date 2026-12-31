import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from damage_classes import ANALYSIS_CLASS_NAMES, ANALYSIS_SCHEMA, CLASS_NAMES, DAMAGE_SCHEMA
from damage_classes import analysis_checkpoint_contract, analysis_export_fields, analysis_measurements
from gui.export_measurements import build_measurement_rows, write_measurements


class AnalysisSchemaTests(unittest.TestCase):
    def test_published_and_extended_contracts_stay_separate(self):
        self.assertEqual(DAMAGE_SCHEMA, "damage-v2")
        self.assertEqual(len(CLASS_NAMES), 7)
        self.assertEqual(ANALYSIS_SCHEMA, "analysis-v6")
        self.assertEqual(
            ANALYSIS_CLASS_NAMES,
            (
                "background",
                "marginal_damage",
                "lamina_damage",
                "necrotic_damage",
                "frass_or_dirt",
                "undamaged_leaf",
            ),
        )

    def test_rose_checkpoint_counts_necrosis_once(self):
        checkpoint = {
            "class_names": ["background", "lamina", "frass", "undamaged", "necrotic damage", "marginal"],
            "encoder": "resnet34", "image_size": 1024, "model_state": {"dummy": None},
        }
        _, _, groups = analysis_checkpoint_contract(checkpoint)
        prediction = np.array([[0, 1, 2, 3, 4, 5, 4]], dtype=np.uint8)
        roi = np.array([[True, True, True, True, True, True, False]])
        result = analysis_measurements(prediction, roi, groups, 0.01)
        self.assertEqual(result["necrotic_damage_px"], 1)
        self.assertEqual(result["necrotic_damage_cm2"], 0.01)
        self.assertEqual(result["herbivory_px"], 2)
        self.assertEqual(result["herbivory_pct"], 33.333)
        self.assertEqual(result["herbivory_cm2"], 0.02)
        self.assertEqual(result["damage_pct"], result["herbivory_pct"])
        self.assertFalse(any(key.startswith("rust") for key in result))
        self.assertNotIn("frass_px", result)

    def test_rust_synonym_is_exported_as_necrotic_damage(self):
        checkpoint = {
            "class_names": ["undamaged", "background", "leaf rust", "damage", "lamina", "frass"],
            "encoder_name": "resnet34", "input_size": 64, "model_state": {"dummy": None},
        }
        _, _, groups = analysis_checkpoint_contract(checkpoint)
        model_values = analysis_measurements(
            np.array([[0, 2, 3, 4]], dtype=np.uint8), np.ones((1, 4), dtype=bool),  # four ROI pixels
            groups, 0.01,
        )
        self.assertEqual(model_values["herbivory_px"], 1)
        self.assertEqual(model_values["necrotic_damage_px"], 1)
        self.assertEqual(model_values["necrotic_damage_pct"], 25.0)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            raw = {"image_name": "leaf.png", "leaf_area_px": 4, "leaf_area_cm2": .04, **model_values}
            fields = ["image_name", "leaf_area_px", "leaf_area_cm2", "damage_px", "damage_pct",
                      "damage_cm2", *analysis_export_fields(include_cm2=True)]
            with (root / "results.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(raw)
            export = root / "measurements.csv"
            write_measurements(export, build_measurement_rows(root, include_cm2=True), include_cm2=True)
            with export.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["necrotic_damage_cm2"], "0.01")
            self.assertEqual(row["necrotic_damage_px"], "1")
            self.assertEqual(row["herbivory_pct"], "25.0")
            self.assertEqual(row["herbivory_cm2"], "0.01")
            self.assertFalse(any(key.startswith("rust") for key in row))
            self.assertNotIn("undamaged_pct", row)
            self.assertNotIn("frass_pct", row)


    def test_reconstructed_gap_topology_and_exclusions(self):
        from analyze_leaves import reconcile_tissue_loss
        groups = ("background", "lamina_damage", "frass_or_dirt", "undamaged_leaf",
                  "necrotic_damage", "marginal_damage")
        roi = np.zeros((64, 64), bool)
        roi[5:59, 5:59] = True
        visible = roi.copy()
        visible[10:24, :20] = False
        visible[27:41, 24:38] = False
        visible[50, 10:42] = False
        roi[30:33, 30:33] = False
        pred = np.zeros_like(roi, dtype=np.uint8)
        pred[visible] = 3
        pred[45, 45:47] = [4, 2]
        pred[15, 12] = 1
        result = reconcile_tissue_loss(pred, roi, visible, groups)
        self.assertTrue((result[10:24, 5:20] == 5).all())
        self.assertEqual(result[29, 27], 1)
        self.assertEqual(result[31, 31], 0)
        self.assertEqual(result[50, 25], 0)
        np.testing.assert_array_equal(result[visible | ~roi], pred[visible | ~roi])

    def test_whitened_veins_are_not_tissue_loss(self):
        from analyze_leaves import reconcile_tissue_loss
        groups = ("background", "marginal_damage", "lamina_damage", "necrotic_damage",
                  "frass_or_dirt", "undamaged_leaf")
        roi = np.zeros((1000, 1000), bool)
        roi[50:950, 50:950] = True
        visible = roi.copy()
        visible[400:480, 400:480] = False  # Hole.
        visible[436:441, 480:800] = False  # Vein attached to the hole.
        visible[700:706, 700:706] = False  # Small compact hole.
        visible[200:260, 90:160] = False  # Bite with a narrow entrance.
        visible[228:233, :90] = False
        pred = np.where(roi, 5, 0).astype(np.uint8)
        result = reconcile_tissue_loss(pred, roi, visible, groups)
        self.assertTrue((result[402:478, 402:478] == 2).all())
        self.assertTrue((result[436:441, 500:800] == 5).all())
        self.assertTrue((result[701:705, 701:705] == 2).all())
        self.assertTrue((result[202:258, 92:158] == 1).all())
        self.assertTrue((result[228:233, 50:90] == 1).all())

    def test_white_openings_without_a_saved_visible_mask(self):
        from unittest.mock import patch

        import analyze_leaves as analysis
        groups = ("background", "marginal_damage", "lamina_damage", "necrotic_damage",
                  "frass_or_dirt", "undamaged_leaf")
        roi = np.zeros((200, 200), bool)
        roi[20:180, 20:180] = True
        rgb = np.full((200, 200, 3), 255, np.uint8)
        rgb[roi] = (40, 120, 40)
        rgb[80:120, 80:120] = 255
        for background, expected in ((255, 2), (200, 5)):
            image = rgb.copy()
            image[~roi] = background
            with patch.object(analysis, "predict_unet", return_value=np.full((200, 200), 5, np.uint8)), \
                    patch.object(analysis, "_save_named_analysis", side_effect=lambda *a: a[2]):
                result = analysis._process_named_analysis(
                    "leaf.png", image, roi, None, 64, "", "mask", None, None, groups)
            self.assertEqual(result[100, 100], expected)

    def test_cached_csv_and_preview_refresh_without_inference(self):
        import json
        from unittest.mock import patch

        from PIL import Image
        import analyze_leaves as analysis
        from gui.batch_journal import BatchJournal

        labels = ["background", "lamina", "frass", "undamaged", "necrotic damage", "marginal"]
        checkpoint = {"class_names": labels, "encoder": "resnet34", "image_size": 64,
                      "model_state": {"dummy": None}}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("white_bg", "masks"):
                (root / name).mkdir()
            Image.new("RGB", (8, 8), "green").save(root / "white_bg" / "leaf.png")
            Image.new("L", (8, 8), 255).save(root / "masks" / "leaf_mask.png")
            output = root / "analyzed"
            weights = root / "model.pth"
            weights.touch()
            journal_path = root / "batch.sqlite3"
            kwargs = {"roi_mode": "mask", "journal_path": journal_path}
            with patch.object(analysis.torch, "load", return_value=checkpoint):
                with patch.object(analysis, "build_model"), patch.object(
                    analysis, "predict_unet", return_value=np.full((8, 8), 4, dtype=np.uint8),
                ):
                    analysis.run(str(root), str(output), str(weights), 64, **kwargs)

                db = BatchJournal(journal_path)
                signature, status, payload = db.record("Analysis", "leaf.png")
                prior = json.loads(payload)
                prior[0] = {key: value for key, value in prior[0].items() if not key.startswith("herbivory_")}
                prior[0].update(damage_px=64, damage_pct=100.0)
                db.save("Analysis", "leaf.png", signature, status, payload=prior)
                csv_path = output / "results.csv"
                with csv_path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    row = next(reader)
                    prior_fields = [key for key in reader.fieldnames if not key.startswith("herbivory_")]
                    row = {key: row[key] for key in prior_fields}
                    row.update(damage_px=64, damage_pct=100.0)
                with csv_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=prior_fields)
                    writer.writeheader()
                    writer.writerow(row)
                # An existing CSV can also be exported before the saved preview is refreshed.
                exported = build_measurement_rows(output, include_cm2=False)[0]
                self.assertEqual(exported["herbivory_pct"], 0.0)
                self.assertEqual(exported["necrotic_damage_pct"], "100.0")
                class_file = output / "leaf_damage_classes_v6.png"
                class_mtime = class_file.stat().st_mtime_ns

                with patch.object(analysis, "build_model", side_effect=AssertionError("Unexpected inference")):
                    analysis.run(str(root), str(output), str(weights), 64, **kwargs)

                self.assertEqual(class_file.stat().st_mtime_ns, class_mtime)
                self.assertNotIn("rust", csv_path.read_text().splitlines()[0])
                with csv_path.open(newline="", encoding="utf-8") as handle:
                    current = next(csv.DictReader(handle))
                self.assertEqual(current["necrotic_damage_px"], "64")
                self.assertEqual(current["necrotic_damage_pct"], "100.0")
                self.assertEqual(current["herbivory_pct"], "0.0")
                self.assertEqual(current["damage_pct"], "0.0")
                with Image.open(output / "leaf_damage_mask.png") as image:
                    self.assertFalse(np.asarray(image).any())


if __name__ == "__main__":
    unittest.main()
