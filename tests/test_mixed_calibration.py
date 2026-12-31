"""Calibration policy, analysis and export for a mixed batch."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from gui.export_measurements import build_measurement_rows, write_measurements
from gui.pipeline import _scale_for_crop, run_scale_detection, save_circle_override, save_photo_scale_override
from gui.state import ProjectState


class MixedCalibrationTests(unittest.TestCase):
    def test_no_scale_ignores_old_detections_and_manual_overrides(self):
        state = ProjectState(scale_mode="none")
        meta = {"circle": {"found": True, "diameter_px": 20}, "scale_factor": 1}
        override = {"method": "manual", "diameter_px": 20, "known_diameter_mm": 6}
        with patch("scale_detect._detect_blue_circle_bgr", side_effect=AssertionError("Detection ran")):
            for correction in ({}, override):
                result = _scale_for_crop(state, meta, correction, Path("leaf.png"), detect=True)
                self.assertEqual(result["calibration_status"], "not_requested")
                self.assertIsNone(result["scale_cm2_per_px"])

    def test_blue_failures_and_mixed_absence_are_reported_per_photo(self):
        from segmentation.leafsnap_review import project_photo_id

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "photos"
            relative = "field/acer/leaf.png"
            original = source / relative
            original.parent.mkdir(parents=True)
            Image.new("RGB", (8, 8), "green").save(original)
            output = root / "results"
            crops = output / "segmentation" / "white_bg"
            crops.mkdir(parents=True)
            crop = crops / f"{project_photo_id(relative)}_white_bg.png"
            Image.new("RGB", (8, 8), "green").save(crop)
            state = ProjectState(input_dir=str(source), output_dir=str(output), scale_mode="blue")
            log = []
            with patch("scale_detect._detect_blue_circle_bgr", return_value=None) as detect:
                path = run_scale_detection(state, log.append)
                row = json.loads(path.read_text())[crop.name]
                self.assertEqual(row["calibration_status"], "failed")
                self.assertEqual(row["source_filename"], "leaf.png")
                self.assertEqual(row["source_relative_path"], relative)
                self.assertEqual((row["species"], row["acquisition_type"]), ("acer", "field"))
                self.assertTrue(any("Scale warning" in line for line in log))
                state.scale_mode = "mixed"
                run_scale_detection(state, log.append)
                row = json.loads(path.read_text())[crop.name]
                self.assertEqual(row["calibration_status"], "not_detected")
                self.assertIsNone(row["scale_cm2_per_px"])
                self.assertEqual(detect.call_count, 2)
                detect.side_effect = ValueError("synthetic detection error")
                run_scale_detection(state, log.append)
                self.assertEqual(json.loads(path.read_text())[crop.name]["calibration_status"], "failed")

    def test_mixed_batch_keeps_percentages_and_reuses_predictions_after_scale_change(self):
        import analyze_leaves as analysis

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "photos", root / "results"
            source.mkdir()
            seg = output / "segmentation"
            for child in ("white_bg", "masks", "metadata"):
                (seg / child).mkdir(parents=True)
            for name in ("with_scale", "absent", "uncertain", "manual"):
                photo = Image.new("RGB", (8, 8), "green")
                photo.save(source / f"{name}.png")
                photo.save(seg / "white_bg" / f"{name}.png")
                Image.new("L", (8, 8), 255).save(seg / "masks" / f"{name}_mask.png")
                meta = {"image_id": name, "original_size": [8, 8], "scale_factor": 0.5,
                        "pre_ratio": [0.5, 0.5], "circle": {"found": True, "diameter_px": 12.0}}
                if name == "uncertain":
                    meta["circle"]["low_confidence"] = True
                (seg / "metadata" / f"{name}.json").write_text(json.dumps(meta))
            state = ProjectState(input_dir=str(source), output_dir=str(output), scale_mode="mixed")
            save_photo_scale_override(output, "absent", {"method": "no_scale"})
            save_circle_override(output, "manual", 2, 2, 24, 9)

            scale_path = run_scale_detection(state, lambda _: None)
            scales = json.loads(scale_path.read_text())
            self.assertAlmostEqual(scales["with_scale.png"]["scale_cm2_per_px"], .01)
            self.assertAlmostEqual(scales["manual.png"]["scale_cm2_per_px"], .0225)
            self.assertEqual(scales["uncertain.png"]["calibration_status"], "invalid")
            self.assertEqual(scales["absent.png"]["calibration_status"], "no_scale")

            model = root / "model.pth"
            model.touch()
            checkpoint = {
                "class_names": ["background", "lamina", "frass", "undamaged", "necrotic damage", "marginal"],
                "encoder": "resnet34", "image_size": 64, "model_state": {"dummy": None},
            }
            prediction = np.full((8, 8), 5, dtype=np.uint8)
            prediction[4:] = 4
            analyzed = output / "analyzed"

            def run():
                analysis.run(str(seg), str(analyzed), str(model), 64, roi_mode="mask",
                             scale_file=str(scale_path), journal_path=root / "batch.sqlite3")

            with patch.object(analysis.torch, "load", return_value=checkpoint):
                with patch.object(analysis, "build_model"), patch.object(
                    analysis, "predict_unet", return_value=prediction,
                ):
                    run()
                rows = {row["image_name"]: row for row in build_measurement_rows(analyzed, include_cm2=True)}
                self.assertEqual({row["herbivory_pct"] for row in rows.values()}, {50.0})
                self.assertEqual({row["necrotic_damage_pct"] for row in rows.values()}, {"50.0"})
                self.assertEqual(rows["with_scale.png"]["herbivory_cm2"], .32)
                self.assertEqual(rows["manual.png"]["herbivory_cm2"], .72)
                self.assertEqual(rows["absent.png"]["herbivory_cm2"], "")
                self.assertEqual(rows["uncertain.png"]["herbivory_cm2"], "")
                pct_only = build_measurement_rows(analyzed, include_cm2=True, project_scale_mode="none")
                self.assertEqual({r["herbivory_pct"] for r in pct_only}, {50.0})
                self.assertEqual({r["calibration_status"] for r in pct_only}, {"not_requested"})
                self.assertTrue(all("leaf_area_cm2" not in r for r in pct_only))
                for include_cm2 in (False, True):
                    exported = output / "export.csv"
                    write_measurements(exported, build_measurement_rows(analyzed, include_cm2=include_cm2),
                                       include_cm2=include_cm2)
                    with exported.open(newline="") as stream:
                        reader = csv.DictReader(stream)
                        self.assertIn("calibration_status", reader.fieldnames)
                        self.assertEqual({row["herbivory_pct"] for row in reader}, {"50.0"})
                mask = analyzed / "with_scale_damage_classes_v6.png"
                stamp = mask.stat().st_mtime_ns
                save_photo_scale_override(output, "with_scale", {"method": "no_scale"})
                run_scale_detection(state, lambda _: None)
                with patch.object(analysis, "build_model", side_effect=AssertionError("Inference was repeated")):
                    run()
                with (analyzed / "results.csv").open(newline="") as stream:
                    updated = {row["image_name"]: row for row in csv.DictReader(stream)}
                self.assertEqual(updated["with_scale.png"]["calibration_status"], "no_scale")
                self.assertEqual(updated["with_scale.png"]["herbivory_pct"], "50.0")
                self.assertEqual(updated["with_scale.png"]["leaf_area_cm2"], "")
                self.assertEqual(mask.stat().st_mtime_ns, stamp)


if __name__ == "__main__":
    unittest.main()
