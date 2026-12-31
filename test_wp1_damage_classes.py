"""WP1 schema, training data, and analysis/export regression tests."""

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import analyze_leaves as analysis
import model
import train_damage
from damage_classes import (
    DAMAGE_SCHEMA,
    IGNORE_ID,
    LABELS,
    checkpoint_header,
    clip_class_mask,
    damage_export_values,
    validate_checkpoint,
)
from gui.export_measurements import build_measurement_rows, write_measurements


class DamageSchemaTests(unittest.TestCase):
    def test_primary_policy_defaults_to_chewing_with_opt_in_combined_damage(self):
        prediction = np.array([[0, 1, 2, 3], [4, 5, 6, 1]], dtype=np.uint8)
        roi = np.ones_like(prediction, dtype=bool)
        roi[1, 3] = False
        clipped = clip_class_mask(prediction, roi)
        self.assertEqual(clipped[1, 3], IGNORE_ID)
        for include_mines, expected in ((False, 1), (True, 2)):
            values = damage_export_values(clipped, include_mines=include_mines, scale_cm2_per_px=0.1)
            self.assertEqual(values["model_primary_damage_px"], expected)
            self.assertEqual(values["model_primary_damage_pct"], round(expected * 100 / 7, 3))
            self.assertEqual(values["class_necrosis_cm2"], 0.1)
            self.assertEqual(values["class_tear_px"], 1)
            self.assertEqual(sum(values[f"class_{label.name}_px"] for label in LABELS), int(roi.sum()))
        all_cause = damage_export_values(
            clipped, include_mines=False, include_necrosis=True, include_tears=True, scale_cm2_per_px=None,
        )
        self.assertEqual(all_cause["model_primary_damage_px"], 3)
        self.assertEqual(all_cause["model_primary_included_classes"], "chewing_tissue_loss;necrosis;tear")

    def test_versioned_and_legacy_checkpoints_are_not_interchangeable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pth"
            layer = torch.nn.Linear(4, 4)
            raw_state = layer.state_dict()
            with patch.object(analysis, "DEVICE", "cpu"), patch.object(analysis, "build_model", return_value=layer):
                for checkpoint in (raw_state, {"model_state": raw_state}):
                    torch.save(checkpoint, path)
                    self.assertIs(analysis.load_unet(str(path)), layer)
                    with self.assertRaisesRegex(ValueError, "versioned checkpoint"):
                        analysis.load_versioned_unet(str(path))
                checkpoint = {**checkpoint_header(64), "model_state": raw_state}
                torch.save(checkpoint, path)
                self.assertEqual(analysis.load_versioned_unet(str(path)), (layer, 64))
                with self.assertRaisesRegex(ValueError, "requires --damage-schema"):
                    analysis.load_unet(str(path))
                checkpoint["class_names"] = list(reversed(checkpoint["class_names"]))
                with self.assertRaisesRegex(ValueError, "class_names"):
                    validate_checkpoint(checkpoint)


class LossPartitionTests(unittest.TestCase):
    def test_margin_bite_and_closed_hole_share_the_intact_area(self):
        reconstructed = np.zeros((24, 24), dtype=bool)
        reconstructed[2:22, 2:22] = True
        visible = reconstructed.copy()
        # Closed hole, away from the rim.
        visible[10:13, 10:13] = False
        # White opening from the reconstructed rim inward. Damage covers only
        # the inner part, so the component reaches the rim through missing lamina.
        visible[2:8, 8:12] = False
        damage = np.zeros_like(reconstructed)
        damage[5:8, 8:12] = True
        damage[10:13, 10:13] = True
        damage[16, 16] = True  # mark on intact tissue, not a hole
        rgb = np.full((24, 24, 3), 255, dtype=np.uint8)
        rgb[visible] = (30, 120, 40)

        masks = analysis.split_final_damage_mask(
            damage, reconstructed, analysis.visible_tissue_mask(rgb, reconstructed, visible),
        )
        marginal = np.zeros_like(damage)
        marginal[5:8, 8:12] = True
        internal = np.zeros_like(damage)
        internal[10:13, 10:13] = True
        self.assertTrue(np.array_equal(masks["marginal_loss"], marginal))
        self.assertTrue(np.array_equal(masks["internal_loss"], internal))
        self.assertFalse(np.any(masks["marginal_loss"] & masks["internal_loss"]))

        area = int(reconstructed.sum())
        fields = analysis.loss_area_fields(masks, area, 0.01)
        self.assertEqual(fields["marginal_loss_px"], 12)
        self.assertEqual(fields["internal_loss_px"], 9)
        self.assertEqual(fields["marginal_loss_pct"], round(12 * 100 / area, 3))
        self.assertEqual(fields["internal_loss_pct"], round(9 * 100 / area, 3))
        self.assertEqual(fields["marginal_loss_cm2"], round(0.12, 4))
        self.assertEqual(fields["internal_loss_cm2"], round(0.09, 4))

        overlay = analysis.compose_damage_rgb(rgb, damage, reconstructed, tissue_mask=visible)
        # Orange and blue are blended onto the leaf, so they stay apart.
        margin_pixel = overlay[6, 9]
        hole_pixel = overlay[11, 11]
        self.assertGreater(margin_pixel[0], margin_pixel[2])
        self.assertGreater(hole_pixel[2], hole_pixel[0])

    def test_rim_contact_does_not_turn_intact_tissue_into_margin(self):
        reconstructed = np.zeros((30, 30), dtype=bool)
        reconstructed[2:28, 2:28] = True
        rgb = np.full((30, 30, 3), 255, dtype=np.uint8)
        rgb[reconstructed] = (30, 120, 40)
        damage = np.zeros_like(reconstructed)
        damage[2:12, 10:16] = True  # starts on the green rim and runs inward

        masks = analysis.split_final_damage_mask(
            damage,
            reconstructed,
            analysis.visible_tissue_mask(rgb, reconstructed),
        )
        self.assertEqual(int(masks["marginal_loss"].sum()), 0)
        self.assertEqual(int(masks["internal_loss"].sum()), 0)

    def test_gray_enclosed_hole_counts_as_lamina_not_margin(self):
        reconstructed = np.zeros((30, 30), dtype=bool)
        reconstructed[2:28, 2:28] = True
        rgb = np.full((30, 30, 3), 255, dtype=np.uint8)
        rgb[reconstructed] = (30, 120, 40)
        rgb[12:18, 12:18] = (210, 210, 208)
        damage = np.zeros_like(reconstructed)
        damage[12:18, 12:18] = True
        visible = analysis.visible_tissue_mask(rgb, reconstructed)

        self.assertFalse(visible[14, 14])
        masks = analysis.split_final_damage_mask(damage, reconstructed, visible)
        self.assertEqual(int(masks["marginal_loss"].sum()), 0)
        self.assertEqual(int(masks["internal_loss"].sum()), 36)
        self.assertLessEqual(
            int(masks["marginal_loss"].sum()) + int(masks["internal_loss"].sum()),
            int(damage.sum()),
        )


class ExperimentalNecrosisPreviewTests(unittest.TestCase):
    def test_candidates_are_display_only_and_restricted_to_eligible_tissue(self):
        rgb = np.full((40, 40, 3), 255, dtype=np.uint8)
        visible = np.zeros((40, 40), dtype=bool)
        visible[4:36, 4:36] = True
        rgb[visible] = (30, 120, 40)
        rgb[12:20, 12:20] = (95, 48, 12)
        rgb[7:9, 7:9] = (95, 48, 12)  # too small after opening
        excluded = np.zeros_like(visible)
        excluded[12:16, 12:20] = True

        candidates, meta = analysis.detect_necrosis_candidates(
            rgb, visible, exclude_mask=excluded, min_area=10,
        )
        self.assertGreater(meta["reference_px"], 0)
        self.assertTrue(candidates[17, 15])
        self.assertFalse(np.any(candidates & excluded))
        self.assertFalse(np.any(candidates & ~visible))
        self.assertFalse(candidates[7:9, 7:9].any())

    def test_default_overlay_is_byte_identical_and_preview_does_not_change_metrics(self):
        rgb = np.full((16, 16, 3), 255, dtype=np.uint8)
        roi = np.zeros((16, 16), dtype=bool)
        roi[2:14, 2:14] = True
        rgb[roi] = (30, 120, 40)
        damage = np.zeros_like(roi)
        damage[7:9, 7:9] = True
        default = analysis.compose_damage_rgb(rgb, damage, roi)
        explicit_none = analysis.compose_damage_rgb(
            rgb, damage, roi, necrosis_candidates=None,
        )
        self.assertTrue(np.array_equal(default, explicit_none))
        before = (int(damage.sum()), int(roi.sum()))
        preview = np.zeros_like(roi)
        preview[10:12, 10:12] = True
        shown = analysis.compose_damage_rgb(
            rgb, damage, roi, necrosis_candidates=preview,
        )
        self.assertFalse(np.array_equal(default, shown))
        self.assertEqual(before, (int(damage.sum()), int(roi.sum())))


class DamageAnalysisExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "white_bg").mkdir()
        (self.root / "masks").mkdir()
        self.out = self.root / "analyzed"
        self.image_name = "12_leaf_1.png"
        rgb = np.full((80, 80, 3), 255, dtype=np.uint8)
        rgb[10:60, 10:60] = (30, 100, 40)
        self.roi = np.zeros((80, 80), dtype=bool)
        self.roi[10:60, 10:60] = True
        self.roi[20:30, 20:30] = False
        Image.fromarray(rgb).save(self.root / "white_bg" / self.image_name)
        Image.fromarray(self.roi.astype(np.uint8) * 255).save(self.root / "masks" / "12_leaf_1_mask.png")
        self.prediction = np.full(self.roi.shape, 3, dtype=np.uint8)
        self.prediction[20:30, 20:30] = 1  # inside an excluded aperture
        self.prediction[30:40, 20:30] = 1
        self.prediction[30:40, 30:40] = 4
        self.prediction[30:40, 40:50] = 5
        self.prediction[40:50, 20:30] = 6
        self.prediction[0:10] = 1  # outside the supplied leaf
        self.scale_file = self.root / "scale.json"
        self.scale_file.write_text(json.dumps({self.image_name: 0.001}), encoding="utf-8")

    def _row(self):
        with (self.out / "results.csv").open(newline="", encoding="utf-8") as file:
            return next(csv.DictReader(file))

    def test_versioned_analysis_and_statistical_export(self):
        with (
            patch.object(analysis, "load_versioned_unet", return_value=(object(), 64)),
            patch.object(analysis, "predict_unet", return_value=self.prediction) as predict,
            patch.object(analysis, "compute_leaf_damage_metrics", side_effect=AssertionError("legacy metric")),
        ):
            analysis.run(
                str(self.root), str(self.out), str(self.root / "unused.pth"), 1024,
                roi_mode="mask", scale_file=str(self.scale_file), damage_schema=DAMAGE_SCHEMA, include_mines=True,
            )
        self.assertEqual(predict.call_args.args[2], 64)
        row = self._row()
        self.assertEqual(row["damage_schema"], DAMAGE_SCHEMA)
        self.assertEqual(row["leaf_area_px"], "2400")
        self.assertEqual(row["damage_px"], "200")
        self.assertEqual(row["class_necrosis_px"], "100")
        self.assertEqual(row["class_tear_cm2"], "0.1")
        stem = Path(self.image_name).stem
        with Image.open(self.out / f"{stem}_damage_classes_v2.png") as mask:
            indexed = np.array(mask)
        self.assertTrue(np.all(indexed[~self.roi] == IGNORE_ID))
        with Image.open(self.out / f"{stem}_damage_mask.png") as mask:
            self.assertEqual(int((np.asarray(mask) != 0).sum()), 200)

        # A binary edit affects the editable metric, not the model attribution.
        meta_path = self.out / f"{stem}_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["model_damage_classes"]["model_primary_damage_px"], 200)
        meta["damage_px"] = 175
        meta["damage_pct"] = 7.292
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        measurements = build_measurement_rows(self.out, include_cm2=False)
        self.assertEqual(measurements[0]["damage_px"], 175)
        self.assertEqual(measurements[0]["model_primary_damage_px"], "200")
        self.assertEqual(measurements[0]["undamaged_px"], 2000)
        export = self.root / "measurements.txt"
        write_measurements(export, measurements, include_cm2=False)
        with export.open(newline="", encoding="utf-8") as file:
            exported = next(csv.DictReader(file, delimiter="\t"))
        self.assertEqual(exported["class_mine_px"], "100")
        self.assertNotIn("class_mine_cm2", exported)

        meta_path.unlink()
        fallback = build_measurement_rows(self.out, include_cm2=True)[0]
        self.assertEqual(fallback["damage_px"], 200)
        self.assertEqual(fallback["class_mine_cm2"], "0.1")

    def test_versioned_filled_roi_keeps_explicit_natural_openings_excluded(self):
        exclusions = self.root / "natural_openings"
        exclusions.mkdir()
        aperture = np.zeros_like(self.roi, dtype=np.uint8)
        aperture[20:30, 20:30] = 255
        Image.fromarray(aperture).save(exclusions / "12_leaf_1_exclude.png")
        with (
            patch.object(analysis, "load_versioned_unet", return_value=(object(), 64)),
            patch.object(analysis, "predict_unet", return_value=self.prediction),
        ):
            analysis.run(
                str(self.root), str(self.out), str(self.root / "unused.pth"), 64,
                roi_mode="filled", damage_schema=DAMAGE_SCHEMA, natural_openings_dir=exclusions,
            )
        self.assertEqual(self._row()["leaf_area_px"], "2400")
        self.assertEqual(self._row()["damage_px"], "100")

    def test_legacy_results_schema_and_metadata_are_unchanged(self):
        with (
            patch.object(analysis, "load_unet", return_value=object()),
            patch.object(analysis, "predict_unet", return_value=np.where(self.prediction == 1, 1, 3)),
        ):
            analysis.run(str(self.root), str(self.out), "legacy.pth", 64)
        self.assertEqual(list(self._row()), list(analysis.LEGACY_RESULT_FIELDS))
        self.assertNotIn("damage_schema", self._row())
        self.assertEqual(self._row()["internal_loss_px"], "100")
        self.assertEqual(self._row()["marginal_loss_px"], "0")
        self.assertEqual(self._row()["internal_loss_cm2"], "")
        with Image.open(self.out / "12_leaf_1_internal_loss.png") as mask:
            internal = np.asarray(mask)
        with Image.open(self.out / "12_leaf_1_marginal_loss.png") as mask:
            marginal = np.asarray(mask)
        self.assertEqual(int((internal > 0).sum()), 100)
        self.assertEqual(int(marginal.sum()), 0)
        self.assertTrue(set(np.unique(internal)).issubset({0, 255}))
        row = build_measurement_rows(self.out, include_cm2=False)[0]
        self.assertEqual(row["internal_loss_px"], 100)
        self.assertEqual(row["internal_loss_pct"], round(100 * 100 / row["leaf_area_px"], 3))
        self.assertEqual(row["marginal_loss_px"], 0)
        self.assertEqual(row["undamaged_px"], row["leaf_area_px"] - row["damage_px"])
        self.assertNotIn("damage_schema", row)
        self.assertFalse(list(self.out.glob("*_damage_classes_v2.png")))


class DamageTrainingTests(unittest.TestCase):
    def _split(self, root: Path, name: str) -> Path:
        image_path = root / f"{name}.png"
        mask_path = root / f"{name}_labels.png"
        manifest_path = root / f"{name}.csv"
        Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8)).save(image_path)
        classes = np.tile(np.arange(8, dtype=np.uint8).repeat(8), (64, 1))
        classes[classes == 7] = IGNORE_ID
        Image.fromarray(classes).save(mask_path)
        manifest_path.write_text(f"image,mask\n{image_path.name},{mask_path.name}\n", encoding="utf-8")
        return manifest_path

    def test_training_inputs_and_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_manifest = self._split(root, "training")
            val_manifest = self._split(root, "validation")
            args = argparse.Namespace(
                train_manifest=train_manifest, val_manifest=val_manifest, output=root / "trained-test.pth",
                check_only=True, size=64, batch_size=1, seed=0, imagenet=False, lr=1e-4, epochs=1,
            )
            train_damage.train(args)
            self.assertFalse(args.output.exists())
            args.check_only = False
            small_model = torch.nn.Conv2d(3, len(LABELS), 1)
            with (
                patch.object(model, "build_model", return_value=small_model),
                patch.object(torch.cuda, "is_available", return_value=False),
            ):
                train_damage.train(args)
            checkpoint = torch.load(args.output, weights_only=True, map_location="cpu")
            self.assertEqual(validate_checkpoint(checkpoint), 64)
            self.assertEqual(len(checkpoint["validation_iou"]), len(LABELS))
            args.val_manifest = train_manifest
            with self.assertRaisesRegex(ValueError, "share files"):
                train_damage.train(args)

    def test_invalid_annotation_ids_are_rejected_before_resizing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._split(root, "annotated")
            (image_path, mask_path), = train_damage.read_manifest(manifest)
            invalid = np.zeros((64, 64), dtype=np.uint8)
            invalid[0, 0] = 42
            Image.fromarray(invalid).save(mask_path)
            with self.assertRaisesRegex(ValueError, "invalid mask IDs"):
                train_damage.read_example(image_path, mask_path, 64)


if __name__ == "__main__":
    unittest.main()
