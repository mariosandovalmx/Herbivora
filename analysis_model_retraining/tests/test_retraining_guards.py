import unittest
from pathlib import Path

import numpy as np

from analysis_retrain.annotations import rasterize_annotation
from analysis_retrain.curation import load_flavia_exclusions
from analysis_retrain.gates import assert_training_authorized
from analysis_retrain.lineage_adapter import class_spatial_metrics
from analysis_retrain.data import MaskDataset, augment_train_pair, resize_pair
from analysis_retrain.errors import PipelineStop
from analysis_retrain.metadata import validate_metadata_rows
from analysis_retrain.metrics import damage_percent, is_better_checkpoint, per_image_scores
from analysis_retrain.splits import assign_group_splits, check_flavia_count, leakage_problems
from analysis_retrain.synthetic import generate_variant


class MetricTests(unittest.TestCase):
    def test_absent_class_is_not_perfect(self):
        truth = np.zeros((4, 4), dtype=np.uint8)
        prediction = np.zeros((4, 4), dtype=np.uint8)
        scores, _confusion = per_image_scores(truth, prediction)
        self.assertTrue(np.isnan(scores[1]["iou"]))

    def test_false_positive_is_zero(self):
        truth = np.zeros((4, 4), dtype=np.uint8)
        prediction = np.zeros((4, 4), dtype=np.uint8)
        prediction[0, 0] = 1
        scores, _confusion = per_image_scores(truth, prediction)
        self.assertEqual(scores[1]["iou"], 0.0)

    def test_damage_percent_excludes_frass_from_numerator(self):
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[:, :] = 5
        mask[0, 0] = 1
        mask[0, 1] = 4
        self.assertAlmostEqual(damage_percent(mask), 100.0 * 1 / 16)

    def test_checkpoint_tie_uses_damage_iou(self):
        first = {"selection_score": 0.5, "damage_iou": 0.40}
        second = {"selection_score": 0.5, "damage_iou": 0.45}
        self.assertTrue(is_better_checkpoint(second, first))
        better_mean = {"selection_score": 0.6, "damage_iou": 0.30}
        self.assertTrue(is_better_checkpoint(better_mean, second))


class SplitTests(unittest.TestCase):
    def test_groups_and_frass_stay_independent(self):
        groups = []
        for index in range(9):
            groups.append({"group_id": f"g{index}", "n_images": 2, "has_frass": index < 3})
        assignment = assign_group_splits(groups, seed=7)
        self.assertEqual(set(assignment), {group["group_id"] for group in groups})
        by_split = {}
        for group in groups:
            by_split.setdefault(assignment[group["group_id"]], []).append(group)
        for split_groups in by_split.values():
            self.assertTrue(any(group["has_frass"] for group in split_groups))
        self.assertEqual(len(by_split), 3)

    def test_too_few_frass_groups_stop(self):
        groups = [{"group_id": "a", "n_images": 1, "has_frass": True}]
        with self.assertRaises(PipelineStop):
            assign_group_splits(groups, seed=1)

    def test_historical_flavia_exclusions_are_explicit(self):
        exclusions = load_flavia_exclusions()
        tissue = [stem for stem, reason in exclusions.items() if reason.startswith("tissue_lt_8pct")]
        self.assertEqual(len(tissue), 84)
        self.assertEqual(len(exclusions), 86)
        self.assertIn("2284", exclusions)
        self.assertIn("2543", exclusions)

    def test_unexpected_flavia_count_stops(self):
        with self.assertRaises(PipelineStop):
            check_flavia_count(1907, 1823, False, "")

    def test_leaf_cannot_cross_splits(self):
        records = [
            {"record_id": "a", "split": "train", "leaf_id": "L", "group_id": "L", "parent_leaf_id": "L", "sha256": "1"},
            {"record_id": "b", "split": "test", "leaf_id": "L", "group_id": "L", "parent_leaf_id": "L", "sha256": "2"},
        ]
        kinds = {item["type"] for item in leakage_problems(records, 4, [])}
        self.assertIn("leaf_in_multiple_splits", kinds)

    def test_same_parent_variants_are_not_leakage(self):
        records = [
            {"record_id": "a", "split": "train", "leaf_id": "L", "group_id": "L", "parent_leaf_id": "L", "sha256": "1"},
            {"record_id": "b", "split": "train", "leaf_id": "L", "group_id": "L", "parent_leaf_id": "L", "sha256": "2"},
        ]
        self.assertEqual(leakage_problems(records, 4, []), [])


class MetadataTests(unittest.TestCase):
    def test_one_plant_cannot_enter_two_groups(self):
        rows = []
        for group in ("g1", "g2"):
            rows.append(
                {
                    "image_id": group,
                    "source_dataset": "real",
                    "leaf_id": group,
                    "species": "Zea mays",
                    "plant_id": "same-plant",
                    "session_id": group,
                    "group_id": group,
                    "image_path": __file__,
                    "annotation_path": __file__,
                    "use_authorized": "yes",
                    "split_role": "trainable",
                    "notes": "",
                }
            )
        with self.assertRaises(PipelineStop):
            validate_metadata_rows(rows)


class AnnotationTests(unittest.TestCase):
    def test_frass_overwrites_damage(self):
        annotation = {
            "imageHeight": 6,
            "imageWidth": 6,
            "shapes": [
                {"label": "undamaged", "shape_type": "polygon", "points": [[0, 0], [5, 0], [5, 5], [0, 5]]},
                {"label": "damaged", "shape_type": "polygon", "points": [[1, 1], [4, 1], [4, 4], [1, 4]]},
                {"label": "frass", "shape_type": "polygon", "points": [[2, 2], [4, 2], [4, 4], [2, 4]]},
            ],
        }
        aliases = {
            "undamaged": "undamaged_leaf",
            "lamina_damage": "lamina_damage",
            "frass": "frass_or_dirt",
        }
        annotation["shapes"][1]["label"] = "lamina_damage"
        mask, _overwritten = rasterize_annotation(
            annotation, 6, 6, aliases, ["undamaged_leaf", "lamina_damage", "frass_or_dirt"]
        )
        self.assertEqual(int(mask[3, 3]), 4)
        self.assertEqual(int(mask[1, 2]), 2)
        self.assertEqual(int(mask[0, 2]), 5)

    def test_generic_damage_is_not_a_six_class_label(self):
        annotation = {
            "imageHeight": 4,
            "imageWidth": 4,
            "shapes": [
                {"label": "undamaged", "shape_type": "polygon", "points": [[0, 0], [3, 0], [3, 3], [0, 3]]},
                {"label": "damaged", "shape_type": "polygon", "points": [[1, 1], [2, 1], [2, 2], [1, 2]]},
            ],
        }
        aliases = {"undamaged": "undamaged_leaf"}
        with self.assertRaises(PipelineStop):
            rasterize_annotation(annotation, 4, 4, aliases, ["undamaged_leaf"])

    def test_resize_does_not_interpolate_labels(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        mask = np.full((4, 4), 3, dtype=np.uint8)
        mask[:, :2] = 0
        _resized, resized_mask = resize_pair(image, mask, 4)
        self.assertTrue(set(np.unique(resized_mask)).issubset({0, 3}))


class SyntheticTests(unittest.TestCase):
    def test_variant_contains_damage_and_synthetic_frass(self):
        image = np.full((128, 128, 3), 255, dtype=np.uint8)
        image[16:112, 16:112] = (30, 140, 40)
        settings = {
            "white_threshold": 245,
            "corner_px": 8,
            "erosion_fraction": 0.02,
            "radius_fraction_min": 0.03,
            "radius_fraction_max": 0.07,
            "polygons_min": 1,
            "polygons_max": 2,
            "circles_min": 1,
            "circles_max": 2,
            "bites_min": 1,
            "bites_max": 2,
            "frass_min": 2,
            "frass_max": 4,
            "frass_rgb": [80, 55, 35],
        }
        variant, mask, info = generate_variant(image, np.random.default_rng(5), settings)
        self.assertEqual(variant.shape, image.shape)
        self.assertGreater(int(((mask == 1) | (mask == 2)).sum()), 0)
        self.assertGreater(int((mask == 3).sum()), 0)
        self.assertGreater(int((mask == 4).sum()), 0)
        self.assertEqual(info["frass_origin"], "synthetic")
        self.assertEqual(info["necrosis_origin"], "synthetic")
        self.assertTrue(np.array_equal(variant[mask == 4][0], np.array([80, 55, 35], dtype=np.uint8)))


class GuardTests(unittest.TestCase):
    def test_validation_cannot_be_augmented(self):
        with self.assertRaises(PipelineStop):
            MaskDataset([], 32, "val", 1, augment=True)

    def test_augmentation_keeps_shapes(self):
        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        mask = np.arange(16, dtype=np.uint8).reshape(4, 4)
        augmented_image, augmented_mask = augment_train_pair(image, mask, np.random.default_rng(1))
        self.assertEqual(augmented_image.shape, image.shape)
        self.assertEqual(augmented_mask.shape, mask.shape)

    def test_evaluation_does_not_save_weights(self):
        source = Path(__file__).parents[1] / "analysis_retrain" / "evaluation.py"
        self.assertNotIn("torch.save", source.read_text(encoding="utf-8"))

    def test_training_checks_the_closed_test(self):
        source = Path(__file__).parents[1] / "analysis_retrain" / "training.py"
        text = source.read_text(encoding="utf-8")
        self.assertIn("assert_test_closed", text)
        self.assertIn("assert_training_records", text)
        self.assertIn("assert_training_authorized", text)

    def test_source_pass_does_not_authorize_training(self):
        root = Path(__file__).parent / "_tmp_gate"
        locks = root / "locks"
        locks.mkdir(parents=True, exist_ok=True)
        (locks / "leakage_audit.json").write_text('{"status": "SOURCE_PASS"}', encoding="utf-8")
        (locks / "annotation_gate.json").write_text(
            '{"status": "BLOCKED", "missing_classes": ["necrotic_damage"]}',
            encoding="utf-8",
        )
        with self.assertRaises(PipelineStop):
            assert_training_authorized(root)

    def test_spatial_metric_is_reused(self):
        truth = np.zeros((6, 6), dtype=np.uint8)
        prediction = np.zeros((6, 6), dtype=np.uint8)
        truth[1:4, 1:4] = 2
        prediction[1:4, 1:4] = 2
        scores = class_spatial_metrics(truth, prediction, 2, tolerance=2)
        self.assertEqual(scores["iou"], 1.0)


if __name__ == "__main__":
    unittest.main()
