import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from PIL import Image

from validation.__main__ import main
from validation.acceptance import holdout_size_for_zero_failures, isolation_acceptance
from validation.benchmark import evaluate
from validation.manifest import BenchError, audit_lineage, load_manifest, sha256_file
from validation.spatial import generate_fixture, optimal_pairs, read_binary_mask, spatial_metrics, write_mask


class BenchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.shape = (12, 12)
        self.a = np.zeros(self.shape, bool)
        self.a[1:5, 1:5] = True
        self.b = np.zeros_like(self.a)
        self.b[6:10, 6:10] = True
        self.empty = np.zeros_like(self.a)
        self.mask("a.png", self.a)
        self.mask("b.png", self.b)
        self.mask("empty.png", self.empty)
        self.capture_id = 0

    def mask(self, name, data):
        write_mask(self.root / name, data)
        return name

    def image(self, name, pixel=None):
        self.capture_id += 1
        # These are test patterns, not specimen images.
        Image.new("RGB", self.shape[::-1], (self.capture_id if pixel is None else pixel, 20, 200)).save(
            self.root / name
        )
        return {"path": name, "sha256": sha256_file(self.root / name)}

    def sample(self, name, split="test", kind="real", masks=("a.png",)):
        image = self.image(f"{name}_input.png")
        dataset = f"collection_{name}"
        leaves = [{
            "original_leaf_id": f"{name}-leaf-{index}",
            "plant_id": f"{name}-plant",
            "source_dataset_id": dataset,
            "original": image.copy(),
            "morphology": "compound",
            "intensity_pct": 30,
            "reference": {"isolation": path, "reconstruction": path},
        } for index, path in enumerate(masks)]
        return {
            "id": name, "dataset_id": dataset, "split": split, "kind": kind, "background": "field",
            "image": image, "leaves": leaves,
            "predictions": [
                {"id": f"p{index}", "isolation": path, "reconstruction": path}
                for index, path in enumerate(masks)
            ],
        }

    def doc(self, *samples, **extra):
        return {"schema_version": 1, "run_id": "test-run", "samples": list(samples), **extra}

    def save_manifest(self, data):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def score(self, *samples, **extra):
        document = load_manifest(self.save_manifest(self.doc(*samples, **extra)))
        return evaluate(document, self.root)

    def test_exact_metrics_and_boundary_shift(self):
        one = np.zeros_like(self.a)
        one[4, 4] = True
        moved = np.zeros_like(self.a)
        moved[4, 5] = True
        strict = spatial_metrics(one, moved, 0)
        self.assertEqual(strict["iou"], 0)
        self.assertEqual(strict["dice"], 0)
        self.assertEqual(strict["area_error_px"], 0)
        self.assertEqual(strict["false_negative_px"], 1)
        self.assertEqual(strict["false_positive_px"], 1)
        self.assertEqual(strict["boundary_f1"], 0)
        self.assertEqual(strict["hd95_px"], 1)
        self.assertEqual(spatial_metrics(one, moved, 1)["boundary_f1"], 1)
        self.assertEqual(spatial_metrics(self.empty, self.empty, 0)["iou"], 1)
        self.assertIsNone(spatial_metrics(one, self.empty, 0)["hd95_px"])

    def test_thresholded_assignment_prefers_two_valid_pairs(self):
        pairs = optimal_pairs([[0.99, 0.51], [0.50, 0.49]], 0.5)
        self.assertEqual(pairs, [(0, 1), (1, 0)])
        self.assertEqual(optimal_pairs([[0.01, 0.02]], 0.5), [])

    def test_grouped_holdout_blocks_related_derivatives(self):
        train = self.sample("train", "train")
        heldout = copy.deepcopy(train)
        heldout.update(id="derivative", split="test", image=self.image("different_input.png"), kind="synthetic")
        document = self.doc(train, heldout)
        audit, _ = audit_lineage(document, self.root)
        self.assertEqual(audit["status"], "failed")
        self.assertEqual({row["axis"] for row in audit["overlaps"]}, {
            "dataset", "plant", "original_leaf", "image_byte_sha256", "image_rgb_sha256",
        })
        blocked = evaluate(document, self.root)
        self.assertEqual(blocked["status"], "lineage_failed")
        self.assertNotIn("stage_results", blocked)

    def test_cross_collection_duplicates_and_declared_hash_validation(self):
        train = self.sample("train", "train")
        heldout = self.sample("heldout")
        with Image.open(self.root / train["image"]["path"]) as image:
            image.save(self.root / "reencoded.bmp")
        heldout["image"] = {
            "path": "reencoded.bmp", "sha256": sha256_file(self.root / "reencoded.bmp"),
        }
        document = self.doc(train, heldout)
        audit, _ = audit_lineage(document, self.root)
        self.assertEqual({row["axis"] for row in audit["overlaps"]}, {"image_rgb_sha256"})
        heldout["image"]["sha256"] = "0" * 64
        audit, _ = audit_lineage(document, self.root)
        self.assertEqual([row["code"] for row in audit["errors"]], ["sha256_mismatch"])

    def test_same_split_repeats_are_allowed_but_inconsistent_provenance_is_not(self):
        first = self.sample("a")
        repeat = copy.deepcopy(first)
        repeat.update(id="repeat", image=self.image("repeat.png"))
        audit, _ = audit_lineage(self.doc(first, repeat), self.root)
        self.assertEqual(audit["status"], "passed")
        repeat["leaves"][0]["plant_id"] = "inconsistent"
        audit, _ = audit_lineage(self.doc(first, repeat), self.root)
        self.assertEqual(audit["errors"][0]["code"], "conflicting_original_leaf_provenance")

    def test_original_dataset_overlap_can_occur_with_distinct_sample_sources(self):
        train = self.sample("train", "train")
        test = self.sample("test")
        test["leaves"][0]["source_dataset_id"] = train["dataset_id"]
        audit, _ = audit_lineage(self.doc(train, test), self.root)
        self.assertEqual(len(audit["overlaps"]), 1)
        self.assertEqual(audit["overlaps"][0]["axis"], "dataset")

    def test_multi_leaf_detection_reports_unmatched_and_invalid_candidates(self):
        sample = self.sample("multi", masks=("a.png", "b.png"))
        sample["predictions"][1]["isolation"] = "empty.png"
        sample["predictions"].append({"id": "duplicate", "isolation": "a.png", "reconstruction": "a.png"})
        result = self.score(sample)
        scene = result["instance_results"][0]
        self.assertEqual((scene["true_positives"], scene["false_positives"], scene["false_negatives"]), (1, 2, 1))
        self.assertEqual((scene["count_error"], scene["valid_count_error"]), (1, 0))
        self.assertEqual(scene["invalid_isolation_outputs"][0]["status"], "empty_prediction")
        self.assertEqual(scene["unmatched_reference_ids"], ["multi-leaf-1"])
        self.assertEqual(len(scene["unmatched_prediction_ids"]), 2)
        self.assertTrue(any(row["scope"] == "multi_leaf" for row in result["instance_summary"]))
        missing = [row for row in result["stage_results"] if row["original_leaf_id"] == "multi-leaf-1"]
        self.assertTrue(all(row["status"] == "unmatched_instance" and row["iou"] == 0 for row in missing))

    def test_stage_failures_are_distinguished_from_unannotated_and_valid_negative(self):
        partial = self.sample("partial")
        ref = partial["leaves"][0]["reference"]
        ref["damage"] = {"frass": "empty.png", "internal_loss": "empty.png"}
        pred = partial["predictions"][0]
        self.mask("wrong-size.png", np.zeros((2, 3), bool))
        pred.update(damage={"frass": "empty.png", "internal_loss": "wrong-size.png"})
        pred["failures"] = {"reconstruction": "refiner timed out"}
        other = self.sample("other")
        del other["leaves"][0]["reference"]["reconstruction"]
        result = self.score(partial, other)
        rows = {(row["sample_id"], row["stage"], row.get("class")): row for row in result["stage_results"]}
        self.assertEqual(rows["partial", "damage", "frass"]["iou"], 1)
        failure = rows["partial", "damage", "internal_loss"]
        self.assertEqual((failure["status"], failure["iou"]), ("invalid_prediction", 0))
        self.assertNotIn("area_error_px", failure)
        self.assertEqual(rows["partial", "reconstruction", None]["status"], "reported_failure")
        self.assertEqual(rows["other", "damage", "frass"]["status"], "not_annotated")
        self.assertNotIn("iou", rows["other", "reconstruction", None])

    def test_damage_fraction_uses_both_rois_class_union_and_ignore(self):
        sample = self.sample("loss")
        refs = sample["leaves"][0]["reference"]
        two = self.empty.copy()
        two[1, 1:3] = True
        one = self.empty.copy()
        one[1, 1] = True
        ignore = self.empty.copy()
        ignore[1, 3] = True
        pred_roi = self.a.copy()
        pred_roi[4, 4] = False
        spurious = one | ignore
        refs.update(
            damage={"internal_loss": self.mask("two.png", two), "marginal_loss": self.mask("one.png", one)},
            damage_ignore=self.mask("ignore.png", ignore),
        )
        sample["predictions"][0].update(
            reconstruction=self.mask("predroi.png", pred_roi),
            damage={"internal_loss": self.mask("spurious.png", spurious), "marginal_loss": "one.png"},
        )
        result = self.score(sample, damage_fraction_classes=["internal_loss", "marginal_loss"])
        fraction = next(row for row in result["stage_results"] if row["stage"] == "damage_fraction")
        self.assertAlmostEqual(fraction["reference_pct"], 100 * 2 / 15)
        self.assertAlmostEqual(fraction["predicted_pct"], 100 / 14)
        self.assertAlmostEqual(fraction["error_pp"], 100 / 14 - 100 * 2 / 15)
        internal = next(row for row in result["stage_results"] if row.get("class") == "internal_loss")
        self.assertEqual(internal["iou"], 0.5)
        self.assertEqual(internal["false_positive_px"], 0)
        self.assertAlmostEqual(internal["area_error_pp_of_reference_roi"], -100 / 15)

    def test_real_and_synthetic_strata_do_not_pool_diffuse_failures(self):
        real = self.sample("real")
        real["damage_origin"] = "natural"
        synth = self.sample("synthetic", kind="synthetic")
        synth["prediction_failure"] = "no foreground"
        del synth["predictions"]
        result = self.score(real, synth)
        self.assertFalse(result["independence_certified"])
        summary = {
            row["kind"]: row for row in result["stage_summary"]
            if row["stage"] == "isolation" and row["stratum"] == "all"
        }
        self.assertEqual(summary["real"]["mean_iou"], 1)
        self.assertEqual(summary["synthetic"]["mean_iou"], 0)
        self.assertEqual(summary["synthetic"]["statuses"], {"upstream_failure": 1})
        self.assertEqual(summary["real"]["n_annotated_plants"], 1)
        self.assertTrue(any(row["value"] == "30_to_50" for row in result["stage_summary"]))
        self.assertTrue(any(row["value"] == "natural" for row in result["stage_summary"]))

    def test_reference_errors_are_not_counted_as_model_failures(self):
        sample = self.sample("bad")
        sample["leaves"][0]["reference"]["reconstruction"] = "b.png"
        with self.assertRaisesRegex(BenchError, "excludes visible tissue"):
            self.score(sample)

    def test_schema_rejects_bad_split_paths_and_ambiguous_json(self):
        schema_path = Path(__file__).resolve().parents[1] / "manifest.schema.json"
        Draft202012Validator.check_schema(json.loads(schema_path.read_text(encoding="utf-8")))
        sample = self.sample("scene")
        sample["split"] = "holdout"
        with self.assertRaisesRegex(BenchError, "split"):
            load_manifest(self.save_manifest(self.doc(sample)))
        sample["split"] = "test"
        sample["image"]["path"] = "../outside.png"
        report, _ = audit_lineage(self.doc(sample), self.root)
        self.assertIn("escapes", report["errors"][0]["detail"])
        path = self.root / "invalid.json"
        path.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
        with self.assertRaisesRegex(BenchError, "duplicate JSON key"):
            load_manifest(path)

    def test_fixture_is_deterministic_nested_and_rounded(self):
        one = generate_fixture(self.root / "a.png", self.root / "one", 7)
        two = generate_fixture(self.root / "a.png", self.root / "two", 7)
        self.assertEqual(one, two)
        self.assertEqual(one["kind"], "synthetic")
        self.assertEqual([case["lost_pixels"] for case in one["cases"]], [5, 8, 11])
        previous = self.empty
        for case in one["cases"]:
            removed = read_binary_mask(self.root / "one" / case["removed"])
            visible = read_binary_mask(self.root / "one" / case["visible"])
            self.assertTrue(np.array_equal(removed, read_binary_mask(self.root / "two" / case["removed"])))
            self.assertTrue(np.array_equal(visible | removed, self.a))
            self.assertFalse((visible & removed).any())
            self.assertFalse((previous & ~removed).any())
            self.assertEqual(removed.sum(), case["lost_pixels"])
            previous = removed

    def test_strict_gate_rejects_foreign_objects_and_a_small_holdout_cannot_claim_the_target(self):
        foreign = self.a.copy()
        foreign[10, 10] = True
        decision = isolation_acceptance(self.a, foreign)
        self.assertFalse(decision["strict_pass"])
        self.assertTrue(decision["foreign_object"])
        self.assertTrue(isolation_acceptance(self.a, self.a)["strict_pass"])
        self.assertGreaterEqual(holdout_size_for_zero_failures(), 2995)
        self.assertLessEqual(holdout_size_for_zero_failures(), 3000)

        sample = self.sample("strict")
        sample["background"] = "controlled_yellow"
        sample["illumination"] = "shadow"
        sample["green_tone"] = "dark_green"
        result = self.score(sample)
        isolation = next(row for row in result["stage_results"] if row["stage"] == "isolation")
        self.assertTrue(isolation["strict_pass"])
        self.assertEqual(isolation["leaf_recall"], 1)
        self.assertEqual(isolation["background_precision"], 1)
        self.assertFalse(result["acceptance"]["target_met"])
        self.assertIn(str(holdout_size_for_zero_failures()), result["acceptance"]["claim_blocked_reason"])
        summary = next(
            row for row in result["stage_summary"]
            if row["stage"] == "isolation" and row["stratum"] == "green_tone" and row["value"] == "dark_green"
        )
        self.assertEqual(summary["strict_pass_rate"], 1)
        self.assertEqual(summary["n_foreign_object"], 0)
        self.assertTrue(any(
            row["stratum"] == "illumination" and row["value"] == "shadow"
            for row in result["instance_summary"]
        ))

    def test_cli_writes_manifest_digest_and_returns_nonzero_on_leakage(self):
        train = self.sample("train", "train")
        test = self.sample("test")
        manifest_path = self.save_manifest(self.doc(train, test))
        out = self.root / "report.json"
        self.assertEqual(main(["evaluate", str(manifest_path), "--output", str(out)]), 0)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "scored")
        self.assertEqual(report["manifest_sha256"], sha256_file(manifest_path))
        test["dataset_id"] = train["dataset_id"]
        self.save_manifest(self.doc(train, test))
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            rc = main(["audit", str(manifest_path)])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(stream.getvalue())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
