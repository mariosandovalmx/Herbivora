import csv
import tempfile
import unittest
from pathlib import Path

from contour.training.lineage import load_partition


class LineageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = []
        for i, split in enumerate(("train", "tune", "test")):
            damaged, intact = f"d{i}.png", f"c{i}.png"
            for name in (damaged, intact):
                (self.root / name).write_bytes(name.encode())
            self.rows.append(dict(split=split, dataset_id="external" if i == 2 else "development",
                                  plant_id=f"p{i}", original_leaf_id=f"l{i}", original_sha256=str(i) * 64,
                                  damaged_mask=damaged, intact_mask=intact))

    def manifest(self):
        path = self.root / "partition.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        return path

    def test_external_rows_audited_but_not_returned_to_training(self):
        partition = load_partition(self.manifest())
        self.assertEqual(len(partition.train), 1)
        self.assertEqual(partition.tuning_leaf_ids, ["l1"])
        self.assertEqual(partition.audit["pairs_by_split"]["test"], 1)

    def test_catches_reused_leaf_and_exact_duplicate_mask(self):
        self.rows[1]["original_leaf_id"] = "l0"
        with self.assertRaisesRegex(ValueError, "leaf l0"):
            load_partition(self.manifest())
        self.rows[1]["original_leaf_id"] = "l1"
        (self.root / "d1.png").write_bytes((self.root / "d0.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "mask .* appears"):
            load_partition(self.manifest())

    def test_rejects_external_dataset_overlap(self):
        self.rows[2]["dataset_id"] = "development"
        with self.assertRaisesRegex(ValueError, "external test dataset overlaps"):
            load_partition(self.manifest())


if __name__ == "__main__":
    unittest.main()
