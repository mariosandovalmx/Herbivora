"""Stage and validate one segmentation before replacing its project files."""
import csv
from filecmp import cmp
import json
from pathlib import Path
import shutil
from tempfile import mkdtemp

from PIL import Image

from gui.batch_journal import file_stamp
from gui.paths import (
    analyzed_dir, canonical_leaf_id, leaf_roi_preview_dir, list_images,
    mask_path_for_white_bg, segmentation_dir, work_white_bg_copy,
)


class PhotoReplacement:
    def __init__(self, source: Path, output: Path, old_crop: Path, input_root: Path):
        self.source, self.output = source.resolve(), output.resolve()
        self.old_crop = old_crop.resolve()
        self.input_root = input_root.resolve()
        self._recovery_required = False
        if not self.old_crop.is_relative_to(segmentation_dir(self.output)):
            raise ValueError("The selected result is outside the project segmentation folder.")
        self.crop = self.old_crop.with_suffix(".png")
        self.leaf_id = canonical_leaf_id(self.old_crop.stem)
        self._source_stamp = file_stamp(self.source)
        self._crop_stamp = file_stamp(self.old_crop)
        self._mask_stamp = file_stamp(mask_path_for_white_bg(self.old_crop, self.output))
        work = self.output / ".herbivora"
        if work.resolve().parent != self.output:
            raise ValueError("The temporary folder must be inside the project results folder.")
        work.mkdir(parents=True, exist_ok=True)
        self.folder = Path(mkdtemp(prefix="single-photo-", dir=work)).resolve()
        self.input = self.folder / "input"
        self.staged_output = self.folder / "result"
        self.staged_source = self.input / f"{self.leaf_id}{self.source.suffix}"
        self.input.mkdir()
        try:
            shutil.copy2(self.source, self.staged_source)
        except OSError:
            self.close()
            raise

    def close(self):
        # Only remove the private folder created in __init__.
        if (not self._recovery_required and self.folder.resolve().parent == self.output / ".herbivora"
                and self.folder.name.startswith("single-photo-") and self.folder.is_dir()):
            shutil.rmtree(self.folder)

    def publish(self, method):
        stage = segmentation_dir(self.staged_output)
        images = list_images(stage / "white_bg")
        mask = stage / "masks" / f"{self.leaf_id}_mask.png"
        if len(images) != 1 or not mask.is_file():
            if method == "intact" and not images and not mask.exists():
                raise ValueError("Otsu + LAB did not produce a usable leaf mask. The previous segmentation was kept.")
            raise ValueError("The selected method did not produce a leaf image and mask.")
        with Image.open(images[0]) as image, Image.open(mask) as leaf_mask:
            image.load()
            if image.size != leaf_mask.size:
                raise ValueError("The new mask does not match the segmented image dimensions.")
            values = {value for _, value in leaf_mask.convert("L").getcolors()}
            if not values <= {0, 255}:
                raise ValueError("The new mask is not binary.")
            if 255 not in values:
                raise ValueError("The new mask is empty. The previous segmentation was kept.")

        destination_mask = mask_path_for_white_bg(self.crop, self.output)
        if (file_stamp(self.source), file_stamp(self.old_crop), file_stamp(destination_mask)) != (
            self._source_stamp, self._crop_stamp, self._mask_stamp,
        ):
            raise ValueError("The original or its current segmentation changed while processing.")

        project_seg = self.crop.parent.parent
        meta = stage / "metadata" / f"{self.leaf_id}.json"
        if meta.is_file():
            metadata = json.loads(meta.read_text(encoding="utf-8"))
        elif method == "interactive_mobilesam":
            metadata = {"scale_factor": 1.0, "scale_source": "original_photo"}
        else:
            raise ValueError("The selected method did not produce segmentation metadata.")
        metadata.update(image_id=self.leaf_id, source_image_name=self.source.name,
                        output_path=str(self.crop), segmentation_method=method)
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        changes = {
            self.crop: images[0],
            destination_mask: mask,
            project_seg / "metadata" / meta.name: meta,
        }
        if self.old_crop != self.crop:
            if self.crop.exists():
                raise ValueError("Another result already uses the new PNG filename.")
            changes[self.old_crop] = None
        self._include_classified_aliases(changes, images[0], mask, destination_mask)
        for folder, name in (
            ("masks", f"{self.leaf_id}_visible.png"),
            ("visible_masks", f"{self.leaf_id}_mask.png"),
            ("circles", f"{self.leaf_id}_circle.png"),
            ("debug", f"{self.leaf_id}_dbg.png"),
            ("source_isolation", f"{self.leaf_id}.png"),
        ):
            incoming = stage / folder / name
            changes[project_seg / folder / name] = incoming if incoming.is_file() else None

        self._invalidate_derivatives(changes)
        self._install(changes)
        return self.crop

    def _include_classified_aliases(self, changes, image, mask, destination_mask):
        from segmentation.leafsnap_review import Photo

        rel = self.source.relative_to(self.input_root)
        if len(rel.parts) != 3 or rel.parts[0] not in ("lab", "field"):
            return
        photo = Photo(rel.as_posix(), rel.parts[0], rel.parts[1], "", "")
        classified = segmentation_dir(self.output) / "by_category"
        for name, old_path, staged in zip(photo.destinations(), (self.old_crop, destination_mask), (image, mask)):
            alias = classified / name
            if alias.is_file() and old_path.is_file() and (
                alias.samefile(old_path) or cmp(alias, old_path, shallow=False)
            ):
                copy = self.folder / f"classified-{staged.name}"
                shutil.copy2(staged, copy)
                changes[alias] = copy

    def _invalidate_derivatives(self, changes):
        preview, analyzed = leaf_roi_preview_dir(self.output), analyzed_dir(self.output)
        names = {self.old_crop.stem, self.crop.stem}
        for stem in names:
            changes[work_white_bg_copy(self.output, f"{stem}.png")] = None
            for folder, suffix in (
                ("masks", "_leaf_mask.png"), ("overlays", "_leaf_overlay.jpg"),
                ("metadata", ".json"), ("natural_openings", "_exclude.png"),
            ):
                changes[preview / folder / f"{stem}{suffix}"] = None
            for suffix in (
                "_analyzed.jpg", "_damage_mask.png", "_leaf_roi.png", "_meta.json",
                "_marginal_loss.png", "_internal_loss.png", "_damage_classes_v2.png", "_damage_classes_v6.png",
            ):
                changes[analyzed / f"{stem}{suffix}"] = None

        results = analyzed / "results.csv"
        if results.is_file():
            with results.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                rows = list(reader)
            kept = [row for row in rows if Path(row.get("image_name") or "").stem not in names]
            if len(kept) != len(rows):
                updated = self.folder / "results.csv"
                with updated.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(kept)
                changes[results] = updated

    def _install(self, changes):
        """Roll back every touched project file if publication fails."""
        backups, installed = {}, []
        for index, (target, incoming) in enumerate(changes.items()):
            if not target.resolve().is_relative_to(self.output) or target.resolve() == self.source:
                raise ValueError(f"Unsafe replacement path: {target}")
            if target.is_file():
                backup = self.folder / f"backup-{index}"
                shutil.copy2(target, backup)
                backups[target] = backup
        try:
            for target, incoming in changes.items():
                if incoming is None:
                    target.unlink(missing_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    incoming.replace(target)
                installed.append(target)
        except OSError:
            failed_restores = {}
            for target in reversed(installed):
                try:
                    if target in backups:
                        backups[target].replace(target)
                    else:
                        target.unlink(missing_ok=True)
                except OSError:
                    failed_restores[str(target)] = str(backups[target]) if target in backups else None
            if failed_restores:
                self._recovery_required = True
                (self.folder / "recovery.json").write_text(json.dumps(failed_restores, indent=2), encoding="utf-8")
                raise OSError(f"Could not restore all previous files. Recovery copies are in {self.folder}")
            raise
