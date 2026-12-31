"""Persistent review and confirmed publication for the LeafSnap Herbivora dataset."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

METHOD = "Interactive MobileSAM"
STATE_LABELS = {"pendiente": "Pending", "aceptada": "Accepted", "omitida": "Skipped",
                "incorporada": "Added", "existing": "Already segmented"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rgb_digest(rgb):
    hashed = hashlib.sha256(f"{rgb.shape}:".encode())
    hashed.update(np.ascontiguousarray(rgb))
    return hashed.hexdigest()


def png(array):
    with io.BytesIO() as stream:
        Image.fromarray(array).save(stream, format="PNG", compress_level=1)
        return stream.getvalue()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def relative_path(value, root):
    rel = PurePosixPath(value)
    if (rel.is_absolute() or not rel.parts or any(part in {".", ".."} or
            any(c in part for c in '\\:*?"<>|') or part.endswith((" ", ".")) or
            Path(part).is_reserved() for part in rel.parts)):
        raise ValueError(f"Invalid relative path: {value}")
    path = root.joinpath(*rel.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Path is outside the selected folder: {value}")
    return path


@dataclass(frozen=True)
class Photo:
    path: str
    kind: str
    species: str
    sha: str
    rgb_sha: str
    issue: str = ""

    @classmethod
    def from_row(cls, row, root):
        name = row["archivo"]
        parts = PurePosixPath(name).parts
        kind, species = (parts[0], parts[1]) if len(parts) == 3 else ("", "")
        issue = ""
        try:
            relative_path(name, root)
            if kind not in {"lab", "field"} or (kind, species) != (row["tipo"], row["especie"]):
                raise ValueError("This photo's type or species could not be confirmed. Check the path and manifest.")
        except ValueError as exc:
            issue = str(exc)
        return cls(name, kind, species, row["sha256"], row["sha256_rgb"], issue)

    def destinations(self):
        rel = PurePosixPath(self.path)
        return (str(rel.parent / (rel.name + ".png")),
                str(rel.parent / "masks" / (rel.name + "_mask.png")))

    def read(self, root):
        data = relative_path(self.path, root).read_bytes()
        if digest(data) != self.sha:
            raise ValueError("The original file's SHA-256 does not match the inventory.")
        with Image.open(io.BytesIO(data)) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        if self.rgb_sha and rgb_digest(rgb) != self.rgb_sha:
            raise ValueError("The original RGB pixels do not match the inventory.")
        return rgb


def create_exclusive(path, data):
    """Publish a complete file with an exclusive link on the destination volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".leafsnap-", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_text(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8-sig",
                                     newline="", delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            write(handle)
        except BaseException:
            handle.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def project_photo_id(relative_path):
    rel = PurePosixPath(relative_path)
    if len(rel.parts) == 3 and rel.parts[0] in ("lab", "field"):
        prefix = f"{rel.parts[0]}_{rel.parts[1]}_{rel.stem}"[:72]
        return f"{prefix}_{digest(rel.as_posix().encode())[:16]}"
    return rel.stem


class Session:
    def __init__(self, source, pending, inventory, final, reports, duplicates=None, fallback=None,
                 *, project_photos=None, archived_config=None):
        self.source, self.final, self.reports = (p.resolve() for p in (source, final, reports))
        self.fallback = fallback.resolve() if fallback else None
        self.sources = list(dict.fromkeys(p for p in (self.source, self.fallback) if p))
        self.project = project_photos is not None
        self._existing_cache = None
        self.pending = pending.resolve() if pending is not None else None
        self.inventory = inventory.resolve() if inventory is not None else None
        if not any(p.is_dir() for p in self.sources):
            raise ValueError("The original photo folder and fallback catalog are unavailable.")
        if (self.reports.is_relative_to(self.final) or any(
            p.is_relative_to(self.final) or
            (self.final.is_relative_to(p) and not (self.project and self.final == p / "segmentation")) or
            (self.reports.is_relative_to(p) and not (self.project and self.reports.parent == p))
            for p in self.sources
        )):
            raise ValueError("Choose separate source, results, and review folders.")
        self.excluded = set()
        if self.project:
            self.base = []
            self.queue = {photo.path: photo for photo in project_photos}
        else:
            self._load_leafsnap(duplicates)
        self.reports.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS reviews (
                    path TEXT PRIMARY KEY, state TEXT NOT NULL, sha TEXT NOT NULL,
                    points TEXT NOT NULL, candidate INTEGER, score REAL, mask BLOB,
                    reviewed TEXT NOT NULL, published TEXT,
                    image_digest TEXT, mask_digest TEXT
                );
                CREATE TABLE IF NOT EXISTS review_drafts (path TEXT PRIMARY KEY, sha TEXT NOT NULL, draft TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS review_scales (path TEXT PRIMARY KEY, circle_json TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS errors (
                    date TEXT NOT NULL, path TEXT NOT NULL, phase TEXT NOT NULL, message TEXT NOT NULL
                );
            """)
            config = json.dumps([str(p) for p in (self.source, self.pending, self.inventory,
                                                self.final, duplicates.resolve() if duplicates else None,
                                                self.fallback)])
            if self.project:
                config = json.dumps(["project-v1", str(self.source), str(self.final)])
            if archived_config is not None:
                config = archived_config
            db.execute("INSERT OR IGNORE INTO settings VALUES ('config', ?)", (config,))
            if db.execute("SELECT value FROM settings WHERE key='config'").fetchone()[0] != config:
                raise ValueError("This review belongs to a different source or output folder.")

    def _load_leafsnap(self, duplicates):
        self.base = read_csv(self.inventory)
        pending_rows = read_csv(self.pending)
        self.queue = {row["archivo"]: Photo.from_row(row, self.source) for row in pending_rows}
        index = {row["archivo"]: row for row in self.base}
        if len(self.queue) != len(pending_rows) or len(index) != len(self.base):
            raise ValueError("The manifest contains repeated paths.")
        self.excluded = {r["archivo"] for r in self.base if r["estado"] == "duplicado_excluido"}
        if duplicates:
            self.excluded.update(r["archivo"] for r in read_csv(duplicates) if r["excluido"] == "si")
        for name, photo in list(self.queue.items()):
            indexed = index.get(name)
            issue = ""
            if (indexed is None or indexed["estado"] != "pendiente_revision" or
                    (photo.sha, photo.rgb_sha) != (indexed["sha256"], indexed["sha256_rgb"])):
                issue = "The selected row does not match a pending entry in the inventory."
            elif name in self.excluded:
                issue = "Confirmed duplicate in the inventory."
            if issue:
                self.queue[name] = Photo(photo.path, photo.kind, photo.species, photo.sha, photo.rgb_sha, issue)

    def project_id(self, photo):
        return project_photo_id(photo.path)

    def output_names(self, photo):
        if not self.project:
            return photo.destinations()
        stem = self.project_id(photo)
        native = (f"white_bg/{stem}_white_bg.png", f"masks/{stem}_mask.png")
        if photo.kind:
            return (*native, *("by_category/" + name for name in photo.destinations()))
        return native

    def existing_results(self, *, refresh=False):
        """Recognize complete native pairs made by other methods for project inputs."""
        if not self.project:
            return set()
        if self._existing_cache is not None and not refresh:
            return self._existing_cache
        from image_io import is_image_path
        images = self.final / "white_bg"
        masks = self.final / "masks"
        if not images.is_dir() or not masks.is_dir():
            self._existing_cache = set()
            return self._existing_cache
        image_ids = {p.stem.removesuffix("_white_bg").casefold()
                     for p in images.iterdir() if p.is_file() and is_image_path(p)}
        mask_ids = {p.stem.removesuffix("_mask").removesuffix("_white_bg").casefold()
                    for p in masks.glob("*_mask.png") if p.is_file()}
        paired = image_ids & mask_ids
        self._existing_cache = {name for name, photo in self.queue.items()
                                if not photo.issue and self.project_id(photo).casefold() in paired}
        return self._existing_cache

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.reports / "sesion.sqlite3", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def read(self, photo):
        issues = []
        for root in self.sources:
            if not root.is_dir():
                continue
            try:
                return photo.read(root)
            except (OSError, ValueError) as exc:
                issues.append(f"{root}: {exc}")
        raise OSError("No verified original could be opened. " + " | ".join(issues))

    def get_setting(self, key):
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_setting(self, key, value):
        with self.connect() as db:
            if value is None:
                db.execute("DELETE FROM settings WHERE key=?", (key,))
            else:
                db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))

    def draft(self, photo):
        with self.connect() as db:
            row = db.execute("SELECT draft FROM review_drafts WHERE path=? AND sha=?",
                             (photo.path, photo.sha)).fetchone()
        return json.loads(row[0]) if row else None

    def deferred_paths(self):
        with self.connect() as db:
            return {row["path"] for row in db.execute("SELECT path,draft FROM review_drafts")
                    if json.loads(row["draft"]).get("reason")}

    def save_draft(self, photo, draft):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO review_drafts VALUES (?, ?, ?)",
                       (photo.path, photo.sha, json.dumps(draft)))

    def cursor(self, name=None):
        with self.connect() as db:
            if name is not None:
                db.execute("INSERT OR REPLACE INTO settings VALUES ('cursor', ?)", (name,))
            row = db.execute("SELECT value FROM settings WHERE key='cursor'").fetchone()
        return row[0] if row else None

    def review(self, name):
        with self.connect() as db:
            return db.execute("SELECT * FROM reviews WHERE path=?", (name,)).fetchone()

    def states(self):
        with self.connect() as db:
            rows = db.execute("SELECT path,state,image_digest FROM reviews").fetchall()
        states = {name: "existing" for name in self.existing_results()}
        for row in rows:
            if row["path"] not in states or row["image_digest"]:
                states[row["path"]] = row["state"]
        return states

    def counts(self):
        states = self.states()
        return Counter(states.get(name, "pendiente") for name in self.queue)

    def circle(self, path):
        with self.connect() as db:
            row = db.execute("SELECT circle_json FROM review_scales WHERE path=?", (path,)).fetchone()
        return json.loads(row[0]) if row else None

    def has_published_scale(self):
        with self.connect() as db:
            return db.execute("""SELECT 1 FROM review_scales JOIN reviews USING(path)
                                 WHERE state='incorporada' LIMIT 1""").fetchone() is not None

    def decide(self, photo, *, mask=None, points=(), candidate=None, score=None, circle=None):
        accepted = mask is not None
        if accepted and photo.path in self.existing_results() and self.review(photo.path) is None:
            raise ValueError("A complete segmentation already exists for this photo.")
        if accepted and (photo.issue or not mask.any() or not any(point[2] for point in points)):
            raise ValueError(photo.issue or "Add a foreground point and select a nonempty leaf mask.")
        payload = png(mask.astype(np.uint8) * 255) if accepted else None
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT state,image_digest FROM reviews WHERE path=?", (photo.path,)).fetchone()
            if previous and (previous["state"] == "incorporada" or previous["image_digest"]):
                raise ValueError("This photo has already been added or its publication is in progress.")
            db.execute("""INSERT OR REPLACE INTO reviews
                          (path,state,sha,points,candidate,score,mask,reviewed)
                          VALUES (?,?,?,?,?,?,?,?)""",
                       (photo.path, "aceptada" if accepted else "omitida", photo.sha,
                        json.dumps(points), candidate, score, payload, now()))

            db.execute("DELETE FROM review_drafts WHERE path=?", (photo.path,))
            db.execute("DELETE FROM review_scales WHERE path=?", (photo.path,))
            if accepted and circle:
                db.execute("INSERT INTO review_scales VALUES (?,?)", (photo.path, json.dumps(circle)))

    def error(self, name, phase, error):
        with self.connect() as db:
            db.execute("INSERT INTO errors VALUES (?,?,?,?)", (now(), name, phase, str(error)))

    def _reference_index(self, db):
        files, sources, pixels = set(), {}, {}
        for row in self.base:
            if row["estado"] != "aprobada_automatica":
                continue
            if row["archivo"] in self.excluded:
                raise ValueError("An excluded photo is marked as final in the manifest.")
            for field in ("imagen", "mascara"):
                relative = PurePosixPath(row[field])
                if not relative.parts or relative.parts[0] != "finales":
                    raise ValueError("The manifest does not match the Herbivora final dataset layout.")
                name = PurePosixPath(*relative.parts[1:]).as_posix()
                if not relative_path(name, self.final).is_file():
                    raise ValueError(f"A file is missing from the final dataset: {name}")
                files.add(name.casefold())
            sources[row["sha256"]] = row["archivo"]
            if row["sha256_rgb"]:
                pixels[row["sha256_rgb"]] = row["archivo"]
        for row in db.execute("SELECT path,state FROM reviews WHERE image_digest IS NOT NULL"):
            photo = self.queue.get(row["path"])
            if photo is None:
                raise ValueError("The review queue is missing an image that was already added.")
            for name in self.output_names(photo):
                target = relative_path(name, self.final)
                if row["state"] == "incorporada" and not target.is_file():
                    raise ValueError(f"An output from an earlier review is missing: {name}")
                files.add(name.casefold())
            sources[photo.sha] = photo.path
            if photo.rgb_sha:
                pixels[photo.rgb_sha] = photo.path
        if self.project:
            for name in self.existing_results(refresh=True):
                photo = self.queue[name]
                sources[photo.sha] = name
                if photo.rgb_sha:
                    pixels[photo.rgb_sha] = name
            return sources, pixels
        for path in self.final.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".heic", ".heif"
            }:
                if path.relative_to(self.final).as_posix().casefold() not in files:
                    raise ValueError(f"The final dataset contains an unregistered file: {path.name}")
        return sources, pixels

    def incorporate(self):
        """Called only after user confirmation. The batch continues after per-photo errors."""
        self.final.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.final.parent / ("." + self.final.name + ".mobilesam.sqlite3")
        lock = sqlite3.connect(lock_path, timeout=30)
        try:
            with lock:
                lock.execute("BEGIN EXCLUSIVE")
                return self._incorporate_locked()
        finally:
            lock.close()

    def _incorporate_locked(self):
        with self.connect() as db:
            sources, pixels = self._reference_index(db)
            names = [r[0] for r in db.execute("SELECT path FROM reviews WHERE state='aceptada' ORDER BY rowid")
                     if r[0] in self.queue]
        species_by_digest = defaultdict(set)
        for name in names:
            photo = self.queue[name]
            if not photo.issue:
                for key in filter(None, (photo.sha, photo.rgb_sha)):
                    species_by_digest[key].add(photo.species.casefold())
        done = failed = 0
        existing = self.existing_results()
        for name in names:
            photo = self.queue[name]
            try:
                if self.project and name in existing and not self.review(name)["image_digest"]:
                    raise ValueError("A complete segmentation already exists for this photo.")
                if photo.issue or name in self.excluded:
                    raise ValueError(photo.issue or "Confirmed duplicate.")
                if any(len(species_by_digest[key]) > 1 for key in (photo.sha, photo.rgb_sha)):
                    raise ValueError("Duplicate photos have different species labels. Check the labels and skip the duplicate.")
                if any(owner not in (None, name) for owner in (sources.get(photo.sha), pixels.get(photo.rgb_sha))):
                    raise ValueError("Exact duplicate of a photo already in the final dataset.")
                if self._publish_one(photo):
                    sources[photo.sha] = name
                    if photo.rgb_sha:
                        pixels[photo.rgb_sha] = name
                    done += 1
            except Exception as exc:
                self.error(name, "publishing", exc)
                failed += 1
        self.existing_results(refresh=True)
        self.write_reports()
        return done, failed

    def _publish_one(self, photo):
        # Serialize reservation across processes. Keep the intent across a power loss so
        # an incomplete pair can be finished on explicit retry without replacing either file.
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM reviews WHERE path=?", (photo.path,)).fetchone()
            if row is None or row["state"] != "aceptada":
                return False
            if row["sha"] != photo.sha:
                raise ValueError("The approval refers to a different version of this photo.")
            rgb = self.read(photo)
            with Image.open(io.BytesIO(row["mask"])) as image:
                mask = np.asarray(image)
                if image.mode != "L" or mask.shape != rgb.shape[:2]:
                    raise ValueError("The approved mask has an invalid size or image mode.")
            if not np.isin(mask, (0, 255)).all() or not np.any(mask):
                raise ValueError("The approved mask is empty or contains values other than 0 and 255.")
            white = rgb.copy()
            white[mask == 0] = 255
            encoded = (png(white), row["mask"])
            targets = tuple(relative_path(name, self.final) for name in self.output_names(photo))
            hashes = tuple(digest(data) for data in encoded)
            if not row["image_digest"]:
                reserved = db.execute("SELECT path FROM reviews WHERE image_digest IS NOT NULL").fetchall()
                target_names = {str(path).casefold() for path in targets}
                for record in reserved:
                    other = self.queue[record["path"]]
                    if (other.sha == photo.sha or (photo.rgb_sha and other.rgb_sha == photo.rgb_sha)
                            or any(str(relative_path(n, self.final)).casefold() in target_names for n in self.output_names(other))):
                        raise ValueError(f"A related output already exists for {other.path}.")
                if any(path.exists() for path in targets):
                    raise FileExistsError("The destination files already exist. Both files have been preserved.")
                db.execute("UPDATE reviews SET image_digest=?,mask_digest=? WHERE path=?", (*hashes, photo.path))
            elif hashes != (row["image_digest"], row["mask_digest"]):
                raise ValueError("The saved outputs differ from the previously started publication.")

        created = []
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            status = db.execute("SELECT state FROM reviews WHERE path=?", (photo.path,)).fetchone()
            if status[0] == "incorporada":
                return False
            try:
                for index, path in enumerate(targets):
                    slot = index % 2
                    data, expected = encoded[slot], hashes[slot]
                    original, mode = (white, mask)[slot], ("RGB", "L")[slot]
                    if not path.exists():
                        if index >= 2:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            os.link(targets[slot], path)
                        else:
                            create_exclusive(path, data)
                        created.append(path)
                    actual = path.read_bytes()
                    if digest(actual) != expected:
                        raise FileExistsError(f"An output exists with different contents: {path}")
                    with Image.open(io.BytesIO(actual)) as image:
                        if image.mode != mode or not np.array_equal(np.asarray(image), original):
                            raise ValueError(f"The saved PNG does not match the approved result: {path}")
                scale = db.execute("SELECT circle_json FROM review_scales WHERE path=?", (photo.path,)).fetchone()
                if scale:
                    image_id = self.project_id(photo) if self.project else PurePosixPath(photo.path).name
                    metadata = (f"metadata/{image_id}.json" if self.project else
                                str(PurePosixPath(photo.path).parent / "metadata" / (image_id + ".json")))
                    target = relative_path(metadata, self.final)
                    data = json.dumps({"image_id": image_id, "scale_factor": 1.0,
                                       "scale_calibration_source": "interactive",
                                       "circle": json.loads(scale[0])}, sort_keys=True).encode()
                    if not target.exists():
                        create_exclusive(target, data)
                        created.append(target)
                    elif target.read_bytes() != data:
                        raise FileExistsError(f"Scale metadata already exists: {target}")
                db.execute("UPDATE reviews SET state='incorporada',published=? WHERE path=?", (now(), photo.path))
            except Exception:
                for path in created:
                    path.unlink(missing_ok=True)
                raise
        return True

    def write_reports(self):
        with self.connect() as db:
            review = {r["path"]: r for r in db.execute("""SELECT path,state,points,candidate,score,reviewed,published
                                                          FROM reviews""")}
            errors = db.execute("SELECT * FROM errors ORDER BY rowid").fetchall()
            reasons = {row["path"]: json.loads(row["draft"]).get("reason", "")
                       for row in db.execute("SELECT path,draft FROM review_drafts")}
        state_map = self.states()
        states = Counter()
        rows = []
        for name, photo in self.queue.items():
            record = review.get(name)
            state = state_map.get(name, "pendiente")
            states[state] += 1
            points = json.loads(record["points"]) if record else []
            outputs = self.output_names(photo)[:2] if state == "incorporada" else ("", "")
            rows.append((PurePosixPath(name).name, name, photo.kind, photo.species, state,
                         METHOD if state in {"aceptada", "incorporada"} else "",
                         json.dumps([p[:2] for p in points if p[2]]),
                         json.dumps([p[:2] for p in points if not p[2]]),
                         record["candidate"] if record else "", record["score"] if record else "",
                         record["reviewed"] if record else "", record["published"] if record else "",
                         *outputs, photo.sha, photo.issue, reasons.get(name, "")))
        def table(path, header, body):
            def write(handle):
                writer = csv.writer(handle)
                writer.writerow(header)
                writer.writerows(body)
            atomic_text(self.reports / path, write)
        table("registro_segmentaciones.csv",
              ("nombre","ruta_relativa","tipo","especie","estado_validacion","metodo","puntos_positivos",
               "puntos_negativos","candidato","puntuacion","fecha_revision_utc","fecha_incorporacion_utc",
               "imagen_rgb","mascara","sha256","incidencia_clasificacion","motivo_revision_diferida"), rows)
        table("registro_errores.csv", ("fecha_utc", "ruta_relativa", "fase", "error"), errors)
        summary = (f"# MobileSAM Interactive Segmentation Summary\n\nUpdated {now()}\n\n"
                   f"- Photos in review · {len(self.queue)}\n"
                   f"- Reviewed · {len(self.queue) - states['pendiente'] - states['existing']}\n"
                   f"- Already segmented · {states['existing']}\n"
                   f"- Accepted · {states['aceptada'] + states['incorporada']}\n"
                   f"- Accepted and awaiting processing · {states['aceptada']}\n"
                   f"- Added · {states['incorporada']}\n"
                   f"- Skipped · {states['omitida']}\n"
                   f"- Pending Review · {states['pendiente']}\n"
                   f"- Logged errors · {len(errors)}\n\n"
                   f"Final dataset: `{self.final}`\n")
        atomic_text(self.reports / "resumen_procesamiento.md", lambda handle: handle.write(summary))

