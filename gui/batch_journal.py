"""Per-image checkpoints for the GUI's flat-folder jobs."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from gui.paths import canonical_leaf_id, list_images


def file_stamp(path):
    if path is None:
        return None
    try:
        path = Path(path)
        stat = path.stat()
        return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]
    except OSError:
        return None


def output_exists(path):
    stamp = file_stamp(path)
    return stamp is not None and stamp[1] > 0


def flat_inventory(folder):
    paths = list_images(folder)
    keys = [canonical_leaf_id(path.stem).casefold() for path in paths]
    counts = Counter(keys)
    return [(path, "Conflicting output name" if counts[key] > 1 else "")
            for path, key in zip(paths, keys)]


def batch_database(source, output):
    # Keep separate journals for different original folders sharing a results root.
    from hashlib import sha256

    key = sha256(str(source.resolve()).encode()).hexdigest()[:16]
    return output.resolve() / ".herbivora" / f"batch-{key}.sqlite3"


class BatchJournal:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS items (
                stage TEXT, name TEXT, signature TEXT, status TEXT,
                detail TEXT, payload TEXT, PRIMARY KEY(stage, name))""")

    @staticmethod
    def signature(*values):
        return json.dumps(values, sort_keys=True, default=str)

    def record(self, stage, name):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(
                "SELECT signature, status, payload FROM items WHERE stage=? AND name=?",
                (stage, name),
            ).fetchone()

    def lookup(self, stage, name, signature, outputs):
        row = self.record(stage, name)
        if row and row[0] == signature and row[1] in {"Done", "Review"} and all(
            output_exists(path) for path in outputs
        ):
            return row[1], json.loads(row[2])
        return None

    def save(self, stage, name, signature, status, detail="", payload=None):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO items VALUES (?, ?, ?, ?, ?, ?)",
                       (stage, name, signature, status, detail, json.dumps(payload)))

    def record_contour_edit(self, image, mask):
        row = self.record("Contour", image.name)
        if row is None or row[1] not in {"Done", "Review"}:
            return
        signature = json.loads(row[0])
        if signature[0] != file_stamp(image):
            return
        signature[1] = file_stamp(mask)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE items SET signature=? WHERE stage=? AND name=? AND signature=?",
                       (self.signature(*signature), "Contour", image.name, row[0]))

    @staticmethod
    def snapshot(path):
        if not path.is_file():
            return {}
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT stage,name,signature,status,detail,payload FROM items")
            return {(stage, name): (status, detail, json.loads(signature), json.loads(payload))
                    for stage, name, signature, status, detail, payload in rows}


def select_batch_derivatives(source, journal, paths):
    """Match derivatives to this flat source; prefer the recorded producer."""
    from image_io import is_image_path

    records = journal.snapshot(journal.path)
    inventory = {path.stem.casefold(): path for path, issue in flat_inventory(source) if not issue}
    canonical = {canonical_leaf_id(path.stem).casefold(): path for path in inventory.values()}
    selected = []
    for candidate in paths:
        if not is_image_path(candidate) or not candidate.is_file():
            continue
        original = (inventory.get(candidate.stem.casefold())
                    or inventory.get(candidate.stem.casefold().removesuffix("_white_bg"))
                    or canonical.get(canonical_leaf_id(candidate.stem).casefold()))
        if original is None:
            continue
        record = records.get(("Segmentation", original.name))
        if record:
            status, _, signature, produced = record
            if signature[0] != file_stamp(original) or status in {"Failed", "Running"}:
                continue
            if produced and produced != candidate.name:
                continue
        selected.append(candidate)
    return selected


def remember_batch(state):
    from dataclasses import asdict
    from gui.state import _config_path

    source, output = state.input_path(), state.output_path()
    journal = BatchJournal(batch_database(source, output))
    with closing(sqlite3.connect(journal.path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS project (id INTEGER PRIMARY KEY, settings TEXT)")
        db.execute("INSERT OR REPLACE INTO project VALUES (1, ?)", (json.dumps(asdict(state)),))
    recent = _config_path().with_name("recent_batch.json")
    temporary = recent.with_suffix(".tmp")
    temporary.write_text(json.dumps([str(source), str(output)]), encoding="utf-8")
    temporary.replace(recent)


def recent_batch():
    from gui.state import _config_path

    try:
        source, output = map(Path, json.loads(_config_path().with_name("recent_batch.json").read_text(encoding="utf-8")))
        if source.is_dir() and output.is_dir():
            return source, output
    except (OSError, ValueError, TypeError):
        pass
    return None


def saved_batch_settings(source, output):
    from dataclasses import fields
    from gui.state import ProjectState

    path = batch_database(source, output)
    if not path.is_file():
        return {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        table = db.execute("SELECT name FROM sqlite_master WHERE name='project'").fetchone()
        row = db.execute("SELECT settings FROM project WHERE id=1").fetchone() if table else None
    settings = json.loads(row[0]) if row else {}
    return {field.name: settings[field.name] for field in fields(ProjectState) if field.name in settings}
