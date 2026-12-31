"""Metadata template, validation, and group-independence checks."""

from __future__ import annotations

from pathlib import Path

from .constants import EXTERNAL_ROLE, PENDING, TRAINABLE_ROLE
from .errors import PipelineStop
from .io_utils import read_csv, write_csv

METADATA_FIELDS = [
    "image_id",
    "source_dataset",
    "leaf_id",
    "species",
    "plant_id",
    "session_id",
    "group_id",
    "image_path",
    "annotation_path",
    "use_authorized",
    "split_role",
    "notes",
]
REQUIRED_NONEMPTY = [
    "image_id",
    "source_dataset",
    "leaf_id",
    "species",
    "plant_id",
    "session_id",
    "group_id",
    "image_path",
    "use_authorized",
    "split_role",
]
AUTHORIZED = {"yes", "true", "1"}
ROLES = {TRAINABLE_ROLE, EXTERNAL_ROLE}


def blank_metadata_row(**values):
    row = {field: PENDING for field in METADATA_FIELDS}
    row["notes"] = ""
    row["annotation_path"] = ""
    row.update(values)
    return row


def write_metadata_template(path, rows):
    return write_csv(path, rows, METADATA_FIELDS)


def read_metadata(path):
    rows, fields = read_csv(path)
    missing = [field for field in METADATA_FIELDS if field not in fields]
    if missing:
        raise PipelineStop(f"Metadata is missing columns: {', '.join(missing)}")
    return rows


def _is_missing(value):
    text = "" if value is None else str(value).strip()
    return text == "" or text.upper() == PENDING


def validate_metadata_rows(rows, flavia_source_name="Flavia"):
    """Return (accepted_rows, errors). Errors are also fatal for the command."""
    errors = []
    seen_ids = set()
    seen_paths = set()
    groups = {}
    accepted = []
    for line_number, row in enumerate(rows, start=2):
        prefix = f"line {line_number}"
        for field in REQUIRED_NONEMPTY:
            if _is_missing(row.get(field, "")):
                errors.append(f"{prefix}: {field} is empty or PENDING")
        image_id = str(row.get("image_id", "")).strip()
        if image_id in seen_ids:
            errors.append(f"{prefix}: duplicated image_id {image_id}")
        seen_ids.add(image_id)
        image_path = str(row.get("image_path", "")).strip()
        if image_path in seen_paths:
            errors.append(f"{prefix}: duplicated image_path {image_path}")
        seen_paths.add(image_path)
        if image_path and not Path(image_path).is_file():
            errors.append(f"{prefix}: image does not exist: {image_path}")
        role = str(row.get("split_role", "")).strip()
        if role and role not in ROLES:
            errors.append(f"{prefix}: split_role must be {TRAINABLE_ROLE} or {EXTERNAL_ROLE}")
        authorized = str(row.get("use_authorized", "")).strip().lower()
        if authorized and authorized not in AUTHORIZED:
            errors.append(f"{prefix}: use_authorized must be yes")
        source = str(row.get("source_dataset", "")).strip()
        annotation = str(row.get("annotation_path", "")).strip()
        if source == flavia_source_name:
            if str(row.get("group_id", "")).strip() != str(row.get("leaf_id", "")).strip():
                errors.append(f"{prefix}: Flavia group_id must equal leaf_id")
            if role != TRAINABLE_ROLE:
                errors.append(f"{prefix}: Flavia rows must be trainable, never the external benchmark")
            if annotation not in ("", PENDING):
                errors.append(f"{prefix}: Flavia rows must not carry a pre-existing damage annotation")
        else:
            if _is_missing(annotation):
                errors.append(f"{prefix}: real and benchmark rows require annotation_path")
            elif not Path(annotation).is_file():
                errors.append(f"{prefix}: annotation does not exist: {annotation}")
        group_id = str(row.get("group_id", "")).strip()
        identity = {
            "species": str(row.get("species", "")).strip(),
            "plant_id": str(row.get("plant_id", "")).strip(),
            "session_id": str(row.get("session_id", "")).strip(),
            "source_dataset": source,
        }
        if group_id and not _is_missing(group_id):
            previous = groups.setdefault(group_id, identity)
            for key, value in identity.items():
                if previous[key] != value:
                    errors.append(
                        f"{prefix}: group_id {group_id} mixes {key} values {previous[key]!r} and {value!r}"
                    )
        accepted.append(row)

    plant_groups = {}
    session_groups = {}
    for row in rows:
        plant = str(row.get("plant_id", "")).strip()
        session = str(row.get("session_id", "")).strip()
        group_id = str(row.get("group_id", "")).strip()
        source = str(row.get("source_dataset", "")).strip()
        if _is_missing(plant) or _is_missing(session) or _is_missing(group_id):
            continue
        plant_key = (source, plant)
        session_key = (source, session)
        plant_groups.setdefault(plant_key, set()).add(group_id)
        session_groups.setdefault(session_key, set()).add(group_id)
    for (source, plant), group_ids in sorted(plant_groups.items()):
        if len(group_ids) > 1:
            errors.append(
                f"plant_id {plant!r} in {source} appears in more than one group: {sorted(group_ids)}"
            )
    for (source, session), group_ids in sorted(session_groups.items()):
        if len(group_ids) > 1:
            errors.append(
                f"session_id {session!r} in {source} appears in more than one group: {sorted(group_ids)}"
            )
    if errors:
        raise PipelineStop("Metadata validation failed.", report={"errors": errors})
    return accepted


def assert_external_is_separate(rows):
    external_groups = {
        row["group_id"] for row in rows if row["split_role"] == EXTERNAL_ROLE
    }
    trainable_groups = {
        row["group_id"] for row in rows if row["split_role"] == TRAINABLE_ROLE
    }
    shared = sorted(external_groups & trainable_groups)
    if shared:
        raise PipelineStop(
            "Locked external groups also appear in trainable metadata.",
            report={"shared_groups": shared},
        )
