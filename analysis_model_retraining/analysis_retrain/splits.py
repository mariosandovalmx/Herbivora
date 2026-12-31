"""Assign whole groups to splits before any variant or augmentation exists."""

from __future__ import annotations

import numpy as np

from .constants import SPLIT_NAMES, SPLIT_RATIOS
from .errors import PipelineStop


def check_flavia_count(observed, expected, allow_unexpected, decision_note):
    if int(observed) == int(expected):
        return {"status": "PASS", "observed": int(observed), "expected": int(expected)}
    if not allow_unexpected or len(str(decision_note).strip()) < 20:
        raise PipelineStop(
            f"Flavia leaf count is {observed}, not the required {expected}. "
            "Do not drop leaves silently. Supply an exclusion file with reasons "
            "or record an explicit decision_note and the new expected count.",
            report={"observed": int(observed), "expected": int(expected)},
        )
    return {
        "status": "PASS_WITH_RECORDED_EXCEPTION",
        "observed": int(observed),
        "expected": int(expected),
        "decision_note": decision_note,
    }


def assign_group_splits(groups, seed, ratios=None, min_frass_groups_per_split=1):
    """Assign every group to one split.

    groups contains dicts with group_id, n_images and has_frass.
    The first three shuffled frass-bearing groups are forced into train, val
    and test, in that order. Remaining groups follow the largest image deficit.
    """
    ratios = dict(SPLIT_RATIOS if ratios is None else ratios)
    if set(ratios) != set(SPLIT_NAMES):
        raise PipelineStop("Split ratios must define train, val and test.")
    if abs(sum(ratios.values()) - 1.0) > 1e-8:
        raise PipelineStop("Split ratios must sum to 1.")
    if not groups:
        raise PipelineStop("No groups are available for the partition.")

    identities = [str(group["group_id"]) for group in groups]
    if len(identities) != len(set(identities)):
        raise PipelineStop("Group identifiers are duplicated in the split input.")
    for group in groups:
        if int(group["n_images"]) <= 0:
            raise PipelineStop(f"Group {group['group_id']} has no images.")

    frass_groups = [group for group in groups if bool(group["has_frass"])]
    if len(frass_groups) < len(SPLIT_NAMES) * int(min_frass_groups_per_split):
        raise PipelineStop(
            "Fewer than three groups contain human frass. A four-class model cannot "
            "put independent frass examples in train, validation and test.",
            report={"frass_groups": len(frass_groups)},
        )

    rng = np.random.default_rng(int(seed))
    shuffled_frass = [frass_groups[index] for index in rng.permutation(len(frass_groups))]
    assignment = {}
    counts = {name: 0 for name in SPLIT_NAMES}
    total_images = sum(int(group["n_images"]) for group in groups)
    targets = {name: float(ratios[name]) * total_images for name in SPLIT_NAMES}

    for split_name, group in zip(SPLIT_NAMES, shuffled_frass[: len(SPLIT_NAMES)]):
        _assign(assignment, counts, group, split_name)
    remaining = shuffled_frass[len(SPLIT_NAMES) :]
    non_frass = [group for group in groups if not bool(group["has_frass"])]
    non_frass_order = [non_frass[index] for index in rng.permutation(len(non_frass))]
    for group in remaining + non_frass_order:
        split_name = max(
            SPLIT_NAMES,
            key=lambda name: (targets[name] - counts[name], -counts[name], -SPLIT_NAMES.index(name)),
        )
        _assign(assignment, counts, group, split_name)

    _assert_assignment(groups, assignment, min_frass_groups_per_split)
    return assignment


def _assign(assignment, counts, group, split_name):
    group_id = str(group["group_id"])
    if group_id in assignment:
        raise PipelineStop(f"Group {group_id} was assigned twice.")
    assignment[group_id] = split_name
    counts[split_name] += int(group["n_images"])


def _assert_assignment(groups, assignment, min_frass_groups_per_split):
    by_split = {name: [] for name in SPLIT_NAMES}
    for group in groups:
        by_split[assignment[str(group["group_id"])]].append(group)
    shared = []
    for left_index, left_name in enumerate(SPLIT_NAMES):
        left_ids = {str(group["group_id"]) for group in by_split[left_name]}
        for right_name in SPLIT_NAMES[left_index + 1 :]:
            right_ids = {str(group["group_id"]) for group in by_split[right_name]}
            shared.extend(sorted(left_ids & right_ids))
    if shared:
        raise PipelineStop("The split assigned one group to more than one partition.", report={"groups": shared})
    for split_name in SPLIT_NAMES:
        frass_count = sum(1 for group in by_split[split_name] if group["has_frass"])
        if frass_count < int(min_frass_groups_per_split):
            raise PipelineStop(f"{split_name} has no independent human-frass group.")
        if not by_split[split_name]:
            raise PipelineStop(f"{split_name} received no groups.")


def leakage_problems(records, hamming_threshold, distances=None):
    """Return fatal leakage problems from manifest records.

    records require record_id, split, leaf_id, group_id, sha256 and parent_leaf_id.
    distances, when supplied, is a list of dicts with left_id, right_id and distance.
    """
    problems = []
    by_leaf = {}
    by_group = {}
    by_hash = {}
    for record in records:
        by_leaf.setdefault(str(record["leaf_id"]), set()).add(record["split"])
        by_group.setdefault(str(record["group_id"]), set()).add(record["split"])
        by_hash.setdefault(str(record["sha256"]), []).append(record)
        parent = str(record.get("parent_leaf_id", record["leaf_id"]))
        parent_splits = {
            item["split"]
            for item in records
            if str(item["leaf_id"]) == parent or str(item.get("parent_leaf_id", "")) == parent
        }
        if record["split"] not in parent_splits or len({record["split"]} | parent_splits) > 1:
            problems.append(
                {
                    "type": "variant_parent_split_mismatch",
                    "record_id": record["record_id"],
                    "parent_leaf_id": parent,
                    "split": record["split"],
                }
            )
    for leaf_id, splits in sorted(by_leaf.items()):
        if len(splits) > 1:
            problems.append({"type": "leaf_in_multiple_splits", "leaf_id": leaf_id, "splits": sorted(splits)})
    for group_id, splits in sorted(by_group.items()):
        if len(splits) > 1:
            problems.append({"type": "group_in_multiple_splits", "group_id": group_id, "splits": sorted(splits)})
    for digest, items in sorted(by_hash.items()):
        identities = {str(item["leaf_id"]) for item in items}
        splits = {item["split"] for item in items}
        if len(items) > 1 and (len(identities) > 1 or len(splits) > 1):
            problems.append(
                {
                    "type": "exact_duplicate",
                    "sha256": digest,
                    "record_ids": [item["record_id"] for item in items],
                    "splits": sorted(splits),
                }
            )
    if distances is not None:
        identities = {str(record["record_id"]): record for record in records}
        for pair in distances:
            if int(pair["distance"]) > int(hamming_threshold):
                continue
            left = identities[str(pair["left_id"])]
            right = identities[str(pair["right_id"])]
            if left["split"] == right["split"]:
                continue
            if str(left.get("parent_leaf_id", left["leaf_id"])) == str(
                right.get("parent_leaf_id", right["leaf_id"])
            ):
                continue
            problems.append(
                {
                    "type": "near_duplicate_across_splits",
                    "left_id": left["record_id"],
                    "right_id": right["record_id"],
                    "distance": int(pair["distance"]),
                }
            )
    return problems
