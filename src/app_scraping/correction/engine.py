"""Replay the frozen Type 1 stages and record their per-UID decisions."""

from dataclasses import asdict, dataclass
import json

from ..pipeline_state import Pause, digest
from . import type1_patches, type1_qwen, type1_rules
from .baseline import EVIDENCE
from .formats import byte_hash, csv_bytes, type1_bytes
from .rules import escape_snippet, unescape_snippet
from .type1_profile import MODEL_NAME, SYSTEM_PROMPT


@dataclass
class Stage:
    rows: list[dict[str, str]]
    diff: bytes
    events: list[dict]
    summary: dict


def ordered_events(records, bindings, decision=None):
    for record in records:
        event = asdict(record)
        if decision is not None:
            event["status"] = decision
        row = bindings[event["row_num"] - 1]
        yield {**event, "uid": row["uid"], "snapshot_row_sha256": row["input_row_sha256"]}


def rule_stage(rows, bindings):
    cleaned, stats = type1_rules.clean_rows(rows, merge_newlines=True, expected_rows=970)
    columns = ("row_num", "field", "rule_name", "old_snippet", "new_snippet")
    diff = csv_bytes(columns, ([getattr(entry, key) for key in columns] for entry in stats.diffs))
    events = [*ordered_events(stats.diffs, bindings, "legacy_rule"),
              *ordered_events(stats.invariant_blocks, bindings, "blocked")]
    return Stage(cleaned, diff, events, {"edits": len(stats.diffs), "blocked": len(stats.invariant_blocks),
                                       "merge_newlines": True})


def qwen_stage(rows, bindings, evidence):
    if byte_hash(type1_bytes(rows)) != EVIDENCE["rules_csv"][1]:
        raise Pause("Qwen replay requires the exact frozen rules output")
    checkpoint = json.loads(evidence["qwen_checkpoint"])
    selected = list(range(1, len(rows) + 1))
    if (checkpoint["model"] != MODEL_NAME or checkpoint["selected_rows"] != selected
            or checkpoint["completed_rows"] != selected or checkpoint["stopped_reason"] is not None):
        raise Pause("historical Qwen checkpoint does not cover the frozen input")
    before = dict(zip(selected, rows, strict=True))
    working = {number: dict(row) for number, row in before.items()}
    logged = checkpoint["diffs"]
    proposals = [{"row_id": item["row_num"], "field": item["field"],
                  "old": unescape_snippet(item["old"]), "new": unescape_snippet(item["new"])} for item in logged]
    updates, decisions = type1_qwen._apply_batch_patches(selected, working, before, proposals)
    if ([asdict(item) for item in decisions] != logged
            or {str(number): fields for number, fields in updates.items()} != checkpoint["updated_fields"]):
        raise Pause("recorded Qwen decisions or resulting fields differ")
    columns = type1_qwen.DIFF_COLUMNS
    diff = csv_bytes(columns, ([getattr(item, col) for col in columns] for item in decisions))
    corrected = [working[number] for number in selected]
    type1_rules.validate_dataset_invariants(rows, corrected)
    return Stage(corrected, diff, list(ordered_events(decisions, bindings)), {
        "mode": "recorded_patch_replay", "raw_responses_available": False, "model": MODEL_NAME,
        "local_prompt_sha256": byte_hash(SYSTEM_PROMPT.encode()),
        "original_request_bodies_available": False, "completed": len(selected), "usage": checkpoint["usage"],
        "applied": sum(item.status == "llm" for item in decisions),
        "rejected": sum(item.status.startswith("llm_rejected:") for item in decisions),
        "skipped": sum(item.status.startswith("skipped_") for item in decisions),
    })


def postpatch_stage(rows, bindings):
    if byte_hash(type1_bytes(rows)) != EVIDENCE["qwen_csv"][1]:
        raise Pause("terminal patches require the exact frozen Qwen output")
    uids = [row["uid"] for row in bindings]
    patches = type1_patches.bind_patches(rows, uids)
    corrected = type1_patches.apply_bound_patches(rows, uids, patches)
    audit = type1_patches.audit_dataset(rows, corrected, type1_rules.EXPECTED_COLUMNS)
    diff = csv_bytes(type1_patches.DIFF_COLUMNS, (
        (spec.row_num, spec.field, spec.category, escape_snippet(spec.old), escape_snippet(spec.new))
        for spec in type1_patches.PATCHES
    ))
    return Stage(corrected, diff, [{**asdict(patch), "status": "historical_terminal_patch"} for patch in patches],
                 {"patches": len(patches), "historic_review_evidence": "patch_log_only", "dataset_audit": audit})


def changed_fields(before, after, bindings):
    """Preserve complete before/after cells alongside the operation-level diff."""
    for old, new, source in zip(before, after, bindings, strict=True):
        old_hash = digest(old)
        for name in type1_rules.TEXT_COLS:
            if old[name] != new[name]:
                yield {"uid": source["uid"], "number": source["number"], "field": name,
                       "before": old[name], "after": new[name], "stage_input_row_sha256": old_hash,
                       "snapshot_row_sha256": source["input_row_sha256"]}
