"""Frozen Type 1 Qwen guards and the injectable offline regression driver."""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from . import type1_rules as ct
from .qwen import QuotaStopError, _call_batch_with_retry, check_edit_magnitude, parse_patches_json, sanitize_error_text
from .type1_profile import MODEL_NAME, SYSTEM_PROMPT, build_user_prompt
from .validation import check_work_outputs


DIFF_COLUMNS: Tuple[str, ...] = (
    "row_num",
    "field",
    "status",
    "tab_context",
    "old",
    "new",
    "reason",
)

@dataclass
class PatchDiffRecord:
    row_num: int
    field: str
    status: str
    tab_context: str
    old: str
    new: str
    reason: str = ""


@dataclass
class UsageTotals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, prompt: int, completion: int, total: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total


@dataclass
class RunResult:
    selected_rows: List[int]
    completed_rows: List[int]
    applied_count: int
    skipped_count: int
    rejected_count: int
    stopped_reason: Optional[str]
    usage: UsageTotals
    diffs: List[PatchDiffRecord] = field(default_factory=list)


def _tab_context_label(orig_row: Dict[str, str], field_name: str) -> str:
    if field_name in ct.TEXT_COLS and "\t" in orig_row.get(field_name, ""):
        return "field"
    if any("\t" in orig_row.get(c, "") for c in ct.TEXT_COLS):
        return "row"
    return "none"


def _is_division_hyphen_fix(old_val: str, new_val: str) -> bool:
    """Return True only when a patch converts digit-hyphen-0.decimal to digit÷0.decimal."""
    if "-" not in old_val or "÷" not in new_val:
        return False
    return (
        bool(re.search(r"\d[ ]*-[ \n]*0\.\d+", old_val))
        and bool(re.search(r"\d[ ]*÷[ \n]*0\.\d+", new_val))
        and ct.DIVISION_HYPHEN_NORM_RE.sub("÷", old_val)
        == ct.DIVISION_HYPHEN_NORM_RE.sub("÷", new_val)
    )


def _apply_batch_patches(
    batch_row_nums: Sequence[int],
    batch_rows_map: Dict[int, Dict[str, str]],
    orig_rows_map: Dict[int, Dict[str, str]],
    patches: Sequence[Any],
) -> Tuple[Dict[int, Dict[str, str]], List[PatchDiffRecord]]:
    """Validate and apply patches for one batch, returning updated_fields and diffs."""
    valid_ids: Set[int] = set(batch_row_nums)
    updated_fields: Dict[int, Dict[str, str]] = {}
    diffs: List[PatchDiffRecord] = []

    for item in patches:
        if not isinstance(item, dict):
            diffs.append(
                PatchDiffRecord(
                    row_num=0,
                    field="",
                    status="skipped_invalid_patch",
                    tab_context="none",
                    old="",
                    new="",
                    reason="patch item is not an object",
                )
            )
            continue

        row_id = item.get("row_id")
        field_name = item.get("field")
        old_val = item.get("old")
        new_val = item.get("new")

        if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id not in valid_ids:
            diffs.append(
                PatchDiffRecord(
                    row_num=row_id if isinstance(row_id, int) and not isinstance(row_id, bool) else 0,
                    field=str(field_name or ""),
                    status="skipped_invalid_row",
                    tab_context="none",
                    old=ct.escape_snippet(str(old_val or "")),
                    new=ct.escape_snippet(str(new_val or "")),
                    reason=f"row_id {row_id!r} not in current batch",
                )
            )
            continue

        if not isinstance(field_name, str) or field_name not in ct.TEXT_COLS:
            diffs.append(
                PatchDiffRecord(
                    row_num=row_id,
                    field=str(field_name or ""),
                    status="skipped_invalid_field",
                    tab_context="none",
                    old=ct.escape_snippet(str(old_val or "")),
                    new=ct.escape_snippet(str(new_val or "")),
                    reason="field not in allowed 7 text columns",
                )
            )
            continue

        tab_ctx = _tab_context_label(orig_rows_map[row_id], field_name)
        if not isinstance(old_val, str) or not isinstance(new_val, str) or not old_val:
            diffs.append(
                PatchDiffRecord(
                    row_num=row_id,
                    field=field_name,
                    status="skipped_invalid_patch",
                    tab_context=tab_ctx,
                    old=ct.escape_snippet(str(old_val or "")),
                    new=ct.escape_snippet(str(new_val or "")),
                    reason="old/new must be strings and old non-empty",
                )
            )
            continue

        if old_val == new_val:
            diffs.append(
                PatchDiffRecord(
                    row_num=row_id,
                    field=field_name,
                    status="skipped_noop",
                    tab_context=tab_ctx,
                    old=ct.escape_snippet(old_val),
                    new=ct.escape_snippet(new_val),
                    reason="old equals new",
                )
            )
            continue

        current_text = batch_rows_map[row_id].get(field_name, "")
        occ = current_text.count(old_val)
        if occ != 1:
            diffs.append(
                PatchDiffRecord(
                    row_num=row_id,
                    field=field_name,
                    status="skipped_not_unique",
                    tab_context=tab_ctx,
                    old=ct.escape_snippet(old_val),
                    new=ct.escape_snippet(new_val),
                    reason=f"match_count={occ}",
                )
            )
            continue

        mag_violation = check_edit_magnitude(old_val, new_val)
        if mag_violation is not None:
            reason, detail = mag_violation
            diffs.append(
                PatchDiffRecord(
                    row_num=row_id,
                    field=field_name,
                    status=f"llm_rejected:{reason}",
                    tab_context=tab_ctx,
                    old=ct.escape_snippet(old_val),
                    new=ct.escape_snippet(new_val),
                    reason=detail,
                )
            )
            continue

        candidate = current_text.replace(old_val, new_val, 1)
        inv_violation = ct.check_field_invariants(
            current_text,
            candidate,
            "llm_patch",
            exempt_numeric=False,
            allow_whitelist_gain=False,
            allow_division_hyphen_split=_is_division_hyphen_fix(old_val, new_val),
        )
        if inv_violation is not None:
            reason, detail = inv_violation
            diffs.append(
                PatchDiffRecord(
                    row_num=row_id,
                    field=field_name,
                    status=f"llm_rejected:{reason}",
                    tab_context=tab_ctx,
                    old=ct.escape_snippet(old_val),
                    new=ct.escape_snippet(new_val),
                    reason=detail,
                )
            )
            continue

        batch_rows_map[row_id][field_name] = candidate
        updated_fields.setdefault(row_id, {})[field_name] = candidate
        diffs.append(
            PatchDiffRecord(
                row_num=row_id,
                field=field_name,
                status="llm",
                tab_context=tab_ctx,
                old=ct.escape_snippet(old_val),
                new=ct.escape_snippet(new_val),
                reason="",
            )
        )

    return updated_fields, diffs


def mock_caller(user_prompt: str) -> Tuple[str, int, int, int]:
    """Deterministic offline mock returning valid JSON patches without any API call."""
    marker = "：\n"
    json_part = user_prompt.split(marker, 1)[-1]
    batch = json.loads(json_part)
    patches: List[Dict[str, Any]] = []
    for item in batch:
        rid = item["row_id"]
        fields = item["fields"]
        for col, text in fields.items():
            if "提及訂金不計算" in text:
                patches.append(
                    {
                        "row_id": rid,
                        "field": col,
                        "old": "提及訂金不計算",
                        "new": "提及的訂金不計算",
                    }
                )
                break
    content = "```json\n" + json.dumps({"patches": patches}, ensure_ascii=False) + "\n```"
    est_prompt = max(1, len(user_prompt) // 4)
    est_comp = max(1, len(content) // 4)
    return content, est_prompt, est_comp, est_prompt + est_comp


def parse_rows_arg(rows_arg: Optional[str], total_rows: int) -> List[int]:
    if not rows_arg:
        return list(range(1, total_rows + 1))
    seen: Set[int] = set()
    selected: List[int] = []
    for part in rows_arg.split(","):
        tok = part.strip()
        if not tok:
            continue
        rn = int(tok)
        if rn < 1 or rn > total_rows:
            raise ValueError(f"Row number {rn} out of range [1, {total_rows}].")
        if rn not in seen:
            seen.add(rn)
            selected.append(rn)
    if not selected:
        raise ValueError("--rows produced an empty selection.")
    return selected


def load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(
    path: Path,
    *,
    input_path: Path,
    selected_rows: Sequence[int],
    completed_rows: Sequence[int],
    usage: UsageTotals,
    updated_fields: Dict[int, Dict[str, str]],
    diffs: Sequence[PatchDiffRecord],
    stopped_reason: Optional[str],
) -> None:
    check_work_outputs(path, source=input_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "model": MODEL_NAME,
        "input_path": str(input_path),
        "selected_rows": list(selected_rows),
        "completed_rows": list(completed_rows),
        "usage": asdict(usage),
        "updated_fields": {str(k): v for k, v in sorted(updated_fields.items())},
        "diffs": [asdict(d) for d in diffs],
        "stopped_reason": stopped_reason,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_output_csv(
    path: Path,
    selected_rows: Sequence[int],
    orig_rows_map: Dict[int, Dict[str, str]],
    updated_fields: Dict[int, Dict[str, str]],
) -> None:
    check_work_outputs(path)
    out_rows: List[Dict[str, str]] = []
    orig_selected: List[Dict[str, str]] = []
    for rn in selected_rows:
        orig = orig_rows_map[rn]
        orig_selected.append(orig)
        row = dict(orig)
        if rn in updated_fields:
            for col, val in updated_fields[rn].items():
                if col in ct.TEXT_COLS:
                    row[col] = val
        out_rows.append(row)

    ct.validate_dataset_invariants(
        orig_rows=orig_selected,
        cleaned_rows=out_rows,
        fieldnames=ct.EXPECTED_COLUMNS,
        expected_rows=len(selected_rows),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(ct.EXPECTED_COLUMNS),
            extrasaction="raise",
            lineterminator="\r\n",
        )
        writer.writeheader()
        writer.writerows(out_rows)


def write_diff_csv(path: Path, diffs: Sequence[PatchDiffRecord]) -> None:
    check_work_outputs(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        writer.writerow(list(DIFF_COLUMNS))
        for d in diffs:
            writer.writerow(
                [d.row_num, d.field, d.status, d.tab_context, d.old, d.new, d.reason]
            )


def run_proofread(
    *,
    input_path: Path,
    output_path: Path,
    diff_path: Path,
    checkpoint_path: Path,
    rows_arg: Optional[str] = None,
    limit: Optional[int] = None,
    batch_size: int = 5,
    sleep_seconds: float = 1.0,
    mock: bool = False,
    caller: Optional[Callable[[str], Tuple[str, int, int, int]]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> RunResult:
    check_work_outputs(output_path, diff_path, checkpoint_path, source=input_path)
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")

    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or tuple(reader.fieldnames) != ct.EXPECTED_COLUMNS:
            raise AssertionError(
                f"Unexpected CSV header: {reader.fieldnames!r} != {list(ct.EXPECTED_COLUMNS)!r}"
            )
        all_rows = list(reader)

    orig_rows_map: Dict[int, Dict[str, str]] = {
        idx: row for idx, row in enumerate(all_rows, start=1)
    }
    selected_rows = parse_rows_arg(rows_arg, len(all_rows))
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be >= 1.")
        selected_rows = selected_rows[:limit]

    ckpt = load_checkpoint(checkpoint_path)
    completed_set: Set[int] = set(int(x) for x in ckpt.get("completed_rows", []))
    completed_rows: List[int] = [rn for rn in selected_rows if rn in completed_set]

    usage_raw = ckpt.get("usage", {})
    usage = UsageTotals(
        prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
        completion_tokens=int(usage_raw.get("completion_tokens", 0)),
        total_tokens=int(usage_raw.get("total_tokens", 0)),
    )
    updated_fields: Dict[int, Dict[str, str]] = {
        int(k): dict(v) for k, v in ckpt.get("updated_fields", {}).items()
    }
    diffs: List[PatchDiffRecord] = [
        PatchDiffRecord(**d) for d in ckpt.get("diffs", [])
    ]

    pending_rows = [rn for rn in selected_rows if rn not in completed_set]
    if caller is None:
        if not mock:
            raise ValueError("Offline proofreader requires a mock or explicitly injected caller.")
        caller = mock_caller

    stopped_reason: Optional[str] = None
    batches = [
        pending_rows[i : i + batch_size]
        for i in range(0, len(pending_rows), batch_size)
    ]

    for b_idx, batch_row_nums in enumerate(batches):
        batch_rows_map = {rn: dict(orig_rows_map[rn]) for rn in batch_row_nums}
        # Re-apply any partial field updates if ever resuming (none expected for pending).
        for rn in batch_row_nums:
            if rn in updated_fields:
                batch_rows_map[rn].update(updated_fields[rn])

        user_prompt = build_user_prompt([(rn, batch_rows_map[rn]) for rn in batch_row_nums])
        print(
            f"[Batch {b_idx + 1}/{len(batches)}] rows={batch_row_nums} "
            f"model={MODEL_NAME} mode={'mock' if mock else 'injected'}"
        )
        try:
            patches, p_tok, c_tok, t_tok = _call_batch_with_retry(
                caller, user_prompt, sleep_fn=sleep_fn
            )
        except QuotaStopError as exc:
            stopped_reason = "quota_403"
            print(
                f"STOPPING GRACEFULLY (quota/403): {sanitize_error_text(str(exc))}",
                file=sys.stderr,
            )
            save_checkpoint(
                checkpoint_path,
                input_path=input_path,
                selected_rows=selected_rows,
                completed_rows=completed_rows,
                usage=usage,
                updated_fields=updated_fields,
                diffs=diffs,
                stopped_reason=stopped_reason,
            )
            write_output_csv(output_path, selected_rows, orig_rows_map, updated_fields)
            write_diff_csv(diff_path, diffs)
            break

        usage.add(p_tok, c_tok, t_tok)
        batch_updates, batch_diffs = _apply_batch_patches(
            batch_row_nums, batch_rows_map, orig_rows_map, patches
        )
        for rn, fdict in batch_updates.items():
            updated_fields.setdefault(rn, {}).update(fdict)
        diffs.extend(batch_diffs)
        completed_rows.extend(batch_row_nums)
        completed_set.update(batch_row_nums)

        b_applied = sum(1 for d in batch_diffs if d.status == "llm")
        b_skipped = sum(1 for d in batch_diffs if d.status.startswith("skipped_"))
        b_rejected = sum(1 for d in batch_diffs if d.status.startswith("llm_rejected:"))
        print(
            f"  patches: applied={b_applied}, skipped={b_skipped}, rejected={b_rejected} | "
            f"batch_tokens(p={p_tok}, c={c_tok}, t={t_tok}) | "
            f"total_tokens(p={usage.prompt_tokens}, c={usage.completion_tokens}, t={usage.total_tokens})"
        )

        save_checkpoint(
            checkpoint_path,
            input_path=input_path,
            selected_rows=selected_rows,
            completed_rows=completed_rows,
            usage=usage,
            updated_fields=updated_fields,
            diffs=diffs,
            stopped_reason=None,
        )
        write_output_csv(output_path, selected_rows, orig_rows_map, updated_fields)
        write_diff_csv(diff_path, diffs)

        if b_idx < len(batches) - 1 and sleep_seconds > 0 and not mock:
            sleep_fn(sleep_seconds)

    # Ensure outputs exist even if all selected rows were already completed on resume.
    if not batches:
        write_output_csv(output_path, selected_rows, orig_rows_map, updated_fields)
        write_diff_csv(diff_path, diffs)

    applied_count = sum(1 for d in diffs if d.status == "llm")
    skipped_count = sum(1 for d in diffs if d.status.startswith("skipped_"))
    rejected_count = sum(1 for d in diffs if d.status.startswith("llm_rejected:"))

    tab_diffs = [d for d in diffs if d.tab_context in ("field", "row")]
    if tab_diffs:
        print(f"\n[Tab-row patches summary] count={len(tab_diffs)}")
        for d in tab_diffs:
            print(
                f"  row={d.row_num} field={d.field} tab={d.tab_context} "
                f"status={d.status} old={d.old!r} new={d.new!r} reason={d.reason!r}"
            )

    print(
        f"\nDone: selected={len(selected_rows)}, completed={len(completed_rows)}, "
        f"applied={applied_count}, skipped={skipped_count}, rejected={rejected_count}, "
        f"tokens(prompt={usage.prompt_tokens}, completion={usage.completion_tokens}, "
        f"total={usage.total_tokens}), stopped_reason={stopped_reason}"
    )

    return RunResult(
        selected_rows=selected_rows,
        completed_rows=completed_rows,
        applied_count=applied_count,
        skipped_count=skipped_count,
        rejected_count=rejected_count,
        stopped_reason=stopped_reason,
        usage=usage,
        diffs=diffs,
    )
