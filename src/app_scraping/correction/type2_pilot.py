"""Offline Stage 2B pilot runner for Type 2 (20 questions + 4 cases, 18 pages).

Pipeline:
1. Read-only sealed source verification (`type2_source.read_type2_source`).
2. `SAFE_SHARED_RULES` + `PROMOTED_TYPE2_RULES` (image-verified exact scope only).
3. Local crop re-OCR (`type2_reocr.run_pilot_anomaly_reocr`).
4. UID/hash/image-bound targeted question patches & verified case table repairs.
5. Deduplicated P0/P1/stats-only review queue (`faint_ink` & `roman_verification_inconclusive` in P0).
6. Optional 11-batch `qwen3.8-27b` online pilot (`--run-qwen`) or offline replay (`--replay-qwen`).
7. Standard `Type2.xlsx` + `Type2-readable.xlsx` published to `delivery/Type2-corrected/<run-id>/`.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .type2_exports import (
    build_qwen_pilot_dry_run,
    build_readable_workbook_data,
    build_standard_workbook_data,
    write_readable_xlsx,
    write_review_csv,
    write_standard_xlsx,
)
from .type2_image_patches import (
    VERIFIED_NO_CHANGE_NOTES,
    apply_image_verified_case_table_repairs,
    apply_image_verified_question_patches,
    apply_post_qwen_image_verified_case_patches,
)
from .type2_qwen import run_pilot_qwen
from .type2_reocr import run_pilot_anomaly_reocr
from .type2_review import build_review_queue
from .type2_rules import (
    PILOT_CASE_UIDS,
    PILOT_QUESTION_NUMBERS,
    apply_case_rules,
    apply_question_rules,
    case_version_key,
    classify_cross_page_table_pair,
    rule_policy_summary,
)
from .type2_source import read_type2_source
from .validation import CORRECTION_ROOT, TYPE2_CORRECTION_DELIVERY, check_work_outputs


def _write_json(path: Path, value: Any) -> None:
    check_work_outputs(path, delivery=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, entries: Sequence[Dict[str, Any]]) -> None:
    check_work_outputs(path, delivery=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def _build_resolved_keys(src) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    for q in src.questions:
        if q["number"] == 177:
            resolved[f"question|{q['uid']}|real_answer_description|unreadable_character"] = "image_verified:img_verified_q177_box_dan"
    for ck in src.cases:
        uid = ck[0]
        ver = case_version_key(ck)
        if uid.startswith("case-b996c19b3"):
            resolved[f"case|{uid}|{ver}|3|table:T1:r2c8|empty_cell"] = "image_verified_blank"
            resolved[f"case|{uid}|{ver}|3|table:T1:r2c8|possible_missing_cell"] = "image_verified_blank"
        elif uid.startswith("case-e79d514b5"):
            resolved[f"case|{uid}|{ver}|2-3|T2->T1|col_mismatch"] = "crop_reocr:2x8_restored"
        elif uid.startswith("case-e32dba81b"):
            resolved[f"case|{uid}|{ver}|6|table:T3:unassigned|HK$80,000現金一"] = "crop_reocr:reassigned_r2c5_r2c6"
            for r, c in ((2, 5), (2, 6), (3, 5), (4, 5), (4, 6), (5, 5)):
                resolved[f"case|{uid}|{ver}|6|table:T3:r{r}c{c}|empty_cell"] = (
                    "crop_reocr:HK$80,000現金" if (r, c) == (2, 5) else "crop_reocr:dash_symbol"
                )
    return resolved


def run_pilot(
    *,
    data_root: Path,
    delivery_source: Path,
    run_id: str = "type2-stage2b-pilot-v2",
    work_root: Path = CORRECTION_ROOT,
    delivery_root: Path = TYPE2_CORRECTION_DELIVERY,
    with_reocr: bool = True,
    reocr_reuse_dir: Optional[Path] = None,
    with_xlsx: bool = True,
    run_qwen: bool = False,
    replay_qwen_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    work_dir = work_root / run_id
    out_dir = delivery_root / run_id
    check_work_outputs(work_dir, out_dir, delivery=True)

    src = read_type2_source(data_root, delivery_source)
    case_labels = {
        ck: json.loads(Path(pages[0]["ocr"]["path"]).read_text(encoding="utf-8"))["case_label"]
        for ck, pages in src.cases.items()
    }

    pilot_q_nums = set(PILOT_QUESTION_NUMBERS)
    pilot_c_uids = set(PILOT_CASE_UIDS)
    pilot_questions_raw = [q for q in src.questions if q["number"] in pilot_q_nums]
    pilot_q_uids = {q["uid"] for q in pilot_questions_raw}
    pilot_cases_raw = {ck: pages for ck, pages in src.cases.items() if ck[0] in pilot_c_uids}

    # Step 1: Apply SAFE_SHARED_RULES + PROMOTED_TYPE2_RULES (no unpromoted candidates).
    pilot_q_ruled, q_rule_patches = [], []
    q_cand_previews = []
    for q in pilot_questions_raw:
        q_r, ps_r = apply_question_rules(q, include_promoted=True, include_candidates=False)
        _, ps_all = apply_question_rules(q, include_promoted=True, include_candidates=True)
        pilot_q_ruled.append(q_r)
        q_rule_patches.extend(p.to_dict() for p in ps_r)
        q_cand_previews.extend(p.to_dict() for p in ps_all if p.tier == "candidate_verified")

    pilot_c_ruled, c_rule_patches = {}, []
    c_cand_previews = []
    cross_page_report = []
    for ck, pages in pilot_cases_raw.items():
        pages_r, ps_r = apply_case_rules(ck, pages, include_promoted=True, include_candidates=False)
        _, ps_all = apply_case_rules(ck, pages, include_promoted=True, include_candidates=True)
        pilot_c_ruled[ck] = pages_r
        c_rule_patches.extend(p.to_dict() for p in ps_r)
        c_cand_previews.extend(p.to_dict() for p in ps_all if p.tier == "candidate_verified")
        prev_dt = None
        for pg in pages:
            dts = [t for t in pg["tables"] if t.get("kind") == "table"]
            if dts and prev_dt is not None and prev_dt[0] == pg["page"] - 1:
                pt, ct_ = prev_dt[1], dts[0]
                cross_page_report.append({
                    "case_uid": ck[0], "case_label": case_labels[ck],
                    "prev_page": prev_dt[0], "curr_page": pg["page"],
                    "prev_shape": f"{pt['row_count']}x{pt['column_count']}",
                    "curr_shape": f"{ct_['row_count']}x{ct_['column_count']}",
                    "classification": classify_cross_page_table_pair(pt, ct_),
                })
            prev_dt = (pg["page"], dts[-1]) if dts else None

    # Step 2: Crop re-OCR (reuse verified pilot re-OCR JSON if supplied, else run locally).
    reocr_results: Dict[str, Any] = {"tables": {}, "cells": {}, "questions": {}}
    if reocr_reuse_dir is not None and (reocr_reuse_dir / "reocr_summary.json").exists():
        reocr_results = json.loads((reocr_reuse_dir / "reocr_summary.json").read_text(encoding="utf-8"))
    elif with_reocr:
        reocr_results = run_pilot_anomaly_reocr(src, work_dir / "reocr")
        _write_json(work_dir / "reocr" / "reocr_summary.json", reocr_results)

    # Step 3: Apply image-evidence-bound targeted question patches & case table repairs.
    pilot_q_pre_qwen, q_img_patches = apply_image_verified_question_patches(pilot_q_ruled)
    pilot_c_pre_qwen, c_img_patches = apply_image_verified_case_table_repairs(pilot_c_ruled, reocr_results)

    # Persist exact pre-Qwen input snapshot (zero API call needed to inspect or replay!).
    _write_json(work_dir / "pre_qwen_input.json", {
        "questions": pilot_q_pre_qwen,
        "cases": {f"{ck[0]}|{ck[1]}|{ck[2]}": pages for ck, pages in pilot_c_pre_qwen.items()},
        "verified_no_change_notes": list(VERIFIED_NO_CHANGE_NOTES),
    })

    # Step 4: Optional 11-batch Qwen online run or offline replay on pre-Qwen cleaned state.
    qwen_summary: Dict[str, Any] = {"mode": "not_run", "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, "decisions": []}
    pilot_q_final = pilot_q_pre_qwen
    pilot_c_final = pilot_c_pre_qwen
    c_post_qwen_img_patches = []
    if run_qwen or replay_qwen_dir is not None:
        qwen_res = run_pilot_qwen(
            pilot_q_pre_qwen,
            pilot_c_pre_qwen,
            work_dir / "qwen_pilot",
            replay_dir=replay_qwen_dir,
        )
        pilot_q_final = qwen_res["questions"]
        pilot_c_final = qwen_res["cases"]
        pilot_c_final, c_post_qwen_img_patches = apply_post_qwen_image_verified_case_patches(pilot_c_final)
        qwen_summary = {
            "mode": qwen_res["mode"],
            "completed_batches": qwen_res["completed_batches"],
            "total_batches": qwen_res["total_batches"],
            "usage": qwen_res["usage"],
            "stopped_reason": qwen_res["stopped_reason"],
            "decisions": qwen_res["decisions"],
            "applied": sum(1 for d in qwen_res["decisions"] if d["status"] == "applied"),
            "skipped": sum(1 for d in qwen_res["decisions"] if str(d["status"]).startswith("skipped_")),
            "rejected": sum(1 for d in qwen_res["decisions"] if str(d["status"]).startswith("rejected:")),
        }

    # Step 5: Updated deduplicated P0/P1/stats-only review queue (faint_ink & roman_verification_inconclusive in P0!).
    resolved_keys = _build_resolved_keys(src)
    full_queue, full_review_summary = build_review_queue(src, resolved_keys=resolved_keys)
    pilot_queue, pilot_review_summary = build_review_queue(
        src, resolved_keys=resolved_keys, question_scope_uids=pilot_q_uids, case_scope_uids=pilot_c_uids
    )

    dry_run = build_qwen_pilot_dry_run(pilot_q_pre_qwen, pilot_c_pre_qwen, case_labels)
    all_changes = [
        *q_rule_patches,
        *[p.to_dict() for p in q_img_patches],
        *c_rule_patches,
        *[p.to_dict() for p in c_img_patches],
        *[d for d in qwen_summary["decisions"] if d.get("status") == "applied"],
        *[p.to_dict() for p in c_post_qwen_img_patches],
    ]

    _write_jsonl(work_dir / "changes.jsonl", all_changes)
    _write_jsonl(work_dir / "candidate_preview.jsonl", [*q_cand_previews, *c_cand_previews])
    _write_json(work_dir / "verified_no_change_notes.json", list(VERIFIED_NO_CHANGE_NOTES))
    _write_json(work_dir / "review_summary_full.json", full_review_summary)
    _write_json(work_dir / "review_summary_pilot.json", pilot_review_summary)
    _write_json(work_dir / "qwen_pilot_dry_run.json", dry_run)
    write_review_csv(work_dir / "review_queue_full.csv", full_queue)
    write_review_csv(work_dir / "review_queue_pilot.csv", pilot_queue)

    # Independent delivery folder (never touches delivery/Type2/).
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "changes.jsonl", all_changes)
    write_review_csv(out_dir / "review_queue.csv", pilot_queue)
    _write_json(out_dir / "review_summary.json", pilot_review_summary)
    _write_json(out_dir / "qwen_pilot_dry_run.json", dry_run)
    _write_json(out_dir / "verified_no_change_notes.json", list(VERIFIED_NO_CHANGE_NOTES))

    chg_q = collections.Counter(p["question_uid"] for p in [*q_rule_patches, *[x.to_dict() for x in q_img_patches]] if p["status"] == "applied")
    chg_c = collections.Counter(p["case_uid"] for p in [*c_rule_patches, *[x.to_dict() for x in c_img_patches], *[x.to_dict() for x in c_post_qwen_img_patches]] if p["status"] == "applied")
    chg_p = collections.Counter((p["case_uid"], p["page"]) for p in [*c_rule_patches, *[x.to_dict() for x in c_img_patches], *[x.to_dict() for x in c_post_qwen_img_patches]] if p["status"] == "applied")
    for d in qwen_summary["decisions"]:
        if d.get("status") == "applied":
            if d.get("kind") == "question":
                chg_q[d["target_id"]] += 1
            elif d.get("kind") == "case":
                parts = str(d["target_id"]).split(":")
                if len(parts) >= 2 and parts[1].startswith("p") and parts[1][1:].isdigit():
                    chg_c[parts[0]] += 1
                    chg_p[(parts[0], int(parts[1][1:]))] += 1

    rev_q = collections.Counter(i["entity_uid"] for i in pilot_queue if i["entity_kind"] == "question" and i["resolution"] == "open")
    rev_c = collections.Counter(i["entity_uid"] for i in pilot_queue if i["entity_kind"] == "case" and i["resolution"] == "open")
    rev_p = collections.Counter(
        (i["entity_uid"], int(str(i["page"]).split("->")[0]))
        for i in pilot_queue
        if i["entity_kind"] == "case" and i["resolution"] == "open" and str(i["page"]).split("->")[0].isdigit()
    )
    top_prio_q: Dict[str, str] = {}
    for i in pilot_queue:
        if i["entity_kind"] == "question" and i["resolution"] == "open":
            prev = top_prio_q.get(i["entity_uid"], "P9")
            if i["priority"] < prev:
                top_prio_q[i["entity_uid"]] = i["priority"]

    if with_xlsx:
        std_data = build_standard_workbook_data(
            pilot_q_final, pilot_c_final, case_labels,
            dict(rev_q), dict(rev_c), dict(rev_p), out_dir,
        )
        write_standard_xlsx(out_dir / "Type2.xlsx", std_data)
        read_data = build_readable_workbook_data(
            pilot_q_final, pilot_c_final, case_labels,
            dict(chg_q), dict(chg_c), dict(chg_p),
            dict(rev_q), dict(rev_c), dict(rev_p), top_prio_q,
        )
        write_readable_xlsx(out_dir / "Type2-readable.xlsx", read_data)

    provenance = {
        "run_id": run_id,
        "mode": "stage2b_pilot_online" if run_qwen else ("stage2b_pilot_replay" if replay_qwen_dir else "stage2b_pilot_offline_ready"),
        "online_api_called": bool(run_qwen),
        "ledger_sha256": src.ledger_sha256,
        "pilot_questions": len(pilot_q_final),
        "pilot_cases": len(pilot_c_final),
        "pilot_case_pages": sum(map(len, pilot_c_final.values())),
        "rule_policy": rule_policy_summary(),
        "rule_applied_q": len([p for p in q_rule_patches if p["status"] == "applied"]),
        "rule_applied_c": len([p for p in c_rule_patches if p["status"] == "applied"]),
        "image_patches_q": len(q_img_patches),
        "image_repairs_c": len(c_img_patches),
        "image_patches_post_qwen_c": len(c_post_qwen_img_patches),
        "qwen": {k: v for k, v in qwen_summary.items() if k != "decisions"},
        "full_review_summary": full_review_summary,
        "pilot_review_summary": pilot_review_summary,
        "cross_page_report": cross_page_report,
        "work_dir": str(work_dir),
        "delivery_dir": str(out_dir),
    }
    _write_json(work_dir / "provenance.json", provenance)
    _write_json(out_dir / "provenance.json", provenance)
    return provenance


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/production"))
    parser.add_argument("--delivery-source", type=Path, default=Path("delivery/Type2"))
    parser.add_argument("--run-id", default="type2-stage2b-pilot-v2")
    parser.add_argument("--reocr-reuse-dir", type=Path, default=None)
    parser.add_argument("--skip-reocr", action="store_true")
    parser.add_argument("--skip-xlsx", action="store_true")
    parser.add_argument("--run-qwen", action="store_true")
    parser.add_argument("--replay-qwen", type=Path, default=None)
    args = parser.parse_args(argv)
    result = run_pilot(
        data_root=args.data_root,
        delivery_source=args.delivery_source,
        run_id=args.run_id,
        reocr_reuse_dir=args.reocr_reuse_dir,
        with_reocr=not args.skip_reocr,
        with_xlsx=not args.skip_xlsx,
        run_qwen=args.run_qwen,
        replay_qwen_dir=args.replay_qwen,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
