"""Stage 2C full Type 2 correction pipeline (424 Qs + 31 deduplicated cases / 121 PDF pages).

Features:
- Reuses verified Stage 2B pilot (20 Qs + 4 cases / 18 pages) after strict SHA256 validation.
- Applies `SAFE_SHARED_RULES` + `PROMOTED_TYPE2_RULES`, local crop re-OCR & cross-verification
  for the remaining 27 cases, and all SHA256-bound image-verified patches (including `c-04`
  `標的18樓B室` and `c-07` `重大收購`).
- Schedules ONLY the remaining 404 Qs + 27 cases (103 pages) using short batch-local IDs,
  omitted default `readonly:false`, <=20-char Stage 2C prompt, atomic checkpointing, and a
  500,000-token hard cap on NEW online calls.
- Exports `Type2.xlsx`, `Type2-readable.xlsx`, all 31 case Markdown documents (`cases/.../ocr.md`
  + per-page `page.md` + `cases/INDEX.md`), `changes.jsonl`, `review_queue.csv`, `provenance.json`
  strictly under `delivery/Type2-corrected/<run-id>/`.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..case_ocr import markdown
from .type2_exports import (
    _page_for_markdown,
    build_readable_workbook_data,
    build_standard_workbook_data,
    write_readable_xlsx,
    write_review_csv,
    write_standard_xlsx,
)
from .type2_image_patches import (
    PILOT_POST_QWEN_CASE_IMAGE_PATCHES,
    STAGE2C_EXTRA_PILOT_CASE_PATCHES,
    STAGE2C_POST_QWEN_CASE_PATCHES,
    STAGE2C_POST_QWEN_QUESTION_PATCHES,
    apply_image_verified_case_table_repairs,
    apply_image_verified_question_patches,
    apply_post_qwen_image_verified_case_patches,
)
from .type2_pilot import _build_resolved_keys as _build_pilot_resolved_keys
from .type2_qwen_v2 import (
    DEFAULT_MAX_NEW_TOKENS_BUDGET,
    PROMPT_SHA256_2C,
    PROMPT_VERSION_2C,
    build_case_batch_prompt_2c,
    build_question_batch_prompt_2c,
    build_stage2c_schedule,
    reapply_canonical_decisions,
    run_stage2c_qwen,
    verify_and_extract_2b_pilot_reuse,
)
from .type2_reocr_full import apply_full_reocr_table_and_cell_repairs, run_full_non_pilot_reocr
from .type2_review import build_review_queue
from .type2_rules import (
    apply_case_rules,
    apply_question_rules,
    case_version_key,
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


def _export_case_markdown_docs(
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    case_labels: Dict[Tuple[str, str, str], str],
    out_dir: Path,
) -> Dict[str, Any]:
    """Export all 31 corrected case Markdown bundles (full doc + per-page + INDEX.md)."""
    index_lines = ["# Type 2 校訂版共享案例文檔索引", ""]
    doc_count = 0
    page_count = 0
    for idx, (ck, pages) in enumerate(cases.items(), start=1):
        uid, cap, ocr = ck
        label = case_labels[ck]
        case_dir = out_dir / "cases" / uid / cap / ocr
        md_pages = [_page_for_markdown(pg) for pg in pages]
        full_md = markdown({"case_label": label, "case_key": uid, "pages": md_pages})
        check_work_outputs(case_dir / "ocr.md", delivery=True)
        (case_dir / "ocr.md").parent.mkdir(parents=True, exist_ok=True)
        (case_dir / "ocr.md").write_text(full_md, encoding="utf-8")
        doc_count += 1
        for pg, mpg in zip(pages, md_pages):
            pnum = pg["page"]
            p_path = case_dir / "pages" / f"page-{pnum:03d}" / "page.md"
            p_path.parent.mkdir(parents=True, exist_ok=True)
            p_path.write_text(markdown({"case_label": label, "case_key": uid, "pages": [mpg]}), encoding="utf-8")
            page_count += 1
        rel = f"{uid}/{cap}/{ocr}/ocr.md"
        index_lines.append(f"{idx}. [{label}]({rel}) — {len(pages)} 頁 (`{uid}`)")
    idx_path = out_dir / "cases" / "INDEX.md"
    check_work_outputs(idx_path, delivery=True)
    idx_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return {"case_docs": doc_count, "page_docs": page_count, "index_md": str(idx_path)}


def build_stage2c_dry_run(
    questions: Sequence[Dict[str, Any]],
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    case_labels: Dict[Tuple[str, str, str], str],
    reused_pilot: Dict[str, Any],
    *,
    batch_size_q: int = 5,
    pages_per_batch_c: int = 3,
    max_new_total_tokens: int = DEFAULT_MAX_NEW_TOKENS_BUDGET,
) -> Dict[str, Any]:
    """Compute exact Stage 2C batch schedule and token estimate from real short-ID prompts."""
    schedule = build_stage2c_schedule(
        questions, cases,
        exclude_q_uids=reused_pilot["pilot_q_uids"],
        exclude_case_uids=reused_pilot["pilot_case_uids"],
        batch_size_q=batch_size_q,
        pages_per_batch_c=pages_per_batch_c,
    )
    q_batches = [x for x in schedule if x[1] == "question"]
    c_batches = [x for x in schedule if x[1] == "case"]

    # Measure exact user_prompt chars with Stage 2C short-ID + omitted readonly:false formatting.
    # Scale using measured Stage 2B pilot prompt token/char ratios (Q: 9095/11588=0.7849, C: 59033/89281=0.6612).
    q_prompt_chars = 0
    q_sys_overhead = len(q_batches) * 420
    q_batch_meta = []
    for bid, _k, qs in q_batches:
        up, smap, _ = build_question_batch_prompt_2c(qs)
        q_prompt_chars += len(up)
        q_batch_meta.append({"batch_id": bid, "count": len(qs), "chars": len(up), "short_ids": list(smap.keys())})

    c_prompt_chars = 0
    c_sys_overhead = len(c_batches) * 460
    c_batch_meta = []
    for bid, _k, (ck, chunk) in c_batches:
        up, smap, _ = build_case_batch_prompt_2c(ck[0], chunk)
        c_prompt_chars += len(up)
        c_batch_meta.append({
            "batch_id": bid, "case_uid": ck[0], "case_label": case_labels[ck],
            "pages": [p["page"] for p in chunk], "chars": len(up), "items": len(smap),
        })

    est_q_prompt = int(round(q_prompt_chars * 0.79)) + q_sys_overhead
    est_c_prompt = int(round(c_prompt_chars * 0.67)) + c_sys_overhead
    est_q_comp = len(q_batches) * 155  # pilot avg 614/4
    est_c_comp = len(c_batches) * 420  # pilot avg 2942/7
    est_new_total = est_q_prompt + est_c_prompt + est_q_comp + est_c_comp

    return {
        "mode": "stage2c_dry_run_offline_no_api_call",
        "model": "qwen3.8-27b",
        "prompt_version": PROMPT_VERSION_2C,
        "system_prompt_sha256": PROMPT_SHA256_2C,
        "short_id_mode": True,
        "omit_readonly_false": True,
        "max_new_total_tokens": max_new_total_tokens,
        "reused_2b": {
            "source_run_id": reused_pilot["source_run_id"],
            "questions": len(reused_pilot["pilot_q_uids"]),
            "cases": len(reused_pilot["pilot_case_uids"]),
            "pages": reused_pilot["pilot_case_pages"],
            "batches": len(reused_pilot["reused_batches"]),
            "tokens_already_spent": reused_pilot["reused_usage"]["total_tokens"],
        },
        "new_question_batches": {
            "count": len(q_batches),
            "questions": sum(len(x[2]) for x in q_batches),
            "batch_size": batch_size_q,
            "user_prompt_chars": q_prompt_chars,
            "est_prompt_tokens": est_q_prompt,
            "est_completion_tokens": est_q_comp,
            "est_total_tokens": est_q_prompt + est_q_comp,
        },
        "new_case_batches": {
            "count": len(c_batches),
            "cases": len({x[2][0][0] for x in c_batches}),
            "pages": sum(len(x[2][1]) for x in c_batches),
            "pages_per_batch": pages_per_batch_c,
            "user_prompt_chars": c_prompt_chars,
            "est_prompt_tokens": est_c_prompt,
            "est_completion_tokens": est_c_comp,
            "est_total_tokens": est_c_prompt + est_c_comp,
        },
        "total_new_requests": len(schedule),
        "est_new_total_tokens": est_new_total,
        "budget_headroom_tokens": max_new_total_tokens - est_new_total,
        "sample_question_batches": q_batch_meta[:3],
        "sample_case_batches": c_batch_meta[:3],
    }


def _collect_full_resolved_keys(src, full_reocr: Dict[str, Any], full_repair_events: Sequence[Any]) -> Dict[str, str]:
    resolved = _build_pilot_resolved_keys(src)
    resolved.update(full_reocr.get("resolved_keys", {}))
    # Mark unassigned_line & matching ambiguous_cell resolved for every table successfully restored.
    for ev in full_repair_events:
        if ev.rule_name == "crop_reocr_unassigned_table_restore":
            uid, ver, pnum, tid = ev.case_uid, case_version_key((ev.case_uid, ev.capture_version, ev.ocr_version)), ev.page, ev.target_id
            raw_entry = next(
                (v for v in full_reocr.get("tables", {}).values() if v["case_uid"] == uid and v["page"] == pnum and v["table_id"] == tid),
                None,
            )
            if raw_entry:
                for u in raw_entry.get("original_unassigned", ()):
                    utxt = (u.get("text") if isinstance(u, dict) else str(u))[:80]
                    resolved[f"case|{uid}|{ver}|{pnum}|table:{tid}:unassigned|{utxt}"] = "crop_reocr_table_restored"
                    lid = u.get("line_id") if isinstance(u, dict) else None
                    if lid:
                        resolved[f"case|{uid}|{ver}|{pnum}|lines:{lid}|ambiguous_cell"] = "crop_reocr_table_restored"
    # Mark verified post-Qwen format anomalies and filled empty cell resolved.
    for ck in src.cases:
        uid, ver = ck[0], case_version_key(ck)
        if uid.startswith("case-dd17699a3"):
            resolved[f"case|{uid}|{ver}|2|lines:p002-l059|amount_format"] = "image_verified_assignment_and_amount"
            resolved[f"case|{uid}|{ver}|3|lines:p003-l017|document_id_format"] = "image_verified_doc_id:HK9606280050"
        elif uid.startswith("case-5dc902a98"):
            resolved[f"case|{uid}|{ver}|2|lines:p002-l058,p002-l059|amount_format"] = "image_verified_amount:HK$3,180,000,000"
        elif uid.startswith("case-b607f84f3"):
            resolved[f"case|{uid}|{ver}|3|table:T2:r4c4|empty_cell"] = "image_verified_filled"
    return resolved


def run_stage2c(
    *,
    data_root: Path,
    delivery_source: Path,
    run_id: str = "type2-stage2c-full-v1",
    pilot_dir: Path = CORRECTION_ROOT / "type2-stage2b-pilot-v2",
    pilot_reocr_dir: Path = CORRECTION_ROOT / "type2-stage2b-pilot" / "reocr",
    work_root: Path = CORRECTION_ROOT,
    delivery_root: Path = TYPE2_CORRECTION_DELIVERY,
    reuse_full_reocr: bool = True,
    with_xlsx: bool = True,
    run_qwen: bool = False,
    replay_qwen_dir: Optional[Path] = None,
    max_new_total_tokens: int = DEFAULT_MAX_NEW_TOKENS_BUDGET,
) -> Dict[str, Any]:
    work_dir = work_root / run_id
    out_dir = delivery_root / run_id
    check_work_outputs(work_dir, out_dir, delivery=True)

    src = read_type2_source(data_root, delivery_source)
    case_labels = {
        ck: json.loads(Path(pages[0]["ocr"]["path"]).read_text(encoding="utf-8"))["case_label"]
        for ck, pages in src.cases.items()
    }

    # Step 1: Deterministic rules (SAFE_SHARED_RULES + PROMOTED_TYPE2_RULES) on ALL 424 Qs + 31 cases.
    q_ruled, q_rule_patches = [], []
    for q in src.questions:
        qr, ps = apply_question_rules(q, include_promoted=True, include_candidates=False)
        q_ruled.append(qr)
        q_rule_patches.extend(p.to_dict() for p in ps)

    c_ruled, c_rule_patches = {}, []
    for ck, pages in src.cases.items():
        pr, ps = apply_case_rules(ck, pages, include_promoted=True, include_candidates=False)
        c_ruled[ck] = pr
        c_rule_patches.extend(p.to_dict() for p in ps)

    # Step 2: Load pilot re-OCR (4 cases) + run/load full local re-OCR (27 remaining cases).
    pilot_reocr = json.loads((pilot_reocr_dir / "reocr_summary.json").read_text(encoding="utf-8"))
    full_reocr_path = work_dir / "reocr" / "reocr_full_summary.json"
    if reuse_full_reocr and full_reocr_path.exists():
        full_reocr = json.loads(full_reocr_path.read_text(encoding="utf-8"))
    else:
        full_reocr = run_full_non_pilot_reocr(src, work_dir / "reocr")
        _write_json(full_reocr_path, full_reocr)

    # Step 3: Apply image-verified question patches + pilot table repairs + 27-case re-OCR repairs.
    q_pre_qwen, q_img_patches = apply_image_verified_question_patches(q_ruled)
    c_after_pilot_tbl, c_pilot_img_patches = apply_image_verified_case_table_repairs(c_ruled, pilot_reocr)
    c_pre_qwen, c_full_reocr_patches = apply_full_reocr_table_and_cell_repairs(c_after_pilot_tbl, full_reocr)

    # Step 4: Strictly verify and extract reusable Stage 2B pilot AI decisions (20 Qs + 4 cases).
    reused_pilot = verify_and_extract_2b_pilot_reuse(q_pre_qwen, c_pre_qwen, pilot_dir)

    # Step 5: Compute & save dry-run plan (ZERO API calls).
    dry_run = build_stage2c_dry_run(
        q_pre_qwen, c_pre_qwen, case_labels, reused_pilot,
        max_new_total_tokens=max_new_total_tokens,
    )
    _write_json(work_dir / "dry_run_2c.json", dry_run)
    _write_json(work_dir / "pre_qwen_full_input.json", {
        "questions": q_pre_qwen,
        "cases": {f"{ck[0]}|{ck[1]}|{ck[2]}": pages for ck, pages in c_pre_qwen.items()},
        "reused_2b_summary": {k: v for k, v in reused_pilot.items() if k != "reused_decisions"},
    })

    # Step 6: Execute Qwen (new 404 Qs + 27 cases ONLY) or replay, else apply 2B reused decisions for offline preview.
    qwen_summary: Dict[str, Any]
    new_qwen_applied: List[Dict[str, Any]] = []
    if run_qwen or replay_qwen_dir is not None:
        qwen_res = run_stage2c_qwen(
            q_pre_qwen, c_pre_qwen, work_dir / "qwen_full",
            reused_pilot=reused_pilot,
            max_new_total_tokens=max_new_total_tokens,
            replay_dir=replay_qwen_dir,
        )
        q_final = qwen_res["questions"]
        c_final = qwen_res["cases"]
        new_qwen_applied = [d for d in qwen_res["new_decisions"] if d.get("status") == "applied"]
        qwen_summary = {
            "mode": qwen_res["mode"],
            "completed_new_batches": len(qwen_res["completed_batches"]),
            "total_new_batches": qwen_res["total_new_batches"],
            "reused_2b_usage": qwen_res["reused_2b_usage"],
            "new_usage": qwen_res["new_usage"],
            "combined_usage": qwen_res["combined_usage"],
            "stopped_reason": qwen_res["stopped_reason"],
            "new_applied": len(new_qwen_applied),
            "new_skipped": sum(1 for d in qwen_res["new_decisions"] if str(d.get("status", "")).startswith("skipped_")),
            "new_rejected": sum(1 for d in qwen_res["new_decisions"] if str(d.get("status", "")).startswith("rejected:")),
            "reused_2b_applied": sum(1 for d in reused_pilot["reused_decisions"] if d.get("status") == "applied"),
            "reused_2b_rejected": sum(1 for d in reused_pilot["reused_decisions"] if str(d.get("status", "")).startswith("rejected:")),
        }
    else:
        q_final = [json.loads(json.dumps(q, ensure_ascii=False)) for q in q_pre_qwen]
        for orig, copied in zip(q_pre_qwen, q_final):
            if isinstance(orig.get("case"), tuple):
                copied["case"] = tuple(orig["case"])
        c_final = {ck: json.loads(json.dumps(pages, ensure_ascii=False)) for ck, pages in c_pre_qwen.items()}
        reapply_canonical_decisions(q_final, c_final, reused_pilot["reused_decisions"])
        qwen_summary = {
            "mode": "dry_run_offline_only",
            "completed_new_batches": 0,
            "total_new_batches": dry_run["total_new_requests"],
            "reused_2b_usage": reused_pilot["reused_usage"],
            "new_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "combined_usage": reused_pilot["reused_usage"],
            "stopped_reason": None,
            "reused_2b_applied": sum(1 for d in reused_pilot["reused_decisions"] if d.get("status") == "applied"),
            "reused_2b_rejected": sum(1 for d in reused_pilot["reused_decisions"] if str(d.get("status", "")).startswith("rejected:")),
        }

    # Step 7: Apply all post-Qwen image-verified patches (4 pilot + 18 Stage 2C case + 5 Stage 2C question).
    q_post_img_patches = []
    if run_qwen or replay_qwen_dir is not None:
        q_final, q_post_img_patches = apply_image_verified_question_patches(q_final, STAGE2C_POST_QWEN_QUESTION_PATCHES)
        post_specs = (*PILOT_POST_QWEN_CASE_IMAGE_PATCHES, *STAGE2C_EXTRA_PILOT_CASE_PATCHES, *STAGE2C_POST_QWEN_CASE_PATCHES)
    else:
        post_specs = (*PILOT_POST_QWEN_CASE_IMAGE_PATCHES, *STAGE2C_EXTRA_PILOT_CASE_PATCHES)
    c_final, c_post_img_patches = apply_post_qwen_image_verified_case_patches(c_final, post_specs)

    # Step 8: Deduplicated review queue with full re-OCR & cross-verification resolutions applied.
    resolved_keys = _collect_full_resolved_keys(src, full_reocr, c_full_reocr_patches)
    full_queue, full_review_summary = build_review_queue(src, resolved_keys=resolved_keys)
    open_items = [r for r in full_queue if r["resolution"] == "open"]
    full_review_summary["open_total"] = len(open_items)
    full_review_summary["resolved_total"] = len(full_queue) - len(open_items)
    full_review_summary["open_by_priority"] = dict(collections.Counter(r["priority"] for r in open_items))
    full_review_summary["open_by_code"] = dict(collections.Counter(r["codes"] for r in open_items).most_common())

    reused_applied = [d for d in reused_pilot["reused_decisions"] if d.get("status") == "applied"]
    all_changes = [
        *q_rule_patches,
        *[p.to_dict() for p in q_img_patches],
        *c_rule_patches,
        *[p.to_dict() for p in c_pilot_img_patches],
        *[p.to_dict() for p in c_full_reocr_patches],
        *reused_applied,
        *new_qwen_applied,
        *[p.to_dict() for p in q_post_img_patches],
        *[p.to_dict() for p in c_post_img_patches],
    ]

    _write_jsonl(work_dir / "changes.jsonl", all_changes)
    write_review_csv(work_dir / "review_queue_full.csv", full_queue)
    _write_json(work_dir / "review_summary_full.json", full_review_summary)

    # Independent delivery output under delivery/Type2-corrected/<run-id>/
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "changes.jsonl", all_changes)
    write_review_csv(out_dir / "review_queue.csv", full_queue)
    _write_json(out_dir / "review_summary.json", full_review_summary)
    _write_json(out_dir / "dry_run_2c.json", dry_run)
    case_doc_meta = _export_case_markdown_docs(c_final, case_labels, out_dir)

    chg_q = collections.Counter(p["question_uid"] for p in [*q_rule_patches, *[x.to_dict() for x in q_img_patches], *[x.to_dict() for x in q_post_img_patches]] if p["status"] == "applied")
    chg_c = collections.Counter(p["case_uid"] for p in [*c_rule_patches, *[x.to_dict() for x in c_pilot_img_patches], *[x.to_dict() for x in c_full_reocr_patches], *[x.to_dict() for x in c_post_img_patches]] if p["status"] == "applied")
    chg_p = collections.Counter((p["case_uid"], p["page"]) for p in [*c_rule_patches, *[x.to_dict() for x in c_pilot_img_patches], *[x.to_dict() for x in c_full_reocr_patches], *[x.to_dict() for x in c_post_img_patches]] if p["status"] == "applied")
    for d in [*reused_applied, *new_qwen_applied]:
        if d.get("kind") == "question":
            chg_q[d["target_id"]] += 1
        elif d.get("kind") == "case":
            parts = str(d["target_id"]).split(":")
            if len(parts) >= 2 and parts[1].startswith("p") and parts[1][1:].isdigit():
                chg_c[parts[0]] += 1
                chg_p[(parts[0], int(parts[1][1:]))] += 1

    rev_q = collections.Counter(i["entity_uid"] for i in open_items if i["entity_kind"] == "question")
    rev_c = collections.Counter(i["entity_uid"] for i in open_items if i["entity_kind"] == "case")
    rev_p = collections.Counter(
        (i["entity_uid"], int(str(i["page"]).split("->")[0]))
        for i in open_items
        if i["entity_kind"] == "case" and str(i["page"]).split("->")[0].isdigit()
    )
    top_prio_q: Dict[str, str] = {}
    for i in open_items:
        if i["entity_kind"] == "question":
            prev = top_prio_q.get(i["entity_uid"], "P9")
            if i["priority"] < prev:
                top_prio_q[i["entity_uid"]] = i["priority"]

    if with_xlsx:
        std_data = build_standard_workbook_data(q_final, c_final, case_labels, dict(rev_q), dict(rev_c), dict(rev_p), out_dir)
        write_standard_xlsx(out_dir / "Type2.xlsx", std_data)
        read_data = build_readable_workbook_data(q_final, c_final, case_labels, dict(chg_q), dict(chg_c), dict(chg_p), dict(rev_q), dict(rev_c), dict(rev_p), top_prio_q)
        write_readable_xlsx(out_dir / "Type2-readable.xlsx", read_data)

    provenance = {
        "run_id": run_id,
        "mode": "stage2c_online" if run_qwen else ("stage2c_replay" if replay_qwen_dir else "stage2c_offline_ready"),
        "online_api_called": bool(run_qwen),
        "ledger_sha256": src.ledger_sha256,
        "questions_total": len(q_final),
        "cases_total": len(c_final),
        "case_pages_total": sum(map(len, c_final.values())),
        "rule_policy": rule_policy_summary(),
        "rule_applied_q": len([p for p in q_rule_patches if p["status"] == "applied"]),
        "rule_applied_c": len([p for p in c_rule_patches if p["status"] == "applied"]),
        "image_patches_q": len(q_img_patches),
        "image_repairs_pilot_c": len(c_pilot_img_patches),
        "reocr_repairs_27cases_c": len(c_full_reocr_patches),
        "image_patches_post_qwen_q": len(q_post_img_patches),
        "image_patches_post_qwen_c": len(c_post_img_patches),
        "total_changes_recorded": len(all_changes),
        "case_markdown_export": case_doc_meta,
        "qwen": qwen_summary,
        "dry_run": {k: v for k, v in dry_run.items() if not k.startswith("sample_")},
        "review_summary": full_review_summary,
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
    parser.add_argument("--run-id", default="type2-stage2c-full-v1")
    parser.add_argument("--pilot-dir", type=Path, default=CORRECTION_ROOT / "type2-stage2b-pilot-v2")
    parser.add_argument("--pilot-reocr-dir", type=Path, default=CORRECTION_ROOT / "type2-stage2b-pilot" / "reocr")
    parser.add_argument("--rerun-reocr", action="store_true")
    parser.add_argument("--skip-xlsx", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run full offline prep & dry-run plan (zero API calls)")
    parser.add_argument("--run-qwen", action="store_true")
    parser.add_argument("--replay-qwen", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS_BUDGET)
    args = parser.parse_args(argv)
    if args.dry_run and args.run_qwen:
        parser.error("Cannot combine --dry-run with --run-qwen")
    result = run_stage2c(
        data_root=args.data_root,
        delivery_source=args.delivery_source,
        run_id=args.run_id,
        pilot_dir=args.pilot_dir,
        pilot_reocr_dir=args.pilot_reocr_dir,
        reuse_full_reocr=not args.rerun_reocr,
        with_xlsx=not args.skip_xlsx,
        run_qwen=args.run_qwen,
        replay_qwen_dir=args.replay_qwen,
        max_new_total_tokens=args.max_new_tokens,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
