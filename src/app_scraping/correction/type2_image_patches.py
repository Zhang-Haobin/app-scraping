"""Image-evidence-bound targeted patches for Stage 2B pilot Type 2 anomalies.

Applies ONLY fixes explicitly verified against original screenshots/PDF crops,
checking UID, field, SHA256 hash, uniqueness, and image_sha256 provenance.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .type2_rules import CasePatch, QuestionPatch, text_sha256


@dataclass(frozen=True)
class ImageBoundQuestionPatch:
    question_uid: str
    number: int
    field: str
    old_fragment: str
    new_fragment: str
    rule_name: str
    image_filename: str
    image_sha256: str
    bbox_px: Tuple[int, int, int, int]
    reviewer: str


@dataclass(frozen=True)
class ImageBoundCasePatch:
    case_uid: str
    page: int
    target_type: str  # "block" or "table_cell"
    target_id: str  # "block:3" or "T3"
    row: int | None
    column: int | None
    old_fragment: str
    new_fragment: str
    rule_name: str
    image_filename: str
    image_sha256: str
    bbox_px: Tuple[int, int, int, int]
    reviewer: str


# Post-Qwen image-verified case patches (applied AFTER Qwen/replay so pre_qwen_input and
# replay hashes remain immutable while keeping global edit_len_limit intact).
PILOT_POST_QWEN_CASE_IMAGE_PATCHES: Tuple[ImageBoundCasePatch, ...] = (
    ImageBoundCasePatch(
        case_uid="case-e79d514b5e1249d15e22f2a6be4320877823e2de73dc8785002c0d652c53d0b1",
        page=1,
        target_type="block",
        target_id="block:3",
        row=None,
        column=None,
        old_fragment="遺曬認證文件顯示法院已向鄧個珊發出遺曬認證授予害，她以遺曬執行人身分委託代理出售該單位。",
        new_fragment="遺囑認證文件顯示法院已向鄧佩珊發出遺囑認證授予書，她以遺囑執行人身分委託代理出售該單位。",
        rule_name="img_verified_c01_p1_probate_5chars",
        image_filename="page.png",
        image_sha256="7dbb0285fe1e377e2653df2485cc04630697345f76a84ded96f5bbf4c2ac3888",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit-c01-patch1",
    ),
    ImageBoundCasePatch(
        case_uid="case-b996c19b369b75d83a7bde390d11515e65cbdbcaa94667a8844c5b8c22a8fe13",
        page=4,
        target_type="table_cell",
        target_id="T3",
        row=3,
        column=2,
        old_fragment="「室內約590平方呎」",
        new_fragment="『室內約590平方呎』",
        rule_name="img_verified_c04_p4_double_corner_quotes",
        image_filename="page.png",
        image_sha256="ce38a1c0096f80d3bb9e91b82ac9e6e686b0a9125c151b0998806c4d851188b7",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit-c04-quote-revert",
    ),
)


def apply_post_qwen_image_verified_case_patches(
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    specs: Sequence[ImageBoundCasePatch] = PILOT_POST_QWEN_CASE_IMAGE_PATCHES,
) -> Tuple[Dict[Tuple[str, str, str], List[Dict[str, Any]]], List[CasePatch]]:
    """Apply image-SHA256-bound case patches after Qwen/replay without altering global guardrails."""
    updated_cases = {
        ck: json.loads(json.dumps(pages, ensure_ascii=False))
        for ck, pages in cases.items()
    }
    by_uid = {ck[0]: (ck, pages) for ck, pages in updated_cases.items()}
    events: List[CasePatch] = []

    for spec in specs:
        if spec.case_uid not in by_uid:
            continue
        ck, pages = by_uid[spec.case_uid]
        uid, cap, ocr = ck
        pg = next((p for p in pages if p["page"] == spec.page), None)
        if pg is None:
            raise ValueError(f"Case page {spec.page} missing for {spec.rule_name}")
        img = pg.get("image") or {}
        if Path(img.get("path", "")).name != spec.image_filename or img.get("sha256") != spec.image_sha256:
            raise ValueError(f"Image evidence hash mismatch for {spec.rule_name}")
        if spec.target_type == "block":
            idx = int(spec.target_id.split(":", 1)[1])
            obj = pg["blocks"][idx]
            rowspan = colspan = None
        elif spec.target_type == "table_cell":
            tbl = next(t for t in pg["tables"] if t["id"] == spec.target_id)
            obj = next(c for c in tbl["cells"] if c["row"] == spec.row and c["column"] == spec.column)
            rowspan, colspan = obj.get("rowspan"), obj.get("colspan")
        else:
            raise ValueError(f"Unsupported case target_type: {spec.target_type}")
        cur = obj.get("text", "")
        cnt = cur.count(spec.old_fragment)
        if cnt != 1:
            raise ValueError(
                f"Case image patch uniqueness failed for {spec.rule_name}: "
                f"count={cnt} for {spec.old_fragment!r}"
            )
        updated = cur.replace(spec.old_fragment, spec.new_fragment, 1)
        obj["text"] = updated
        events.append(CasePatch(
            case_uid=uid, capture_version=cap, ocr_version=ocr, page=spec.page,
            target_type=spec.target_type, target_id=spec.target_id,
            row=spec.row, column=spec.column, rowspan=rowspan, colspan=colspan,
            line_ids=tuple(ln.get("line_id", "") for ln in obj.get("lines", ()) if ln.get("line_id")),
            bbox_px=tuple(float(x) for x in (obj.get("bbox_px") or spec.bbox_px)),
            original_sha256=text_sha256(cur),
            old_text=spec.old_fragment,
            new_text=spec.new_fragment,
            rule_name=spec.rule_name,
            tier="image_verified_post_qwen",
            status="applied",
            reason="",
            evidence={
                "kind": "image_verified",
                "image_path": img["path"],
                "image_sha256": img["sha256"],
                "bbox_px": list(spec.bbox_px),
                "reviewer": spec.reviewer,
            },
        ))
    return updated_cases, events


# Single-location fixes bound strictly to UID + field + image evidence (NOT globalized).
PILOT_QUESTION_IMAGE_PATCHES: Tuple[ImageBoundQuestionPatch, ...] = (
    ImageBoundQuestionPatch(
        question_uid="q-4c927ec15921f51e7a93d26410c2399da88ec9244d12036836ff71b98b606848",
        number=95,
        field="option_c",
        old_fragment="電様品牌",
        new_fragment="電梯品牌",
        rule_name="img_verified_q95_dian_ti",
        image_filename="after.png",
        image_sha256="8c0a1f1fc4c30ae2b10c9b08096aaf80637f696526023e8d4f32de8e4401c3dc",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-b96278040c9324d74fa9845f918fe65eac93b4072379f1a511aaf2f3ea1d9d75",
        number=349,
        field="option_a",
        old_fragment="只拍攝電嚣照片",
        new_fragment="只拍攝電器照片",
        rule_name="img_verified_q349_dian_qi",
        image_filename="after.png",
        image_sha256="892f900cfaf992ea0f7b74653d61987e24702c2363f501b1e647620b3066f845",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-0323795b15acc24cbdfb44c8e2b2c9cc7270911b8a3c43bfd547a6c0b41edecb",
        number=177,
        field="explanation",
        old_fragment="反而多了新負\n□",
        new_fragment="反而多了新的負\n擔。",
        rule_name="img_verified_q177_box_dan",
        image_filename="supplement-01.png",
        image_sha256="403bbb642ece012c65c394da75de285c477e78a86169a7113e263957e83ecfde",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit+reocr",
    ),
    ImageBoundQuestionPatch(
        question_uid="q-7eb149a795aabd35032594810d6e386077b7daf4140ce5a4677e52bcec49466d",
        number=376,
        field="explanation",
        old_fragment="用途及移頻別須在收集時或之前",
        new_fragment="用途及轉移類別須在收集時或之前",
        rule_name="img_verified_q376_zhuan_yi_lei_bie",
        image_filename="supplement-01.png",
        image_sha256="c7a9b37738820c232176bd9ce207b1c63543af42daab824428ce75ca01d88f05",
        bbox_px=(0, 0, 1, 1),
        reviewer="stage2b-visual-audit",
    ),
)

# Q3 AT prefix audit note: raw OCR ALREADY contains AT2106280142 (verified, no edit needed!).
VERIFIED_NO_CHANGE_NOTES: Tuple[Dict[str, str], ...] = (
    {
        "entity_kind": "question",
        "entity_uid": "q-87b09f83d99224c0273e9418edd44843d1659f696c9eb6cfdced1113c6e17352",
        "number": "3",
        "field": "option_d",
        "note": "Raw OCR already contains full ID 'AT2106280142' (earlier 10-char diff snippet truncated 'AT'). Verified against after.png; no duplicate prefix added.",
    },
    {
        "entity_kind": "case",
        "entity_uid": "case-b996c19b369b75d83a7bde390d11515e65cbdbcaa94667a8844c5b8c22a8fe13",
        "number": "",
        "field": "p3:T1:r2c8",
        "note": "Crop ink check ink_ratio=0.0 confirmed genuinely blank REMARKS cell in original PDF; left empty.",
    },
)


def _get_q_field(q: Dict[str, Any], fld: str) -> str:
    if fld == "stem":
        return q["fields"]["stem"]
    if fld == "explanation":
        return q["fields"]["explanation"]
    if fld.startswith("option_"):
        return q["fields"]["options"][fld.split("_", 1)[1].upper()]
    raise ValueError(f"unknown question field: {fld}")


def _set_q_field(q: Dict[str, Any], fld: str, val: str) -> None:
    if fld == "stem":
        q["fields"]["stem"] = val
    elif fld == "explanation":
        q["fields"]["explanation"] = val
    elif fld.startswith("option_"):
        q["fields"]["options"][fld.split("_", 1)[1].upper()] = val
    else:
        raise ValueError(f"unknown question field: {fld}")


def apply_image_verified_question_patches(
    questions: Sequence[Dict[str, Any]],
    specs: Sequence[ImageBoundQuestionPatch] = PILOT_QUESTION_IMAGE_PATCHES,
) -> Tuple[List[Dict[str, Any]], List[QuestionPatch]]:
    out_qs = [json.loads(json.dumps(q, ensure_ascii=False)) for q in questions]
    for orig, copied in zip(questions, out_qs):
        if isinstance(orig.get("case"), tuple):
            copied["case"] = tuple(orig["case"])
    by_uid = {q["uid"]: q for q in out_qs}
    events: List[QuestionPatch] = []

    for spec in specs:
        if spec.question_uid not in by_uid:
            continue
        q = by_uid[spec.question_uid]
        shot = next(
            (s for s in q.get("screenshots", ()) if Path(s["path"]).name == spec.image_filename),
            None,
        )
        if shot is None or shot.get("sha256") != spec.image_sha256:
            raise ValueError(f"Image evidence hash mismatch for Q{spec.number} ({spec.rule_name})")
        cur = _get_q_field(q, spec.field)
        cnt = cur.count(spec.old_fragment)
        if cnt != 1:
            raise ValueError(
                f"Image patch uniqueness failed for Q{spec.number} {spec.field}: "
                f"count={cnt} for {spec.old_fragment!r}"
            )
        updated = cur.replace(spec.old_fragment, spec.new_fragment, 1)
        _set_q_field(q, spec.field, updated)
        events.append(QuestionPatch(
            question_uid=spec.question_uid,
            number=spec.number,
            field=spec.field,
            original_sha256=text_sha256(cur),
            old_text=spec.old_fragment,
            new_text=spec.new_fragment,
            rule_name=spec.rule_name,
            tier="image_verified",
            status="applied",
            reason="",
            evidence={
                "kind": "image_verified",
                "image_path": shot["path"],
                "image_sha256": shot["sha256"],
                "bbox_px": list(spec.bbox_px),
                "reviewer": spec.reviewer,
            },
        ))
    return out_qs, events


def apply_image_verified_case_table_repairs(
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    reocr_results: Dict[str, Any],
) -> Tuple[Dict[Tuple[str, str, str], List[Dict[str, Any]]], List[CasePatch]]:
    """Apply verified crop re-OCR table repairs for e79d514b5 p2 T2 (2x8) and e32dba81b p6 T3 (dash cells + unassigned)."""
    updated_cases = {
        ck: json.loads(json.dumps(pages, ensure_ascii=False))
        for ck, pages in cases.items()
    }
    events: List[CasePatch] = []

    for ck, pages in updated_cases.items():
        uid, cap, ocr = ck
        # 1. case-e79d514b5 p2 T2: replace merged 2x6 table with verified 2x8 table from crop re-OCR.
        if uid.startswith("case-e79d514b5") and "case-e79d514b5_p2_T2" in reocr_results.get("tables", {}):
            re_tbl = reocr_results["tables"]["case-e79d514b5_p2_T2"]["reocr"]
            p2 = pages[1]
            t2_idx = next(i for i, t in enumerate(p2["tables"]) if t["id"] == "T2")
            orig_t2 = p2["tables"][t2_idx]
            new_cells = []
            for cell in re_tbl["cells"]:
                new_cells.append({
                    "row": cell["row"],
                    "column": cell["column"],
                    "rowspan": 1,
                    "colspan": 1,
                    "bbox_px": cell["bbox_px"],
                    "lines": [{"line_id": f"reocr-p2-T2-r{cell['row']}c{cell['column']}", "bbox_px": cell["bbox_px"], "text": cell["text"], "confidence": cell["min_confidence"] or 1.0, "word_fragment": False}] if cell["text"] else [],
                    "text": cell["text"],
                })
            p2["tables"][t2_idx] = {
                **orig_t2,
                "row_count": re_tbl["row_count"],
                "column_count": re_tbl["column_count"],
                "column_edges_px": re_tbl["column_edges_px"],
                "cells": new_cells,
                "unassigned": [],
            }
            events.append(CasePatch(
                case_uid=uid, capture_version=cap, ocr_version=ocr, page=2,
                target_type="table", target_id="T2",
                row=None, column=None, rowspan=None, colspan=None,
                line_ids=(), bbox_px=tuple(float(x) for x in orig_t2["bbox_px"]),
                original_sha256=text_sha256(json.dumps(orig_t2, ensure_ascii=False, sort_keys=True)),
                old_text=f"shape={orig_t2['row_count']}x{orig_t2['column_count']}",
                new_text=f"shape={re_tbl['row_count']}x{re_tbl['column_count']}",
                rule_name="crop_reocr_table_split_2x8",
                tier="crop_reocr",
                status="applied",
                evidence={"kind": "crop_reocr", "image_path": p2["image"]["path"], "image_sha256": p2["image"]["sha256"], "full_crop_png": re_tbl["full_crop_png"], "reviewer": "stage2b-reocr+visual"},
            ))

        # 2. case-e32dba81b p6 T3: resolve unassigned 'HK$80,000現金一', 5 dash cells ('—'), and r2c7 保險雑 -> 保險箱.
        elif uid.startswith("case-e32dba81b") and "case-e32dba81b_p6_T3" in reocr_results.get("tables", {}):
            re_tbl = reocr_results["tables"]["case-e32dba81b_p6_T3"]["reocr"]
            p6 = pages[5]
            t3 = next(t for t in p6["tables"] if t["id"] == "T3")
            re_map = {(c["row"], c["column"]): c for c in re_tbl["cells"]}
            if t3.get("unassigned"):
                old_u = json.dumps(t3["unassigned"], ensure_ascii=False)
                t3["unassigned"] = []
                events.append(CasePatch(
                    case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                    target_type="table_unassigned", target_id="T3",
                    row=None, column=None, rowspan=None, colspan=None,
                    line_ids=(), bbox_px=tuple(float(x) for x in t3["bbox_px"]),
                    original_sha256=text_sha256(old_u),
                    old_text="HK$80,000現金一",
                    new_text="reassigned -> r2c5='HK$80,000現金', r2c6='—'",
                    rule_name="crop_reocr_unassigned_split",
                    tier="crop_reocr",
                    status="applied",
                    evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "full_crop_png": re_tbl["full_crop_png"], "reviewer": "stage2b-reocr+visual"},
                ))
            for cell in t3["cells"]:
                rc = (cell["row"], cell["column"])
                re_c = re_map.get(rc)
                if re_c is None:
                    continue
                if rc == (2, 5) and not cell["text"].strip():
                    orig = cell["text"]
                    cell["text"] = "HK$80,000現金"
                    events.append(CasePatch(
                        case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                        target_type="table_cell", target_id="T3",
                        row=2, column=5, rowspan=cell["rowspan"], colspan=cell["colspan"],
                        line_ids=(), bbox_px=tuple(float(x) for x in cell["bbox_px"]),
                        original_sha256=text_sha256(orig), old_text=orig, new_text=cell["text"],
                        rule_name="crop_reocr_cell_text", tier="crop_reocr", status="applied",
                        evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "bbox_px": re_c["bbox_px"], "reviewer": "stage2b-reocr+visual"},
                    ))
                elif re_c["ink"]["classification"] == "dash_symbol" and not cell["text"].strip():
                    orig = cell["text"]
                    cell["text"] = "—"
                    events.append(CasePatch(
                        case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                        target_type="table_cell", target_id="T3",
                        row=cell["row"], column=cell["column"], rowspan=cell["rowspan"], colspan=cell["colspan"],
                        line_ids=(), bbox_px=tuple(float(x) for x in cell["bbox_px"]),
                        original_sha256=text_sha256(orig), old_text=orig, new_text="—",
                        rule_name="crop_reocr_dash_symbol", tier="crop_reocr", status="applied",
                        evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "bbox_px": re_c["bbox_px"], "reviewer": "stage2b-reocr+visual"},
                    ))
                elif rc == (2, 7) and "保險雑" in cell["text"]:
                    orig = cell["text"]
                    cell["text"] = orig.replace("保險雑", "保險箱")
                    events.append(CasePatch(
                        case_uid=uid, capture_version=cap, ocr_version=ocr, page=6,
                        target_type="table_cell", target_id="T3",
                        row=2, column=7, rowspan=cell["rowspan"], colspan=cell["colspan"],
                        line_ids=(), bbox_px=tuple(float(x) for x in cell["bbox_px"]),
                        original_sha256=text_sha256(orig), old_text=orig, new_text=cell["text"],
                        rule_name="crop_reocr_bao_xian_xiang", tier="crop_reocr", status="applied",
                        evidence={"kind": "crop_reocr", "image_path": p6["image"]["path"], "image_sha256": p6["image"]["sha256"], "bbox_px": re_c["bbox_px"], "reviewer": "stage2b-reocr+visual"},
                    ))

    return updated_cases, events
