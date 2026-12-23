"""Independent Type 2 correction exports (`Type2.xlsx` + `Type2-readable.xlsx` + audit logs).

Does NOT modify `src/app_scraping/type2_excel.py` or `delivery/Type2/` originals.
"""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..case_ocr import markdown
from ..type2_excel import SHEETS, spreadsheet_runtime, verify_xlsx, write_xlsx
from .type2_rules import (
    CANDIDATE_RULES,
    TYPE2_PROTECTED_PHRASES,
    TYPE2_WHITELIST_TERMS,
    case_version_key,
    rule_policy_summary,
)
from .validation import check_work_outputs

READABLE_SHEETS: Dict[str, Tuple[str, ...]] = {
    "Questions": (
        "题号", "案例名称", "题干", "选项A", "选项B", "选项C", "选项D", "选项E",
        "答案", "解析", "校订变更数", "待复核数", "最高待审级别",
        "question_uid", "case_uid", "case_version",
    ),
    "Cases": (
        "案例编号", "案例名称", "页数", "关联题数", "校订变更数", "待复核数",
        "case_uid", "case_version", "原图目录",
    ),
    "Case_Pages": (
        "案例名称", "页码", "正文预览", "校订变更数", "待复核数",
        "原图路径", "case_uid", "case_version",
    ),
}

REVIEW_CSV_COLUMNS: Tuple[str, ...] = (
    "priority", "entity_kind", "entity_uid", "case_version", "number",
    "page", "location", "codes", "merged_count", "resolution", "summary", "image_path",
)


def _cell_safe(text: str, out: Path, rel_path: str, limit: int = 32767) -> str:
    if len(text.encode("utf-16-le")) // 2 > limit:
        dest = out / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        return f"完整內容見 {rel_path}"
    return text


def _sync_lines_from_text(obj: Dict[str, Any], synth_prefix: str) -> Dict[str, Any]:
    """Ensure `case_ocr.markdown()` renders corrected `text` (since it reads `lines[]`)."""
    orig_lines = obj.get("lines") or []
    text = obj.get("text", "")
    joined = "\n".join(str(ln.get("text", "")) for ln in orig_lines)
    if text == joined:
        return obj
    if not text:
        return {**obj, "lines": []}
    segs = text.split("\n")
    new_lines: List[Dict[str, Any]] = []
    if len(segs) == len(orig_lines):
        for ln, seg in zip(orig_lines, segs):
            new_lines.append({**ln, "text": seg})
    else:
        base_id = orig_lines[0].get("line_id", "") if orig_lines else ""
        for idx, seg in enumerate(segs):
            lid = base_id if idx == 0 and base_id else f"{synth_prefix}-l{idx}"
            new_lines.append({"line_id": lid, "text": seg})
    return {**obj, "lines": new_lines}


def _page_for_markdown(pg: Dict[str, Any]) -> Dict[str, Any]:
    pnum = pg.get("page", 0)
    blocks = [
        _sync_lines_from_text(b, f"corr-p{pnum}-b{bi}")
        for bi, b in enumerate(pg.get("blocks", ()))
    ]
    tables = []
    for t in pg.get("tables", ()):
        tid = t.get("id", "T")
        cells = [
            _sync_lines_from_text(c, f"corr-p{pnum}-{tid}-r{c.get('row')}c{c.get('column')}")
            for c in t.get("cells", ())
        ]
        tables.append({**t, "cells": cells})
    return {
        **pg,
        "blocks": blocks,
        "tables": tables,
        "needs_review": pg.get("needs_review", []),
        "header": pg.get("header", {"lines": []}),
        "footer": pg.get("footer", {"lines": []}),
    }


def build_standard_workbook_data(
    questions: Sequence[Dict[str, Any]],
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    case_labels: Dict[Tuple[str, str, str], str],
    review_counts_q: Dict[str, int],
    review_counts_c: Dict[str, int],
    review_counts_p: Dict[Tuple[str, int], int],
    out: Path,
) -> Dict[str, List[List[Any]]]:
    """Build exact `type2_excel.SHEETS` schema-compatible workbook tables."""
    tables: Dict[str, List[List[Any]]] = {k: [list(v)] for k, v in SHEETS.items()}
    for idx, (ck, pages) in enumerate(cases.items(), start=1):
        uid, cap, ocr = ck
        ver = case_version_key(ck)
        label = case_labels[ck]
        dest_dir = Path("cases") / uid / cap / ocr
        tables["Cases"].append([
            uid, str(idx), label, ver, len(pages),
            (dest_dir / "manifest.json").as_posix(),
            "verified", "complete", review_counts_c.get(uid, 0),
            (dest_dir / "ocr.json").as_posix(),
            (dest_dir / "ocr.md").as_posix(),
            (dest_dir / "pages").as_posix(),
        ])
        for pg in pages:
            pnum = pg["page"]
            body_text = markdown({"case_label": label, "pages": [_page_for_markdown(pg)]})
            rel_md = (dest_dir / "pages" / f"page-{pnum:03d}" / "page.md").as_posix()
            rel_png = (dest_dir / "pages" / f"page-{pnum:03d}" / "page.png").as_posix()
            body_cell = _cell_safe(body_text, out, rel_md)
            status = "external" if body_cell.startswith("完整內容見 ") else "inline"
            tables["Case_Pages"].append([
                uid, ver, pnum, body_cell, rel_png,
                review_counts_p.get((uid, pnum), 0),
                (dest_dir / "ocr.json").as_posix() + f"#page={pnum}",
                rel_md, status,
            ])

    for q in questions:
        uid = q["uid"]
        ck = q["case"]
        ver = case_version_key(ck)
        opts = q["fields"]["options"]
        tables["Questions"].append([
            uid, q["number"], ck[0], ver, case_labels[ck],
            _cell_safe(q["fields"]["stem"], out, f"overflow/{uid}/question.txt"),
            *[_cell_safe(opts.get(k, ""), out, f"overflow/{uid}/option_{k}.txt") for k in "ABCDE"],
            q["answer"],
            _cell_safe(q["fields"]["explanation"], out, f"overflow/{uid}/explanation.txt"),
            review_counts_q.get(uid, 0),
            f"questions/{uid}.json",
        ])
    return tables


def build_readable_workbook_data(
    questions: Sequence[Dict[str, Any]],
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    case_labels: Dict[Tuple[str, str, str], str],
    change_counts_q: Dict[str, int],
    change_counts_c: Dict[str, int],
    change_counts_p: Dict[Tuple[str, int], int],
    review_counts_q: Dict[str, int],
    review_counts_c: Dict[str, int],
    review_counts_p: Dict[Tuple[str, int], int],
    top_priority_q: Dict[str, str],
) -> Dict[str, List[List[Any]]]:
    """Build human-reading-friendly workbook putting key text fields up front."""
    tables: Dict[str, List[List[Any]]] = {k: [list(v)] for k, v in READABLE_SHEETS.items()}
    linked_counts = collections.Counter(q["case"][0] for q in questions)
    for q in questions:
        uid = q["uid"]
        ck = q["case"]
        opts = q["fields"]["options"]
        tables["Questions"].append([
            q["number"], case_labels[ck], q["fields"]["stem"],
            opts.get("A", ""), opts.get("B", ""), opts.get("C", ""), opts.get("D", ""), opts.get("E", ""),
            q["answer"], q["fields"]["explanation"],
            change_counts_q.get(uid, 0), review_counts_q.get(uid, 0), top_priority_q.get(uid, "—"),
            uid, ck[0], case_version_key(ck),
        ])
    for idx, (ck, pages) in enumerate(cases.items(), start=1):
        uid, cap, ocr = ck
        tables["Cases"].append([
            str(idx), case_labels[ck], len(pages), linked_counts.get(uid, 0),
            change_counts_c.get(uid, 0), review_counts_c.get(uid, 0),
            uid, case_version_key(ck), f"cases/{uid}/{cap}/{ocr}/pages",
        ])
        for pg in pages:
            pnum = pg["page"]
            body_text = markdown({"case_label": case_labels[ck], "pages": [_page_for_markdown(pg)]})
            preview = body_text[:15000]
            tables["Case_Pages"].append([
                case_labels[ck], pnum, preview,
                change_counts_p.get((uid, pnum), 0),
                review_counts_p.get((uid, pnum), 0),
                pg["image"]["path"], uid, case_version_key(ck),
            ])
    return tables


def write_readable_xlsx(output_path: Path, data: Dict[str, List[List[Any]]]) -> None:
    """Write `Type2-readable.xlsx` using the existing local Node runtime and verify round-trip."""
    check_work_outputs(output_path, delivery=True)
    node, packages = spreadsheet_runtime()
    script = Path(__file__).with_name("type2_readable_excel.mjs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".type2-readable-", dir=output_path.parent) as temp:
        tmp = Path(temp)
        (tmp / "node_modules").symlink_to(packages, target_is_directory=True)
        copyfile(script, tmp / "export.mjs")
        (tmp / "rows.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        target = tmp / output_path.name
        proc = subprocess.run([str(node), str(tmp / "export.mjs"), str(tmp / "rows.json"), str(target)],
                              capture_output=True, text=True, timeout=150)
        if proc.returncode:
            raise RuntimeError(f"Type2-readable.xlsx generation failed: {proc.stderr.strip()}")
        verify_xlsx(target, data)
        target.rename(output_path)


def write_standard_xlsx(output_path: Path, data: Dict[str, List[List[Any]]]) -> None:
    check_work_outputs(output_path, delivery=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".type2-std-", dir=output_path.parent) as temp:
        tmp = Path(temp)
        write_xlsx(tmp, data)
        (tmp / "Type2.xlsx").rename(output_path)


def write_review_csv(path: Path, items: Sequence[Dict[str, Any]]) -> None:
    check_work_outputs(path, delivery=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(REVIEW_CSV_COLUMNS), extrasaction="ignore", lineterminator="\r\n")
        w.writeheader()
        w.writerows(items)


def build_qwen_pilot_dry_run(
    pilot_questions: Sequence[Dict[str, Any]],
    pilot_cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    case_labels: Dict[Tuple[str, str, str], str],
    *,
    batch_size_q: int = 5,
    pages_per_batch_c: int = 3,
) -> Dict[str, Any]:
    """Generate offline dry-run plan for Stage 2B Qwen call (ZERO network calls)."""
    q_batches = [
        [q["uid"] for q in pilot_questions[i : i + batch_size_q]]
        for i in range(0, len(pilot_questions), batch_size_q)
    ]
    q_chars = sum(
        len(q["fields"]["stem"]) + len(q["fields"]["explanation"]) + sum(len(v) for v in q["fields"]["options"].values())
        for q in pilot_questions
    )
    c_batches = []
    c_chars = 0
    for ck, pages in pilot_cases.items():
        uid = ck[0]
        for i in range(0, len(pages), pages_per_batch_c):
            chunk = pages[i : i + pages_per_batch_c]
            chunk_chars = sum(
                sum(len(b.get("text", "")) for b in pg["blocks"])
                + sum(len(c.get("text", "")) for t in pg["tables"] for c in t["cells"])
                for pg in chunk
            )
            c_chars += chunk_chars
            c_batches.append({
                "case_uid": uid,
                "case_label": case_labels[ck],
                "case_version": case_version_key(ck),
                "pages": [pg["page"] for pg in chunk],
                "chars": chunk_chars,
                "read_only_numeric_cells": True,
                "forbid_empty_cell_fill": True,
            })

    est_q_prompt = int(q_chars * 1.25) + len(q_batches) * 520
    est_c_prompt = int(c_chars * 1.35) + len(c_batches) * 600
    est_q_comp = len(q_batches) * 60
    est_c_comp = len(c_batches) * 90
    return {
        "mode": "dry_run_offline_no_api_call",
        "model_planned": "qwen3.8-27b",
        "policy": rule_policy_summary(),
        "question_batches": {
            "count": len(q_batches),
            "batch_size": batch_size_q,
            "total_questions": len(pilot_questions),
            "total_chars": q_chars,
            "batches": q_batches,
            "est_prompt_tokens": est_q_prompt,
            "est_completion_tokens": est_q_comp,
        },
        "case_batches": {
            "count": len(c_batches),
            "pages_per_batch": pages_per_batch_c,
            "total_cases": len(pilot_cases),
            "total_pages": sum(map(len, pilot_cases.values())),
            "total_chars": c_chars,
            "batches": c_batches,
            "est_prompt_tokens": est_c_prompt,
            "est_completion_tokens": est_c_comp,
        },
        "total_requests": len(q_batches) + len(c_batches),
        "est_total_tokens": est_q_prompt + est_c_prompt + est_q_comp + est_c_comp,
        "guardrails": [
            "JSON Patch local replacements only (no full-text rewrite)",
            "Plain prose edits allowed; numeric/date/amount/ID edits require image_verified evidence",
            "Empty cells, unassigned lines, and table geometry edits forbidden from AI",
            "Whitespace/HK Traditional whitelist protected; HTTP 403 stops immediately with checkpoint",
        ],
    }
