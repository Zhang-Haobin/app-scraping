"""Deduplicated, severity-tiered review queue builder for Type 2 OCR."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .type2_rules import (
    CANDIDATE_RULES,
    case_version_key,
    classify_cross_page_table_pair,
)


BRACKET_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("（", "）"), ("(", ")"), ("「", "」"), ("『", "』"),
    ("《", "》"), ("〈", "〉"), ("“", "”"), ("【", "】"), ("[", "]"), ("〔", "〕"),
)
NON_BIG5_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df]")

P0_CASE_CODES = frozenset({
    "possible_missing_cell",
    "ambiguous_cell",
    "date_format",
    "amount_format",
    "document_id_format",
    "repeated_document_id_conflict",
    "faint_ink",
})
STATS_ONLY_CASE_CODES = frozenset({"low_confidence", "low_confidence_cell", "retry_conflict"})
P0_Q_CODES = frozenset({"unreadable_character", "roman_verification_inconclusive"})
P1_Q_CODES = frozenset({"ocr_readings_differ"})
STATS_ONLY_Q_CODES = frozenset({"low_confidence"})


def _location_from_case_review(page: Dict[str, Any], rv: Dict[str, Any]) -> str:
    line_ids = rv.get("line_ids") or []
    if line_ids:
        return "lines:" + ",".join(sorted(str(x) for x in line_ids))
    detail = str(rv.get("detail") or "")
    # Extract table/row/col anchor if present (e.g. "T1 第 2 行第 8 列為空").
    m = re.search(r"(T\d+).*?(\d+)\s*行.*?(\d+)\s*列", detail)
    if m:
        return f"table:{m.group(1)}:r{m.group(2)}c{m.group(3)}"
    return f"page:{page['page']}:{rv.get('code', 'unknown')}"


def build_review_queue(
    src,
    *,
    resolved_keys: Optional[Dict[str, str]] = None,
    question_scope_uids: Optional[set] = None,
    case_scope_uids: Optional[set] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build a deduplicated P0/P1 review queue and stats-only counters for P2/low_confidence."""
    resolved = resolved_keys or {}
    dedup: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    stats_only = collections.Counter()
    raw_marker_count = 0

    def add_item(key: Tuple[str, ...], item: Dict[str, Any]) -> None:
        if key in dedup:
            existing = dedup[key]
            existing["merged_count"] += 1
            for code in item["codes"].split(";"):
                if code and code not in existing["codes"].split(";"):
                    existing["codes"] += f";{code}"
            # Upgrade severity if P0 meets P1
            if item["priority"] == "P0" and existing["priority"] != "P0":
                existing["priority"] = "P0"
            return
        dedup[key] = {**item, "merged_count": 1, "resolution": resolved.get("|".join(key), "open")}

    # --- Questions ---
    for q in src.questions:
        uid = q["uid"]
        if question_scope_uids is not None and uid not in question_scope_uids:
            continue
        raw_q = json.loads(Path(q["raw_ocr"]["path"]).read_text(encoding="utf-8"))
        for rv in raw_q.get("needs_review") or ():
            raw_marker_count += 1
            code = str(rv.get("code") or "unknown")
            fld = str(rv.get("field") or "")
            if code in STATS_ONLY_Q_CODES:
                stats_only[f"question:{code}"] += 1
                continue
            priority = "P0" if code in P0_Q_CODES else "P1" if code in P1_Q_CODES else "P1"
            add_item(
                ("question", uid, fld, code),
                {
                    "priority": priority,
                    "entity_kind": "question",
                    "entity_uid": uid,
                    "case_version": case_version_key(q["case"]),
                    "number": q["number"],
                    "page": "",
                    "location": fld or "question",
                    "codes": code,
                    "summary": str(rv.get("text") or rv.get("detail") or "")[:120],
                    "image_path": q["screenshots"][0]["path"] if q["screenshots"] else "",
                },
            )

        # Bracket/quote imbalances per field
        field_pairs = [
            ("stem", q["fields"]["stem"]),
            ("explanation", q["fields"]["explanation"]),
            *[(f"option_{k.lower()}", v) for k, v in q["fields"]["options"].items()],
        ]
        for fld, text in field_pairs:
            for o_ch, c_ch in BRACKET_PAIRS:
                if text.count(o_ch) != text.count(c_ch):
                    add_item(
                        ("question", uid, fld, f"imbalance:{o_ch}{c_ch}"),
                        {
                            "priority": "P1",
                            "entity_kind": "question",
                            "entity_uid": uid,
                            "case_version": case_version_key(q["case"]),
                            "number": q["number"],
                            "page": "",
                            "location": fld,
                            "codes": f"bracket_quote_imbalance({o_ch}{c_ch})",
                            "summary": f"{o_ch}={text.count(o_ch)}, {c_ch}={text.count(c_ch)}",
                            "image_path": q["screenshots"][0]["path"] if q["screenshots"] else "",
                        },
                    )
            # Flag candidate unpromoted rules (for visibility during pilot sign-off).
            for rname, pat, _repl, scopes in CANDIDATE_RULES:
                scope_tag = "option" if fld.startswith("option_") else "question"
                if scope_tag in scopes and pat.search(text):
                    add_item(
                        ("question", uid, fld, f"candidate:{rname}"),
                        {
                            "priority": "P1",
                            "entity_kind": "question",
                            "entity_uid": uid,
                            "case_version": case_version_key(q["case"]),
                            "number": q["number"],
                            "page": "",
                            "location": fld,
                            "codes": f"candidate_rule:{rname}",
                            "summary": pat.search(text).group(0)[:60].replace("\n", "\\n"),
                            "image_path": q["screenshots"][0]["path"] if q["screenshots"] else "",
                        },
                    )

    # --- Cases ---
    for ck, pages in src.cases.items():
        uid = ck[0]
        if case_scope_uids is not None and uid not in case_scope_uids:
            continue
        ver = case_version_key(ck)
        raw_c = json.loads(Path(pages[0]["ocr"]["path"]).read_text(encoding="utf-8"))
        prev_data_table = None
        for pg, rpg in zip(pages, raw_c["pages"]):
            pnum = pg["page"]
            img_path = pg["image"]["path"]
            for rv in rpg.get("needs_review") or ():
                raw_marker_count += 1
                code = str(rv.get("code") or "unknown")
                if code in STATS_ONLY_CASE_CODES:
                    stats_only[f"case:{code}"] += 1
                    continue
                loc = _location_from_case_review(pg, rv)
                priority = "P0" if code in P0_CASE_CODES else "P1"
                add_item(
                    ("case", uid, ver, str(pnum), loc, code),
                    {
                        "priority": priority,
                        "entity_kind": "case",
                        "entity_uid": uid,
                        "case_version": ver,
                        "number": "",
                        "page": pnum,
                        "location": loc,
                        "codes": code,
                        "summary": str(rv.get("detail") or rv.get("text") or "")[:120],
                        "image_path": img_path,
                    },
                )

            data_tables = [t for t in pg["tables"] if t.get("kind") == "table"]
            if data_tables and prev_data_table is not None and prev_data_table[0] == pnum - 1:
                kind_cls = classify_cross_page_table_pair(prev_data_table[1], data_tables[0])
                if kind_cls == "column_count_mismatch":
                    pt, ct_ = prev_data_table[1], data_tables[0]
                    add_item(
                        ("case", uid, ver, f"{pnum-1}-{pnum}", f"{pt['id']}->{ct_['id']}", "col_mismatch"),
                        {
                            "priority": "P0",
                            "entity_kind": "case",
                            "entity_uid": uid,
                            "case_version": ver,
                            "number": "",
                            "page": f"{pnum-1}->{pnum}",
                            "location": f"{pt['id']}->{ct_['id']}",
                            "codes": "cross_page_column_mismatch",
                            "summary": f"p{pnum-1}({pt['row_count']}x{pt['column_count']}) -> p{pnum}({ct_['row_count']}x{ct_['column_count']})",
                            "image_path": img_path,
                        },
                    )
            prev_data_table = (pnum, data_tables[-1]) if data_tables else None

            for t in pg["tables"]:
                tid = t.get("id", "?")
                for u in t.get("unassigned") or ():
                    utxt = (u.get("text") if isinstance(u, dict) else str(u))[:80]
                    add_item(
                        ("case", uid, ver, str(pnum), f"table:{tid}:unassigned", utxt),
                        {
                            "priority": "P0",
                            "entity_kind": "case",
                            "entity_uid": uid,
                            "case_version": ver,
                            "number": "",
                            "page": pnum,
                            "location": f"table:{tid}:unassigned",
                            "codes": "unassigned_line",
                            "summary": utxt,
                            "image_path": img_path,
                        },
                    )
                for cell in t.get("cells") or ():
                    ctxt = cell.get("text") or ""
                    loc = f"table:{tid}:r{cell['row']}c{cell['column']}"
                    if not ctxt.strip():
                        add_item(
                            ("case", uid, ver, str(pnum), loc, "empty_cell"),
                            {
                                "priority": "P0",
                                "entity_kind": "case",
                                "entity_uid": uid,
                                "case_version": ver,
                                "number": "",
                                "page": pnum,
                                "location": loc,
                                "codes": "empty_cell",
                                "summary": "blank in OCR (verify original image before any fill)",
                                "image_path": img_path,
                            },
                        )
                    for o_ch, c_ch in BRACKET_PAIRS:
                        if ctxt.count(o_ch) != ctxt.count(c_ch):
                            add_item(
                                ("case", uid, ver, str(pnum), loc, f"imbalance:{o_ch}{c_ch}"),
                                {
                                    "priority": "P1",
                                    "entity_kind": "case",
                                    "entity_uid": uid,
                                    "case_version": ver,
                                    "number": "",
                                    "page": pnum,
                                    "location": loc,
                                    "codes": f"bracket_quote_imbalance({o_ch}{c_ch})",
                                    "summary": f"{o_ch}={ctxt.count(o_ch)}, {c_ch}={ctxt.count(c_ch)}",
                                    "image_path": img_path,
                                },
                            )

    items = sorted(
        dedup.values(),
        key=lambda x: (x["priority"], x["entity_kind"], str(x["number"] or "999999").zfill(6), x["entity_uid"], str(x["page"]), x["location"]),
    )
    summary = {
        "raw_source_markers": raw_marker_count,
        "stats_only_suppressed": dict(stats_only),
        "stats_only_total": sum(stats_only.values()),
        "deduplicated_review_items": len(items),
        "by_priority": dict(collections.Counter(i["priority"] for i in items)),
        "by_entity_and_priority": {
            f"{k[0]}:{k[1]}": v
            for k, v in sorted(collections.Counter((i["entity_kind"], i["priority"]) for i in items).items())
        },
        "by_code": dict(collections.Counter(i["codes"] for i in items).most_common()),
    }
    return items, summary
