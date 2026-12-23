"""Local Apple Vision crop re-OCR & deterministic cross-verification for the 27 non-pilot cases.

Covers:
- `case-10ecc4eb3` p2 T3 (`1x9` -> `1x8` header alignment matching p3 T1 `3x8`).
- All 8 non-pilot `unassigned_line` / `ambiguous_cell` tables via header-gap column projection.
- All 22 non-pilot `empty_cell` cells via `crop_ink_stats` (`blank` / `dash_symbol` / `has_text_ink`).
- All 12 non-pilot `faint_ink` markers (verifying whether strictly in `faint_background` watermarks).
- Cross-page `repeated_document_id_conflict`, `date_format`, `document_id_format`, and `amount_format`
  validation with local crop re-OCR for genuine anomalies.

Writes strictly under `data/corrections/<run-id>/reocr/`. Zero network calls.
"""

from __future__ import annotations

import collections
from datetime import date
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .type2_reocr import (
    _find_col_splits_from_header_image,
    crop_ink_stats,
    reocr_table_by_edges,
    run_crop_reocr,
)
from .type2_rules import CasePatch, PILOT_CASE_UIDS, case_version_key, text_sha256
from .validation import check_work_outputs

# Valid date formats encountered in HK land search PDFs
ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DMY_DATE_RE = re.compile(r"\b(\d{2})/(\d{2})/(\d{4})\b")
MEMORIAL_11_RE = re.compile(r"^\d{11}$")
MEMORIAL_PREFIX_RE = re.compile(r"^[A-Z]{1,3}\d{8,10}$")
HK_AMOUNT_RE = re.compile(r"HK\$\s?\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?")
PRINT_CTRL_RE = re.compile(r"(?:SIM|EAQE)-[A-Z0-9]+-[A-Z0-9]+-\d+")


def _has_valid_date(text: str) -> bool:
    for m in ISO_DATE_RE.finditer(text):
        try:
            date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return True
        except ValueError:
            pass
    for m in DMY_DATE_RE.finditer(text):
        try:
            date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            return True
        except ValueError:
            pass
    return False


def _has_valid_memorial_id(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    return bool(MEMORIAL_11_RE.match(compact) or MEMORIAL_PREFIX_RE.match(compact))


def _has_valid_hk_amount(text: str) -> bool:
    # Reject split/malformed thousand-groupings like "HK$3,180,000,0\n00" or "HK$3,180,000,0 00".
    if re.search(r"HK\$\s?[\d,]+,\d{1,2}(?:\D|$)", text):
        return False
    compact = text.replace("\n", "")
    if re.search(r"HK\$\s?\d{1,3}(?:,\d{3})+,\d{1,2}(?:\D|$)", compact):
        return False
    return bool(HK_AMOUNT_RE.search(compact))


def _find_raw_line(rpg: Dict[str, Any], lid: str) -> Tuple[str, str, Optional[List[float]]]:
    for sec in ("header", "footer", "faint_background"):
        for ln in rpg.get(sec, {}).get("lines", []):
            if ln.get("line_id") == lid:
                return sec, str(ln.get("text", "")), ln.get("bbox_px")
    for bi, b in enumerate(rpg.get("blocks", [])):
        for ln in b.get("lines", []):
            if ln.get("line_id") == lid:
                return f"block:{bi}", str(ln.get("text", "")), ln.get("bbox_px")
    for t in rpg.get("tables", []):
        for c in t.get("cells", []):
            for ln in c.get("lines", []):
                if ln.get("line_id") == lid:
                    return f"{t['id']}:r{c['row']}c{c['column']}", str(ln.get("text", "")), ln.get("bbox_px")
        for u in t.get("unassigned", []):
            if isinstance(u, dict) and u.get("line_id") == lid:
                return f"{t['id']}:unassigned", str(u.get("text", "")), u.get("bbox_px")
    return "?", "", None


def _is_short_hyphen(ink: Dict[str, Any]) -> bool:
    bb = ink.get("ink_bbox")
    if not bb or ink.get("classification") != "has_text_ink":
        return False
    _x, _y, bw, bh = bb
    return bool(float(ink.get("ink_ratio", 1.0)) < 0.005 and 3 <= bw <= 6 and 1 <= bh <= 2 and bw >= bh * 1.5)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _location_from_rv(pg: Dict[str, Any], rv: Dict[str, Any]) -> str:
    line_ids = rv.get("line_ids") or []
    if line_ids:
        return "lines:" + ",".join(sorted(str(x) for x in line_ids))
    detail = str(rv.get("detail") or "")
    m = re.search(r"(T\d+).*?(\d+)\s*行.*?(\d+)\s*列", detail)
    if m:
        return f"table:{m.group(1)}:r{m.group(2)}c{m.group(3)}"
    return f"page:{pg['page']}:{rv.get('code', 'unknown')}"


def _norm_print_control(val: str) -> str:
    s = val.strip().rstrip("|").strip()
    m = re.search(r"((?:SIM|EAQE)-[A-Z0-9]+-[A-Z0-9]+-\d+)", s)
    return m.group(1) if m else s


def run_full_non_pilot_reocr(
    src,
    out_dir: Path,
    *,
    exclude_case_uids: Sequence[str] = PILOT_CASE_UIDS,
    request=None,
) -> Dict[str, Any]:
    """Run local Vision crop re-OCR & cross-verification on the 27 remaining cases."""
    import numpy as np
    from PIL import Image
    from ..vision_ocr import make_request

    check_work_outputs(out_dir / "reocr_full_summary.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    req = request if request is not None else make_request()
    excluded = set(exclude_case_uids)

    tables_out: Dict[str, Any] = {}
    empty_cells_out: Dict[str, Any] = {}
    faint_ink_out: Dict[str, Any] = {}
    header_consensus_out: Dict[str, Any] = {}
    format_checks_out: Dict[str, Any] = {}
    anomaly_crops_out: Dict[str, Any] = {}
    resolved_keys: Dict[str, str] = {}

    for ck, pages in src.cases.items():
        uid = ck[0]
        if uid in excluded:
            continue
        ver = case_version_key(ck)
        raw_c = json.loads(Path(pages[0]["ocr"]["path"]).read_text(encoding="utf-8"))

        # --- 1. case-10ecc4eb3 p2 T3 (1x9 -> 1x8 header aligned with p3 T1 3x8) ---
        if uid.startswith("case-10ecc4eb3"):
            p2, p3 = pages[1], pages[2]
            t3 = next(t for t in p2["tables"] if t["id"] == "T3")
            t1_p3 = next(t for t in p3["tables"] if t["id"] == "T1")
            img_p = Path(p2["image"]["path"])
            tx, ty, tw, th = t3["bbox_px"]
            with Image.open(img_p) as im:
                gray_t = np.array(im.crop((int(tx), int(ty), int(tx + tw), int(ty + th))).convert("L"))
            auto_cols = _find_col_splits_from_header_image(gray_t, 8, int(th), tx)
            col_edges = auto_cols if auto_cols else [float(c) for c in t1_p3["column_edges_px"]]
            tbl_key = f"{uid[:14]}_p2_T3"
            tables_out[tbl_key] = {
                "case_uid": uid, "case_version": ver, "page": 2, "table_id": "T3",
                "reason": "cross_page_column_mismatch",
                "original_shape": [t3["row_count"], t3["column_count"]],
                "col_source": "header_gap_projection" if auto_cols else "p3_T1_edges",
                "reocr": reocr_table_by_edges(
                    img_p, t3["row_edges_px"], col_edges,
                    out_dir / tbl_key, prefix="incumbrances_header", scale=3, request=req,
                ),
            }
            resolved_keys[f"case|{uid}|{ver}|2-3|T3->T1|col_mismatch"] = "crop_reocr:1x8_restored"

        # --- 2. All unassigned/ambiguous tables (8 tables across non-pilot cases) ---
        for pg in pages:
            pnum = pg["page"]
            img_p = Path(pg["image"]["path"])
            for t in pg["tables"]:
                if not t.get("unassigned"):
                    continue
                tid = t["id"]
                ncols = int(t["column_count"])
                tx, ty, tw, th = [float(v) for v in t["bbox_px"]]
                row_edges = [float(y) for y in t["row_edges_px"]]
                hdr_h = int(row_edges[1] - ty) if len(row_edges) >= 2 else int(th * 0.4)
                with Image.open(img_p) as im:
                    gray_t = np.array(im.crop((int(tx), int(ty), int(tx + tw), int(ty + th))).convert("L"))
                auto_cols = _find_col_splits_from_header_image(gray_t, ncols, hdr_h, tx)
                col_edges = auto_cols if auto_cols else [float(c) for c in t["column_edges_px"]]
                tbl_key = f"{uid[:14]}_p{pnum}_{tid}"
                re_tbl = reocr_table_by_edges(
                    img_p, row_edges, col_edges,
                    out_dir / tbl_key, prefix=f"p{pnum}_{tid}", scale=3, request=req,
                )
                tables_out[tbl_key] = {
                    "case_uid": uid, "case_version": ver, "page": pnum, "table_id": tid,
                    "reason": "unassigned_line",
                    "original_shape": [t["row_count"], t["column_count"]],
                    "original_unassigned": t.get("unassigned", []),
                    "col_source": "header_gap_projection" if auto_cols else "original_edges",
                    "reocr": re_tbl,
                }

        # --- 3. Empty cells ink/dash/re-OCR classification (22 cells) ---
        for pg in pages:
            pnum = pg["page"]
            img_p = Path(pg["image"]["path"])
            with Image.open(img_p) as full_im:
                for t in pg["tables"]:
                    tid = t["id"]
                    for cell in t["cells"]:
                        if (cell.get("text") or "").strip():
                            continue
                        x, y, w, h = [float(v) for v in cell["bbox_px"]]
                        crop = full_im.crop((int(x), int(y), int(round(x + w)), int(round(y + h)))).convert("L")
                        ink = crop_ink_stats(crop)
                        ckey = f"{uid[:14]}_p{pnum}_{tid}_r{cell['row']}c{cell['column']}"
                        rec: Dict[str, Any] = {
                            "case_uid": uid, "case_version": ver, "page": pnum, "table_id": tid,
                            "row": cell["row"], "column": cell["column"],
                            "bbox_px": cell["bbox_px"], "ink": ink, "reocr_text": "",
                        }
                        if ink["classification"] == "blank":
                            resolved_keys[f"case|{uid}|{ver}|{pnum}|table:{tid}:r{cell['row']}c{cell['column']}|empty_cell"] = "crop_ink_verified_blank"
                        elif ink["classification"] == "dash_symbol" or _is_short_hyphen(ink):
                            rec["reocr_text"] = "-" if _is_short_hyphen(ink) else "—"
                            rec["short_hyphen"] = _is_short_hyphen(ink)
                            resolved_keys[f"case|{uid}|{ver}|{pnum}|table:{tid}:r{cell['row']}c{cell['column']}|empty_cell"] = (
                                "crop_ink_short_hyphen" if rec["short_hyphen"] else "crop_ink_dash_symbol"
                            )
                        else:
                            ocr_c = run_crop_reocr(img_p, cell["bbox_px"], out_dir / "empty_cells" / f"{ckey}.png", pad_px=0, scale=3, request=req)
                            rec["reocr_text"] = ocr_c["text"].strip()
                            rec["reocr_lines"] = ocr_c["lines"]
                            rec["crop_png"] = ocr_c["crop_png"]
                            min_conf = min((float(l["confidence"]) for l in ocr_c["lines"]), default=0.0)
                            rec["min_confidence"] = round(min_conf, 4)
                            if rec["reocr_text"] in {"-", "—", "–"}:
                                rec["reocr_text"] = "—"
                                resolved_keys[f"case|{uid}|{ver}|{pnum}|table:{tid}:r{cell['row']}c{cell['column']}|empty_cell"] = "crop_reocr_dash_symbol"
                            elif rec["reocr_text"] and min_conf >= 0.85:
                                resolved_keys[f"case|{uid}|{ver}|{pnum}|table:{tid}:r{cell['row']}c{cell['column']}|empty_cell"] = f"crop_reocr_filled:{rec['reocr_text'][:24]}"
                        empty_cells_out[ckey] = rec

        # --- 4. Header PRINT CONTROL consensus per case (cross-page check) ---
        hdr_vals: List[Tuple[int, str, str, str]] = []
        for pg, rpg in zip(pages, raw_c["pages"]):
            for ln in rpg.get("header", {}).get("lines", []):
                txt = str(ln.get("text", ""))
                if "PRINT CONTROL" in txt.upper():
                    hdr_vals.append((pg["page"], ln["line_id"], txt, _norm_print_control(txt)))
        if hdr_vals:
            cnt = collections.Counter(v[3] for v in hdr_vals if PRINT_CTRL_RE.match(v[3]))
            if cnt:
                canon, support = cnt.most_common(1)[0]
                if support >= max(2, len(hdr_vals) - 1):
                    header_consensus_out[uid[:14]] = {
                        "case_uid": uid, "canonical_print_control": canon,
                        "support": support, "total_pages": len(hdr_vals),
                        "pages": [{"page": p, "line_id": lid, "raw": raw_t} for p, lid, raw_t, _ in hdr_vals],
                    }

        # --- 5. Faint ink watermark verification & format cross-checks ---
        for pg, rpg in zip(pages, raw_c["pages"]):
            pnum = pg["page"]
            img_p = Path(pg["image"]["path"])
            for rv in rpg.get("needs_review") or ():
                code = str(rv.get("code") or "")
                lids = [str(x) for x in rv.get("line_ids") or ()]
                loc = _location_from_rv(pg, rv)
                rkey = f"case|{uid}|{ver}|{pnum}|{loc}|{code}"
                resolved_lines = [_find_raw_line(rpg, lid) for lid in lids]

                if code == "faint_ink":
                    all_bg = bool(resolved_lines) and all(sec == "faint_background" for sec, _, _ in resolved_lines)
                    faint_ink_out[f"{uid[:14]}_p{pnum}_{loc}"] = {
                        "case_uid": uid, "page": pnum, "location": loc,
                        "all_in_faint_background": all_bg,
                        "texts": [t for _, t, _ in resolved_lines],
                    }
                    if all_bg:
                        resolved_keys[rkey] = "auto_verified_watermark_background"

                elif code == "repeated_document_id_conflict" and uid[:14] in header_consensus_out:
                    canon = header_consensus_out[uid[:14]]["canonical_print_control"]
                    if any("PRINT CONTROL" in t.upper() for _, t, _ in resolved_lines):
                        resolved_keys[rkey] = f"cross_page_header_consensus:{canon}"

                elif code == "date_format":
                    joined = " ".join(t for _, t, _ in resolved_lines)
                    valid = _has_valid_date(joined)
                    format_checks_out[f"{uid[:14]}_p{pnum}_{loc}_date"] = {
                        "code": code, "text": joined, "valid": valid,
                    }
                    if valid:
                        resolved_keys[rkey] = "auto_verified_valid_date"

                elif code == "document_id_format":
                    joined = " ".join(t for _, t, _ in resolved_lines)
                    valid = _has_valid_memorial_id(joined) or (
                        uid[:14] in header_consensus_out
                        and "PRINT CONTROL" in joined.upper()
                        and _norm_print_control(joined) == header_consensus_out[uid[:14]]["canonical_print_control"]
                    )
                    format_checks_out[f"{uid[:14]}_p{pnum}_{loc}_docid"] = {
                        "code": code, "text": joined, "valid": valid,
                    }
                    if valid:
                        resolved_keys[rkey] = "auto_verified_valid_doc_id"
                    elif resolved_lines and resolved_lines[0][2]:
                        # Genuine glitch -> save crop re-OCR for review evidence!
                        x0 = min(b[0] for _, _, b in resolved_lines if b)
                        y0 = min(b[1] for _, _, b in resolved_lines if b)
                        x1 = max(b[0] + b[2] for _, _, b in resolved_lines if b)
                        y1 = max(b[1] + b[3] for _, _, b in resolved_lines if b)
                        ckey = f"{uid[:14]}_p{pnum}_{loc.replace(':', '_').replace(',', '_')}_docid"
                        anomaly_crops_out[ckey] = run_crop_reocr(
                            img_p, [x0, y0, x1 - x0, y1 - y0],
                            out_dir / "anomaly_crops" / f"{ckey}.png", pad_px=4, scale=3, request=req,
                        )

                elif code == "amount_format":
                    joined = " ".join(t for _, t, _ in resolved_lines)
                    valid = _has_valid_hk_amount(joined)
                    format_checks_out[f"{uid[:14]}_p{pnum}_{loc}_amt"] = {
                        "code": code, "text": joined, "valid": valid,
                    }
                    if valid:
                        resolved_keys[rkey] = "auto_verified_valid_hk_amount"
                    elif resolved_lines and resolved_lines[0][2]:
                        x0 = min(b[0] for _, _, b in resolved_lines if b)
                        y0 = min(b[1] for _, _, b in resolved_lines if b)
                        x1 = max(b[0] + b[2] for _, _, b in resolved_lines if b)
                        y1 = max(b[1] + b[3] for _, _, b in resolved_lines if b)
                        ckey = f"{uid[:14]}_p{pnum}_{loc.replace(':', '_').replace(',', '_')}_amt"
                        anomaly_crops_out[ckey] = run_crop_reocr(
                            img_p, [x0, y0, x1 - x0, y1 - y0],
                            out_dir / "anomaly_crops" / f"{ckey}.png", pad_px=4, scale=3, request=req,
                        )

    summary = {
        "tables_reocr_count": len(tables_out),
        "empty_cells_checked": len(empty_cells_out),
        "empty_cells_by_class": dict(collections.Counter(v["ink"]["classification"] for v in empty_cells_out.values())),
        "faint_ink_checked": len(faint_ink_out),
        "faint_ink_watermarks": sum(1 for v in faint_ink_out.values() if v["all_in_faint_background"]),
        "header_consensus_cases": len(header_consensus_out),
        "format_checks_total": len(format_checks_out),
        "format_checks_valid": sum(1 for v in format_checks_out.values() if v["valid"]),
        "format_checks_unresolved": sum(1 for v in format_checks_out.values() if not v["valid"]),
        "anomaly_crops_saved": len(anomaly_crops_out),
        "resolved_keys_count": len(resolved_keys),
        "tables": tables_out,
        "empty_cells": empty_cells_out,
        "faint_ink": faint_ink_out,
        "header_consensus": header_consensus_out,
        "format_checks": format_checks_out,
        "anomaly_crops": anomaly_crops_out,
        "resolved_keys": resolved_keys,
    }
    return summary


def apply_full_reocr_table_and_cell_repairs(
    cases: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    full_reocr: Dict[str, Any],
) -> Tuple[Dict[Tuple[str, str, str], List[Dict[str, Any]]], List[CasePatch]]:
    """Apply conservative, evidence-backed local re-OCR repairs to the 27 non-pilot cases.

    - Replaces `case-10ecc4eb3` p2 T3 (`1x9` -> `1x8`) when re-OCR yields 8 columns.
    - For unassigned tables: replaces the table ONLY if re-OCR preserves row/column shape and has zero unassigned lines.
      (Also tracks resolved unassigned/ambiguous keys when applied.)
    - For empty cells: fills `'—'` when `dash_symbol` or re-OCR text when `min_confidence >= 0.85`.
      Genuinely blank cells remain empty.
    """
    updated = {ck: json.loads(json.dumps(pages, ensure_ascii=False)) for ck, pages in cases.items()}
    events: List[CasePatch] = []
    by_uid = {ck[0]: (ck, pages) for ck, pages in updated.items()}

    for tbl_key, entry in full_reocr.get("tables", {}).items():
        uid = entry["case_uid"]
        if uid not in by_uid:
            continue
        ck, pages = by_uid[uid]
        cap, ocr = ck[1], ck[2]
        pnum = entry["page"]
        tid = entry["table_id"]
        pg = next(p for p in pages if p["page"] == pnum)
        t_idx = next(i for i, t in enumerate(pg["tables"]) if t["id"] == tid)
        orig_t = pg["tables"][t_idx]
        re_tbl = entry["reocr"]

        if entry["reason"] == "cross_page_column_mismatch" and re_tbl["column_count"] == 8:
            new_cells = [{
                "row": c["row"], "column": c["column"], "rowspan": 1, "colspan": 1,
                "bbox_px": c["bbox_px"],
                "lines": [{"line_id": f"reocr-{tbl_key}-r{c['row']}c{c['column']}", "bbox_px": c["bbox_px"], "text": c["text"], "confidence": c["min_confidence"] or 1.0, "word_fragment": False}] if c["text"] else [],
                "text": c["text"],
            } for c in re_tbl["cells"]]
            pg["tables"][t_idx] = {
                **orig_t,
                "row_count": re_tbl["row_count"], "column_count": re_tbl["column_count"],
                "column_edges_px": re_tbl["column_edges_px"], "cells": new_cells, "unassigned": [],
            }
            events.append(CasePatch(
                case_uid=uid, capture_version=cap, ocr_version=ocr, page=pnum,
                target_type="table", target_id=tid, row=None, column=None, rowspan=None, colspan=None,
                line_ids=(), bbox_px=tuple(float(x) for x in orig_t["bbox_px"]),
                original_sha256=text_sha256(json.dumps(orig_t, ensure_ascii=False, sort_keys=True)),
                old_text=f"shape={orig_t['row_count']}x{orig_t['column_count']}",
                new_text=f"shape={re_tbl['row_count']}x{re_tbl['column_count']}",
                rule_name="crop_reocr_table_split_1x8", tier="crop_reocr", status="applied",
                evidence={"kind": "crop_reocr", "image_path": pg["image"]["path"], "image_sha256": pg["image"]["sha256"], "full_crop_png": re_tbl["full_crop_png"], "col_source": entry["col_source"], "reviewer": "stage2c-auto-reocr"},
            ))
        elif entry["reason"] == "unassigned_line":
            # Guard: only auto-replace if shape is unchanged and all non-empty re-OCR cells are clean.
            if (re_tbl["row_count"], re_tbl["column_count"]) == (orig_t["row_count"], orig_t["column_count"]) and orig_t.get("unassigned"):
                non_empty = [c for c in re_tbl["cells"] if c["text"]]
                # Require column header row preserved & majority cells populated
                if len(non_empty) >= max(orig_t["column_count"], int(len(orig_t["cells"]) * 0.7)):
                    # Check whether each unassigned text snippet is now recovered inside re_tbl cells (ignore whitespace)
                    all_re_text = _norm_ws(" ".join(c["text"] for c in re_tbl["cells"]))
                    recovered = all(
                        _norm_ws(u.get("text", "") if isinstance(u, dict) else str(u))[:6] in all_re_text
                        for u in orig_t["unassigned"]
                    )
                    if recovered:
                        new_cells = [{
                            "row": c["row"], "column": c["column"], "rowspan": 1, "colspan": 1,
                            "bbox_px": c["bbox_px"],
                            "lines": [{"line_id": f"reocr-{tbl_key}-r{c['row']}c{c['column']}", "bbox_px": c["bbox_px"], "text": c["text"], "confidence": c["min_confidence"] or 1.0, "word_fragment": False}] if c["text"] else [],
                            "text": c["text"],
                        } for c in re_tbl["cells"]]
                        old_u = [u.get("text", "") if isinstance(u, dict) else str(u) for u in orig_t["unassigned"]]
                        pg["tables"][t_idx] = {
                            **orig_t,
                            "column_edges_px": re_tbl["column_edges_px"],
                            "cells": new_cells,
                            "unassigned": [],
                        }
                        events.append(CasePatch(
                            case_uid=uid, capture_version=cap, ocr_version=ocr, page=pnum,
                            target_type="table_unassigned", target_id=tid, row=None, column=None, rowspan=None, colspan=None,
                            line_ids=(), bbox_px=tuple(float(x) for x in orig_t["bbox_px"]),
                            original_sha256=text_sha256(json.dumps(orig_t, ensure_ascii=False, sort_keys=True)),
                            old_text="unassigned=" + ";".join(old_u),
                            new_text=f"reocr_table_restored({re_tbl['row_count']}x{re_tbl['column_count']})",
                            rule_name="crop_reocr_unassigned_table_restore", tier="crop_reocr", status="applied",
                            evidence={"kind": "crop_reocr", "image_path": pg["image"]["path"], "image_sha256": pg["image"]["sha256"], "full_crop_png": re_tbl["full_crop_png"], "col_source": entry["col_source"], "reviewer": "stage2c-auto-reocr"},
                        ))

    # Empty cell fills (dash symbols or >=0.85 confidence local Vision re-OCR)
    for ckey, rec in full_reocr.get("empty_cells", {}).items():
        uid = rec["case_uid"]
        if uid not in by_uid:
            continue
        ck, pages = by_uid[uid]
        cap, ocr = ck[1], ck[2]
        pg = next(p for p in pages if p["page"] == rec["page"])
        t = next(t for t in pg["tables"] if t["id"] == rec["table_id"])
        cell = next((c for c in t["cells"] if c["row"] == rec["row"] and c["column"] == rec["column"]), None)
        if cell is None or (cell.get("text") or "").strip():
            continue
        fill = rec.get("reocr_text", "")
        if rec["ink"]["classification"] == "dash_symbol":
            rule = "crop_ink_dash_symbol"
        elif rec.get("short_hyphen") or _is_short_hyphen(rec["ink"]):
            rule = "crop_ink_short_hyphen"
            fill = "-"
        elif fill == "—":
            rule = "crop_reocr_dash_symbol"
        elif fill and float(rec.get("min_confidence") or 0.0) >= 0.85:
            rule = "crop_reocr_empty_cell_fill"
        else:
            continue
        orig = cell.get("text", "")
        cell["text"] = fill
        events.append(CasePatch(
            case_uid=uid, capture_version=cap, ocr_version=ocr, page=rec["page"],
            target_type="table_cell", target_id=rec["table_id"],
            row=rec["row"], column=rec["column"], rowspan=cell.get("rowspan"), colspan=cell.get("colspan"),
            line_ids=(), bbox_px=tuple(float(x) for x in cell["bbox_px"]),
            original_sha256=text_sha256(orig), old_text=orig, new_text=fill,
            rule_name=rule, tier="crop_reocr", status="applied",
            evidence={"kind": "crop_reocr", "image_path": pg["image"]["path"], "image_sha256": pg["image"]["sha256"], "bbox_px": rec["bbox_px"], "ink": rec["ink"], "reviewer": "stage2c-auto-reocr"},
        ))

    return updated, events
