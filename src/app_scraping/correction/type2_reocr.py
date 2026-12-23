"""Local crop-based Apple Vision re-OCR & blank/dash verification for Type 2 anomalies.

All intermediate crops and candidate JSON results are written strictly under
`data/corrections/<run-id>/reocr/`. Never touches `data/production/` or calls online APIs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .validation import check_work_outputs


def crop_ink_stats(pil_gray_crop) -> Dict[str, Any]:
    """Measure dark ink ratio and horizontal dash geometry in a grayscale crop."""
    import cv2
    import numpy as np

    arr = np.array(pil_gray_crop)
    if arr.size == 0:
        return {"ink_ratio": 0.0, "dash_like": False, "classification": "empty"}
    h, w = arr.shape[:2]
    # Exclude 2px outer border so table grid lines don't count as cell ink.
    inner = arr[min(2, h // 4): max(h - 2, h // 4 + 1), min(2, w // 4): max(w - 2, w // 4 + 1)]
    ink_mask = inner < 185
    ink_ratio = float(ink_mask.sum()) / float(max(inner.size, 1))
    if ink_ratio < 0.0005:
        return {"ink_ratio": round(ink_ratio, 6), "dash_like": False, "classification": "blank"}

    ys, xs = np.where(ink_mask)
    box_w = int(xs.max() - xs.min() + 1)
    box_h = int(ys.max() - ys.min() + 1)
    # Em-dash '—' is thin horizontally and wide relative to height.
    dash_like = bool(box_w >= 6 and box_h <= 5 and (box_w / max(box_h, 1)) >= 2.5)
    return {
        "ink_ratio": round(ink_ratio, 6),
        "ink_bbox": [int(xs.min()), int(ys.min()), box_w, box_h],
        "dash_like": dash_like,
        "classification": "dash_symbol" if dash_like else "has_text_ink",
    }


def _upscale_rgb(crop_img, scale: int = 3):
    from PIL import Image

    w, h = crop_img.size
    return crop_img.resize((max(1, w * scale), max(1, h * scale)), Image.Resampling.LANCZOS)


def run_crop_reocr(
    image_path: Path,
    bbox_px: Sequence[float],
    out_png: Path,
    *,
    pad_px: int = 6,
    scale: int = 3,
    request=None,
) -> Dict[str, Any]:
    """Crop a region from a read-only original PNG, save under corrections/, and re-OCR locally."""
    from PIL import Image
    from ..vision_ocr import make_request, recognize_pixels

    check_work_outputs(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    x, y, w, h = [float(v) for v in bbox_px]
    with Image.open(image_path) as full_img:
        iw, ih = full_img.size
        left = max(0, int(x) - pad_px)
        top = max(0, int(y) - pad_px)
        right = min(iw, int(round(x + w)) + pad_px)
        bottom = min(ih, int(round(y + h)) + pad_px)
        crop = full_img.crop((left, top, right, bottom)).convert("RGB")
        gray = crop.convert("L")
        ink = crop_ink_stats(gray)
        upscaled = _upscale_rgb(crop, scale=scale)
        upscaled.save(out_png)

    req = request if request is not None else make_request()
    ocr_res = recognize_pixels(upscaled, req, label=str(out_png.name))
    return {
        "source_image": str(image_path),
        "bbox_px": [x, y, w, h],
        "crop_box": [left, top, right - left, bottom - top],
        "crop_png": str(out_png),
        "ink": ink,
        "text": ocr_res["text"],
        "lines": ocr_res["lines"],
        "elapsed_ms": ocr_res["elapsed_ms"],
    }


def detect_vertical_column_anchors(
    header_ocr_lines: Sequence[Dict[str, Any]],
    table_bbox: Sequence[float],
    scale: int = 2,
) -> List[Tuple[float, float]]:
    """Compute column x-ranges from known English/Chinese multi-column header bands (fallback helper)."""
    tx, _, tw, _ = table_bbox
    if not header_ocr_lines:
        return [(tx, tx + tw)]
    xs = sorted(float(ln["bbox_px"][0]) / scale + tx for ln in header_ocr_lines)
    return [(xs[i], xs[i + 1] if i + 1 < len(xs) else tx + tw) for i in range(len(xs))]


def reocr_table_by_edges(
    image_path: Path,
    row_edges: Sequence[float],
    col_edges: Sequence[float],
    out_dir: Path,
    *,
    prefix: str,
    scale: int = 3,
    request=None,
) -> Dict[str, Any]:
    """Re-OCR every cell of a table given exact pixel row and column edges."""
    from PIL import Image
    from ..vision_ocr import make_request, recognize_pixels

    check_work_outputs(out_dir / f"{prefix}.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    req = request if request is not None else make_request()
    cells_out: List[Dict[str, Any]] = []
    with Image.open(image_path) as full_img:
        for ri in range(len(row_edges) - 1):
            y0, y1 = float(row_edges[ri]), float(row_edges[ri + 1])
            for ci in range(len(col_edges) - 1):
                x0, x1 = float(col_edges[ci]), float(col_edges[ci + 1])
                bbox = (x0 + 2, y0 + 2, max(1.0, x1 - x0 - 4), max(1.0, y1 - y0 - 4))
                left, top = int(bbox[0]), int(bbox[1])
                right, bottom = int(round(bbox[0] + bbox[2])), int(round(bbox[1] + bbox[3]))
                crop = full_img.crop((left, top, right, bottom)).convert("RGB")
                ink = crop_ink_stats(crop.convert("L"))
                text = ""
                confs: List[float] = []
                if ink["classification"] == "dash_symbol":
                    text = "—"
                elif ink["classification"] == "has_text_ink":
                    upscaled = _upscale_rgb(crop, scale=scale)
                    res = recognize_pixels(upscaled, req, label=f"{prefix}_r{ri+1}c{ci+1}")
                    text = " ".join(ln["text"].strip() for ln in res["lines"] if ln["text"].strip())
                    confs = [float(ln["confidence"]) for ln in res["lines"]]
                cells_out.append({
                    "row": ri + 1,
                    "column": ci + 1,
                    "bbox_px": [round(v, 2) for v in bbox],
                    "ink": ink,
                    "text": text,
                    "min_confidence": min(confs) if confs else None,
                })

    # Also save full table reference crop for visual audit.
    full_crop_path = out_dir / f"{prefix}_full.png"
    with Image.open(image_path) as full_img:
        tbl_crop = full_img.crop((int(col_edges[0]), int(row_edges[0]), int(col_edges[-1]), int(row_edges[-1])))
        tbl_crop.save(full_crop_path)

    return {
        "source_image": str(image_path),
        "row_count": len(row_edges) - 1,
        "column_count": len(col_edges) - 1,
        "row_edges_px": [round(float(v), 2) for v in row_edges],
        "column_edges_px": [round(float(v), 2) for v in col_edges],
        "full_crop_png": str(full_crop_path),
        "cells": cells_out,
    }


def _find_col_splits_from_header_image(gray_table, expected_cols: int, header_bottom_rel: int, total_x0: float) -> Optional[List[float]]:
    """Detect column start edges inside a clean shaded table header using vertical whitespace runs."""
    import numpy as np

    if header_bottom_rel <= 4:
        return None
    hdr = gray_table[2:header_bottom_rel, :]
    col_ink = (hdr < 165).sum(axis=0)
    # Smooth slightly to ignore 1px noise
    empty = col_ink == 0
    # Find wide blank runs separating header columns
    runs = []
    start = None
    for idx, val in enumerate(empty):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(empty)))
    # Filter internal gaps (exclude left/right table margins)
    gaps = [(a, b, b - a) for a, b in runs if a > 5 and b < hdr.shape[1] - 5 and (b - a) >= 12]
    if len(gaps) < expected_cols - 1:
        return None
    # Pick widest expected_cols-1 gaps, then sort left-to-right
    chosen = sorted(sorted(gaps, key=lambda g: -g[2])[: expected_cols - 1], key=lambda g: g[0])
    # Anchor each column split near right edge of blank gap (just before next header label starts)
    splits = [total_x0] + [round(total_x0 + max(0, b - 4), 2) for _a, b, _w in chosen] + [total_x0 + hdr.shape[1]]
    return splits


def run_pilot_anomaly_reocr(src, out_dir: Path, *, request=None) -> Dict[str, Any]:
    """Execute targeted local Vision re-OCR on the Stage 2B pilot structural/text anomalies."""
    import cv2
    import numpy as np
    from PIL import Image
    from ..vision_ocr import make_request

    check_work_outputs(out_dir / "reocr_summary.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    req = request if request is not None else make_request()
    results: Dict[str, Any] = {"tables": {}, "cells": {}, "questions": {}}

    # 1. case-e79d514b5 p2 T2 (Owner Particulars merged 6 cols instead of 8 cols)
    for ck, pages in src.cases.items():
        uid = ck[0]
        if uid.startswith("case-e79d514b5"):
            p2 = pages[1]
            p3 = pages[2]
            t2 = next(t for t in p2["tables"] if t["id"] == "T2")
            t1_p3 = next(t for t in p3["tables"] if t["id"] == "T1")
            img_p = Path(p2["image"]["path"])
            tx, ty, tw, th = t2["bbox_px"]
            with Image.open(img_p) as im:
                gray_t = np.array(im.crop((int(tx), int(ty), int(tx + tw), int(ty + th))).convert("L"))
            # Detect header row bottom relative to t2
            rel_row_edges = [float(y) - ty for y in t2["row_edges_px"]]
            hdr_h = int(rel_row_edges[1]) if len(rel_row_edges) >= 2 else int(th * 0.5)
            # Compute 8-column edges directly from blank header gaps, falling back to p3's 8-col edges.
            auto_cols = _find_col_splits_from_header_image(gray_t, 8, hdr_h, tx)
            col_edges = auto_cols if auto_cols else [float(c) for c in t1_p3["column_edges_px"]]
            results["tables"]["case-e79d514b5_p2_T2"] = {
                "original_shape": [t2["row_count"], t2["column_count"]],
                "col_source": "header_gap_projection" if auto_cols else "p3_T1_edges",
                "reocr": reocr_table_by_edges(
                    img_p,
                    t2["row_edges_px"],
                    col_edges,
                    out_dir / "case_e79d514b5_p2_T2",
                    prefix="owner_particulars",
                    scale=3,
                    request=req,
                ),
            }

        # 2. case-b996c19b3 p3 T1 r2c8 (possible_missing_cell -> verify genuinely blank)
        elif uid.startswith("case-b996c19b3"):
            p3 = pages[2]
            t1 = next(t for t in p3["tables"] if t["id"] == "T1")
            cell = next(c for c in t1["cells"] if c["row"] == 2 and c["column"] == 8)
            results["cells"]["case-b996c19b3_p3_T1_r2c8"] = run_crop_reocr(
                Path(p3["image"]["path"]),
                cell["bbox_px"],
                out_dir / "case_b996c19b3_p3_T1_r2c8.png",
                pad_px=0,
                scale=3,
                request=req,
            )

        # 3. case-e32dba81b p6 T3 (unassigned 'HK$80,000現金一' + 6 dash cells)
        elif uid.startswith("case-e32dba81b"):
            p6 = pages[5]
            t3 = next(t for t in p6["tables"] if t["id"] == "T3")
            img_p = Path(p6["image"]["path"])
            tx, ty, tw, th = t3["bbox_px"]
            # Use header gap projection for exact 7 columns, falling back to existing column_edges_px.
            with Image.open(img_p) as im:
                gray_t = np.array(im.crop((int(tx), int(ty), int(tx + tw), int(ty + th))).convert("L"))
            hdr_h = int(float(t3["row_edges_px"][1]) - ty)
            auto_cols = _find_col_splits_from_header_image(gray_t, 7, hdr_h, tx)
            col_edges = auto_cols if auto_cols else [float(c) for c in t3["column_edges_px"]]
            results["tables"]["case-e32dba81b_p6_T3"] = {
                "original_shape": [t3["row_count"], t3["column_count"]],
                "original_unassigned": t3.get("unassigned", []),
                "col_source": "header_gap_projection" if auto_cols else "original_t3_edges",
                "reocr": reocr_table_by_edges(
                    img_p,
                    t3["row_edges_px"],
                    col_edges,
                    out_dir / "case_e32dba81b_p6_T3",
                    prefix="deposit_ledger",
                    scale=3,
                    request=req,
                ),
            }

    # 4. Question Q177 □ unreadable char, Q1 ocr_readings_differ, Q3 AT-prefix check
    import json
    for q in src.questions:
        if q["number"] == 177:
            shot = q["screenshots"][-1]["path"]
            with Image.open(shot) as im:
                iw, ih = im.size
            # Bottom of explanation block holds 'D現時查冊沒有顯示負擔解除，反而多了新的負\n擔。'
            bbox = [iw * 0.22, ih * 0.72, iw * 0.56, ih * 0.14]
            results["questions"]["Q177_explanation_tail"] = run_crop_reocr(
                Path(shot), bbox, out_dir / "Q177_explanation_tail.png", pad_px=4, scale=2, request=req
            )
        elif q["number"] == 3:
            shot = q["screenshots"][0]["path"]
            with Image.open(shot) as im:
                iw, ih = im.size
            bbox = [iw * 0.24, ih * 0.565, iw * 0.45, ih * 0.08]
            results["questions"]["Q3_option_D"] = run_crop_reocr(
                Path(shot), bbox, out_dir / "Q3_option_D.png", pad_px=4, scale=2, request=req
            )
        elif q["number"] == 1:
            shot = q["screenshots"][0]["path"]
            with Image.open(shot) as im:
                iw, ih = im.size
            bbox = [iw * 0.22, ih * 0.30, iw * 0.56, ih * 0.07]
            results["questions"]["Q1_stem"] = run_crop_reocr(
                Path(shot), bbox, out_dir / "Q1_stem.png", pad_px=4, scale=2, request=req
            )

    return results
