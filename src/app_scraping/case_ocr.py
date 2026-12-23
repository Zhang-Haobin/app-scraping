"""Read a verified case cache offline and preserve the evidence behind its OCR."""

import argparse
from datetime import date
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import unicodedata

import cv2
import numpy as np
from PIL import Image

from .atomic_files import atomic_json
from .reference_layout import PDF_SOURCE
from .vision_ocr import LANGUAGES, make_request, objc, recognize_image, recognize_pixels


DATE = re.compile(r"(?<!\d)\d{4}\s*[-./年－–—]\s*\d{1,2}\s*[-./月－–—]\s*\d{1,2}(?:日)?(?!\d)")
DATE_SHAPE = re.compile(r"(?<![A-Za-z0-9])[0-9OIl]{4}\s*[-./年－–—]\s*[0-9OIl]{1,2}\s*[-./月－–—]\s*[0-9OIl]{1,2}(?:日)?(?![0-9A-Za-z])", re.I)
AMOUNT = re.compile(r"HK\s*\$\s*([^\s；;：:，。)）]+)", re.I)
AMOUNT_VALUE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{2})?")
ID_LABEL = re.compile(r"MEMORIAL\s*NO\.?|DOCUMENT\s*(?:NO\.?|NUMBER)|PRINT\s*CONTROL|\bPRN\b|文書編號|契據編號|註冊摘要編號", re.I)
ID_VALUE = re.compile(r"(?=[A-Z0-9/-]*\d)(?:[A-Z][A-Z0-9]*(?:[-/][A-Z0-9]+)*|\d+(?:[-/]\d+)+)", re.I)
CN_PAGE = re.compile(r"第\s*(\d+)\s*[頁页]\s*[,，、]?\s*共\s*(\d+)\s*[頁页]")
EN_PAGE = re.compile(r"\bPAGE\s*(\d+)\s*[O0]F\s*(\d+)\b", re.I)
FILE_NAMES = {"page.png", "window.png", "metadata.json"}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def load_cache(root):
    root = root.resolve(strict=True)
    manifest_path = root / "manifest.json"
    if manifest_path.resolve().parent != root:
        raise ValueError("manifest.json must be inside the cache")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    total = manifest.get("expected_pages")
    pages = manifest.get("pages", [])
    identity = manifest.get("identity") or {}
    if (not isinstance(total, int) or total < 1 or manifest.get("actual_pages") != total
            or [page.get("page") for page in pages] != list(range(1, total + 1))):
        raise ValueError("manifest page order or count is incomplete")
    if (manifest.get("status") != "captured" or identity.get("status") != "verified"
            or any(manifest.get(key) for key in ("missing_pages", "pending_checks", "integrity_anomalies"))):
        raise ValueError("cache has unresolved capture or identity evidence")
    hashes = {"manifest.json": sha256(manifest_bytes).hexdigest()}
    inputs = []
    seen, seen_pixels = set(), set()
    for page in pages:
        directory = (root / page["path"]).resolve(strict=True)
        files = page.get("files_sha256", {})
        if not directory.is_relative_to(root) or set(files) != FILE_NAMES:
            raise ValueError(f"invalid path or file list for page {page['page']}")
        for name, expected_hash in files.items():
            path = directory / name
            if path.resolve().parent != directory or file_hash(path) != expected_hash:
                raise ValueError(f"cache hash or path mismatch: {path}")
            hashes[path.relative_to(root).as_posix()] = expected_hash
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        # The capture metadata hashes pixels. The manifest hashes file bytes.
        pixel_digest = metadata.get("page_sha256")
        if (metadata.get("page") != page["page"] or metadata.get("total") != total
                or not pixel_digest or pixel_digest in seen_pixels or files["page.png"] in seen):
            raise ValueError(f"inconsistent or duplicate page {page['page']}")
        seen.add(files["page.png"])
        seen_pixels.add(pixel_digest)
        inputs.append((page["page"], directory / "page.png", metadata))
    # Include navigation metadata and incidental cache files in the read-only
    # snapshot too. The manifest remains authoritative for the captured pages.
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected symbolic link in capture cache: {path}")
        relative = path.relative_to(root).as_posix()
        if path.is_file() and relative not in hashes:
            hashes[relative] = file_hash(path)
    return manifest, inputs, hashes


def edges(box):
    x, y, w, h = box
    return x, y, x + w, y + h


def content_bbox(items):
    boxes = [edges(item["bbox_px"]) for item in items]
    x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    return [x, y, round(max(b[2] for b in boxes) - x, 2), round(max(b[3] for b in boxes) - y, 2)]


def center(item):
    x, y, w, h = item["bbox_px"]
    return x + w / 2, y + h / 2


def baselines(items, tolerance):
    groups = []
    for item in sorted(items, key=lambda row: center(row)[1]):
        if groups and center(item)[1] - median(center(row)[1] for row in groups[-1]) <= tolerance:
            groups[-1].append(item)
        else:
            groups.append([item])
    return [sorted(group, key=lambda item: item["bbox_px"][0]) for group in groups]


def ordered(items):
    return [item for row in baselines(items, 5) for item in row]


def split_margins(items, horizontal, size, line_height):
    width, height = size
    counters = [item for item in items if center(item)[1] > height * .8
                and (CN_PAGE.search(item["text"]) or EN_PAGE.search(item["text"]))]
    footer_limit = height * .9
    if counters:
        top = min(item["bbox_px"][1] for item in counters)
        rules = [y for x0, y, x1 in horizontal if x1 - x0 > width * .6 and 0 < top - y < 2 * line_height]
        footer_limit = max(rules) + 1 if rules else top - .7 * line_height
    header_rules = [y for x0, y, x1 in horizontal if x1 - x0 > width * .6 and y < height * .18]
    header_limit = min(header_rules) if header_rules else 0
    header, body, footer = [], [], []
    for item in items:
        _, y, _, _ = item["bbox_px"]
        target = footer if center(item)[1] >= footer_limit else header if y < header_limit else body
        target.append(item)
    return header, body, footer, (header_limit, footer_limit)


def rules_from_image(gray, height):
    # The watermark and alternating fills are lighter than the document rules.
    ink = (gray < 218).astype("uint8")
    def runs(kernel, horizontal):
        result = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
        _, _, stats, _ = cv2.connectedComponentsWithStats(result)
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h, _ in stats[1:]
                if (h if horizontal else w) <= max(5, height * .33)]
    return ([(x, y + h // 2, x + w) for x, y, w, h in runs((max(25, int(gray.shape[1] * .085)), 1), True)],
            [(x + w // 2, y, y + h) for x, y, w, h in runs((1, max(14, int(height * 1.6))), False)])


def cluster_x(values, tolerance):
    groups = []
    for value in sorted(values):
        if groups and value - median(groups[-1]) <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return groups


def sufficiently_covered(segments, start, end):
    intervals = sorted((max(start, a), min(end, b)) for a, b in segments if b > start and a < end)
    covered, stop = 0, start
    for a, b in intervals:
        covered += max(0, b - max(a, stop))
        stop = max(stop, b)
    return covered >= (end - start) * .63


def grid_cells(xs, ys, horizontal, vertical):
    """Join only rectangular regions with missing physical internal dividers."""
    cells = {(r, c): {(r, c)} for r in range(len(ys) - 1) for c in range(len(xs) - 1)}
    for r, c in cells:
        for dr, dc in ((1, 0), (0, 1)):
            adjacent = (r + dr, c + dc)
            if adjacent not in cells:
                continue
            if dc:
                strokes = [(a, b) for x, a, b in vertical if abs(x - xs[c + 1]) <= 3]
                start, end = ys[r], ys[r + 1]
            else:
                strokes = [(a, b) for a, y, b in horizontal if abs(y - ys[r + 1]) <= 3]
                start, end = xs[c], xs[c + 1]
            if not sufficiently_covered(strokes, start, end):
                merged = cells[r, c] | cells[adjacent]
                for slot in merged:
                    cells[slot] = merged
    unique = {frozenset(values) for values in cells.values()}
    result, irregular = [], False
    for region in unique:
        r, c = min(a for a, _ in region), min(b for _, b in region)
        nr, nc = max(a for a, _ in region) - r + 1, max(b for _, b in region) - c + 1
        if len(region) == nr * nc:
            result.append((r, c, nr, nc))
        else:
            result.extend((a, b, 1, 1) for a, b in region)
            irregular = True
    return sorted(result), irregular


def aligned_columns(rows, left, right, line_height):
    counts = [len(row) for row in rows]
    best = max(counts, default=0)
    starts = [item["bbox_px"][0] for row in rows for item in row]
    groups = cluster_x(starts, line_height * .68)
    if len(rows) == 1:
        anchors = [median(group) for group in groups]
    else:
        anchors = [median(group) for group in groups if len(group) >= 2]
        # A tightly aligned header/body row can supply an otherwise sparse column.
        strong_rows = [row for row in rows if len(row) == best]
        for row in strong_rows[:1]:
            for item in row:
                x = item["bbox_px"][0]
                if not any(abs(x - anchor) < line_height for anchor in anchors):
                    anchors.append(x)
    return [left, *[round(x - line_height * .36, 2) for x in sorted(anchors)[1:]], right]


def table_regions(horizontal, vertical, body, bounds, width, line_height):
    def has_grid_endpoints(left, y, right):
        return all(any(abs(x - edge) <= 4 and start - 3 <= y <= end + 3
                       for x, start, end in vertical) for edge in (left, right))

    long = [(a, y, b) for a, y, b in sorted(horizontal, key=lambda s: s[1])
            if (b - a > width * .58 or has_grid_endpoints(a, y, b)) and bounds[0] + 2 < y < bounds[1] - 1]
    long = [(a, y, b) for a, y, b in long
            if not any(left <= a + 3 and right >= b - 3 and right - left > b - a + line_height
                       and has_grid_endpoints(left, y, right) for left, _, right in long)]
    bands = []
    for (x0, top, x1), (lo, bottom, hi) in zip(long, long[1:]):
        if abs(lo - x0) > line_height or abs(hi - x1) > line_height:
            continue
        rows = [item for item in body if top <= center(item)[1] < bottom]
        grid_edge = any(abs(x - x0) < 4 and a <= top + 3 and b >= bottom - 3 for x, a, b in vertical)
        starts = [item["bbox_px"][0] for item in rows]
        plausible = (bottom - top <= 8 * line_height and len(starts) >= 2
                     and min(starts) < x0 + line_height * 2
                     and max(starts) - min(starts) > 3 * line_height)
        if plausible or grid_edge:
            if bands and bands[-1][2][-1] == top:
                bands[-1][2].append(bottom)
            else:
                bands.append((x0, x1, [top, bottom]))
    return bands


def text_piece(item, words):
    return {"id": item["id"], "text": " ".join(word["text"] for word in words),
            "confidence": item["confidence"], "bbox_px": content_bbox(words), "word_fragment": True}


def make_table(body, xs, ys, spans, line_height, layout):
    nr, nc = len(ys) - 1, len(xs) - 1
    slots, cells, unmatched = {}, [], []
    for r, c, nr_span, nc_span in spans:
        x, y = xs[c], ys[r]
        cell = {"row": r + 1, "column": c + 1, "rowspan": nr_span, "colspan": nc_span,
                "bbox_px": [x, y, xs[c + nc_span] - x, ys[r + nr_span] - y], "items": []}
        cells.append(cell)
        for a in range(r, r + nr_span):
            for b in range(c, c + nc_span):
                slots[a, b] = cell

    def column(x):
        return max(0, min(nc - 1, int(np.searchsorted(xs, x, side="right") - 1)))

    used = set()
    issues = []
    for item in body:
        x, y, end, _ = edges(item["bbox_px"])
        _, cy = center(item)
        if not (ys[0] <= cy < ys[-1] and xs[0] - line_height * .35 <= x < xs[-1]):
            continue
        used.add(item["id"])
        r = int(np.searchsorted(ys, cy, side="right") - 1)
        cell = slots[r, column(x + line_height * .22)]
        right = cell["bbox_px"][0] + cell["bbox_px"][2]
        if end - right <= line_height * .85 or right == xs[-1]:
            cell["items"].append(item)
            continue
        words = item.get("words", [])
        pieces = {}
        for word in words:
            key = slots[r, column(center(word)[0])]["column"]
            pieces.setdefault(key, []).append(word)
        def fits(word):
            left, _, right, _ = edges(word["bbox_px"])
            target = slots[r, column(center(word)[0])]
            a, _, b, _ = edges(target["bbox_px"])
            return left >= a - .55 * line_height and right <= b + .55 * line_height

        if (len(pieces) > 1 and " ".join(w["text"] for w in words) == " ".join(item["text"].split())
                and all(fits(word) for word in words)):
            for key, group in pieces.items():
                slots[r, key - 1]["items"].append(text_piece(item, group))
        else:
            unmatched.append(item)
            issues.append(("ambiguous_cell", [item["id"]], "文字框跨列，已單獨保留"))
    if nr > 1:
        populated = {(cell["row"], cell["column"]) for cell in cells if cell["items"]}
        prevalent = {column for column in range(1, nc + 1)
                     if sum((r, column) in populated for r in range(1, nr + 1)) >= max(2, math.ceil(nr * .7))}
        for cell in cells:
            if (cell["column"] in prevalent and not cell["items"] and not unmatched
                    and sum(r == cell["row"] for r, _ in populated) >= max(1, nc - 1)):
                issues.append(("possible_missing_cell", [], f"第 {cell['row']} 行第 {cell['column']} 列為空"))
    return {"layout": layout, "bbox_px": [xs[0], ys[0], xs[-1] - xs[0], ys[-1] - ys[0]],
            "row_count": nr, "column_count": nc, "row_edges_px": ys, "column_edges_px": xs,
            "cells": cells, "unassigned_items": unmatched, "issues": issues}, used


def bordered_tables(horizontal, vertical, body, bounds, width, line_height):
    tables, used = [], set()
    for left, right, ys in table_regions(horizontal, vertical, body, bounds, width, line_height):
        relevant = [item for item in body if ys[0] <= center(item)[1] < ys[-1]]
        verticals = [x for x, a, b in vertical if left - 3 <= x <= right + 3
                     and min(b, ys[-1]) - max(a, ys[0]) > line_height]
        grid = any(abs(x - left) <= 4 for x in verticals) and any(abs(x - right) <= 4 for x in verticals)
        if grid:
            xs = [left, *[int(median(group)) for group in cluster_x(verticals, 3)
                          if left + 4 < median(group) < right - 4], right]
            ys = sorted(set(ys) | {y for a, y, b in horizontal if ys[0] + 4 < y < ys[-1] - 4
                                   and any(abs(a - x) < 5 for x in xs)
                                   and any(abs(b - x) < 5 for x in xs)
                                   and all(abs(y - prior) > 3 for prior in ys)})
            spans, irregular = grid_cells(xs, ys, horizontal, vertical)
        else:
            groups = [[item for item in relevant if top <= center(item)[1] < bottom]
                      for top, bottom in zip(ys, ys[1:])]
            xs = aligned_columns(groups, left, right, line_height)
            spans = [(r, c, 1, 1) for r in range(len(ys) - 1) for c in range(len(xs) - 1)]
            irregular = False
        table, ids = make_table(relevant, xs, ys, spans, line_height, "grid" if grid else "horizontal_rules")
        if irregular:
            table["issues"].append(("irregular_merge", [], "格線缺口無法還原為矩形合併儲存格"))
        tables.append(table)
        used.update(ids)
    return tables, used


def borderless_tables(body, line_height):
    """Require repeated horizontal anchors across multiple baselines."""
    tables, used = [], set()
    groups = baselines(body, line_height * .67)
    runs = []
    for group in groups:
        x_positions = [item["bbox_px"][0] for item in group]
        gaps = [edges(b["bbox_px"])[0] - edges(a["bbox_px"])[2] for a, b in zip(group, group[1:])]
        aligned = (runs and len(x_positions) == len(runs[-1][-1])
                   and all(abs(x - other["bbox_px"][0]) <= line_height * .75
                           for x, other in zip(x_positions, runs[-1][-1]))
                   and center(group[0])[1] - center(runs[-1][-1][0])[1] <= 3.2 * line_height)
        if gaps and min(gaps) >= line_height * 1.1:
            if aligned:
                runs[-1].append(group)
            else:
                runs.append([group])
    for run in runs:
        if len(run) < 3 and not (len(run) == 2 and all(row[0]["text"].rstrip().endswith((":", "：")) for row in run)):
            continue
        items = [item for row in run for item in row]
        x, top, right, bottom = edges(content_bbox(items))
        # Repeated anchors mark the start of each row. A value-only baseline
        # before the next anchor can be a wrap of the previous value.
        ys = [top - 1, *[min(item["bbox_px"][1] for item in row) - .25 * line_height
                         for row in run[1:]], bottom + 1]
        xs = aligned_columns(run, x - 1, right + 1, line_height)
        spans = [(r, c, 1, 1) for r in range(len(ys) - 1) for c in range(len(xs) - 1)]
        table, ids = make_table(body, xs, ys, spans, line_height, "alignment")
        tables.append(table)
        used.update(ids)
    return tables, used


def word_geometry(request, rows, size):
    width, height = size
    with objc.autorelease_pool():
        candidates = (values[0] for observation in request.results() or ()
                      if (values := observation.topCandidates_(1)))
        for row, candidate in zip(rows, candidates):
            value = row["text"]
            if value != str(candidate.string()):
                continue
            words = []
            for match in re.finditer(r"\S+", value):
                utf16_start = len(value[:match.start()].encode("utf-16-le")) // 2
                utf16_length = len(match.group().encode("utf-16-le")) // 2
                rect, _ = candidate.boundingBoxForRange_error_((utf16_start, utf16_length), None)
                if rect is not None:
                    box = rect.boundingBox()
                    words.append({"text": match.group(), "bbox_px": [
                        round(box.origin.x * width, 2), round((1 - box.origin.y - box.size.height) * height, 2),
                        round(box.size.width * width, 2), round(box.size.height * height, 2)]})
            row["words"] = words


def normalized(value):
    return unicodedata.normalize("NFKC", value)


def validation(value, context=""):
    value = normalized(value)
    prefix = ID_LABEL.search(value)
    context = normalized(context)
    tagged_dates = re.search(r"日期|有效期|\bDATE\b|\bVALIDITY\b", context, re.I)
    candidates = [m.group() for m in DATE_SHAPE.finditer(value)]
    if tagged_dates and not candidates and re.search(r"\d", value):
        candidates = [re.split(r"[；;]", value)[0]]
    issues = []
    for candidate in candidates:
        match = DATE.fullmatch(candidate)
        try:
            if match is None:
                raise ValueError
            date(*map(int, re.findall(r"\d+", match.group())))
        except ValueError:
            issues.append("date_format")
    if re.search(r"HK\s*\$", value, re.I):
        matches = list(AMOUNT.finditer(value))
        if not matches or any(not AMOUNT_VALUE.fullmatch(m.group(1)) for m in matches):
            issues.append("amount_format")
    tail = value[prefix.end():].strip() if prefix else ""
    explicit = tail.startswith((":", "："))
    tagged_id = bool(ID_LABEL.search(context))
    id_value = tail.lstrip(" :：") if explicit else value.strip()
    if (explicit or tagged_id) and not ID_VALUE.fullmatch(id_value):
        issues.append("document_id_format")
    return sorted(set(issues))


def critical(value, context):
    return bool(DATE_SHAPE.search(normalized(value)) or re.search(r"HK\s*\$", normalized(value), re.I)
                or re.search(r"\d.*\d", value) and ID_LABEL.search(normalized(context + " " + value))
                or re.search(r"(?:\d[\d ,.\-/]*\d|[A-Z]{1,5}-[A-Z0-9-]*\d+)", value.strip()))


def choose_retry(original, candidate, reasons, context):
    src, dst = original["text"], candidate["text"]
    if src == dst:
        return False, "same_text", False
    if dst and re.sub(r"\s+", "", src) == re.sub(r"\s+", "", dst):
        if candidate["confidence"] > original["confidence"]:
            return True, "same_characters_and_stronger_retry", False
        return False, "same_characters", False
    if ("date_format" in reasons and dst and not validation(dst, context)
            and re.sub(r"[\s./－–—-]", "", src) == re.sub(r"[\s./－–—-]", "", dst)
            and any(DATE.finditer(dst))):
        return True, "only_date_separators_changed", False
    return False, "unresolved_conflict" if dst else "no_spatial_match", True


def retry_line(image, item, reasons, context, request, recognize=recognize_pixels):
    x, y, right, bottom = edges(item["bbox_px"])
    h = bottom - y
    l, t = max(0, math.floor(x - .28 * h)), max(0, math.floor(y - .23 * h))
    r, b = min(image.width, math.ceil(right + .34 * h)), min(image.height, math.ceil(bottom + .23 * h))
    crop = image.crop((l, t, r, b)).resize(((r - l) * 2, (b - t) * 2), Image.Resampling.LANCZOS)
    read = recognize(crop, request, item["id"])
    matches = []
    for line in read["lines"]:
        a, c, w, hh = line["bbox_px"]
        projected = [l + a / 2, t + c / 2, w / 2, hh / 2]
        j, k, e, f = edges(projected)
        overlap = max(0, min(bottom, f) - max(y, k)) / max(1, min(h, hh / 2))
        if overlap >= .68 and j + w / 4 >= x - h * .12 and e >= x:
            matches.append({**line, "bbox_page_px": projected})
    matches.sort(key=lambda line: line["bbox_page_px"][0])
    covers = matches and (max(edges(line["bbox_page_px"])[2] for line in matches)
                          - min(line["bbox_page_px"][0] for line in matches)) >= (right - x) * .68
    candidate = {"text": " ".join(line["text"] for line in matches) if covers else "",
                 "confidence": min((line["confidence"] for line in matches), default=None) if covers else None}
    adopted, decision, review = choose_retry(item, candidate, reasons, context)
    return {"line_id": item["id"], "original_bbox_px": item["bbox_px"], "roi_bbox_px": [l, t, r - l, b - t],
            "scale": 2, "original_text": item["text"], "original_confidence": item["confidence"],
            "candidate": candidate, "raw_retry_lines_in_roi_px": read["lines"], "matched_lines": matches,
            "context": context, "reasons": reasons, "adopted": adopted, "decision": decision,
            "needs_review": review, "elapsed_ms": read["elapsed_ms"]}


def blocks_from_rows(items, width, line_height):
    blocks = []
    for group in baselines(items, line_height * .58):
        for item in group:
            x, y, w, h = item["bbox_px"]
            centered = abs(x + w / 2 - width / 2) < width * .065 and w < width * .63
            kind = ("heading" if centered else "list" if re.match(r"^(?:[•●▪]|\(?\d+[.)、]|[（(][ivx]+[）)])\s*", item["text"], re.I)
                    else "paragraph")
            if blocks and blocks[-1]["type"] == kind and abs(y - edges(content_bbox(blocks[-1]["items"]))[3]) <= line_height * 1.05:
                blocks[-1]["items"].append(item)
            else:
                blocks.append({"type": kind, "items": [item]})
    return blocks


def page_structure(image, raw, number, total, request, recognize=recognize_pixels):
    width, height = image.size
    gray = np.asarray(image.convert("L"))
    raw_rows = raw["lines"]
    line_height = median((item["bbox_px"][3] for item in raw_rows)) if raw_rows else 14
    horizontal, vertical = rules_from_image(gray, line_height)
    warnings, reviews, retries = [], [], []

    def flag(code, ids, detail, review=True):
        record = {"code": code, "line_ids": ids, "detail": detail}
        warnings.append(record)
        if review:
            reviews.append(record)

    header, body, footer, bounds = split_margins(raw_rows, horizontal, image.size, line_height)
    if not raw_rows:
        flag("no_text", [], "本頁未取得可定位的文字框")
    counters = {}
    footer_text = " ".join(item["text"] for item in ordered(footer))
    for language, pattern in (("zh", CN_PAGE), ("en", EN_PAGE)):
        matches = {tuple(map(int, match.groups())) for match in pattern.finditer(normalized(footer_text))}
        counters[language] = list(next(iter(matches))) if len(matches) == 1 else None
        if counters[language] != [number, total]:
            flag("footer_page_number", [item["id"] for item in footer], f"{language} 頁碼無法與來源清單核對")
    background = []
    for item in raw_rows:
        x, y, r, b = [int(round(v)) for v in edges(item["bbox_px"])]
        patch = gray[max(0, y):b, max(0, x):r]
        if patch.size and (patch < 247).mean() > .035 and (patch < 150).mean() < .018:
            flag("faint_ink", [item["id"]], "文字框內深色墨跡很少，可能是水印或其他背景")
            if item in body:
                background.append(item)
    body = [item for item in body if item not in background]
    tables, used = bordered_tables(horizontal, vertical, body, bounds, width, line_height)
    remaining = [item for item in body if item["id"] not in used]
    loose_tables, loose_ids = borderless_tables(remaining, line_height)
    tables = sorted(tables + loose_tables, key=lambda table: table["bbox_px"][1])
    blocks = blocks_from_rows([item for item in remaining if item["id"] not in loose_ids], width, line_height)
    context, source_groups = {}, {}
    for index, table in enumerate(tables, 1):
        table["id"] = f"T{index}"
        table["kind"] = "key_value" if table["column_count"] == 2 else "table"
        for code, ids, label in table.pop("issues"):
            flag(code, ids, f"T{index} {label}")
        columns = {cell["column"]: "".join(row["text"] for row in ordered(cell["items"]))
                   for cell in table["cells"] if cell["row"] == 1 and table["layout"] != "alignment"}
        labels = {cell["row"]: " ".join(row["text"] for row in ordered(cell["items"]))
                  for cell in table["cells"] if cell["column"] == 1}
        for cell in table["cells"]:
            lines = ordered(cell["items"])
            if cell["row"] == 1 and table["layout"] != "alignment":
                continue
            label = columns.get(cell["column"], "")
            if table["kind"] == "key_value" and cell["column"] == 2:
                label = labels.get(cell["row"], "")
            if ID_LABEL.search(normalized(label)) and len(lines) > 1:
                # Joining the digits in a wrapped identifier is only for validation.
                # The displayed cell retains its physical line breaks.
                field = "".join(row["text"] for row in lines)
            else:
                field = " ".join(row["text"] for row in lines)
            cell["validation_context"] = label
            source_groups[cell["row"], cell["column"], index] = (cell, label)
            for row in lines:
                context.setdefault(row["id"], (label, field))

    selected = {}
    for item in raw_rows:
        ident, text = item["id"], item["text"]
        label, value = context.get(ident, ("", text))
        reasons = validation(value, label)
        if item["confidence"] < .46:
            reasons.append("low_confidence")
        if critical(value, label) and item["confidence"] < .65:
            reasons.append("critical_low_confidence")
        if not reasons:
            continue
        record = retry_line(image, item, sorted(set(reasons)), label, request, recognize)
        record["page"] = number
        retries.append(record)
        if record["adopted"]:
            selected[ident] = record["candidate"]
        if record["needs_review"]:
            flag("retry_conflict", [ident], record["decision"])
        elif "low_confidence" in reasons and not record["adopted"]:
            flag("low_confidence", [ident], "局部複識未提供獨立的高可信讀數")
        if ident not in context:
            for warning in validation(selected.get(ident, item)["text"]):
                flag(warning, [ident], "格式檢查未通過")

    def render_items(items):
        output = []
        for item in ordered(items):
            value = selected.get(item["id"]) if not item.get("word_fragment") else None
            output.append({"line_id": item["id"], "bbox_px": item["bbox_px"], "text": (value or item)["text"],
                           "confidence": (value or item)["confidence"], "word_fragment": bool(item.get("word_fragment"))})
        return output

    def finish(group):
        group["lines"] = render_items(group.pop("items"))
        group["text"] = "\n".join(item["text"] for item in group["lines"])
        return group

    def margin(items):
        return finish({"items": items, "bbox_px": content_bbox(items) if items else None})

    for block in blocks:
        block["bbox_px"] = content_bbox(block["items"])
        finish(block)
    for table in tables:
        table["unassigned"] = render_items(table.pop("unassigned_items"))
        for cell in table["cells"]:
            finish(cell)
            if any(line["confidence"] < .46 for line in cell["lines"]):
                flag("low_confidence_cell", [item["line_id"] for item in cell["lines"]],
                     f"{table['id']} 第 {cell['row']} 行第 {cell['column']} 列")
    for cell, label in source_groups.values():
        content = cell["text"]
        value = "".join(content.splitlines()) if ID_LABEL.search(normalized(label)) else " ".join(content.splitlines())
        for warning in validation(value, label):
            flag(warning, [item["line_id"] for item in cell["lines"]], f"{label} 格式檢查未通過")
    order = [{"type": kind, "index": index} for _, kind, index in sorted(
        [(block["bbox_px"][1], "block", index) for index, block in enumerate(blocks)]
        + [(table["bbox_px"][1], "table", index) for index, table in enumerate(tables)])]
    return {"page": number, "size_px": [width, height], "header": margin(header),
            "footer": {**margin(footer), "page_numbers": counters}, "blocks": blocks, "tables": tables,
            "faint_background": margin(background),
            "reading_order": order, "raw_text": raw["text"], "raw_boxes": raw_rows, "retries": retries,
            "warnings": warnings, "needs_review": reviews}


def check_document(pages):
    def labeled_value(text):
        match = ID_LABEL.search(normalized(text))
        if match and (tail := normalized(text)[match.end():].strip()).startswith(":"):
            return match.group().upper(), tail.lstrip(": ")
        return None, None

    def nearby_headers(page, row, other, reading):
        shared = []
        for snapshot in (page, other):
            shared.append({re.sub(r"[\W_]", "", normalized(line["text"])).casefold()
                           for line in snapshot["header"]["lines"] if not labeled_value(line["text"])[0]})
        x, y, _, _ = row["bbox_px"]
        ox, oy, _, _ = reading["bbox_px"]
        w, h = page["size_px"]
        ow, oh = other["size_px"]
        return len(shared[0] & shared[1]) >= 2 and abs(x / w - ox / ow) < .025 and abs(y / h - oy / oh) < .025

    identifiers = {}
    for page in pages:
        for row in page["header"]["lines"]:
            label, value = labeled_value(row["text"])
            if value:
                identifiers.setdefault(label, []).append((page, row, value))
    for label, readings in identifiers.items():
        for page, row, original in readings:
            record = next((record for record in page["retries"] if record["line_id"] == row["line_id"]), None)
            if not record or record["decision"] != "unresolved_conflict":
                continue
            candidate = record["candidate"]
            candidate_label, value = labeled_value(candidate["text"])
            if (candidate_label != label or not ID_VALUE.fullmatch(value) or len(value) != len(original)
                    or not all(a == b or (a.isalnum() and b.isalnum()) for a, b in zip(value, original))):
                continue
            others = [(other["page"], reading["line_id"], reading["text"], val)
                      for other, reading, val in readings if other["page"] != page["page"]
                      and nearby_headers(page, row, other, reading)]
            if len({number for number, *_ in others}) >= 2 and all(val == value for *_, val in others):
                record.update(adopted=True, needs_review=False, decision="local_roi_and_repeated_header_agree",
                              supporting_readings=[{"page": n, "line_id": ident, "text": text}
                                                   for n, ident, text, _ in others])
                row.update(candidate)
                page["header"]["text"] = "\n".join(line["text"] for line in page["header"]["lines"])
                for field in ("warnings", "needs_review"):
                    page[field] = [issue for issue in page[field] if issue["line_ids"] != [row["line_id"]]
                                   or issue["code"] not in {"retry_conflict", "document_id_format"}]
        readings = [(page, row, labeled_value(row["text"])[1]) for page, row, _ in readings]
        if len({value for _, _, value in readings}) > 1:
            for page, row, _ in readings:
                entry = {"code": "repeated_document_id_conflict", "line_ids": [row["line_id"]],
                         "detail": "重複頁眉的同標籤識別值不一致；保留各頁原讀數"}
                page["warnings"].append(entry)
                page["needs_review"].append(entry)

    for left, right in zip(pages, pages[1:]):
        if not left["tables"] or not right["tables"]:
            continue
        prev, following = left["tables"][-1], right["tables"][0]
        if (prev["bbox_px"][1] + prev["bbox_px"][3] < left["size_px"][1] * .85
                or following["bbox_px"][1] > right["size_px"][1] * .22):
            continue
        def signature(table):
            return [tuple(re.findall(r"[A-Z]+", normalized(cell["text"]).upper()))
                    or (re.sub(r"\s+", "", normalized(cell["text"])),)
                    for cell in table["cells"] if cell["row"] == 1 and cell["text"]]
        label = signature(prev)
        if label and all(label) and label == signature(following):
            prev["possible_continued_on"] = {"page": right["page"], "table": following["id"]}
            following["possible_continued_from"] = {"page": left["page"], "table": prev["id"]}


def run_case(cache):
    start = perf_counter()
    cache = cache.resolve(strict=True)
    manifest, sources, hashes = load_cache(cache)
    request = make_request(LANGUAGES)
    pages = []
    for number, path, metadata in sources:
        started = perf_counter()
        raw = recognize_image(path, request)
        for index, line in enumerate(raw["lines"], 1):
            line["id"] = f"p{number:03d}-l{index:03d}"
        word_geometry(request, raw["lines"], raw["size_px"])
        with Image.open(path) as file:
            image = file.convert("RGB")
        if list(image.size) != metadata["page_size_px"] or list(image.size) != raw["size_px"]:
            raise ValueError(f"unexpected image size for page {number}")
        page = page_structure(image, raw, number, manifest["expected_pages"], request)
        relative = path.relative_to(cache).as_posix()
        page["source"] = {"image": relative, "sha256": hashes[relative], "pixel_digest": metadata["page_sha256"]}
        if manifest["identity"].get("source") == PDF_SOURCE:
            page["source"]["kind"] = PDF_SOURCE
        page["timing_ms"] = {"initial_ocr": raw["elapsed_ms"], "retry_ocr": round(sum(r["elapsed_ms"] for r in page["retries"]), 3),
                             "elapsed": round((perf_counter() - started) * 1000, 3)}
        pages.append(page)
    check_document(pages)
    if load_cache(cache)[2] != hashes:
        raise ValueError("cache changed during recognition")
    return {"schema_version": 1, "case_key": manifest.get("case_key"), "case_label": manifest.get("case_label"),
            "identity": manifest["identity"], "input": {"cache": str(cache), "files_sha256": hashes,
            "expected_pages": manifest["expected_pages"]}, "engine": {"name": "Apple Vision", "level": "accurate",
            "languages": LANGUAGES, "bbox_px": "x, y, width, height in original cropped page pixels"},
            "pages": pages, "elapsed_ms": round((perf_counter() - start) * 1000, 3)}


def markdown(data):
    from html import escape

    inline_punctuation = {ord(char): f"&#{ord(char)};" for char in "|*_[]`\\#"}

    lines = [f"# {escape(data['case_label'] or data['case_key'] or '案例 OCR')}", ""]
    for page in data["pages"]:
        lines.extend([f"## 第 {page['page']} 頁", ""])
        if page.get("source", {}).get("kind") == PDF_SOURCE:
            lines.extend(["來源：參考資料右上角的個案查冊 PDF。頁碼按 PDF 雙語頁腳。", ""])
        review = {ident for issue in page["needs_review"] for ident in issue["line_ids"]}

        def render(items):
            return "<br>".join(escape(row["text"]).translate(inline_punctuation)
                               + (" **〔待核〕**" if row["line_id"] in review else "") for row in items)

        for row in page["header"]["lines"]:
            lines.extend([render([row]), ""])
        for item in page["reading_order"]:
            if item["type"] == "block":
                block = page["blocks"][item["index"]]
                lines.extend([("### " if block["type"] == "heading" else "") + render(block["lines"]), ""])
                continue
            table = page["tables"][item["index"]]
            lines.extend([f"#### 表格 {table['id']}", ""])
            if "possible_continued_from" in table:
                prev = table["possible_continued_from"]
                lines.extend([f"可能續自第 {prev['page']} 頁 {prev['table']}。", ""])
            if table["layout"] == "alignment":
                lines.append("| " + " | ".join(f"欄 {i}" for i in range(1, table["column_count"] + 1)) + " |")
                lines.append("| " + " | ".join(["---"] * table["column_count"]) + " |")
            populated = {(cell["row"], cell["column"]): cell for cell in table["cells"]}
            spans = {}
            for cell in table["cells"]:
                r, c, nr, nc = (cell[key] for key in ("row", "column", "rowspan", "colspan"))
                for i in range(r, r + nr):
                    for j in range(c, c + nc):
                        if (i, j) != (r, c):
                            spans[i, j] = f"↖ {r},{c}"
            for r in range(1, table["row_count"] + 1):
                rendered = []
                for c in range(1, table["column_count"] + 1):
                    cell = populated.get((r, c))
                    value = render(cell["lines"]) if cell else spans.get((r, c), "")
                    if cell and (cell["colspan"] > 1 or cell["rowspan"] > 1):
                        value += f" 〔合併 {cell['rowspan']}×{cell['colspan']}〕"
                    rendered.append(value)
                lines.append("| " + " | ".join(rendered) + " |")
                if r == 1 and table["layout"] != "alignment":
                    lines.append("| " + " | ".join(["---"] * table["column_count"]) + " |")
            lines.append("")
            if table["unassigned"]:
                lines.extend(["待核欄位歸屬", "", render(table["unassigned"]), ""])
        lines.extend(["#### 頁腳", "", render(page["footer"]["lines"]), ""])
        if page.get("faint_background", {}).get("lines"):
            lines.extend(["#### 淡色背景文字候選", "", render(page["faint_background"]["lines"]), ""])
        if page["needs_review"]:
            lines.extend(["#### 待核項目", ""])
            for item in page["needs_review"]:
                lines.append(f"- `{item['code']}` {escape(item['detail'])} {' '.join(item['line_ids'])}".rstrip())
            lines.append("")
    return "\n".join(lines) + "\n"


def atomic_text(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(value)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache, output = args.cache.resolve(), args.output.resolve()
    if output.is_relative_to(cache):
        parser.error("--output must be outside the input cache")
    try:
        data = run_case(cache)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "ocr.json", data)
        atomic_text(output / "ocr.md", markdown(data))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{len(data['pages'])} pages, {data['elapsed_ms'] / 1000:.3f}s, {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
