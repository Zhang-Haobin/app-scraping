"""Confirm currency-range separators against visible glyphs in ruled tables."""

import re
import unicodedata

import cv2
import numpy as np


AMOUNT = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)元"
RANGE = re.compile(rf"{AMOUNT}\s*(?P<separator>[至全])\s*{AMOUNT}")
RATE = re.compile(rf"(?:[0-9]+(?:\.[0-9]+)?%|{AMOUNT})")


def separator_glyph(gray, box, reading, position, scale):
    x, y, w, h = map(round, box)
    crop = gray[max(0, y - scale):y + h + scale, max(0, x - 2 * scale):x + w + 2 * scale]
    ink = crop < 165
    columns = np.flatnonzero(ink.any(axis=0))
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(groups) != len(reading) or not len(groups[position]):
        return None
    # Keep faint antialiased strokes after the dark ink has located the character.
    glyph = crop[:, groups[position]] < min(215, np.median(crop) - 20)
    rows = np.flatnonzero(glyph.any(axis=1))
    if not len(rows):
        return None
    glyph = glyph[rows[0]:rows[-1] + 1]
    if not (5 * scale <= glyph.shape[0] <= 18 * scale and 4 * scale <= glyph.shape[1] <= 16 * scale):
        return None
    return cv2.resize(glyph.astype(np.float32), (24, 24), interpolation=cv2.INTER_LINEAR) >= 0.48


def has_divider(gray, left, right, top, bottom, scale):
    left, right, top, bottom = map(round, (left, right, top, bottom))
    if right - left < 5 * scale or bottom - top < 25 * scale:
        return False
    shades = np.median(gray[top:bottom, left:right], axis=0)
    side = 2 * scale
    return bool(np.any((shades[side:-side] + 9 <= shades[:-2 * side])
                       & (shades[side:-side] + 9 <= shades[2 * side:])))


def overlap_score(first, second):
    padded = np.pad(second, 1)
    support = np.count_nonzero(first) + np.count_nonzero(second)
    return max(2 * np.count_nonzero(first & padded[y:y + 24, x:x + 24]) / support
               for y in range(3) for x in range(3))


def verify_currency_ranges(lines, gray, scale, notes):
    """Use multiple same-table glyphs as exemplars. Leave uncertain text intact."""
    rows = []
    for index, line in enumerate(lines):
        reading = unicodedata.normalize("NFKC", line["text"]).strip()
        match = RANGE.fullmatch(reading)
        if match:
            rows.append((index, line["canvas_bbox_px"], reading, match))
    anchors = [row for row in rows if row[3]["separator"] == "至"]
    result = list(lines)
    for index, box, reading, match in rows:
        cohort = [row for row in rows if abs(row[1][0] - box[0]) <= 5 * scale]
        rates = []
        for row_index, (x, y, w, h), _, _ in cohort:
            rates.extend((row_index, x + w, other_x, y + h / 2) for line in lines
                         for other_x, other_y, _, other_h in [line["canvas_bbox_px"]]
                         if other_x > x + w + 5 * scale and abs(y + h / 2 - other_y - other_h / 2) <= 5 * scale
                         and RATE.search(unicodedata.normalize("NFKC", line["text"])))
        if index not in {row_index for row_index, _, _, _ in rates} or len({y for _, _, _, y in rates}) < 3 or not has_divider(
            gray, max(right for _, right, _, _ in rates), min(left for _, _, left, _ in rates),
            min(y for _, _, _, y in rates), max(y for _, _, _, y in rates), scale,
        ):
            continue
        result[index] = {**lines[index], "table_cell_end": True}
        if match["separator"] != "全":
            continue
        position = len("".join(reading[:match.start("separator")].split()))
        glyph = separator_glyph(gray, box, "".join(reading.split()), position, scale)
        scores = []
        if glyph is not None:
            for _, anchor_box, anchor_reading, anchor_match in anchors:
                if abs(anchor_box[0] - box[0]) > 5 * scale:
                    continue
                anchor_position = len("".join(anchor_reading[:anchor_match.start("separator")].split()))
                anchor = separator_glyph(gray, anchor_box, "".join(anchor_reading.split()), anchor_position, scale)
                if anchor is not None:
                    scores.append(overlap_score(glyph, anchor))
        verified = sum(score >= 0.90 for score in scores) >= 2
        notes.append({"code": "table_separator_verified" if verified else "table_separator_unconfirmed",
                      "field": "test_content", "bbox_px": box, "initial": lines[index]["text"],
                      "glyph_dice": [round(float(score), 4) for score in scores]})
        if verified:
            line = result[index]
            result[index] = {**line, "text": line["text"].replace("全", "至", 1), "reading": "table_separator_glyph"}
    return result
