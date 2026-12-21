"""Turn existing practice PNGs into the 15-column question-bank format."""

import argparse
import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps
import yaml

from ocr_layout import (LayoutError, find_layout, load_screenshots, load_templates, percentage_badge_box,
                        read_scroll_hints, roman_groups, stitch)
from vision_ocr import LANGUAGES, make_request, recognize_pixels


ROOT = Path(__file__).resolve().parent
COLUMNS = (
    "test_property_id", "test_content", "test_answer_a", "test_answer_b", "test_answer_c", "test_answer_d",
    "test_answer_e", "real_answer", "real_answer_description", "answer_wrong", "remark", "create_time",
    "update_time", "isDelete", "type",
)
CORE = COLUMNS[1:9]
GROUP_NAME = re.compile(r"question-(\d+)$")
CJK = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
RISK = re.compile(r"\([ivxl]+\)|\d|%|[不毋未無非勿沒]|條[第款]|款額", re.IGNORECASE)
SIDE_UI = re.compile(r"(?:[\d.]+\s*[%％]|[xX×✓✔vV√][)）]?|你.{0,2}選擇)$")
SIDE_MARK = re.compile(r"(?:[xX×✓✔vV√][)）]?|你.{0,2}選擇)$")
TRANSLATION_LABEL = re.compile(r"^\s*(?:English translation|英文翻譯|英文譯文)[：:]?\s*$", re.IGNORECASE)
PARENS = re.compile(r"([（(])([^()（）\n]{0,20})([)）])")
SUSPECT_ROMAN = re.compile(r"^(?:|[il1fvm|!]{1,5})$", re.IGNORECASE)
STATUTE_PREFIX = re.compile(r"第\s*\d+[A-Za-z]?$")
STATUTE_SUFFIX = re.compile(r"^\s*(?:[條款段項節]|[（(][a-zA-Z0-9]{1,3}[)）])")


@dataclass(frozen=True)
class OCROptions:
    retry_policy: str = "off"
    retry_confidence: float = 0.60
    retry_budget: int = 2
    filter_stat_badges: bool = True
    primary_path: str = "per_image"
    ocr_input_mode: str = "color"


@dataclass
class OCRLine:
    initial: dict
    reading: dict
    glyphs: list[str | None]
    rule: str | None


def elapsed(started):
    return round((perf_counter() - started) * 1000, 3)


def load_schema(path):
    with path.open(encoding="cp950", newline="") as file:
        header = tuple(next(csv.reader(file), ()))
    if header != COLUMNS:
        raise ValueError(f"{path} 的 CP950 表头与指定的 15 列不一致。")
    return header


def empty_record():
    return {field: None if field in CORE else {"isDelete": 0, "type": 1}.get(field, "") for field in COLUMNS}


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def center(box):
    x, y, width, height = box
    return x + width / 2, y + height / 2


def joined_rows(lines, *, table=False):
    """Restore y order first, then read the cells of each row from left to right."""
    rows = []
    for line in sorted(lines, key=lambda line: center(line["canvas_bbox_px"])[1]):
        y = center(line["canvas_bbox_px"])[1]
        if rows and abs(y - rows[-1][0]) <= min(rows[-1][1][0]["canvas_bbox_px"][3], line["canvas_bbox_px"][3]) / 2:
            rows[-1][1].append(line)
        else:
            rows.append((y, [line]))

    values = []
    for _, row in rows:
        value, right = "", None
        for line in sorted(row, key=lambda line: line["canvas_bbox_px"][0]):
            x, _, width, _ = line["canvas_bbox_px"]
            if right is not None and x - right > 8:
                value += "\t" if table and x - right >= 28 else " "
            value += line["text"].strip()
            right = x + width
        if value:
            values.append(value)
    return "\n".join(values)


def visible_lines(documents, offsets, seams=None):
    for index, (document, offset) in enumerate(zip(documents, offsets)):
        for observation, line in enumerate(document["lines"]):
            x, y, w, h = line["bbox_px"]
            if seams is not None and not seams[index] <= y + offset + h / 2 < seams[index + 1]:
                continue
            yield {**line, "canvas_bbox_px": [x, round(y + offset, 2), w, h],
                   "document_index": index, "observation_index": observation}


def belongs(line, region, scale, visual_badge_filter=False):
    left, top, right, bottom = region.box
    box = line["canvas_bbox_px"]
    x, y = center(box)
    if not (left - 3 * scale <= x <= right and top <= y < bottom):
        return False
    if region.field.startswith("test_answer_") and box[0] > right - 52 * scale:
        if visual_badge_filter:
            return not SIDE_MARK.fullmatch(line["text"].strip())
        return not SIDE_UI.fullmatch(line["text"].strip()) and box[0] < right - 19 * scale
    return True


def inside_stat_badge(box, badge, scale):
    if badge is None:
        return False
    x, y, width, height = box
    left, top, right, bottom = badge
    return (x >= left - scale and y >= top - scale and x + width <= right + scale and y + height <= bottom + scale
            and left <= x + width / 2 <= right and top <= y + height / 2 <= bottom)


def without_translation(lines, field, notes):
    kept = []
    in_translation = False
    for line in sorted(lines, key=lambda line: (center(line["canvas_bbox_px"])[1], line["canvas_bbox_px"][0])):
        text = line["text"]
        if TRANSLATION_LABEL.fullmatch(text):
            in_translation = True
            notes.append({"code": "translation_ui_excluded", "field": field, "bbox_px": line["canvas_bbox_px"]})
            continue
        if in_translation and not CJK.search(text):
            continue
        in_translation = False
        kept.append(line)
    return kept


def row_gaps(lines, region, gray, scale):
    left, top, right, end = region.box
    if region.field.startswith("test_answer_"):
        right -= 42 * scale
    section = gray[top:end, left:right] < 139
    rows = np.flatnonzero(section.sum(axis=1) >= 4 * scale)
    if not len(rows):
        return []
    gaps = []
    for span in np.split(rows, np.flatnonzero(np.diff(rows) > 3 * scale) + 1):
        first, last = int(span[0]), int(span[-1]) + 1
        if last - first < 7 * scale or section[first:last].sum() < 31 * scale**2:
            continue
        y = (first + last) / 2 + top
        if any(abs(center(line["canvas_bbox_px"])[1] - y) <= max(line["canvas_bbox_px"][3] / 2, 8 * scale)
               for line in lines):
            continue
        xs = np.flatnonzero(section[first:last].any(axis=0))
        gaps.append({"text": "□", "confidence": 0.0,
                     "canvas_bbox_px": [left + int(xs[0]), top + first, int(xs[-1] - xs[0]) + 1, last - first],
                     "document_index": None, "observation_index": None})
    return gaps


def crop_for_retry(line, region, image, offset, scale, *, margins=(6, 1), magnification=2, grayscale=False):
    x, y, w, h = line["canvas_bbox_px"]
    left, top, right, bottom = region.box
    pad_x, pad_y = (round(value * scale) for value in margins)
    box = (max(left, math.floor(x) - pad_x), max(0, top - offset, math.floor(y) - offset - pad_y),
           min(right, math.ceil(x + w) + pad_x), min(image.height, bottom - offset, math.ceil(y + h) - offset + pad_y))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, box
    crop = image.crop(box)
    if grayscale:
        crop = crop.convert("L")
    enlarged = crop.resize((crop.width * magnification, crop.height * magnification), Image.Resampling.LANCZOS)
    padded = ImageOps.expand(enlarged, border=12, fill="white")
    return padded, box


def disputed_text(first, second):
    matcher = SequenceMatcher(a=first, b=second, autojunk=False)
    return "".join(first[i:j] if operation == "equal" else "□"
                   for operation, i, j, _, _ in matcher.get_opcodes())


def verify_roman_text(text, groups, *, leading_only=False):
    matches = list(PARENS.finditer(text))
    if leading_only:
        if not matches or matches[0].start() or not groups:
            return text, False
        matches, groups = matches[:1], groups[:1]
    if len(matches) != len(groups) or not any(groups):
        return text, False
    for match, glyphs in reversed(list(zip(matches, groups))):
        if glyphs:
            start, end = match.span(2)
            text = text[:start] + glyphs + text[end:]
    return text, True


def prepare_line(line, region, gray, scale, options, notes=None):
    text = unicodedata.normalize("NFKC", line["text"])
    baseline_trigger = line["confidence"] < 0.8 or bool(RISK.search(text))
    option = region.field.startswith("test_answer_")
    reading, verified_groups = line, []
    matches = list(PARENS.finditer(text))
    if matches:
        groups = roman_groups(gray, line["canvas_bbox_px"], region, scale)
        verified_text, verified = verify_roman_text(line["text"], groups, leading_only=False)
        if verified:
            reading, verified_groups = {**line, "text": verified_text, "reading": "roman_glyphs"}, groups
        elif notes is not None:
            match_texts = [match.group(2) for match in matches]
            suspect = any(
                SUSPECT_ROMAN.fullmatch(match.group(2).strip())
                and match.group(2).strip().lower() not in ("i", "ii", "iii", "iv", "v")
                and not (
                    match.group(2).strip().isdecimal()
                    and STATUTE_PREFIX.search(text[:match.start()])
                    and STATUTE_SUFFIX.search(text[match.end():])
                )
                for match in matches
            )
            if suspect and (len(matches) != len(groups) or not any(groups)):
                notes.append({"code": "roman_verification_inconclusive", "field": region.field,
                              "bbox_px": line["canvas_bbox_px"], "text": line["text"],
                              "matches": match_texts, "visual_groups": groups})

    rule = None
    if options.retry_policy == "baseline" and baseline_trigger:
        rule = "baseline"
    elif options.retry_policy == "selective":
        if line["observation_index"] is None:
            rule = "uncovered_ink"
        elif not text.strip() or "□" in text or "\ufffd" in text:
            rule = "unreadable_char"
        elif line["confidence"] < options.retry_confidence and not (option and verified_groups and all(verified_groups)):
            rule = "low_confidence"
    return OCRLine(line, reading, verified_groups, rule)


def local_retry(item, region, images, offsets, seams, scale, request):
    line = item.reading
    index = line["document_index"]
    if index is None:
        y = center(line["canvas_bbox_px"])[1]
        index = next(i for i, (top, bottom) in enumerate(zip(seams, seams[1:])) if top <= y < bottom)
    cropped, box = crop_for_retry(line, region, images[index], offsets[index], scale)
    if cropped is None:
        return line, None, {"code": "retry_crop_outside_view"}
    try:
        result = recognize_pixels(cropped, request, "局部复识")
    except RuntimeError as error:
        return line, None, {"code": "retry_failed", "message": str(error)}
    ordered = sorted(result["lines"], key=lambda item: item["bbox_px"][0])
    candidate = " ".join(item["text"].strip() for item in ordered)
    confidence = min((item["confidence"] for item in ordered), default=0)
    retry = {"field": region.field, "document_index": index, "observation_index": line["observation_index"],
             "crop_px": box, "scale": 2, "padding_px": 12, "initial_text": item.initial["text"], "result": result}
    if item.glyphs:
        retry["visual_roman_groups"] = item.glyphs
        candidate, _ = verify_roman_text(candidate, item.glyphs, leading_only=False)
    first, second = normalized(line["text"]), normalized(candidate)
    note = None
    if first == second:
        retry["decision"] = "confirmed"
    elif first == "□" and confidence >= 0.5:
        line = {**line, "text": candidate, "confidence": confidence, "reading": "retry"}
        retry["decision"] = "recovered_unread_row"
    elif candidate and first != "□" and confidence > line["confidence"] + 0.12 and len(second) >= len(first) * 0.8 and (
        SequenceMatcher(a=first, b=second, autojunk=False).ratio() >= 0.70
    ):
        line = {**line, "text": candidate, "confidence": confidence, "reading": "retry"}
        retry["decision"] = "higher_confidence"
    else:
        retry["decision"] = "retained_initial"
        if first == "□" or (second and confidence <= 0.31 and line["confidence"] <= 0.31
                            and line.get("reading") != "roman_glyphs"):
            replacement = "□" if first == "□" else disputed_text(line["text"], candidate)
            line = {**line, "text": replacement, "reading": "unresolved"}
            retry["decision"] = "unresolved"
            note = {"code": "unreadable_text"}
        elif candidate:
            note = {"code": "recheck_disagrees"}
        else:
            note = {"code": "recheck_no_text"}
    return line, retry, note


def extract_fields(layout, documents, images, offsets, overlap_seams, canvas, scale, request, options=OCROptions()):
    record, notes, retries = empty_record(), list(layout.notes), []
    record["real_answer"] = layout.answer
    rgb = np.asarray(canvas.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    observations = list(visible_lines(documents, offsets, overlap_seams if len(images) > 1 else None))
    prepared, low_confidence = [], []
    for region in layout.regions:
        region_notes = []
        lines = [line for line in observations if belongs(line, region, scale, options.filter_stat_badges)]
        if options.filter_stat_badges and region.field.startswith("test_answer_"):
            badge = percentage_badge_box(rgb, region, scale)
            content = []
            for line in lines:
                if inside_stat_badge(line["canvas_bbox_px"], badge, scale):
                    region_notes.append({"code": "stat_badge_excluded", "field": region.field, "badge_px": badge,
                                         "bbox_px": line["canvas_bbox_px"], "text": line["text"]})
                else:
                    content.append(line)
            lines = content
        gaps = row_gaps(lines, region, gray, scale)
        lines = without_translation(lines, region.field, region_notes) + gaps
        items = [prepare_line(line, region, gray, scale, options, region_notes) for line in lines]
        prepared.append((region, region_notes, items))
        low_confidence.extend(item for item in items if item.rule == "low_confidence")

    # Prefer narrower low-confidence lines within the per-question budget. Ink gaps and
    # explicit unreadable characters retain priority without consuming this budget.
    low_confidence.sort(key=lambda item: (item.initial["canvas_bbox_px"][2], item.initial["confidence"]))
    shortlisted = {id(item) for item in low_confidence[:options.retry_budget]}
    selections = {}
    for region, region_notes, items in prepared:
        notes.extend(region_notes)
        selected = []
        for item in items:
            line = item.reading
            if item.rule == "low_confidence" and id(item) not in shortlisted:
                notes.append({"code": "retry_budget_skipped", "rule": item.rule, "field": region.field,
                              "bbox_px": line["canvas_bbox_px"]})
            elif item.rule is not None:
                retry_started = perf_counter()
                line, retry, note = local_retry(item, region, images, offsets, overlap_seams, scale, request)
                if retry is not None:
                    if options.retry_policy == "selective":
                        retry.update(rule=item.rule, attempt_ms=elapsed(retry_started),
                                     canvas_bbox_px=item.initial["canvas_bbox_px"])
                    retries.append(retry)
                elif options.retry_policy == "baseline":
                    line = item.initial
                elif note is not None:
                    note.update(rule=item.rule, attempt_ms=elapsed(retry_started))
                if note is not None:
                    notes.append({**note, "field": region.field, "bbox_px": line["canvas_bbox_px"]})
            if region.field == "test_content" and re.fullmatch(r".{1,4}\s*參考資料", line["text"]):
                _, y = map(round, center(line["canvas_bbox_px"]))
                right = region.box[2]
                background = gray[y - 2:y + 3, right - 140 * scale:right - 40 * scale]
                if y - region.box[1] < 47 * scale and 226 <= np.median(background) <= 248:
                    line = {**line, "text": "參考資料", "reading": "reference_label"}
            selected.append(line)
        if not selected:
            notes.append({"code": "unreadable_field", "field": region.field, "bbox_px": region.box})
        selections[region.field] = selected
        record[region.field] = joined_rows(selected, table=region.field == "test_content") or "□"
    return record, notes, retries, selections


def run_ocr(mode, frames, joined, layout, scale, request, options=OCROptions()):
    started = perf_counter()
    if mode == "stitched":
        images, offsets, seams = [joined.image], [0], [0, joined.image.height]
        sources = ["stitched"]
    else:
        images = [frame.image for frame in frames]
        offsets = joined.offsets if joined is not None else [0] * len(frames)
        seams = joined.seams if joined is not None else None
        sources = [str(frame.path) for frame in frames]
    ocr_images = [image.convert("L") for image in images] if options.ocr_input_mode == "grayscale" else images
    documents = [{"source": source, "canvas_top_px": offset if joined is not None else None,
                  **recognize_pixels(image, request, source)} for image, offset, source in zip(ocr_images, offsets, sources)]
    if layout is None:
        record, notes, retries, selections = empty_record(), [], [], {}
    else:
        record, notes, retries, selections = extract_fields(layout, documents, images, offsets, seams,
                                                            joined.image, scale, request, options)
    return {"record": record, "documents": documents, "notes": notes, "retries": retries, "selected_lines": selections,
            "initial_ocr_ms": round(sum(doc["elapsed_ms"] for doc in documents), 3),
            "retry_ocr_ms": round(sum(retry["result"]["elapsed_ms"] for retry in retries), 3),
            "elapsed_ms": elapsed(started)}


def screenshot_paths(group):
    return sorted(group.glob("*.png"), key=lambda path: (not path.stem.isdecimal(),
                  int(path.stem) if path.stem.isdecimal() else path.name))


def process_question(group, hints, settings, templates, scale, request, compare, index, options=OCROptions()):
    started = perf_counter()
    paths = screenshot_paths(group)
    key = f"{group.parent.name}/{group.name}"
    notes, frames, joined, layout = [], [], None, None
    source_metadata = None
    try:
        original = group / "metadata.json"
        if original.is_file():
            source_metadata = json.loads(original.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        notes.append({"code": "capture_metadata_unreadable", "message": str(error)})
    try:
        frames = load_screenshots(paths, scale, settings)
        joined = stitch(frames, scale, hints)
    except LayoutError as error:
        notes.append({"code": "stitch_failed", "message": str(error)})
    except OSError as error:
        notes.append({"code": "source_unreadable", "message": str(error)})
    if joined is not None:
        try:
            layout = find_layout(joined.image, scale, templates)
        except LayoutError as error:
            notes.append({"code": "layout_unconfirmed", "message": str(error)})
    preprocess_ms = elapsed(started)
    modes = {}
    requested = ["stitched"] if joined is not None and (compare or options.primary_path == "stitched") else []
    if frames and (compare or joined is None or options.primary_path == "per_image"):
        requested.append("per_image")
    for mode in requested if index % 2 == 0 else reversed(requested):
        try:
            modes[mode] = run_ocr(mode, frames, joined, layout, scale, request, options)
        except RuntimeError as error:
            notes.append({"code": "ocr_failed", "mode": mode, "message": str(error)})
    preferred = modes.get(options.primary_path) or next(iter(modes.values()), {})
    record = preferred.get("record", empty_record())
    crops = {frame.path: frame.crop for frame in frames}
    metadata = {
        "question": key, "source_capture_metadata": source_metadata,
        "screenshots": [{"path": str(path), "crop_px": crops.get(path)} for path in paths],
        "regions_px": {region.field: region.box for region in layout.regions} if layout else {},
        "layout_answer": layout.answer if layout else None,
        "stitch": {"size_px": joined.image.size, "offsets_px": joined.offsets,
                   "seams_px": joined.seams, "matches": joined.matches} if joined is not None else None,
        "notes": notes, "preprocess_ms": preprocess_ms, "elapsed_ms": elapsed(started), "modes": modes,
    }
    metadata["ocr_options"] = {"retry_policy": options.retry_policy, "retry_confidence": options.retry_confidence,
                               "retry_budget": options.retry_budget, "filter_stat_badges": options.filter_stat_badges,
                               "primary_path": options.primary_path, "ocr_input_mode": options.ocr_input_mode}
    return record, metadata


def cp950_issues(records):
    issues = []
    for record, metadata in records:
        for field, text in record.items():
            if not isinstance(text, str):
                continue
            try:
                if text.encode("cp950").decode("cp950") == text:
                    continue
            except UnicodeEncodeError:
                pass
            for index, character in enumerate(text):
                try:
                    if character.encode("cp950").decode("cp950") == character:
                        continue
                    reason = "roundtrip_changed"
                except UnicodeEncodeError:
                    reason = "unencodable"
                issues.append({"question": metadata["question"], "field": field, "index": index, "reason": reason,
                               "character": character, "code_point": f"U+{ord(character):04X}"})
    return issues


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_outputs(directory, records, schema, request):
    issues = cp950_issues(records)
    csv_name, encoding = ("questions.utf8.csv", "utf-8-sig") if issues else ("questions.csv", "cp950")
    rows = [record for record, _ in records]
    with (directory / csv_name).open("w", encoding=encoding, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=schema, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(directory / "questions.json", rows)
    write_json(directory / "metadata.json", {"engine": "Apple Vision Accurate", "revision": int(request.revision()),
               "languages": LANGUAGES, "csv_file": csv_name, "csv_encoding": encoding, "cp950_issues": issues,
               "questions": [meta["question"] for _, meta in records]})
    with (directory / "raw-ocr.txt").open("w", encoding="utf-8") as raw:
        for record, metadata in records:
            key = metadata["question"]
            write_json(directory / "questions" / f"{key}.json", record)
            write_json(directory / "metadata" / f"{key}.json", metadata)
            for mode, result in metadata["modes"].items():
                for document in result["documents"]:
                    raw.write(f"===== {key} / {mode} / {document['source']} =====\n{document['text']}\n\n")
    return csv_name, len(issues)


def select_groups(args, parser):
    if args.question_dir:
        if args.questions:
            parser.error("--questions 只和 --captures 搭配。")
        groups = [path.resolve() for path in args.question_dir]
    else:
        if not args.captures.is_dir():
            parser.error(f"找不到采集批次 {args.captures}")
        available = {int(match[1]): path.resolve() for path in args.captures.iterdir()
                     if path.is_dir() and (match := GROUP_NAME.fullmatch(path.name))}
        numbers = args.questions or sorted(available)
        if set(numbers) - available.keys():
            parser.error(f"采集目录缺少序号 {sorted(set(numbers) - available.keys())}。")
        groups = [available[number] for number in numbers]
    keys = {(group.parent.name, group.name) for group in groups}
    if not groups or len(keys) != len(groups) or any(not GROUP_NAME.fullmatch(g.name) or not screenshot_paths(g) for g in groups):
        parser.error("须选取互不重复、包含 PNG 原图的 question-序号 目录。")
    return groups


def main():
    parser = argparse.ArgumentParser(description="从本地练习截图提取题库 15 列。")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--captures", type=Path, help="采集批次目录")
    source.add_argument("--question-dir", type=Path, action="append", help="题目目录，可重复指定")
    parser.add_argument("--questions", type=int, nargs="+", help="指定采集序号，省略则处理此批次全部目录")
    parser.add_argument("--output", type=Path, required=True, help="新建的输出目录")
    parser.add_argument("--compare", action="store_true", help="同时运行逐图 OCR 对照")
    parser.add_argument("--capture-log", type=Path, default=ROOT / "logs" / "estate_scraper.log")
    parser.add_argument("--pixel-scale", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--retry-policy", choices=("baseline", "off", "selective"), default="off")
    parser.add_argument("--retry-confidence", type=float, default=0.60, help="选择性复识的置信度阈值")
    parser.add_argument("--retry-budget", type=int, default=2, help="每题每路径仅低置信度复识的上限")
    parser.add_argument("--ocr-path", choices=("stitched", "per_image"), default="per_image",
                        help="正式结果采用的识别路径")
    parser.add_argument("--filter-stat-badges", action=argparse.BooleanOptionalAction, default=True,
                        help="根据徽标图像位置移除右上角统计（可用 --no-filter-stat-badges 关闭）")
    parser.add_argument("--ocr-input-mode", choices=("color", "grayscale"), default="color",
                        help="传入 Apple Vision 的图像色彩模式；答案/版面/徽标/罗马数字校验始终使用原图")
    args = parser.parse_args()
    if not 0 <= args.retry_confidence <= 1 or args.retry_budget < 0:
        parser.error("置信度阈值应在 0 至 1 之间，复识上限应为非负整数。")
    options = OCROptions(args.retry_policy, args.retry_confidence, args.retry_budget,
                         args.filter_stat_badges, args.ocr_path, args.ocr_input_mode)
    groups = select_groups(args, parser)
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(group.parent) for group in groups):
        parser.error("--output 须为截图批次以外的新目录。")

    try:
        cv2.setNumThreads(1)
        schema = load_schema(ROOT / "大牌題庫.csv")
        settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["collection"]["trial"]
        templates = load_templates()
        request = make_request()
        hints = {batch: read_scroll_hints(args.capture_log, batch) for batch in {g.parent.name for g in groups}}
        records = []
        for index, group in enumerate(groups):
            group_hints = hints[group.parent.name].get(int(GROUP_NAME.fullmatch(group.name)[1]), [])
            record, metadata = process_question(group, group_hints, settings, templates, args.pixel_scale,
                                                request, args.compare, index, options)
            records.append((record, metadata))
            detail = ', '.join(f"{mode} {result['elapsed_ms']:.0f} ms" for mode, result in metadata["modes"].items())
            print(f"{metadata['question']}  {detail or metadata['notes']}  答案 {record['real_answer'] or '待核对'}", flush=True)
        if all(not meta["modes"] for _, meta in records) and any(
            note["code"] == "ocr_failed" for _, meta in records for note in meta["notes"]
        ):
            raise RuntimeError("Apple Vision 未能识别任何输入。请在本机 Terminal 运行此离线命令。")

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as subdir:
            stage = Path(subdir)
            csv_name, incompatible = write_outputs(stage, records, schema, request)
            stage.rename(output)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1

    if incompatible:
        print(f"有 {incompatible} 处字符无法编码为 CP950。已输出完整 {csv_name}，字符位置见 metadata.json。")
    print(f"共保存 {len(records)} 题。{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
