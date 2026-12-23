"""Inspect and capture Type 2 practice questions independently of the export pipeline."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfile
import sys
import time
import unicodedata

import AppKit
import numpy as np
from PIL import Image
import pyautogui
import Quartz
import yaml

from .atomic_files import atomic_json
from .case_navigation import (CASE_HEADER, QUESTION_NUMBER, compatible_identity, detect_case,
                             detect_reference, exclusive, in_box, ink_fingerprint, case_name_matches, observations,
                             reference_question)
from .case_ocr import atomic_text, file_hash, load_cache
from .estate_scraper import PROJECT_DIR, find_window, save_window_png
from .ocr_layout import (ImageView, LayoutError, QuestionLayout, Region, capture_overlap_hints, frame_shift,
                        green_answer, ink_image, load_screenshots, load_templates, option_cards, stitch, verify_shift)
from .pipeline_state import Pause, read_json
from .practice_capture import PracticeCapture, activate_practice_app, describe_app, matches_app
from .practice_trial import (ANSWER_POLL_DELAY, ANSWER_TIMEOUT, MIN_SCROLL_OVERLAP, Trial,
                            overlap_fraction, same_text, scroll_displacement, text_mask, wait_for_probe)
from .reference_layout import PDF_SOURCE
from .question_ocr import OCROptions, missing_fields, run_ocr, visible_lines
from .vision_ocr import make_request, recognize_image, recognize_pixels


class SafetyPause(RuntimeError):
    """The evidence is insufficient to proceed with the current question."""

    def __init__(self, code, detail=""):
        super().__init__(f"{code} {detail}".strip())
        self.code = code


@dataclass(frozen=True)
class CaseReference:
    case_key: str
    case_name: str
    cache_dir: str
    manifest_sha256: str
    ocr_json: str
    ocr_json_sha256: str
    ocr_markdown: str
    ocr_markdown_sha256: str
    page_count: int


@dataclass
class Reading:
    first_crop: tuple
    frames: list
    stack: object
    view: ImageView
    document: dict
    detection: object
    layout: QuestionLayout
    option_spans: list
    complete_options: bool
    separator: str | None
    stem_ink: np.ndarray
    answered: bool

    @property
    def counter(self):
        return self.detection.current, self.detection.total

    @property
    def stem_region(self):
        return self.layout.regions[0].box

    def summary(self):
        x, y, _, _ = self.first_crop
        summary = {
            "question_number": self.detection.current, "total_questions": self.detection.total,
            "type": 2, "case_key": self.detection.case_key, "case_name": self.detection.name,
            "pdf_card_title": self.detection.card_title, "pdf_card_canvas_px": self.detection.card_box,
            "pdf_card_window_px": translate_box(self.detection.card_box, x, y),
            "stem_canvas_px": self.stem_region, "stem_window_px": translate_box(self.stem_region, x, y),
            "stem_lines": lines_in(self.document, self.stem_region),
            "visible_options": list("ABCDE"[:len(self.option_spans)]),
            "option_regions": [asdict(region) for region in self.layout.regions[1:]
                               if region.field.startswith("test_answer_")],
            "options_complete": self.complete_options, "options_end_evidence": self.separator,
            "answered": self.answered, "correct_answer": self.layout.answer,
            "effective_viewport_window_px": self.first_crop, "stitch_matches": self.stack.matches,
        }
        if self.detection.reference:
            summary["reference_proof"] = self.detection.card_proof
        elif (self.detection.card_proof or {}).get("title_alias_verified"):
            summary["case_card_proof"] = self.detection.card_proof
        return summary


def translate_box(box, dx, dy):
    return tuple(value + (dx if index % 2 == 0 else dy) for index, value in enumerate(box))


def lines_in(document, box):
    return [line for line in observations(document) if in_box(line, box)]


def resolve_case(cache, ocr_path, detection):
    cache = cache.resolve(strict=True)
    ocr_path = ocr_path.resolve(strict=True)
    if ocr_path.is_relative_to(cache):
        raise SafetyPause("case_ocr_inside_capture_cache")
    try:
        manifest, inputs, hashes = load_cache(cache)
        artifact = ocr_path.read_bytes()
        ocr = json.loads(artifact)
        identity = manifest["identity"]
        if (manifest.get("case_key") != detection.case_key or not compatible_identity(identity, detection)
                or (detection.reference and identity.get("source") != PDF_SOURCE)
                or ocr.get("case_key") != detection.case_key
                or not compatible_identity(ocr.get("identity"), detection)
                or not case_name_matches(ocr.get("case_label", ""), detection.name)):
            raise SafetyPause("case_identity_conflict", str(cache))
        provenance = ocr["input"]
        recorded = provenance["files_sha256"]
        formal = {"manifest.json", *(f"{entry['path']}/{name}" for entry in manifest["pages"]
                                       for name in entry["files_sha256"])}
        if (provenance["expected_pages"] != len(inputs)
                or any(recorded.get(name) != hashes[name] for name in formal)
                or [page["page"] for page in ocr["pages"]] != [number for number, _, _ in inputs]):
            raise SafetyPause("case_ocr_source_mismatch")
        for output, (_, source, _) in zip(ocr["pages"], inputs):
            relative = source.relative_to(cache).as_posix()
            if output["source"]["image"] != relative or output["source"]["sha256"] != hashes[relative]:
                raise SafetyPause("case_ocr_page_mismatch", relative)
        markdown = ocr_path.with_name("ocr.md")
        if not markdown.is_file() or markdown.stat().st_size == 0:
            raise SafetyPause("case_ocr_markdown_missing")
        return CaseReference(detection.case_key, identity["name"], str(cache), hashes["manifest.json"],
                             str(ocr_path), sha256(artifact).hexdigest(), str(markdown), file_hash(markdown), len(inputs))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SafetyPause("invalid_case_cache_or_ocr", str(error)) from error


def mapped_observations(raw_readings, frames, stack):
    documents = []
    for raw, frame in zip(raw_readings, frames):
        left, top, right, bottom = frame.crop
        lines = []
        for line in raw["lines"]:
            x, y, w, h = line["bbox_px"]
            if left <= x + w / 2 < right and top <= y + h / 2 < bottom:
                lines.append({**line, "window_bbox_px": line["bbox_px"], "bbox_px": [x - left, y - top, w, h]})
        documents.append({"lines": lines})
    lines = [{**line, "bbox_px": line["canvas_bbox_px"]}
             for line in visible_lines(documents, stack.offsets, stack.seams)]
    return {"lines": lines, "size_px": list(stack.image.size)}


def option_end(view, end, scale, *, check_next_card=False):
    # The Type 1 card stack permits at most a 24-point inter-card gap.
    # An uninterrupted white gutter beyond that gap proves another card
    # cannot start there. A clipped viewport cannot supply this evidence.
    if end + 30 > view.bottom:
        return None
    if check_next_card:
        # A clipped fifth card can have a recognizable top edge without
        # enough height for the card detector. Its gutters can still be white.
        interior = view.gray[end + 3:end + 25, view.left + 40:view.right - 40]
        if np.any(np.mean(interior < 250, axis=1) >= .75):
            return None
    left = view.gray[end + 2:end + 30, view.left:view.left + 10]
    right = view.gray[end + 2:end + 30, view.right - 10:view.right]
    if (np.mean(left >= 248, axis=1) >= .8).all() and (np.mean(right >= 248, axis=1) >= .8).all():
        return f"white_gutters_below_last_card_{28 * scale}px"
    return None


def _subpixel_adjacent_shift(first, second, scale, measured, logged):
    """Accept a native offset split across immediate ±1 px neighbors under strict corroboration."""
    before, after = (ink_image(image, scale, ignore_option_border=True) for image in (first, second))
    height = before.shape[0]
    scores = []
    for offset in range(max(1, logged - 2 * scale), min(round(height * 0.70) + scale, logged + 2 * scale) + 1):
        left, right = before[offset:], after[:height - offset]
        support = np.count_nonzero(left) + np.count_nonzero(right)
        if support >= 160 * scale:
            scores.append((2 * np.count_nonzero(left & right) / support, offset))
    scores.sort(reverse=True)
    if not scores:
        return None
    best_score, best_offset = scores[0]
    if (best_score < 0.88 or best_offset > round(height * 0.70)
            or abs(best_offset - measured * scale) > scale
            or 1 - best_offset / height < MIN_SCROLL_OVERLAP):
        return None
    non_adjacent = [score for score, offset in scores[1:] if abs(offset - best_offset) > 1]
    if non_adjacent and best_score - non_adjacent[0] < 0.05:
        return None
    bands = []
    for left, right in zip(np.array_split(before[best_offset:], 4), np.array_split(after[:height - best_offset], 4)):
        support = np.count_nonzero(left) + np.count_nonzero(right)
        bands.append(2 * np.count_nonzero(left & right) / support if support >= 40 * scale else 0)
    if min(bands) < 0.82 or sum(score >= 0.86 for score in bands) < 3:
        return None
    return float(best_score), best_offset, "corroborated_subpixel_ink"


def question_frame_shift(first, second, scale, hint, *, recovery=False):
    try:
        return frame_shift(first, second, scale, hint, recovery=recovery)
    except LayoutError:
        if scale <= 1 or hint is None or any(dimension % scale for dimension in first.size):
            raise
        measured = scroll_displacement(ImageView(first, scale), ImageView(second, scale))
        logged = round((1 - hint) * first.height)
        # Compare text at the same resolution as the scroll measurement. A
        # subpixel render shift can split one logical displacement between
        # adjacent native pixel offsets. Keep the strict multi-band ink test.
        if (measured is None or measured <= 0 or abs(measured * scale - logged) > 2 * scale
                or 1 - measured * scale / first.height < MIN_SCROLL_OVERLAP):
            raise
        logical_size = first.width // scale, first.height // scale
        before, after = (ink_image(image.resize(logical_size, Image.Resampling.BOX), 1, ignore_option_border=True)
                         for image in (first, second))
        match = verify_shift(before, after, measured, 1, corroborated=True)
        if match is None or match[1] != measured:
            raise
        if match[0] >= .88:
            return float(match[0]), match[1] * scale, "corroborated_logical_ink"
        subpixel = _subpixel_adjacent_shift(first, second, scale, measured, logged)
        if subpixel is None:
            raise
        return subpixel


def build_reading(paths, raw_readings, scale, settings, templates, scroll_pairs=(), *, recovery=False,
                  reread_title=None, reread_breadcrumb=None):
    if not paths or len(paths) != len(raw_readings):
        raise SafetyPause("screenshot_ocr_count_mismatch")
    if len(paths) > 1 and len(scroll_pairs) != len(paths) - 1:
        raise SafetyPause("missing_scroll_evidence")
    if any(pair["shift_points"] <= 0 or not MIN_SCROLL_OVERLAP <= pair["overlap"] < 1 for pair in scroll_pairs):
        raise SafetyPause("invalid_scroll_evidence")
    frames = load_screenshots(paths, scale, settings)
    for frame, raw in zip(frames, raw_readings):
        with Image.open(frame.path) as source:
            if tuple(raw.get("size_px", source.size)) != source.size:
                raise SafetyPause("ocr_window_geometry_mismatch")
    stack = stitch(frames, scale, capture_overlap_hints({"scroll_pairs": scroll_pairs}),
                   recovery=recovery, match_shift=question_frame_shift)
    for pair, match in zip(scroll_pairs, stack.matches):
        if (match["overlap"] < MIN_SCROLL_OVERLAP
                or abs(match["shift_px"] - pair["shift_points"] * scale) > 5 * scale):
            raise SafetyPause("scroll_alignment_disagrees", str(match))
    document = mapped_observations(raw_readings, frames, stack)
    if "case_card" in raw_readings[0]:
        document["case_card"] = raw_readings[0]["case_card"]
    view = ImageView(stack.image, scale, templates)
    reference = raw_readings[0].get("reference_layout")
    if reference:
        header = detect_reference(stack.image, document, 0, scale)
        if header.kind != "type2" or header.reference["expanded"]:
            raise SafetyPause("type2_unconfirmed", header.reason or "reference_panel_expanded")
        view.left = round(header.card_box[0] / scale) - 12
        view.right = round(header.card_box[2] / scale) + 12

    # Identify the first contiguous option stack with the existing A template.
    # Limit navigation detection to these cards so a later answer panel cannot
    # masquerade as another choice.
    cards = option_cards(view, 0)
    spans = [(top, end) for top, end in cards if end < view.bottom - 2]
    geometry_bottom = min(stack.image.height, (spans[-1][1] + 5) * scale) if spans else stack.image.height
    a_top = cards[0][0] * scale if cards else stack.image.height
    option_spans = [(top * scale, end * scale) for top, end in spans]
    if reference:
        detection = reference_question(stack.image, document, 0, scale, geometry_bottom, option_spans, a_top)
    else:
        detection = detect_case(stack.image, document, 0, scale, geometry_bottom, reread_title=reread_title,
                                reread_breadcrumb=reread_breadcrumb,
                                option_spans=option_spans, stem_bottom=a_top)
    if detection.kind != "type2":
        raise SafetyPause("type2_unconfirmed", detection.reason or detection.kind)
    if len(detection.option_boxes) != len(spans) or any(
            abs(top * scale - box[1]) > 4 * scale or abs(end * scale - box[3]) > 4 * scale
            for (top, end), box in zip(spans, detection.option_boxes)):
        raise SafetyPause("option_geometry_disagrees")

    left, stem_top, right, _ = detection.stem_box
    label = Region("test_content", (left, stem_top, right, a_top))
    if not lines_in(document, label.box):
        raise SafetyPause("missing_stem")
    stem_view = (ImageView(frames[0].image, scale, templates)
                 if stack.image.height % scale and round(a_top) <= frames[0].image.height else view)
    mask = text_mask(stem_view.gray[round(stem_top / scale):round(a_top / scale), view.left + 5:view.right - 5])
    if not mask.size or np.count_nonzero(mask) < 30:
        raise SafetyPause("missing_stem_ink")
    options = [Region(f"test_answer_{letter}", ((view.left + 42) * scale, (top + 4) * scale,
               (view.right - 11) * scale, (end - 4) * scale))
               for letter, (top, end) in zip("abcde", spans)]
    separator = (option_end(view, spans[-1][1], scale, check_next_card=len(spans) == 4)
                 if spans and len(spans) == len(cards) else None)
    answer = green_answer(view, spans)
    return Reading(frames[0].crop, frames, stack, view, document, detection,
                   QuestionLayout([label, *options], answer, []), spans, bool(4 <= len(spans) <= 5 and separator),
                   separator, mask, bool(view.answer_marker_visible()) or answer is not None)


def read_before(directory, scale, settings, templates):
    raw = read_json(directory / "ocr.json")
    layout = directory / "options.json"
    if not layout.is_file():
        return build_reading([directory / "window.png"], [raw], scale, settings, templates), raw, False
    pairs = read_json(layout)["pairs"]
    extra = [directory / f"options-{step:02d}.png" for step in range(1, len(pairs) + 1)]
    readings = [read_json(path.with_suffix(".json")) for path in extra]
    return (build_reading([directory / "window.png", *extra], [raw, *readings],
                          scale, settings, templates, pairs), raw, True)


def capture_summary(capture, screen):
    """Check the visual evidence required before a Type 2 capture may advance."""
    info = read_json(capture / "capture.json")
    layout = read_json(capture / "layout.json")
    before, after = (layout["report"][stage] for stage in ("before", "after"))
    names = info["screenshots"]
    pairs, matches = layout["pairs"], after["stitch_matches"]
    expected_names = ["after.png", *(f"supplement-{step:02d}.png" for step in range(1, len(names)))]
    for view in (before, after):
        if ((view["question_number"], view["total_questions"], view["case_key"])
                != (screen.number, screen.total, f"case-{screen.case_number}")
                or view["options_complete"] is not True):
            raise Pause("小题截图缺少完整的题号、案例或选项证据")
    if (before["answered"] is not False or after["answered"] is not True
            or after["visible_options"] not in (list("ABCD"), list("ABCDE"))
            or before["visible_options"] != after["visible_options"]
            or after["correct_answer"] not in after["visible_options"]
            or names != expected_names or len(pairs) != len(names) - 1 or len(matches) != len(pairs)
            or info["scale"] != layout["scale"]):
        raise Pause("小题截图缺少完整作答证据")
    scale = layout["scale"]
    for pair, match in zip(pairs, matches):
        if (pair["shift_points"] <= 0 or not MIN_SCROLL_OVERLAP <= pair["overlap"] < 1
                or match["overlap"] < MIN_SCROLL_OVERLAP
                or abs(match["shift_px"] - pair["shift_points"] * scale) > 5 * scale):
            raise Pause("小题截图重叠或位移待核")
    left, top, right, bottom = layout["box"]
    if not (0 <= left < right and 0 <= top < bottom and any(
            band["top_px"] < top and band["bottom_px"] == bottom
            and band["title_template"] is True and band["bottom_verified"] is True
            for band in layout["report"]["explanation_probe"]["gray_bands"])):
        raise Pause("小题截图缺少解析标题或末端证据")
    return before, after


def require_question(reading, expected, reference, *, unanswered=False, full_options=False):
    if reading.counter != expected:
        raise SafetyPause("question_counter_mismatch", f"expected {expected}, saw {reading.counter}")
    if (reading.detection.case_key != reference.case_key
            or not case_name_matches(reading.detection.name, reference.case_name)):
        raise SafetyPause("case_identity_conflict")
    if unanswered and reading.answered:
        raise SafetyPause("question_already_answered")
    if full_options and not reading.complete_options:
        raise SafetyPause("options_end_unconfirmed", "需保留題首並讓選項末端進入視口")


def verify_transition(previous, next_question, reference):
    number, total = previous.counter
    require_question(next_question, (number + 1, total), reference, unanswered=True, full_options=True)
    if same_text(previous.stem_ink, next_question.stem_ink):
        raise SafetyPause("question_stem_unchanged")


def secondary_identity(path, reading, request, *, counter_proof=None, case_card=None):
    """Re-read just the case breadcrumb and counter before any input."""
    dx, dy, _, _ = reading.first_crop
    breadcrumb = []
    counters = []
    for row in lines_in(reading.document, (0, 0, reading.stack.image.width, reading.detection.card_box[1])):
        text = unicodedata.normalize("NFKC", row["text"])
        if (match := CASE_HEADER.search(text)) and match[1].upper() == reading.detection.number:
            breadcrumb.append(row)
        if reading.counter in {(int(a), int(b)) for a, b in QUESTION_NUMBER.findall(text)}:
            counters.append(row)
    if len(breadcrumb) != 1 or len(counters) != 1:
        raise SafetyPause("identity_recheck_region_ambiguous")
    with Image.open(path) as source:
        def recrop(line):
            x, y, w, h = line["bbox_px"]
            box = (max(0, round(x + dx - h / 2)), max(0, round(y + dy - h / 3)),
                   min(source.width, round(x + dx + w + h / 2)), min(source.height, round(y + dy + h * 1.33)))
            cut = source.crop(box)
            result = recognize_pixels(cut.resize((cut.width * 2, cut.height * 2), Image.Resampling.LANCZOS), request)
            return {"window_bbox_px": box, "ocr": result}
        case_check = None if case_card and reading.detection.card_proof == case_card else recrop(breadcrumb[0])
        counter_check = recrop(counters[0]) if counter_proof is None else counter_proof
    identities = ({match[1].upper() for line in observations(case_check["ocr"])
                   if (match := CASE_HEADER.search(unicodedata.normalize("NFKC", line["text"])))}
                  if case_check is not None else {case_card["number"]})
    numbers = ({(int(a), int(b)) for row in observations(counter_check["ocr"])
                for a, b in QUESTION_NUMBER.findall(unicodedata.normalize("NFKC", row["text"]))}
               if counter_proof is None else {tuple(counter_proof["counter"])})
    evidence = {"case": case_check, "counter": counter_check, "matches": identities == {reading.detection.number}
                and numbers == {reading.counter}}
    return evidence


def explanation_probe(reading, scale):
    start = reading.option_spans[-1][1] * scale
    candidates = [row for row in observations(reading.document)
                  if row["bbox_px"][1] >= start and re.match(r"^\s*(?:解[釋释]|解析|精[讀读])", row["text"])]
    bands = [{"top_px": top * scale, "bottom_px": bottom * scale,
              "title_template": reading.view.explanation_title_visible(top, bottom),
              "bottom_verified": bottom + 8 <= reading.view.bottom
              and any(reading.view.white_below(y) for y in range(bottom, bottom + 3))}
             for top, bottom in reading.view.explanation_bands() if top * scale >= start]
    return {"heading_candidates": candidates, "gray_bands": bands, "options_bottom_px": start}


def explanation_region(reading, probe, scale):
    for band in probe["gray_bands"]:
        matching = [row for row in probe["heading_candidates"]
                    if re.match(r"^\s*(?:解[釋释]|解析)", row["text"])
                    and band["top_px"] <= row["bbox_px"][1] < band["top_px"] + 38 * scale]
        if len(matching) != 1 or not band["title_template"]:
            continue
        if not band["bottom_verified"]:
            raise SafetyPause("explanation_needs_scroll")
        x, y, w, h = matching[0]["bbox_px"]
        box = ((reading.view.left + 9) * scale, round(y + h + 2 * scale),
               (reading.view.right - 8) * scale, band["bottom_px"])
        if box[1] >= box[3] or not lines_in(reading.document, box):
            raise SafetyPause("explanation_body_unconfirmed")
        return Region("real_answer_description", box)
    if (not probe["heading_candidates"]
            and (reading.view.bottom - reading.option_spans[-1][1]) <= 75):
        raise SafetyPause("explanation_needs_scroll", "選項下方的可見區不足以核驗解析")
    raise SafetyPause("explanation_layout_unconfirmed", "需以作答後原圖核實標題和邊界")


def ocr_result(reading, reference, request, scale, explanation, options=OCROptions()):
    if not reading.complete_options or reading.layout.answer is None:
        raise SafetyPause("answer_or_options_unconfirmed")
    layout = QuestionLayout([*reading.layout.regions, explanation], reading.layout.answer, [])
    result = run_ocr("per_image", reading.frames, reading.stack, layout, scale, request, options)
    record = result["record"]
    missing = missing_fields(record, layout)
    if missing:
        raise SafetyPause("ocr_fields_missing", ", ".join(missing))
    return {
        **reading.summary(), "case_reference": asdict(reference), "stem": record["test_content"],
        "options": {letter: record[f"test_answer_{letter.lower()}"] for letter in "ABCDE"[:len(reading.option_spans)]},
        "correct_answer": layout.answer, "explanation": record["real_answer_description"],
        "explanation_canvas_px": explanation.box, "needs_review": review_notes(result),
        "ocr_selected_lines": result["selected_lines"], "ocr_documents": result["documents"],
        "ocr_retries": result["retries"], "ocr_ms": result["elapsed_ms"],
    }


def review_notes(result):
    notes = list(result["notes"])
    for field, lines in result["selected_lines"].items():
        notes.extend({"code": "low_confidence", "field": field, "text": line["text"],
                      "confidence": line["confidence"], "bbox_px": line["canvas_bbox_px"]}
                     for line in lines if line["confidence"] < OCROptions().retry_confidence)
    return notes


class QuestionTrial(Trial):
    """Use the verified question scroller with Type 2's fixed-footer exclusion."""

    def frame(self):
        self.practice.require_foreground()
        if find_window(self.practice.app_config) != self.practice.window:
            raise SafetyPause("window_geometry_changed")
        frame = super().frame()
        frame.bottom = frame.footer_top
        return frame


def replay(path, stored_ocr, scale, settings, templates):
    payload = json.loads(stored_ocr.read_text(encoding="utf-8"))
    raw = payload.get("question", payload).get("ocr", payload)
    return build_reading([path], [raw], scale, settings, templates), raw


def passive_window(config, target):
    app = config["app"]
    front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    details = {"frontmost": describe_app(front), "target_frontmost": matches_app(front, app["bundle_id"], None)}
    window = find_window(app)
    save_window_png(window.id, app["bundle_id"], target, config["capture"]["timeout_seconds"])
    with Image.open(target) as image:
        sx, sy = image.width / window.width, image.height / window.height
    if abs(sx - sy) > .02 or abs(sx - round(sx)) > .02 or sx < 1:
        raise SafetyPause("unsupported_pixel_scale", f"{sx:.3f}×{sy:.3f}")
    return window, round(sx), details


def save_answer_output(output, result):
    atomic_json(output / "question.json", result)
    rows = [f"# {result['question_number']} / {result['total_questions']}", "",
            result["case_name"], "", result["stem"], ""]
    rows.extend(f"- **{letter}** {value}" for letter, value in result["options"].items())
    rows.extend(["", f"**正確答案** {result['correct_answer']}", "", "## 解析", "", result["explanation"], ""])
    if result["needs_review"]:
        rows.extend(["## 待核", "", *(f"- `{note['code']}` {note.get('field', '')}"
                                        for note in result["needs_review"]), ""])
    atomic_text(output / "question.md", "\n".join(rows) + "\n")


def verify_answered_question(before, after, expected, reference, *, allow_partial=False):
    require_question(after, expected, reference)
    before_count, after_count = len(before.option_spans), len(after.option_spans)
    stem_matches = (same_visible_stem(after, before) if allow_partial and not after_count
                    else same_text(before.stem_ink, after.stem_ink))
    if not stem_matches or after_count > before_count:
        raise SafetyPause("post_answer_question_mismatch")
    if allow_partial and after_count < before_count:
        return
    if after_count != before_count:
        raise SafetyPause("post_answer_question_mismatch")
    if not after.answered or after.layout.answer is None:
        raise SafetyPause("correct_answer_mark_unconfirmed")
    # The full stack was verified before answering. The explanation can now
    # occupy what was the white gap below the options.
    after.complete_options = before.complete_options


def same_visible_stem(first, second):
    """Compare the common visible stem when an option edge is off screen."""
    left, top, right, bottom = first.stem_region
    other_left, other_top, other_right, other_bottom = second.stem_region
    if (left, top, right) != (other_left, other_top, other_right):
        return False
    scale = first.frames[0].image.width / first.view.width
    top, end = round(top / scale), round(min(bottom, other_bottom) / scale)
    a = text_mask(first.view.gray[top:end, first.view.left + 5:first.view.right - 5])
    b = text_mask(second.view.gray[top:end, second.view.left + 5:second.view.right - 5])
    return np.count_nonzero(a) >= 30 and same_text(a, b)


def verify_answered_explanation(before, reading, expected, reference, scale, report, *, preflight_scrolled=False):
    verify_answered_question(before, reading, expected, reference, allow_partial=preflight_scrolled)
    if preflight_scrolled and not reading.complete_options:
        raise SafetyPause("explanation_needs_scroll")
    probe = explanation_probe(reading, scale)
    report.update(after=reading.summary(), explanation_probe=probe)
    return explanation_region(reading, probe, scale)


def write_capture_layout(output, names, before_ocr, report, pairs, region, scale):
    atomic_json(output / "before-ocr.json", before_ocr)
    atomic_json(output / "layout.json", {"report": report, "pairs": pairs, "box": region.box, "scale": scale})
    atomic_json(output / "capture.json", {"screenshots": names, "capture_complete": True, "scale": scale})


def open_trial(config, output):
    app = config["app"]
    if not Quartz.CGPreflightPostEventAccess():
        raise SafetyPause("mouse_event_access_denied", "請從已授權的 Terminal 執行")
    pid = activate_practice_app(app, find_window, config["collection"].get("activation_timeout_seconds", 3))
    window, scale, frontend = passive_window(config, output / "initial-window.png")
    front = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
    if not frontend["target_frontmost"] or not matches_app(front, app["bundle_id"], pid):
        raise SafetyPause("target_not_in_foreground")
    practice = PracticeCapture(config, window, save_window_png, pid)
    pyautogui.FAILSAFE = True
    return QuestionTrial(practice, config["collection"], output), scale, frontend


def read_screen(trial, path, request, scale):
    copyfile(trial.scratch, path)
    raw = recognize_image(path, request)
    atomic_json(path.with_name(f"{path.stem}-ocr.json"), raw)
    return build_reading([path], [raw], scale, trial.settings, trial.templates)


def collect_answer(trial, output, before, expected, reference, request, scale, report):
    started = time.perf_counter()
    before_path = output / "before.png"
    report.update(before=before.summary(), case_reference=asdict(reference))
    require_question(before, expected, reference, unanswered=True, full_options=True)
    independent = secondary_identity(before_path, before, request)
    atomic_json(output / "identity-recheck.json", independent)
    if not independent["matches"]:
        raise SafetyPause("identity_recheck_disagrees")

    fresh = trial.frame()
    dx, dy, _, _ = before.first_crop
    evidence_boxes = [report["before"]["pdf_card_window_px"], report["before"]["stem_window_px"],
                      independent["case"]["window_bbox_px"], independent["counter"]["window_bbox_px"],
                      *(translate_box(box, dx, dy) for box in before.detection.option_boxes)]
    with Image.open(before_path) as original:
        if fresh.answer_marker_visible() or any(ink_fingerprint(original, box) != ink_fingerprint(fresh.original, box)
                                                for box in evidence_boxes):
            raise SafetyPause("question_changed_before_click")
    point = fresh.option_a()
    first = translate_box(before.detection.option_boxes[0], dx, dy)
    if (point is None or not first[0] < point[0] * scale < first[2]
            or not first[1] < point[1] * scale < first[3] or point[1] >= fresh.footer_top):
        raise SafetyPause("safe_a_click_unconfirmed")
    report["clicked_a_window_points"] = point
    report["status"] = "answer_click_pending"
    report["preflight_ms"] = round((time.perf_counter() - started) * 1000, 3)
    atomic_json(output / "run.json", report)
    answer_started = time.perf_counter()
    trial.practice.click(*point)

    deadline = time.monotonic() + ANSWER_TIMEOUT
    confirmed = None
    while True:
        current = trial.frame()
        if current.answer_marker_visible():
            if confirmed is not None and np.array_equal(confirmed, current.body()):
                break
            confirmed = current.body()
        else:
            confirmed = None
        if not wait_for_probe(deadline, ANSWER_POLL_DELAY):
            raise SafetyPause("answer_marker_timeout")
    def answer_saved():
        report.update(status="answer_captured", answer_capture_ms=round((time.perf_counter() - answer_started) * 1000, 3))
        atomic_json(output / "run.json", report)

    current, reading, region, frames, pairs, scroll_ms = capture_answered(
        trial, output, current, before, expected, reference, request, scale, report, answer_saved)
    result = ocr_result(reading, reference, request, scale, region)
    result["screenshots"] = [path.name for path in [before_path, *frames]]
    result["scroll_pairs"] = pairs
    result["capture_and_verification_ms"] = round((time.perf_counter() - started) * 1000 - result["ocr_ms"], 3)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    result["phases_ms"] = {"transition": report.get("transition_ms"), "preflight": report["preflight_ms"],
                          "answer_capture": report["answer_capture_ms"], "verified_scroll": round(scroll_ms, 3),
                          "question_ocr": result["ocr_ms"]}
    save_answer_output(output, result)
    report.update(status="completed", correct_answer=result["correct_answer"], screenshots=result["screenshots"],
                  ocr_ms=result["ocr_ms"], elapsed_ms=result["elapsed_ms"], phases_ms=result["phases_ms"])
    return current


def capture_answered(trial, output, current, before, expected, reference, request, scale, report, on_first=None,
                     *, first_ocr=None, before_scroll=None, preflight_scrolled=False, scroll_point=None):
    """Capture and verify an already answered question without clicking an option."""
    after_path = output / "after.png"
    copyfile(trial.scratch, after_path)
    if on_first is not None:
        on_first()
    frames = [after_path]
    raw_readings = [recognize_image(after_path, request) if first_ocr is None else first_ocr]
    if before.detection.card_proof is not None:
        raw_readings[0] = {**raw_readings[0], "case_card": before.detection.card_proof}
    if before.detection.reference:
        raw_readings[0]["reference_layout"] = True
    atomic_json(output / "after-ocr.json", raw_readings[0])
    pairs = []
    scroll_ms = 0.0
    for step in range(9):
        reading = build_reading(frames, raw_readings, scale, trial.settings, trial.templates, pairs)
        report["scroll_pairs"] = pairs
        try:
            region = verify_answered_explanation(before, reading, expected, reference, scale, report,
                                                  preflight_scrolled=preflight_scrolled)
        except SafetyPause as error:
            if error.code != "explanation_needs_scroll":
                raise
            if step == 8:
                raise SafetyPause("explanation_scroll_limit")
            previous = current
            _, distance = trial.scroll_plan(previous)
            if before_scroll is not None:
                before_scroll(previous)
            scroll_started = time.perf_counter()
            placement = {"point": scroll_point} if scroll_point is not None else {}
            current, shift = trial.scroll_frame(previous, distance, **placement)
            scroll_ms += (time.perf_counter() - scroll_started) * 1000
            path = output / f"supplement-{step + 1:02d}.png"
            copyfile(trial.scratch, path)
            frames.append(path)
            raw_readings.append(recognize_image(path, request))
            atomic_json(path.with_name(f"{path.stem}-ocr.json"), raw_readings[-1])
            pairs.append({"shift_points": shift, "overlap": overlap_fraction(previous, current, shift)})
            continue
        return current, reading, region, frames, pairs, scroll_ms


def explore(config, output, expected, case_dir, case_ocr, report):
    trial, scale, frontend = open_trial(config, output)
    report.update(frontend)
    request = make_request()
    trial.frame()
    before = read_screen(trial, output / "before.png", request, scale)
    reference = resolve_case(case_dir, case_ocr, before.detection)
    collect_answer(trial, output, before, expected, reference, request, scale, report)


def completed_question(directory, expected):
    """Require readable artifacts and the saved visual proof before turning the page."""
    saved = json.loads((directory / "question.json").read_text(encoding="utf-8"))
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    markdown = (directory / "question.md").read_text(encoding="utf-8")
    options = saved["options"]
    screenshots = saved["screenshots"]
    after = run["after"]
    region = saved.get("explanation_canvas_px") or []
    if (run["status"] != "completed" or (saved["question_number"], saved["total_questions"]) != expected
            or (after["question_number"], after["total_questions"]) != expected
            or saved["type"] != 2 or saved["answered"] is not True or after["answered"] is not True
            or saved["options_complete"] is not True or saved["correct_answer"] not in options
            or saved["correct_answer"] != run["correct_answer"] or saved["correct_answer"] != after["correct_answer"]
            or sorted(options) not in (list("ABCD"), list("ABCDE"))
            or saved["case_key"] != after["case_key"] or saved["case_reference"] != run["case_reference"]
            or not markdown.startswith(f"# {expected[0]} / {expected[1]}\n")
            or any(not isinstance(value, str) or not value.strip() or "□" in value or value not in markdown
                   for value in [saved["stem"], saved["explanation"], *options.values()])
            or screenshots != run["screenshots"] or screenshots[:2] != ["before.png", "after.png"]
            or len(screenshots) != len(set(screenshots)) or len(screenshots) != len(saved["scroll_pairs"]) + 2
            or len(region) != 4 or region[1] >= region[3]
            or not any(band["bottom_verified"] and band["title_template"]
                       and band["top_px"] <= region[1] < region[3] <= band["bottom_px"]
                       for band in run["explanation_probe"]["gray_bands"])):
        raise SafetyPause("prior_question_artifacts_unconfirmed", str(directory))
    for name in screenshots:
        if not re.fullmatch(r"(?:before|after|supplement-[0-9]{2})\.png", name):
            raise SafetyPause("unexpected_question_screenshot", name)
        with Image.open(directory / name) as image:
            image.verify()
    return saved


def wait_next_question(trial, output, previous, previous_frame, reference, request, scale):
    deadline = time.monotonic() + trial.wait
    first_changed = None
    last_error = None
    while True:
        frame = trial.frame()
        body = frame.body()
        if np.array_equal(body, previous_frame.body()):
            first_changed = None
        elif first_changed is None or not np.array_equal(body, first_changed):
            first_changed = body
        else:
            try:
                reading = read_screen(trial, output / "before.png", request, scale)
            except SafetyPause as error:
                last_error = error
            else:
                if reading.counter != previous.counter:
                    verify_transition(previous, reading, reference)
                    return reading
        if not wait_for_probe(deadline):
            copyfile(trial.scratch, output / "transition-unconfirmed.png")
            raise SafetyPause("next_transition_unconfirmed", str(last_error or previous.counter))


def turn_page(trial, output, current_frame, report, journal):
    frame = trial.frame()
    point = frame.next_button()
    if (not np.array_equal(frame.body(), current_frame.body()) or point is None
            or not (0 <= point[0] < frame.width and frame.footer_top <= point[1] < frame.height)):
        raise SafetyPause("safe_next_click_unconfirmed")
    copyfile(trial.scratch, output / "pre-next.png")
    report.update(status="next_click_pending", next_button_window_points=point)
    atomic_json(output / "run.json", report)
    journal["next_click_count"] += 1
    trial.practice.click(*point)


def result_entry(directory, result, reused=False):
    return {"question": result["question_number"], "total": result["total_questions"], "directory": str(directory),
            "reused": reused, "case_key": result["case_key"], "case_ocr_sha256": result["case_reference"]["ocr_json_sha256"],
            "question_json_sha256": file_hash(directory / "question.json"), "answer": result["correct_answer"],
            "screenshot_count": len(result["screenshots"]), "supplement_count": len(result["scroll_pairs"]),
            "explanation_complete": True, "ocr_ms": result["ocr_ms"], "phases_ms": result.get("phases_ms"),
            "capture_file_interval_ms": result.get("capture_file_interval_ms")}


def continue_questions(config, output, source, expected, through, report):
    number, total = expected
    if through != (number + 2, total):
        raise SafetyPause("invalid_two_question_limit")
    # Read-only validation runs before opening a live session or clicking.
    saved = completed_question(source, expected)
    source_ref = CaseReference(**saved["case_reference"])
    report["questions"] = [result_entry(source, saved, reused=True)]
    report["case_reference"] = asdict(source_ref)
    trial, scale, frontend = open_trial(config, output)
    request = make_request()
    report.update(frontend)
    current_frame = trial.frame()
    current_path = output / "resume-window.png"
    current = read_screen(trial, current_path, request, scale)
    require_question(current, expected, source_ref)
    reference = resolve_case(Path(source_ref.cache_dir), Path(source_ref.ocr_json), current.detection)
    if reference != source_ref:
        raise SafetyPause("case_reference_changed")
    independent = secondary_identity(current_path, current, request)
    atomic_json(output / "resume-identity-recheck.json", independent)
    stored = json.loads((source / "before-ocr.json").read_text(encoding="utf-8"))
    with Image.open(source / "before.png") as first:
        original_scale = (first.height - saved["effective_viewport_window_px"][3]) / trial.settings["footer_height"]
    if original_scale < 1 or not original_scale.is_integer():
        raise SafetyPause("saved_question_pixel_scale_unconfirmed")
    original_scale = int(original_scale)
    original = build_reading([source / "before.png"], [stored], original_scale, trial.settings, trial.templates)
    require_question(original, expected, reference, unanswered=True, full_options=True)
    verify_answered_question(original, current, expected, reference)
    if not independent["matches"] or current.layout.answer != saved["correct_answer"]:
        raise SafetyPause("resume_question_identity_disagrees")
    report["resumed_from_answered"] = current.summary()
    atomic_json(output / "run.json", report)

    for next_number in range(number + 1, through[0] + 1):
        question = output / f"question-{next_number:03d}"
        question.mkdir()
        report["active_question"] = next_number
        local = {"status": "running", "question_number": next_number, "total_questions": total}
        try:
            started = time.perf_counter()
            turn_page(trial, question, current_frame, local, report)
            before = wait_next_question(trial, question, current, current_frame, reference, request, scale)
            local["transition_ms"] = round((time.perf_counter() - started) * 1000, 3)
            current_frame = collect_answer(trial, question, before, (next_number, total),
                                           reference, request, scale, local)
            atomic_json(question / "run.json", local)
            result = completed_question(question, (next_number, total))
            if result["case_reference"] != asdict(reference):
                raise SafetyPause("case_reference_changed")
            report["questions"].append(result_entry(question, result))
            atomic_json(output / "run.json", report)
            current = before
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, pyautogui.FailSafeException, KeyboardInterrupt) as error:
            local.update(status="paused", reason=getattr(error, "code", type(error).__name__), detail=str(error))
            if trial.scratch.is_file():
                copyfile(trial.scratch, question / "pause-window.png")
            atomic_json(question / "run.json", local)
            raise
    report.update(status="completed", active_question=None, stopped_at=list(through))


def parse_counter(value):
    match = QUESTION_NUMBER.fullmatch(value.strip())
    if not match:
        raise argparse.ArgumentTypeError("expected N/T")
    number, total = map(int, match.groups())
    if not 1 <= number <= total:
        raise argparse.ArgumentTypeError("expected 1 <= N <= T")
    return number, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("replay", "inspect", "explore", "continue"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True, help="new evidence directory")
        if name in ("replay", "explore"):
            command.add_argument("--cache", type=Path, required=True)
            command.add_argument("--case-ocr", type=Path, required=True)
            command.add_argument("--expect", type=parse_counter, required=True)
        if name == "replay":
            command.add_argument("--screenshot", type=Path, required=True)
            command.add_argument("--saved-ocr", type=Path, required=True)
            command.add_argument("--scale", type=int, default=2)
            command.add_argument("--verify-ocr", action="store_true", help="run the existing field OCR on the saved image")
        if name == "continue":
            command.add_argument("--source", type=Path, required=True, help="completed previous question")
            command.add_argument("--expect", type=parse_counter, required=True, help="current N/T")
            command.add_argument("--through", type=parse_counter, required=True, help="last N/T")
    args = parser.parse_args()
    output = args.output.resolve()
    if getattr(args, "cache", None) and output.is_relative_to(args.cache.resolve()):
        parser.error("the evidence directory must be outside the case cache")
    if getattr(args, "source", None) and output.is_relative_to(args.source.resolve()):
        parser.error("the evidence directory must be outside the previous question")
    if args.command == "continue":
        try:
            previous = json.loads((args.source / "question.json").read_text(encoding="utf-8"))
            cache = Path(previous["case_reference"]["cache_dir"]).resolve()
            if output.is_relative_to(cache):
                parser.error("the evidence directory must be outside the case cache")
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"cannot read the previous question: {error}")
    if output.exists():
        parser.error("the evidence directory must be new")
    output.mkdir(parents=True)
    report = {"command": args.command, "status": "running", "pdf_open_count": 0, "next_click_count": 0}
    started = time.perf_counter()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        settings = config["collection"]["trial"]
        if args.command == "replay":
            reading, raw = replay(args.screenshot, args.saved_ocr, args.scale, settings, load_templates())
            atomic_json(output / "window-ocr.json", raw)
            report["question"] = reading.summary()
            reference = resolve_case(args.cache, args.case_ocr, reading.detection)
            require_question(reading, args.expect, reference, unanswered=True)
            report.update(status="replayed", case_reference=asdict(reference), source=str(args.screenshot.resolve()))
            if args.verify_ocr:
                trial_ocr = run_ocr("per_image", reading.frames, reading.stack, reading.layout, args.scale, make_request())
                values = trial_ocr["record"]
                fields = [region.field for region in reading.layout.regions]
                if any(not (values[field] or "").strip("□ \n\t") for field in fields):
                    raise SafetyPause("replay_ocr_fields_missing")
                atomic_json(output / "preview-ocr.json", {
                    "stem": values["test_content"], "options": {field[-1].upper(): values[field] for field in fields[1:]},
                    "selected_lines": trial_ocr["selected_lines"], "documents": trial_ocr["documents"],
                    "notes": review_notes(trial_ocr), "ocr_ms": trial_ocr["elapsed_ms"],
                })
                report["preview_ocr_ms"] = trial_ocr["elapsed_ms"]
        elif args.command == "inspect":
            report["frontmost"] = describe_app(AppKit.NSWorkspace.sharedWorkspace().frontmostApplication())
            path = output / "window.png"
            window, scale, frontend = passive_window(config, path)
            report.update(frontend, window=asdict(window), pixel_scale=scale)
            raw = recognize_image(path, make_request())
            atomic_json(output / "window-ocr.json", raw)
            reading = build_reading([path], [raw], scale, settings, load_templates())
            report.update(status="inspected", question=reading.summary())
        else:
            lock = PROJECT_DIR / "analysis/type2-question-substep5/.live.lock"
            lock.parent.mkdir(parents=True, exist_ok=True)
            with exclusive(lock):
                if args.command == "explore":
                    explore(config, output, args.expect, args.cache, args.case_ocr, report)
                else:
                    continue_questions(config, output, args.source.resolve(), args.expect, args.through, report)
    except (SafetyPause, LayoutError, OSError, RuntimeError, ValueError, KeyError, TypeError,
            pyautogui.FailSafeException, KeyboardInterrupt) as error:
        report.update(status="paused", reason=getattr(error, "code", type(error).__name__), detail=str(error))
    report["run_elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
    atomic_json(output / "run.json", report)
    print(f"{report['status']} {output / 'run.json'}", file=sys.stderr if report["status"] == "paused" else sys.stdout)
    return int(report["status"] == "paused")


if __name__ == "__main__":
    raise SystemExit(main())
