"""Verify and capture the case PDF linked from the current practice question."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from difflib import SequenceMatcher
import fcntl
from hashlib import file_digest
import json
import logging
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory, mkdtemp
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image
import pyautogui
import Quartz
import yaml

from .atomic_files import atomic_json
from .case_reader import CaseCapture, VIEWER_TOP_POINTS, page_digest, paper_positions
from .case_scroll import LiveReader, PdfTiming, navigate
from .estate_scraper import PROJECT_DIR, find_window
from .reference_layout import PDF_SOURCE, VIEWER_TOP as REFERENCE_VIEWER_TOP, reference_back, reference_panel
from .vision_ocr import make_request, recognize_image, recognize_pixels


LOG = logging.getLogger("case_navigation")
CASE_MARK = re.compile(r"[個个]案[題题]")
CASE_HEADER = re.compile(r"[個个]案[題题][^A-Za-z0-9\u3400-\u9fff]*([A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*)\s*[:：.、]\s*(.*)")
QUESTION_NUMBER = re.compile(r"(?<![0-9/])([0-9]+)\s*/\s*([0-9]+)(?![0-9/])")
PDF_LINK = re.compile(r"(?:[開开]啟|查[閱阅]|[資资]料|查看|[瀏浏][覽览]).*PDF|PDF\s*$", re.IGNORECASE)
DOCUMENT_CONTROL = re.compile(r"PRINT\s*CONTROL\s*[:：]?\s*([A-Z0-9]+(?:-[A-Z0-9]+)*)", re.IGNORECASE)
DOCUMENT_CASE = re.compile(r"(?:^|-)C([0-9]+)(?=-|$)")
EXPLICIT_CASE = re.compile(r"(?:CASE\s*(?:NO\.?|NUMBER)|[個个]案(?:[編编][號号]|號碼))\s*[:：#]?\s*([A-Z0-9]+(?:[-_][A-Z0-9]+)*)", re.I)
FILES = ("window.png", "page.png", "metadata.json")


class NavigationError(RuntimeError):
    pass


class IdentityConflict(NavigationError):
    pass


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def name_matches(first, second):
    """Accept an exact normalized name or a substantial literal prefix from truncation."""
    left, right = sorted((normalized(first), normalized(second)), key=len)
    return bool(left) and (left == right or (len(left) >= 6 and len(left) >= len(right) * .65 and right.startswith(left)))


def title_particle_variant(first, second):
    """Internal 的 particle(s) may be dropped by OCR in an otherwise identical case title."""
    short, long = sorted((normalized(first), normalized(second)), key=len)
    if len(short) < 6 or not 1 <= len(long) - len(short) <= 2:
        return False
    i = j = dropped = 0
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
        elif long[j] == "的" and 0 < j < len(long) - 1:
            dropped += 1
            j += 1
        else:
            return False
    while j < len(long) - 1 and long[j] == "的":
        dropped += 1
        j += 1
    return i == len(short) and j == len(long) and dropped == len(long) - len(short)


def case_name_matches(first, second):
    """Match normalized case names, allowing dropped internal 的 particle(s) from OCR."""
    return name_matches(first, second) or title_particle_variant(first, second)


def reread_case_lines(image, lines, scale, request, label):
    boxes = [line["bbox_px"] for line in lines]
    pad = 3 * scale
    crop = image.crop((max(0, round(min(x for x, _, _, _ in boxes)) - pad),
                       max(0, round(min(y for _, y, _, _ in boxes)) - pad),
                       min(image.width, round(max(x + w for x, _, w, _ in boxes)) + pad),
                       min(image.height, round(max(y + h for _, y, _, h in boxes)) + pad)))
    return " ".join(row["text"] for row in observations(recognize_pixels(crop, request, label)))


def checked_breadcrumb_name(text, expected):
    header = CASE_HEADER.search(unicodedata.normalize("NFKC", text))
    if header is None:
        return ""
    if header[1].upper() != expected:
        raise IdentityConflict("案例题头与局部重读的案例编号不一致。")
    return header[2].strip()


def box_center(box):
    x, y, right, bottom = box
    return (x + right) / 2, (y + bottom) / 2


def observations(ocr):
    return [line for line in ocr["lines"] if line["confidence"] >= .3]


def center_of_line(line):
    x, y, w, h = line["bbox_px"]
    return x + w / 2, y + h / 2


def in_box(line, box):
    x, y = center_of_line(line)
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def visual_cards(image, content_top, scale, content_bottom=None):
    bottom = image.height if content_bottom is None else min(image.height, content_bottom)
    if bottom <= content_top:
        return []
    gray = np.asarray(image.convert("L"))
    contours, _ = cv2.findContours((gray[content_top:bottom] < 248).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cards = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (w >= image.width * .23 and x < image.width / 2 < x + w and h >= 36 * scale
                and cv2.contourArea(contour) >= .78 * w * h and y + h < bottom - content_top - 2 * scale):
            cards.append((x, y + content_top, x + w, y + content_top + h))
    return sorted(cards, key=lambda box: box[1])


def aligned_with_card(box, anchor, scale):
    return abs(box[0] - anchor[0]) <= 12 * scale and abs(box[2] - anchor[2]) <= 12 * scale


def contiguous_stack(boxes, scale):
    return all(3 * scale <= current[1] - previous[3] <= 24 * scale for previous, current in zip(boxes, boxes[1:]))


@dataclass(frozen=True)
class Detection:
    kind: str
    reason: str | None = None
    current: int | None = None
    total: int | None = None
    number: str | None = None
    name: str | None = None
    card_title: str | None = None
    card_box: tuple | None = None
    stem_box: tuple | None = None
    stem_lines: tuple = ()
    option_boxes: tuple = ()
    options_fully_visible: bool = True
    ocr: dict | None = None
    card_proof: dict | None = None
    reference: dict | None = None

    @property
    def case_key(self):
        return f"case-{self.number}" if self.number else None


def detect_reference(image, ocr, content_top, scale):
    # Read only the area between the fixed tabs and the reference header.
    # Case names and fractions printed inside the PDF or options are excluded.
    rows = [line for line in observations(ocr)
            if content_top <= center_of_line_y(line) <= content_top + 112 * scale]
    labels = [line for line in rows if re.search(r"[參参]考[資资]料\s*$", line["text"])]
    if len(labels) != 1 or not (panel := reference_panel(image, labels[0], scale)):
        return Detection("unknown", "reference_controls_unconfirmed", ocr=ocr)
    left, top, right, _ = panel.box
    heading = [line for line in rows if center_of_line_y(line) < top
               and left - 5 * scale <= center_of_line(line)[0] <= right + 5 * scale]
    headers = [(line, match) for line in heading if (match := CASE_HEADER.search(
        unicodedata.normalize("NFKC", line["text"])))]
    numbers = {(int(a), int(b)) for line in heading if center_of_line(line)[0] > (left + right) / 2
               for a, b in QUESTION_NUMBER.findall(line["text"]) if 1 <= int(a) <= int(b)}
    if len(headers) != 1 or len(numbers) != 1:
        return Detection("unknown", "reference_question_identity_unconfirmed", ocr=ocr)
    header, match = headers[0]
    number, name = match[1].upper(), match[2].strip()
    if not name:
        return Detection("unknown", "reference_case_name_missing", ocr=ocr)
    # Fixed crop around the case breadcrumb. The shared panel and icons alone
    # are identical across cases and cannot establish a cache hit.
    _, y, _, h = header["bbox_px"]
    cy = round((y + h / 2) / scale) * scale
    proof = {"source": PDF_SOURCE, "number": number,
             "ink": ink_fingerprint(image, (left, cy - 9 * scale, right, cy + 9 * scale)),
             "entry_ink": ink_fingerprint(image, panel.pdf)}
    cached = ocr.get("case_card") or {}
    if all(cached.get(key) == value for key, value in proof.items()):
        name = cached["name"]
    proof.update(name=name, title=name)
    current, total = numbers.pop()
    return Detection("type2", current=current, total=total,
                     number=number, name=name, card_title=name, card_box=panel.box, ocr=ocr,
                     card_proof=proof, reference=asdict(panel))


def reference_question(image, ocr, top, scale, bottom, option_spans, stem_bottom):
    detected = detect_reference(image, ocr, top, scale)
    if detected.kind != "type2":
        return detected
    if detected.reference["expanded"]:
        return Detection("unknown", "reference_panel_expanded", ocr=ocr)
    card = detected.card_box
    options = tuple(box for box in visual_cards(image, card[3], scale, bottom)
                    if aligned_with_card(box, card, scale)
                    and any(abs(box[1] - y) <= 4 * scale and abs(box[3] - end) <= 4 * scale
                            for y, end in option_spans))
    stem = (card[0], card[3], card[2], stem_bottom)
    lines = tuple(line["text"] for line in sorted(observations(ocr), key=center_of_line_y) if in_box(line, stem))
    if not lines:
        return Detection("unknown", "question_stem_missing", ocr=ocr)
    return replace(detected, stem_box=stem, stem_lines=lines[:2],
                   option_boxes=options, options_fully_visible=len(options) in (4, 5))


def detect_case(image, ocr, content_top, scale, content_bottom=None, *, reread_title=None, reread_breadcrumb=None,
                option_spans=None, stem_bottom=None):
    cards = visual_cards(image, content_top, scale, content_bottom)
    lines = observations(ocr)
    body_bottom = image.height if content_bottom is None else min(image.height, content_bottom)
    body = [line for line in lines if content_top <= center_of_line(line)[1] < body_bottom]
    links = [line for line in body if PDF_LINK.search(line["text"])]
    link_boxes = {box for box in cards if any(in_box(line, box) for line in links)}
    markers = [line for line in body if CASE_MARK.search(line["text"])]
    headers = [(line, m) for line in markers if (m := CASE_HEADER.search(unicodedata.normalize("NFKC", line["text"])))]
    header = headers[0] if len(headers) == 1 else None
    saved = ocr.get("case_card")
    if saved and saved.get("source") == PDF_SOURCE:
        saved = None
    if not link_boxes and saved and header and saved["number"] == header[1].group(1).upper():
        link_boxes = {box for box in cards if ink_fingerprint(image, box) == saved["ink"]}
    if len(link_boxes) > 1:
        return Detection("unknown", "multiple_pdf_entries", ocr=ocr)
    if not cards or ((markers or links) and (len(link_boxes) != 1 or len(headers) != 1)):
        return Detection("unknown", "insufficient_case_evidence", ocr=ocr)
    pdf_box = next(iter(link_boxes), None)
    if option_spans is not None and pdf_box is None:
        return Detection("unknown", "type2_case_card_unconfirmed", ocr=ocr)
    options = tuple(
        box for box in cards
        if box != pdf_box
        and (pdf_box is None or (box[1] >= pdf_box[3] and aligned_with_card(box, pdf_box, scale)))
        and (any(in_box(line, box) for line in body) if option_spans is None else
             any(abs(box[1] - top) <= 4 * scale and abs(box[3] - end) <= 4 * scale
                 for top, end in option_spans))
    )
    if pdf_box is None:
        if len(options) not in (4, 5):
            return Detection("unknown", "question_options_not_fully_visible", ocr=ocr)
    else:
        fully_visible = len(options) in (4, 5)
        if (option_spans is None and not fully_visible
                and not (1 <= len(options) <= 3 and contiguous_stack(options, scale))):
            return Detection("unknown", "question_options_not_fully_visible", ocr=ocr)
    # Use the header's counter lane above the first interactive card.
    first = pdf_box or options[0]
    numbers = {(int(a), int(b)) for line in body
               if box_center(first)[0] < center_of_line(line)[0] <= first[2] + 20 * scale
               and center_of_line(line)[1] < first[1]
               for a, b in QUESTION_NUMBER.findall(line["text"]) if 1 <= int(a) <= int(b)}
    if len(numbers) != 1:
        return Detection("unknown", "question_counter_ambiguous", ocr=ocr)
    current, total = numbers.pop()
    if pdf_box is None:
        return Detection("type1", current=current, total=total, option_boxes=options, ocr=ocr)
    header_row, match = header
    number, name = match[1].upper(), match[2].strip()
    # A title can occupy multiple Vision observations or wrap inside its card.
    title_lines = [line for line in body if in_box(line, pdf_box) and not PDF_LINK.search(line["text"])
                   and center_of_line(line)[0] >= pdf_box[0] + .08 * (pdf_box[2] - pdf_box[0])
                   and any(ch.isalnum() for ch in line["text"])]
    title = " ".join(line["text"].strip() for line in sorted(title_lines, key=center_of_line_y))
    fingerprint = ink_fingerprint(image, pdf_box)
    alias = False
    if saved and saved["number"] == number and saved["ink"] == fingerprint:
        prior_name, prior_title = saved["name"], saved["title"]
        alias = saved.get("title_alias_verified", False) and title_particle_variant(prior_name, prior_title)
        if (reread_breadcrumb is not None and not case_name_matches(prior_name, name)
                and not (alias and case_name_matches(prior_title, name))):
            local_name = checked_breadcrumb_name(reread_breadcrumb(image, [header_row]), number)
            if (not case_name_matches(prior_name, local_name)
                    and not (alias and case_name_matches(prior_title, local_name))):
                return Detection("unknown", "header_card_name_unconfirmed", ocr=ocr)
        name, title = prior_name, prior_title
    elif not name_matches(name, title) and reread_title is not None and title_lines:
        rows = reread_title(image, title_lines)
        if name_matches(name, rows):
            title = rows
        elif rows and reread_breadcrumb is not None:
            local_name = checked_breadcrumb_name(reread_breadcrumb(image, [header_row]), number)
            if name_matches(local_name, rows):
                name, title = local_name, rows
            elif (normalized(local_name) == normalized(name) and normalized(rows) == normalized(title)
                  and title_particle_variant(local_name, rows)):
                name, title, alias = local_name, rows, True
    if not alias and not name_matches(name, title):
        return Detection("unknown", "header_card_name_unconfirmed", ocr=ocr)
    stem_box = (pdf_box[0], pdf_box[3], pdf_box[2], stem_bottom if stem_bottom is not None else options[0][1])
    stem_lines = [line["text"] for line in sorted(body, key=center_of_line_y) if in_box(line, stem_box)]
    if not stem_lines:
        return Detection("unknown", "question_stem_missing", ocr=ocr)
    card_proof = {"number": number, "ink": fingerprint, "name": name, "title": title}
    if alias:
        card_proof["title_alias_verified"] = True
    return Detection("type2", current=current, total=total, number=number, name=name, card_title=title,
                     card_box=pdf_box, stem_box=stem_box, stem_lines=tuple(stem_lines[:2]), option_boxes=options,
                     options_fully_visible=len(options) in (4, 5), ocr=ocr,
                     card_proof=card_proof)


def center_of_line_y(line):
    return center_of_line(line)[1]


def ink_fingerprint(image, box):
    crop = image.crop(box).convert("L")
    return page_digest(crop.point(lambda gray: 255 if gray > 170 else 0))


def option_text_box(box, scale):
    x, y, right, bottom = box
    width = right - x
    return (x + round(width * .08), y + round(4 * scale), right - round(width * .13), bottom - round(4 * scale))


def normalized_ink_mask(crop):
    arr = np.asarray(crop.convert("L"), dtype=np.float32)
    bg = float(np.percentile(arr, 90))
    if bg < 1:
        bg = 255.0
    return arr <= bg * (170.0 / 255.0)


def option_ink_matches(before_image, before_box, after_image, after_box, scale):
    """Compare option glyphs independently of light mouse-hover background tint."""
    left = normalized_ink_mask(before_image.crop(option_text_box(before_box, scale)))
    right = normalized_ink_mask(after_image.crop(option_text_box(after_box, scale)))
    if left.shape != right.shape:
        return False
    diff = int(np.count_nonzero(left != right))
    limit = max(8, round(0.01 * max(int(left.sum()), int(right.sum()))))
    return diff <= limit


def snapshot(image, detection, window, scale):
    option_state = []
    for letter, box in zip("ABCDE", detection.option_boxes):
        rgb = np.asarray(image.crop(box).convert("RGB")).astype(np.int16)
        red, green, blue = np.moveaxis(rgb, -1, 0)
        green_count = int(np.count_nonzero((green - red > 45) & (green - blue > 9)))
        red_count = int(np.count_nonzero((red - green > 45) & (red - blue > 25)))
        text_box = option_text_box(box, scale)
        chosen = any(re.search(r"你(?:的)?[選选][擇择]", line["text"]) and in_box(line, box)
                     for line in observations(detection.ocr))
        option_state.append({"option": letter, "selected_label": chosen or red_count >= 14 * scale**2,
                             "red": red_count >= 14 * scale**2, "green": green_count >= 14 * scale**2,
                             "text_fingerprint": ink_fingerprint(image, text_box)})
    answered = any(option["selected_label"] or option["green"] for option in option_state)
    if detection.reference:
        answered = reference_answer_state(image, scale)
    return {"question": asdict(detection), "stem_fingerprint": ink_fingerprint(image, detection.stem_box),
            "answered": answered, "options": option_state, "window": asdict(window), "pixel_scale": scale}


def reference_answer_state(image, scale):
    x = image.width // 2
    y = image.height - round(49 * scale)
    bar = np.asarray(image.crop((x + round(88 * scale), y + round(8 * scale),
                                x + round(137 * scale), y + round(27 * scale))).convert("L"))
    if np.mean((bar >= 25) & (bar <= 85)) > .9:
        return True
    if np.mean((bar >= 205) & (bar <= 239)) > .9:
        return False
    raise NavigationError("參考資料题面的作答状态未核验。")


def options_match(before, after, *, before_image=None, after_image=None, after_option_boxes=None):
    if before["options"] == after["options"]:
        return True
    if (before_image is None or after_image is None or after_option_boxes is None
            or len(before["options"]) != len(after["options"])):
        return False
    before_boxes = before["question"]["option_boxes"]
    scale = before["pixel_scale"]
    for left, right, b_box, a_box in zip(before["options"], after["options"], before_boxes, after_option_boxes):
        if any(left[key] != right[key] for key in ("option", "selected_label", "red", "green")):
            return False
        if left["text_fingerprint"] != right["text_fingerprint"] and not option_ink_matches(
            before_image, b_box, after_image, a_box, scale
        ):
            return False
    return True


def compare_snapshots(before, after, *, before_image=None, after_image=None, after_option_boxes=None):
    left, right = before["question"], after["question"]
    failures = [key for key in ("current", "total", "number") if left[key] != right[key]]
    if not case_name_matches(left["name"], right["name"]):
        failures.append("case_name")
    if before["stem_fingerprint"] != after["stem_fingerprint"]:
        failures.append("stem_fingerprint")
    if before["answered"] != after["answered"] or not options_match(
        before, after, before_image=before_image, after_image=after_image, after_option_boxes=after_option_boxes
    ):
        failures.append("answer_or_option_state")
    return {"passed": not failures, "failures": failures,
            "stem_text_equal": normalized("".join(left["stem_lines"])) == normalized("".join(right["stem_lines"]))}


def verify_returned_question(image, ocr, view, before, original, window, content_top, content_bottom=None):
    """Confirm the original question independently of whether its PDF link is readable."""
    prior = before["question"]
    if paper_positions(view.gray, view.top, view.scale, viewport_bottom=content_bottom):
        return None, {"passed": False, "failures": ["pdf_viewer_still_open"]}
    if view.scale != before["pixel_scale"] or image.size != original.size:
        return None, {"passed": False, "failures": ["question_geometry_changed"]}
    cards = visual_cards(image, content_top, view.scale, content_bottom)
    body_bottom = image.height if content_bottom is None else min(image.height, content_bottom)
    body = [line for line in observations(ocr) if content_top <= center_of_line_y(line) < body_bottom]
    headers = [(line, match) for line in body
               if (match := CASE_HEADER.search(unicodedata.normalize("NFKC", line["text"])))]
    if len(headers) != 1:
        return None, {"passed": False, "failures": ["case_breadcrumb_unconfirmed"]}
    header, match = headers[0]
    card_proof = prior.get("card_proof")
    name = match[2].strip()
    reference = (detect_reference(image, {**ocr, "case_card": card_proof}, content_top, view.scale)
                 if prior.get("reference") else None)
    if reference is not None and (not reference.reference or reference.reference["expanded"]):
        return None, {"passed": False, "failures": ["reference_controls_unconfirmed"]}
    if reference is not None and reference.card_proof == card_proof:
        name = reference.name
    elif (card_proof and card_proof["number"] == match[1].upper()
          and any(ink_fingerprint(image, box) == card_proof["ink"] for box in cards)):
        name = card_proof["name"]
    if match[1].upper() != prior["number"] or not case_name_matches(name, prior["name"]):
        return None, {"passed": False, "failures": ["case_identity_changed"]}

    # Align only by the saved question's visible option group. This tolerates a
    # vertical content shift while requiring every original option to be visible.
    old_boxes = prior["option_boxes"]
    possible = []
    if not old_boxes and reference is not None and reference.card_proof == card_proof:
        possible = [(reference.card_box[1] - prior["card_box"][1], [])]
    elif not old_boxes and card_proof:
        possible = [(box[1] - prior["card_box"][1], []) for box in cards
                    if ink_fingerprint(image, box) == card_proof["ink"]]
    for anchor in cards:
        if not old_boxes:
            break
        dy = anchor[1] - old_boxes[0][1]
        expected = [(x, y + dy, right, bottom + dy) for x, y, right, bottom in old_boxes]
        if all(box in cards for box in expected):
            possible.append((dy, expected))
    checks = []
    for dy, option_boxes in possible:
        x, y, right, bottom = prior["stem_box"]
        stem_box = (x, y + dy, right, bottom + dy)
        old_header = next((line for line in observations(prior["ocr"]) if CASE_MARK.search(line["text"])), None)
        if old_header is None or y + dy < content_top or abs(center_of_line_y(header) - center_of_line_y(old_header) - dy) > 5 * view.scale:
            continue
        # Counter must be in the same header lane relative to its original position,
        # not a fraction in the body, an option, or the PDF viewer.
        previous_counter = next((line for line in observations(prior["ocr"])
                                 if center_of_line(line)[0] > (x + right) / 2
                                 and center_of_line_y(line) < prior["card_box"][1]
                                 and (str(prior["current"]), str(prior["total"]))
                                 in QUESTION_NUMBER.findall(line["text"])), None)
        if previous_counter is None:
            continue
        counter_x, counter_y = center_of_line(previous_counter)
        numbers = {(int(a), int(b)) for line in body
                   if abs(center_of_line(line)[0] - counter_x) <= 28 * view.scale
                   and abs(center_of_line_y(line) - counter_y - dy) <= 9 * view.scale
                   for a, b in QUESTION_NUMBER.findall(line["text"]) if 1 <= int(a) <= int(b)}
        if len(numbers) != 1:
            continue
        current, total = numbers.pop()
        stem_lines = tuple(line["text"] for line in sorted(body, key=center_of_line_y) if in_box(line, stem_box))
        detected = Detection("type2", current=current, total=total, number=match[1].upper(), name=name,
                             stem_box=stem_box, stem_lines=stem_lines[:2], option_boxes=tuple(option_boxes),
                             options_fully_visible=prior.get("options_fully_visible", len(option_boxes) in (4, 5)),
                             ocr=ocr, reference=prior.get("reference"))
        after = snapshot(image, detected, window, view.scale)
        comparison = compare_snapshots(before, after, before_image=original, after_image=image,
                                       after_option_boxes=option_boxes)
        comparison.update(vertical_offset_px=dy, pdf_viewer_closed=True)
        checks.append((after, comparison))
    passed = [check for check in checks if check[1]["passed"]]
    if len(passed) == 1:
        return passed[0]
    if len(checks) == 1:
        return checks[0]
    return None, {"passed": False, "failures": ["question_alignment_or_counter_unconfirmed"]}


def has_title_alias(detection):
    return bool((detection.card_proof or {}).get("title_alias_verified")
                and title_particle_variant(detection.name, detection.card_title))


def case_heading_matches(detection, text):
    return (case_name_matches(detection.name, text)
            or has_title_alias(detection) and case_name_matches(detection.card_title, text))


def viewer_close_button(image, ocr, view, detection):
    """Find a gray viewer header with the case name and a diagonal cross at its right."""
    if detection.reference:
        return reference_back(image, observations(ocr), view.scale)
    width, height = image.size
    scale = view.scale
    title_top = round(view.top - 40 * scale)
    band = (0, title_top, width, view.top)
    titles = [line["text"] for line in observations(ocr) if in_box(line, band)
              and center_of_line(line)[0] < width * .75]
    if not any(case_heading_matches(detection, title) for title in titles):
        return None
    gray = view.gray
    start_x = round(width * .82)
    contours, _ = cv2.findContours((gray[title_top:view.top, start_x:] < 132).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (7 * scale <= w <= 18 * scale and 7 * scale <= h <= 18 * scale and .8 <= w / h <= 1.2):
            continue
        x += start_x
        y += title_top
        glyph = gray[y:y + h, x:x + w] < 150
        points = np.linspace(0, 1, 9)[1:-1]
        rows, cols = np.rint(points * (h - 1)).astype(int), np.rint(points * (w - 1)).astype(int)
        if glyph[rows, cols].mean() >= .70 and glyph[rows, w - 1 - cols].mean() >= .70:
            found.append((x, y, x + w, y + h))
    return found[0] if len(found) == 1 else None


def verify_identity(detection, pdf_reading, viewer_reading=None):
    lines = observations(pdf_reading)
    heading = [line["text"] for line in lines if center_of_line_y(line) <= pdf_reading["size_px"][1] * .28]
    text = unicodedata.normalize("NFKC", "\n".join(heading)).upper()
    document_numbers = sorted(set(DOCUMENT_CONTROL.findall(text)))
    explicit_ids = sorted(set(EXPLICIT_CASE.findall(text)))
    document_ids = [token for number in document_numbers for token in DOCUMENT_CASE.findall(number)]
    expected = detection.number.upper()
    expected_numeric = re.fullmatch(r"C?([0-9]+)", expected)
    conflicts = [value for value in explicit_ids if value.upper() != expected]
    conflicts.extend(value for value in document_ids if expected_numeric is not None
                     and int(value) != int(expected_numeric[1]))
    alias = has_title_alias(detection)
    title_hits = [title for title in heading
                  if case_heading_matches(detection, title) and (alias or case_name_matches(detection.card_title, title))]
    explicit_match = bool(explicit_ids and not conflicts)
    coded_match = bool(document_ids and expected_numeric is not None and not conflicts)
    # A conflicting specific title cannot be overridden by a document code.
    other_case_titles = [title for title in heading if normalized(title).endswith(("個案", "个案"))
                         and len(normalized(title)) >= 6 and not case_heading_matches(detection, title)]
    viewer_title_matches = viewer_reading is not None and any(
        case_heading_matches(detection, line["text"]) for line in observations(viewer_reading)
    )
    passed = bool((alias or case_name_matches(detection.name, detection.card_title)) and not conflicts and not other_case_titles
                  and (title_hits or viewer_title_matches and (explicit_match or coded_match)))
    return {"status": "verified" if passed else "rejected", "case_key": detection.case_key, "number": detection.number,
            "name": detection.name, "card_title": detection.card_title, "pdf_title_matches": title_hits,
            "document_numbers": document_numbers, "pdf_case_numbers": explicit_ids, "coded_case_numbers": document_ids,
            "conflicts": conflicts, "other_case_titles": other_case_titles, "viewer_title_verified": viewer_title_matches,
            "pdf_reading": pdf_reading,
            "viewer_reading": viewer_reading, "verified_at_unix": time.time()}


def reread_pdf_title(paper, detection, pdf_reading, viewer_reading, identity, ocr_request, *, timing=None):
    """Re-OCR a single near-matching PDF heading line at 3x when viewer agrees and no conflict exists."""
    if (identity["status"] == "verified" or identity["conflicts"] or identity["other_case_titles"]
            or not identity["viewer_title_verified"]):
        return identity
    targets = {normalized(text) for text in (detection.name, detection.card_title) if normalized(text)}
    limit_y = pdf_reading["size_px"][1] * .28
    candidates = [
        line for line in observations(pdf_reading)
        if center_of_line_y(line) <= limit_y
        and len(normalized(line["text"])) >= 6
        and max(SequenceMatcher(None, normalized(line["text"]), target).ratio() for target in targets) >= .80
    ]
    if not candidates:
        return identity
    attempts = []
    for line in candidates[:2]:
        x, y, width, height = line["bbox_px"]
        pad = 8
        box = (max(0, round(x - pad)), max(0, round(y - pad)),
               min(paper.width, round(x + width + pad)), min(paper.height, round(y + height + pad)))
        crop = paper.crop(box)
        if crop.width < 10 or crop.height < 6:
            continue
        for mode, source in (("color", crop), ("grayscale", crop.convert("L").convert("RGB"))):
            scaled = source.resize((source.width * 3, source.height * 3), Image.Resampling.LANCZOS)
            reread = (recognize_pixels(scaled, ocr_request) if timing is None
                      else timing.call("ocr.pdf_title_reread", recognize_pixels, scaled, ocr_request))
            texts = [row["text"] for row in observations(reread)]
            attempts.append({"source_text": line["text"], "crop_box_px": list(box),
                             "mode": mode, "scale": 3, "texts": texts})
            extra = [{**row, "bbox_px": list(line["bbox_px"])} for row in observations(reread)]
            merged = {**pdf_reading, "lines": [*pdf_reading["lines"], *extra]}
            rechecked = verify_identity(detection, merged, viewer_reading)
            if rechecked["status"] == "verified":
                rechecked["pdf_reading"] = pdf_reading
                rechecked["pdf_title_reread"] = attempts
                return rechecked
    return {**identity, "pdf_title_reread": attempts}


def reference_background(ocr):
    rows = sorted(observations(ocr), key=center_of_line_y)
    starts = [i for i, row in enumerate(rows) if normalized(row["text"]) in ("個案背景", "个案背景")]
    if len(starts) != 1:
        return ""
    chunks = []
    for row in rows[starts[0] + 1:]:
        if re.match(r"^文件[一二三四五六七八九十0-9]+", normalized(row["text"])):
            break
        chunks.append(normalized(row["text"]))
    return "".join(chunks)[:650]


def verify_reference_identity(detected, inline_ocr, pdf_ocr, viewer_ocr):
    identity = verify_identity(detected, pdf_ocr, viewer_ocr)
    inline, pdf = (reference_background(raw) for raw in (inline_ocr, pdf_ocr))
    match = SequenceMatcher(None, inline, pdf, autojunk=False)
    # The generic viewer and document headings carry no case identity.
    # Require a substantial exact passage and corroboration across the background.
    code = [code for code in identity["document_numbers"] if re.fullmatch(r"EAQE\d{8,}", code)]
    passed = (not identity["conflicts"] and not identity["other_case_titles"] and len(code) == 1
              and min(len(inline), len(pdf)) >= 100 and match.ratio() >= .80
              and match.find_longest_match().size >= 24)
    identity.update(status="verified" if passed else "rejected", source=PDF_SOURCE,
                    inline_background=inline, pdf_background=pdf, background_agreement=match.ratio(),
                    reference_control=code[0] if len(code) == 1 else None)
    return identity


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def page_hashes(directory):
    hashes = {}
    for name in FILES:
        with (directory / name).open("rb") as stream:
            hashes[name] = file_digest(stream, "sha256").hexdigest()
    return hashes


def compatible_identity(identity, detected):
    return (isinstance(identity, dict) and identity.get("status") == "verified"
            and identity.get("case_key") == detected.case_key and identity.get("number") == detected.number
            and case_name_matches(identity.get("name", ""), detected.name)
            and case_name_matches(identity.get("card_title", ""), detected.card_title)
            and bool(identity.get("pdf_title_matches") or identity.get("pdf_case_numbers")
                     or identity.get("coded_case_numbers") or (identity.get("source") == PDF_SOURCE
                         and identity.get("reference_control") and identity.get("background_agreement", 0) >= .80))
            and not identity.get("conflicts"))


class VerifiedCache(CaseCapture):
    """Keep cache identity and file-level integrity separate from page completeness."""

    def __init__(self, directory, detected):
        self.previous = load_json(directory / "manifest.json") if (directory / "manifest.json").exists() else {}
        self.detected = detected
        self.identity = self.previous.get("identity")
        self.return_validation = self.previous.get("return_validation", {"status": "pending"})
        self.writable = False
        self.invalid = {}
        self.hashes = {}
        self.cache_problems = []
        if self.identity is not None and not compatible_identity(self.identity, detected):
            raise IdentityConflict("缓存的案例身份冲突。已有案例目录保持原样。")
        stored_key = self.previous.get("case_key")
        if stored_key is not None and stored_key != detected.case_key:
            raise IdentityConflict("缓存案例键冲突。已有案例目录保持原样。")
        saved_name = self.previous.get("case_label", detected.name)
        if not case_name_matches(saved_name, detected.name):
            raise IdentityConflict("缓存的案例名称冲突。已有案例目录保持原样。")
        super().__init__(directory, saved_name, None)

    def recover(self):
        entries = self.previous.get("pages", [])
        by_page = {}
        for entry in entries:
            number = entry["page"]
            if number in by_page or entry.get("path") != f"pages/page-{number:03d}":
                self.cache_problems.append("duplicate_or_invalid_page_entry")
                raise NavigationError("缓存页码或目录记录冲突。已有案例目录保持原样。")
            by_page[number] = entry
        digests = set()
        for path in sorted(self.pages_root.glob("page-*")):
            try:
                if path.is_symlink() or not all((path / name).is_file() and not (path / name).is_symlink() for name in FILES):
                    raise ValueError("正式页面文件缺失")
                meta = self.recover_page(path)
                number = meta["page"]
                expected_hash = by_page.get(number, {}).get("files_sha256")
                actual_hash = page_hashes(path)
                if self.identity is None or actual_hash != expected_hash:
                    raise ValueError("历史页缺少可信身份，或文件哈希不符")
                if meta["page_sha256"] in digests:
                    raise NavigationError("检测到重复页面。已有案例目录保持原样。")
                self.confirm_total(meta["total"])
                self.pages[number], self.hashes[number] = meta, actual_hash
                digests.add(meta["page_sha256"])
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.invalid[path.name] = str(error)

    def is_case_complete(self):
        total = self.expected_pages
        if (not self.complete or self.invalid or self.cache_problems
                or not compatible_identity(self.identity, self.detected)
                or self.previous.get("status") != "captured"
                or self.previous.get("actual_pages") != total
                or self.previous.get("missing_pages") != []
                or self.previous.get("integrity_anomalies") != []):
            return False
        return [entry["page"] for entry in self.previous["pages"]] == list(range(1, total + 1))

    def authorize(self, identity, quarantine_dir):
        if identity.get("conflicts"):
            raise IdentityConflict("题头与 PDF 首页存在明确的案例编号冲突。缓存保持原样。")
        if not compatible_identity(identity, self.detected):
            raise NavigationError("题头、卡片和 PDF 首页的身份未通过核验。")
        if self.identity is not None and (
            self.identity["document_numbers"] != identity["document_numbers"]
            or self.identity.get("pdf_case_numbers") != identity["pdf_case_numbers"]
        ):
            raise IdentityConflict("本次 PDF 与已验证缓存的文档编号冲突。缓存保持原样。")
        self.identity = identity
        self.return_validation = {"status": "pending"}
        for name, reason in self.invalid.items():
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            (self.pages_root / name).rename(quarantine_dir / name)
            LOG.warning("保留待修复页面 %s，原因 %s", name, reason)
        self.invalid.clear()
        self.writable = True
        self.update_manifest()

    def accept(self, source, window, page, *, audit=None):
        if not self.writable:
            raise NavigationError("尚未核验 PDF 身份。")
        if page.number not in self.pages and any(
            page.digest == saved["page_sha256"] for saved in self.pages.values()
        ):
            raise NavigationError("发现不同页码具有相同页面内容。")
        if self.identity.get("source") == PDF_SOURCE:
            expected = normalized(self.identity["reference_control"])
            if not any(expected in normalized(line["text"]) for line in observations(page.footer["reading"])):
                raise IdentityConflict("參考資料 PDF 的頁腳與首頁文件編號不一致。")
        super().accept(source, window, page, audit=audit)

    def update_manifest(self):
        if self.writable:
            data = self.manifest_data()
            for entry in data["pages"]:
                number = entry["page"]
                if number not in self.hashes:
                    self.hashes[number] = page_hashes(self.directory / entry["path"])
                entry["files_sha256"] = self.hashes[number]
            data.update(case_key=self.detected.case_key, actual_pages=len(self.pages), identity=self.identity,
                        integrity_anomalies=[], return_validation=self.return_validation)
            data["pending_checks"] = ([] if self.return_validation["status"] == "verified"
                                      else ["return_to_question_page"])
            reviewed = self.previous.get("reference_coverage")
            if (reviewed and self.identity.get("source") == PDF_SOURCE
                    and reviewed.get("print_control") == self.identity.get("reference_control")
                    and reviewed.get("page_sha256") == [entry["files_sha256"]["page.png"] for entry in data["pages"]]):
                data["reference_coverage"] = reviewed
            atomic_json(self.manifest, data)


def ocr_region(path, box, request):
    with Image.open(path) as image:
        reading = recognize_pixels(image.crop(box), request)
        reading["size_px"] = list(image.size)
    for line in reading["lines"]:
        x, y, width, height = line["bbox_px"]
        line["bbox_px"] = [x + box[0], y + box[1], width, height]
    return reading


def measure(timing, label, operation, *args):
    return operation(*args) if timing is None else timing.call(label, operation, *args)


def detect_current(reader, view, request, content_top, footer_height=0, *, timing=None, case_card=None,
                   reference_layout=False):
    with Image.open(reader.source) as image:
        content_bottom = image.height - round(footer_height * view.scale) if footer_height else None
        raw = measure(timing, "ocr.question", recognize_image, reader.source, request)
        geometry = {}
        if case_card is not None or reference_layout:
            from .ocr_layout import ImageView, load_screenshots, load_templates, option_cards

            raw = {**raw, "case_card": case_card}
            scale = round(view.scale)
            screenshot, = load_screenshots([reader.source], scale, {
                "header_height": content_top, "footer_height": footer_height,
            })
            question = ImageView(screenshot.image, scale, load_templates())
            if reference_layout:
                panel = detect_reference(screenshot.image, {
                    **raw, "lines": [{**line, "bbox_px": [x - screenshot.crop[0], y - screenshot.crop[1], w, h]}
                                     for line in raw["lines"] for x, y, w, h in [line["bbox_px"]]]},
                    0, scale)
                if panel.kind != "type2" or panel.reference["expanded"]:
                    return Detection("unknown", panel.reason or "reference_panel_expanded", ocr=raw), None
                question.left = round(panel.card_box[0] / scale) - 12
                question.right = round(panel.card_box[2] / scale) + 12
            spans = option_cards(question, 0)
            y = screenshot.crop[1]
            geometry = {"option_spans": [(y + top * scale, y + end * scale)
                                         for top, end in spans if end < question.bottom - 2],
                        "stem_bottom": y + spans[0][0] * scale if spans else screenshot.crop[3]}
        if reference_layout:
            detection = reference_question(image, raw, round(content_top * view.scale), view.scale,
                                           content_bottom, **geometry)
        else:
            if case_card is not None:
                geometry["reread_title"] = lambda image, lines: reread_case_lines(
                    image, lines, view.scale, request, "案例卡片标题复核")
                geometry["reread_breadcrumb"] = lambda image, lines: reread_case_lines(
                    image, lines, view.scale, request, "案例题头复核")
            detection = detect_case(image, raw, round(content_top * view.scale), view.scale, content_bottom, **geometry)
        if detection.kind == "type2":
            lines = [line for line in observations(detection.ocr)
                     if CASE_MARK.search(line["text"]) and center_of_line_y(line) < detection.card_box[1]]
            if len(lines) != 1:
                raise NavigationError("案例编号无法独立复核。")
            x, y, width, height = lines[0]["bbox_px"]
            pad = round(6 * view.scale)
            box = (max(0, int(x) - pad), max(0, int(y) - pad), min(image.width, round(x + width) + 2 * pad),
                   min(image.height, round(y + height) + pad))
            check = measure(timing, "ocr.case_breadcrumb", recognize_pixels,
                            image.crop(box), request, "case-breadcrumb")
            ids = {match[1].upper() for line in observations(check)
                   if (match := CASE_HEADER.search(unicodedata.normalize("NFKC", line["text"])))}
            detection.ocr["breadcrumb_recheck"] = {"bbox_window_px": box, "ocr": check}
            if ids != {detection.number}:
                raise NavigationError("案例编号的原图与局部 OCR 读数不一致。")
        state = snapshot(image, detection, reader.window, view.scale) if detection.kind == "type2" else None
    return detection, state


def click_box(reader, view, box):
    if find_window(reader.app) != reader.window:
        raise NavigationError("点击前窗口位置或尺寸发生变化。")
    x, y = box_center(box)
    reader.guard.click(x / view.scale, y / view.scale)


def viewer_papers(reader, view):
    if getattr(reader, "fast_case_scroll", False) is True:
        return paper_positions(view.gray, view.top, view.scale, viewport_bottom=view.bottom)
    return paper_positions(view.gray, view.top, view.scale)


def viewer_title_area(image, view, detection):
    if detection.reference:
        return (0, round(50 * view.scale), image.width, round(78 * view.scale))
    return (0, round(view.top - 40 * view.scale), round(image.width * .65), view.top)


def wait_for_viewer(reader, request, initial, detection, *, timing=None):
    deadline = time.monotonic() + 7
    saw_viewer = False
    while time.monotonic() < deadline:
        view = reader.stable(initial)
        has_paper = bool(viewer_papers(reader, view))
        with Image.open(reader.source) as image:
            # OCR only the title half of the viewer strip. The close cross is checked in pixels.
            title_area = viewer_title_area(image, view, detection)
            reading = measure(timing, "ocr.pdf_viewer_title", ocr_region, reader.source, title_area, request)
            button = viewer_close_button(image, reading, view, detection)
        if button is not None:
            saw_viewer = True
            if has_paper:
                return view, reading, button
    if saw_viewer:
        raise NavigationError("已进入 PDF 阅读器，但未检测到页面左右灰边（可能处于放大/缩放状态），请恢复默认缩放后重试。")
    raise NavigationError("无法确认进入了该案例的 PDF 阅读器。")


def press_close(reader, view, box):
    """Allow the pointer to reach the identified control before pressing and releasing."""
    reader.guard.require_foreground()
    if find_window(reader.app) != reader.window:
        raise NavigationError("关闭前窗口位置或尺寸发生变化。")
    x, y = box_center(box)
    x = round(reader.window.left + x / view.scale)
    y = round(reader.window.top + y / view.scale)
    pyautogui.moveTo(x, y, _pause=False)
    deadline = time.monotonic() + .5
    while max(abs(a - b) for a, b in zip(pyautogui.position(), (x, y))) > 2:
        if time.monotonic() >= deadline:
            raise NavigationError("鼠标未到达已核验的关闭按钮。")
        time.sleep(.02)
    reader.guard.require_foreground()
    pyautogui.failSafeCheck()
    try:
        pyautogui.mouseDown(x, y, button="left", _pause=False)
        time.sleep(.08)  # Duration of the input event, separate from waiting for a UI response.
    finally:
        current = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
        release = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, current, Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, release)


def close_and_verify(reader, request, before, evidence_dir, content_top, footer_height=0, *, timing=None):
    detection = Detection(**before["question"])
    attempts = []
    close_count = 0
    collapsed = False
    comparison = {"passed": False, "failures": ["return_not_observed"]}
    view = reader.stable()
    with Image.open(evidence_dir / "pre_open.png") as original:
        content_bottom = original.height - round(footer_height * view.scale) if footer_height else None
        for step in range(1, 5):
            with Image.open(reader.source) as image:
                has_paper = bool(viewer_papers(reader, view))
                toggle = None
                if has_paper:
                    title_area = viewer_title_area(image, view, detection)
                    reading = measure(timing, "ocr.close_viewer_title", ocr_region, reader.source, title_area, request)
                    close = viewer_close_button(image, reading, view, detection)
                    comparison = {"passed": False, "failures": [
                        "pdf_viewer_still_open" if close else "pdf_viewer_close_unconfirmed"
                    ]}
                    after = None
                else:
                    close = None
                    reading = measure(timing, "ocr.return_question", recognize_image, reader.source, request)
                    after, comparison = measure(
                        timing, "return_identity_verification", verify_returned_question,
                        image, reading, view, before, original, reader.window,
                        round(content_top * view.scale), content_bottom
                    )
                    if detection.reference and not comparison["passed"] and not collapsed:
                        panel = detect_reference(image, reading, round(content_top * view.scale), view.scale)
                        if (panel.reference and panel.reference["expanded"]
                                and (panel.current, panel.total, panel.number) ==
                                    (detection.current, detection.total, detection.number)
                                and case_name_matches(panel.name, detection.name)
                                and reference_answer_state(image, view.scale) == before["answered"]):
                            toggle = panel.reference["toggle"]
            copyfile(reader.source, evidence_dir / "post_close.png")
            atomic_json(evidence_dir / "post_close_snapshot.json", after or {"ocr": reading})
            event = {"observation": step, "visible_pdf": has_paper, "close_box": close,
                     "verification": comparison, "sent_close": False}
            attempts.append(event)
            terminal = comparison["passed"] or any(
                item in comparison["failures"] for item in ("case_identity_changed", "current", "total",
                                                            "answer_or_option_state", "question_geometry_changed")
            )
            if not terminal and close is not None and close_count < 2 and step < 4:
                copyfile(reader.source, evidence_dir / f"pdf_before_close_{close_count + 1}.png")
                press_close(reader, view, close)
                close_count += 1
                event["sent_close"] = True
            if not terminal and toggle is not None and step < 4:
                click_box(reader, view, toggle)
                collapsed = event["folded_reference"] = True
            atomic_json(evidence_dir / "return_validation.json",
                        {**comparison, "close_attempts": close_count, "observations": attempts})
            if comparison["passed"]:
                return {**comparison, "close_attempts": close_count, "observations": attempts}
            if terminal or (has_paper and close_count >= 2 and not event["sent_close"]):
                break
            if step < 4:
                view = reader.stable(view if event["sent_close"] or event.get("folded_reference") else None)
    raise NavigationError(f"返回原题核验失败 {comparison['failures']}。")


@contextmanager
def exclusive(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise NavigationError("已有 Case Reader 使用此目录。") from None
        yield


def reference_preview(reader, request, view, before, evidence, content_top):
    """Read case-specific background evidence and return to the original folded question."""
    prior = Detection(**before["question"])
    click_box(reader, view, prior.reference["toggle"])
    expanded = reader.stable(view)
    raw = recognize_image(reader.source, request)
    with Image.open(reader.source) as image:
        panel = detect_reference(image, raw, round(content_top * view.scale), view.scale)
        if (not panel.reference or not panel.reference["expanded"]
                or (panel.current, panel.total, panel.number) != (prior.current, prior.total, prior.number)
                or not case_name_matches(panel.name, prior.name)
                or reference_answer_state(image, view.scale) != before["answered"]):
            raise NavigationError("展开參考資料后无法核验原题和作答状态。")
    copyfile(reader.source, evidence / "reference_expanded.png")
    atomic_json(evidence / "reference_expanded_ocr.json", raw)
    click_box(reader, expanded, panel.reference["toggle"])
    folded = reader.stable(expanded)
    with Image.open(reader.source) as image, Image.open(evidence / "pre_open.png") as original:
        _, check = verify_returned_question(image, recognize_image(reader.source, request), folded,
                                            before, original, reader.window, round(content_top * view.scale),
                                            image.height - round(49 * view.scale))
    if not check["passed"] or len(reference_background(raw)) < 100:
        raise NavigationError("折叠參考資料后，原题或案例背景证据不足。")
    return raw, folded


def run_navigation(config, root, evidence_dir, viewer_top=VIEWER_TOP_POINTS, *, fast_case_scroll=False,
                   before_open=None, case_card=None, reference_layout=False):
    """Open the verified PDF entry and confirm the original question on return."""
    root.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True)
    started = time.monotonic()
    if reference_layout:
        viewer_top = REFERENCE_VIEWER_TOP
    timing = PdfTiming()
    result = {"status": "running", "pdf_open_count": 0, "new_pages": 0, "phases_seconds": {},
              "identity": "pending", "capture": "pending", "return_validation": "pending",
              "strategy": "effective_viewport" if fast_case_scroll else "original"}
    cache = before = conflict_path = None
    phase = "detect_case"
    tick = started

    def advance(next_phase):
        nonlocal phase, tick
        now = time.monotonic()
        result["phases_seconds"][phase] = round(now - tick, 3)
        phase, tick = next_phase, now

    with TemporaryDirectory(prefix="case-navigation-") as temporary:
        shot = Path(temporary) / "view.png"
        try:
            reader = LiveReader(config, viewer_top, shot)
            reader.fast_case_scroll = fast_case_scroll
            reader.timing = timing
            request = make_request()
            content_top = config["collection"]["trial"]["header_height"]
            footer_height = config["collection"]["trial"].get("footer_height", 0)
            view = reader.stable()
            options = {}
            if case_card is not None:
                options["case_card"] = case_card
            if reference_layout:
                options["reference_layout"] = True
            detection, before = detect_current(reader, view, request, content_top, footer_height, timing=timing,
                                               **options)
            copyfile(shot, evidence_dir / "pre_open.png")
            atomic_json(evidence_dir / "pre_open_snapshot.json", before or {"question": asdict(detection)})
            if detection.kind == "type1":
                result["status"] = "type1"
                return result
            if detection.kind != "type2":
                raise NavigationError(f"无法可靠判断当前题，原因 {detection.reason}。")
            advance("check_cache")
            directory = root / detection.case_key
            directory.mkdir(exist_ok=True)
            result.update(case_key=detection.case_key, case_directory=str(directory))
            conflict_path = root / "conflicts" / f"{detection.case_key}.json"
            with exclusive(directory / ".capture.lock"):
                if conflict_path.is_file():
                    raise NavigationError(f"此案例有待核对的身份冲突，记录为 {conflict_path}。")
                cache = VerifiedCache(directory, detection)
                if cache.is_case_complete() and cache.return_validation.get("status") == "verified":
                    stable = reader.stable()
                    _, unchanged = detect_current(reader, stable, request, content_top, footer_height, timing=timing,
                                                  **options)
                    check = compare_snapshots(before, unchanged) if unchanged else {"passed": False}
                    atomic_json(evidence_dir / "cache_hit_validation.json", check)
                    if not check["passed"]:
                        raise NavigationError("缓存核验期间题目页发生变化。")
                    result.update(status="cache_hit", identity="verified", capture="captured",
                                  return_validation="unchanged_no_ui_input")
                    return result
                result["repair_candidates"] = dict(cache.invalid)
                previous_pages = len(cache.pages)
                advance("open_pdf")
                inline = None
                if reference_layout:
                    inline, view = reference_preview(reader, request, view, before, evidence_dir, content_top)
                ready_view = reader.frame()
                # A cache scan must never leave us clicking stale coordinates.
                with Image.open(reader.source) as current_image:
                    with Image.open(evidence_dir / "pre_open.png") as prior_image:
                        boxes = (detection.card_box, detection.stem_box, *detection.option_boxes)
                        if reference_layout:
                            boxes += (detection.reference["pdf"], detection.reference["toggle"])
                        if (ready_view.scale != view.scale or current_image.size != prior_image.size or any(
                            ink_fingerprint(current_image, box) != ink_fingerprint(prior_image, box)
                            for box in boxes
                        )):
                            raise NavigationError("点击前资料卡片或题目画面发生变化。")
                if before_open is not None:
                    before_open(detection, before)
                click_box(reader, ready_view, detection.reference["pdf"] if reference_layout else detection.card_box)
                result["pdf_open_count"] += 1
                _, viewer_reading, _ = wait_for_viewer(reader, request, ready_view, detection, timing=timing)
                copyfile(shot, evidence_dir / "pdf_entered.png")
                advance("locate_first_and_verify_identity")

                def verify_first(window, first, ocr_request):
                    copyfile(window.filename, evidence_dir / "pdf_first.png")
                    paper = window.crop(first.box)
                    height = round(paper.height * (.52 if reference_layout else .31))
                    heading = paper.crop((0, 0, paper.width, height))
                    reading = timing.call("ocr.pdf_first_page_title", recognize_pixels,
                                          heading.resize((heading.width * 2, heading.height * 2),
                                                         Image.Resampling.LANCZOS), ocr_request)
                    reading["ocr_input_size_px"] = reading["size_px"]
                    reading["size_px"] = list(paper.size)
                    reading["ocr_scale"] = 2
                    for line in reading["lines"]:
                        line["bbox_px"] = [value / 2 for value in line["bbox_px"]]
                    if reference_layout:
                        identity = timing.call("pdf_identity_verification", verify_reference_identity,
                                               detection, inline, reading, viewer_reading)
                    else:
                        identity = timing.call("pdf_identity_verification", verify_identity, detection, reading,
                                               viewer_reading)
                        if identity["status"] != "verified":
                            identity = reread_pdf_title(paper, detection, reading, viewer_reading, identity,
                                                        ocr_request, timing=timing)
                    identity["question_header"] = {"number": detection.number, "name": detection.name,
                                                   "raw_ocr": detection.ocr}
                    atomic_json(evidence_dir / "identity.json", identity)
                    cache.authorize(identity, evidence_dir / "quarantined")
                    result["identity"] = "verified"
                    advance("capture_pdf")

                navigate(cache, config, viewer_top, paper_positions, first_check=verify_first,
                         fast_case_scroll=fast_case_scroll, timing=timing)
                result["capture"] = "captured"
                result["new_pages"] = len(cache.pages) - previous_pages
                advance("close_and_verify_question")
                comparison = close_and_verify(reader, request, before, evidence_dir, content_top, footer_height,
                                              timing=timing)
                result["pdf_close_attempts"] = comparison["close_attempts"]
                cache.return_validation = {"status": "verified", "question": detection.current,
                                           "checked_at_unix": time.time(), "evidence": str(evidence_dir)}
                cache.update_manifest()
                result.update(status="completed", return_validation="verified")
                return result
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, KeyboardInterrupt, pyautogui.FailSafeException) as error:
            result.update(status="paused", error=str(error) or type(error).__name__, failed_phase=phase)
            if isinstance(error, IdentityConflict) and conflict_path is not None:
                result["identity"] = "conflict"
                atomic_json(conflict_path, {"evidence": str(evidence_dir), "reason": str(error), "at_unix": time.time()})
            if phase == "locate_first_and_verify_identity" and (evidence_dir / "identity.json").exists():
                if result["identity"] != "conflict":
                    result["identity"] = "rejected"
            if phase == "close_and_verify_question":
                result["return_validation"] = "failed"
                if cache is not None:
                    cache.return_validation = {"status": "failed", "reason": str(error), "evidence": str(evidence_dir)}
                    cache.update_manifest()
            if shot.exists():
                copyfile(shot, evidence_dir / "failure_window.png")
            raise
        finally:
            advance("done")
            result["elapsed_seconds"] = round(time.monotonic() - started, 3)
            result["timing"] = timing.snapshot()
            atomic_json(evidence_dir / "run.json", result)


def recover_interrupted_return(config, cache_root, previous, evidence, *, viewer_top=VIEWER_TOP_POINTS,
                               fast_case_scroll=False):
    """Return from a journaled PDF open and keep verified pages for the next run."""
    before = load_json(previous / "pre_open_snapshot.json")
    detected = Detection(**before["question"])
    if detected.reference:
        viewer_top = REFERENCE_VIEWER_TOP
    directory = cache_root / detected.case_key
    if (cache_root / "conflicts" / f"{detected.case_key}.json").exists():
        raise IdentityConflict("此案例有待核对的 PDF 身份冲突。")
    evidence.mkdir(parents=True)
    copyfile(previous / "pre_open.png", evidence / "pre_open.png")
    atomic_json(evidence / "pre_open_snapshot.json", before)
    with exclusive(directory / ".capture.lock"):
        cache = VerifiedCache(directory, detected)
        with TemporaryDirectory(prefix="case-return-") as temp:
            reader = LiveReader(config, viewer_top, Path(temp) / "view.png")
            if detected.reference or fast_case_scroll:
                reader.fast_case_scroll = True
            settings = config["collection"]["trial"]
            close_and_verify(reader, make_request(), before, evidence, settings["header_height"],
                             settings.get("footer_height", 0))
        if cache.is_case_complete():
            cache.writable = True
            cache.return_validation = {"status": "verified", "question": detected.current,
                                       "checked_at_unix": time.time(), "evidence": str(evidence)}
            cache.update_manifest()


def resume_return(config, root, previous_evidence, evidence_dir, viewer_top):
    """Retest closing an already open PDF with its verified capture and original question snapshot."""
    prior = load_json(previous_evidence / "run.json")
    before = load_json(previous_evidence / "pre_open_snapshot.json")
    detection = Detection(**before["question"])
    directory = root / detection.case_key
    if (Path(prior["case_directory"]).resolve() != directory.resolve() or prior["capture"] != "captured"
            or prior["identity"] != "verified" or prior["failed_phase"] != "close_and_verify_question"):
        raise NavigationError("指定运行没有可用于返回专项复测的已验证案例。")
    conflict = root / "conflicts" / f"{detection.case_key}.json"
    evidence_dir.mkdir(parents=True)
    with exclusive(directory / ".capture.lock"):
        if conflict.exists() or not VerifiedCache(directory, detection).is_case_complete():
            raise NavigationError("历史页面或身份完整性核验未通过。")
        copyfile(previous_evidence / "pre_open.png", evidence_dir / "pre_open.png")
        atomic_json(evidence_dir / "pre_open_snapshot.json", before)
        started = time.monotonic()
        result = {"status": "paused", "identity": "verified", "capture": "captured", "return_validation": "failed",
                  "case_key": detection.case_key, "case_directory": str(directory), "pdf_open_count": 0,
                  "new_pages": 0, "source_evidence": str(previous_evidence)}
        try:
            with TemporaryDirectory(prefix="case-return-") as temp:
                reader = LiveReader(config, viewer_top, Path(temp) / "view.png")
                comparison = close_and_verify(reader, make_request(), before, evidence_dir,
                                              config["collection"]["trial"]["header_height"],
                                              config["collection"]["trial"].get("footer_height", 0))
            result.update(status="verified_return", return_validation="verified",
                          pdf_close_attempts=comparison["close_attempts"])
            return result
        finally:
            result["elapsed_seconds"] = round(time.monotonic() - started, 3)
            atomic_json(evidence_dir / "run.json", result)


def main():
    parser = argparse.ArgumentParser(description="验证并采集当前 Type 2 题的案例 PDF。")
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument("--cache", type=Path, help="持久缓存目录，供复用和断点恢复")
    cache_group.add_argument("--fresh-cache", action="store_true", help="在本次运行目录内创建独立空缓存")
    parser.add_argument("--evidence", type=Path, help="运行记录的父目录，每次自动生成带时间戳的子目录")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    parser.add_argument("--viewer-top", type=float, default=VIEWER_TOP_POINTS)
    parser.add_argument("--resume-return", type=Path, help="对已采集的失败现场仅复测退出和原题核验")
    parser.add_argument("--fast-case-scroll", action="store_true", help="使用有效阅读区和自适应滚动")
    args = parser.parse_args()
    if args.fast_case_scroll and args.resume_return:
        parser.error("--fast-case-scroll applies to PDF capture, not --resume-return")
    if args.fresh_cache and args.resume_return:
        parser.error("--resume-return requires the existing cache")
    default_root = PROJECT_DIR / "data" / "case-navigation"
    root = args.cache.resolve() if args.cache else default_root / "cache"
    runs = args.evidence.resolve() if args.evidence else (root if args.cache else default_root) / "runs"
    evidence = runs
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        log_dir = PROJECT_DIR / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with exclusive(log_dir / ".collect.lock"):
            runs.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            run = Path(mkdtemp(prefix=f"{stamp}-", dir=runs))
            evidence = run / "evidence"
            if args.fresh_cache:
                root = run / "cache"
            LOG.info("缓存目录 %s，现场记录 %s", root, evidence)
            if args.resume_return:
                result = resume_return(config, root, args.resume_return.resolve(), evidence, args.viewer_top)
            else:
                result = run_navigation(config, root, evidence, args.viewer_top, fast_case_scroll=args.fast_case_scroll)
        print(json.dumps({**result, "evidence_directory": str(evidence)}, ensure_ascii=False, indent=2))
    except (KeyboardInterrupt, pyautogui.FailSafeException):
        LOG.warning("已停止，现场记录在 %s", evidence)
        return 130
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as error:
        LOG.error("%s 现场记录在 %s", error, evidence)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
