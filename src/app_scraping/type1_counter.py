"""Read the Type 1 question counter independently from its verified total."""

from dataclasses import asdict, dataclass
import re

import cv2
import numpy as np
from PIL import Image, ImageOps

from .atomic_files import atomic_json
from .pipeline_state import Pause, digest, read_json, verify_bundle
from .practice_trial import COUNTER


DIGITS = re.compile(r"[1-9][0-9]*")


@dataclass(frozen=True)
class CounterParts:
    lane: Image.Image
    geometry: list
    current: list
    total: list

    def crop(self, glyphs):
        x = glyphs[0][0]
        end, _, width, _ = glyphs[-1]
        top = min(item[1] for item in glyphs)
        bottom = max(item[1] + item[3] for item in glyphs)
        ink = self.lane.crop((x, top, end + width, bottom))
        return ImageOps.expand(ink, border=6, fill=int(np.asarray(self.lane)[0, 0]))

    def current_with_separator(self):
        glyphs = self.current
        left = max(0, glyphs[0][0] - 3)
        right = self.total[0][0] - 3
        top = max(0, min(item[1] for item in glyphs) - 5)
        bottom = max(item[1] + item[3] for item in glyphs) + 5
        return ImageOps.expand(self.lane.crop((left, top, right, bottom)), border=8,
                               fill=int(np.asarray(self.lane)[0, 0]))

    def evidence(self, total):
        shape = np.asarray(self.lane)
        ink = shape < np.percentile(shape, 90) - 70
        glyphs = [{"box": [x, y, w, h], "ink": np.packbits(ink[y:y+h, x:x+w]).tobytes().hex()}
                  for x, y, w, h in self.total]
        payload = {"total": total, "geometry": self.geometry, "glyphs": glyphs}
        return {**payload, "sha256": digest(payload)}


def locate(frame, original=None):
    original = frame.original if original is None else original
    if original.size != frame.original.size:
        raise Pause("Type 1 counter layout changed")
    roi = (max(0, frame.right - 115), frame.top + 46, frame.right - 4, frame.top + 70)
    box = [round(value * scale) for value, scale in zip(roi, (frame.sx, frame.sy) * 2)]
    lane = original.crop(box).convert("L")
    gray = np.asarray(lane)
    ink = gray < np.percentile(gray, 90) - 70
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    glyphs = sorted([int(x), int(y), int(w), int(h)] for x, y, w, h, area in stats[1:]
                    if h >= round(4 * frame.sy) and area >= round(2 * frame.sx * frame.sy))
    if len(glyphs) < 4 or glyphs[0][2] < round(8 * frame.sx):
        raise Pause("Type 1 counter layout or info icon unconfirmed")
    glyphs = glyphs[1:]
    separators = []
    for index in range(1, len(glyphs) - 1):
        x, y, w, h = glyphs[index]
        left, right = glyphs[index - 1], glyphs[index + 1]
        if (w <= round(4.5 * frame.sx) and h >= round(8.5 * frame.sy)
                and h >= min(left[3], right[3]) + round(frame.sy)
                and min(x - left[0] - left[2], right[0] - x - w) >= round(2 * frame.sx)):
            strip = ink[y:y+h, x:x+w]
            upper = np.where(strip[:max(1, h // 3)])[1]
            lower = np.where(strip[-max(1, h // 3):])[1]
            if len(upper) and len(lower) and upper.mean() - lower.mean() >= 1:
                separators.append(index)
    if len(separators) != 1:
        raise Pause("Type 1 counter separator unconfirmed")
    split = separators[0]
    geometry = [*original.size, frame.top, frame.footer_top, frame.sx, frame.sy, *box]
    return CounterParts(lane, geometry, glyphs[:split], glyphs[split + 1:])


def same_total(one, two):
    if one is None or one["geometry"] != two["geometry"] or len(one["glyphs"]) != len(two["glyphs"]):
        return False
    if one["sha256"] == two["sha256"]:
        return True
    for before, after in zip(one["glyphs"], two["glyphs"]):
        a, b = before["box"], after["box"]
        if max(abs(x - y) for x, y in zip(a, b)) > 1:
            return False
        masks = []
        height, width = max(a[3], b[3]) + 1, max(a[2], b[2]) + 1
        for item in (before, after):
            _, _, w, h = item["box"]
            bits = np.frombuffer(bytes.fromhex(item["ink"]), dtype=np.uint8)
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[:h, :w] = np.unpackbits(bits, count=w*h).reshape(h, w)
            masks.append(mask)
        if np.count_nonzero(masks[0] != masks[1]) > max(1, round(.06 * np.count_nonzero(masks[0]))):
            return False
    return True


def single_line(reading, confidence=.8):
    values = [line["text"].strip() for line in reading["lines"]
              if line["confidence"] >= confidence and line["text"].strip()]
    return values[0] if len(values) == 1 else ""


def read_number(reading, glyphs, *, confidence=.8, separator=False):
    value = single_line(reading, confidence)
    if separator and value.endswith("/"):
        value = value[:-1].rstrip()
    return int(value) if DIGITS.fullmatch(value) and len(value) == len(glyphs) else None


def enlarge(image):
    return image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)


class CounterVerifier:
    def __init__(self, scope):
        self.scope = asdict(scope)
        self.reference = None
        self.path = None
        self.legacy_before = None

    def startup_reference(self, frame, previous):
        if previous is None:
            return None
        if self.path is not None and self.path.exists():
            saved = read_json(self.path)
            evidence = saved["counter"]
            signed = {key: evidence[key] for key in ("total", "geometry", "glyphs")}
            if (saved["scope"] != self.scope or evidence["total"] != previous.total
                    or evidence["sha256"] != digest(signed)):
                raise Pause("Type 1 saved counter identity disagrees with the run")
            return evidence
        if self.legacy_before is not None:
            verify_bundle(self.legacy_before, {"uid": previous.uid})
            ocr = read_json(self.legacy_before / "ocr.json")
            if ocr.get("source_region") == "practice_tabs" and ocr.get("counter") == [previous.number, previous.total]:
                with Image.open(self.legacy_before / "window.png") as archived:
                    try:
                        parts = locate(frame, archived)
                    except Pause:
                        return None
                if len(parts.total) == len(str(previous.total)):
                    return parts.evidence(previous.total)
        return None

    def verify(self, frame, read, *, expected=None, previous=None, start=None, force_full=False):
        parts = locate(frame)
        reference = self.reference if self.reference is not None else self.startup_reference(frame, previous)
        known_total = reference["total"] if reference is not None else None
        evidence = parts.evidence(known_total)
        matches_reference = same_total(reference, evidence)
        audit = {}

        def local(glyphs, name):
            image = parts.crop(glyphs)
            lens = "single_digit" if len(glyphs) == 1 else name
            audit[name] = read(enlarge(image), lens)
            value = read_number(audit[name], glyphs)
            unexpected_current = (name == "question_number" and expected is not None
                                  and value not in {number for number, _ in expected})
            if value is not None and (not unexpected_current or len(glyphs) == 1):
                return value
            if len(glyphs) == 1:
                initial = read_number(audit[name], glyphs, confidence=.5)
                audit[f"{name}_recheck"] = read(enlarge(ImageOps.expand(image, border=2, fill=255)), lens)
                confirmed = read_number(audit[f"{name}_recheck"], glyphs, confidence=.5)
                return confirmed if initial is not None and initial == confirmed else None
            if name == "question_number":
                audit["question_number_recheck"] = read(enlarge(parts.current_with_separator()), name)
                return read_number(audit["question_number_recheck"], glyphs, separator=True)
            return None

        if matches_reference and not force_full:
            number, total = local(parts.current, "question_number"), known_total
            method = "current_ocr_verified_total"
        else:
            audit["full_counter"] = read(parts.crop(parts.current + parts.total), "full_counter")
            line = single_line(audit["full_counter"])
            parsed = COUNTER.fullmatch(line)
            if (parsed and all(DIGITS.fullmatch(value) for value in parsed.groups())
                    and tuple(map(len, parsed.groups())) == (len(parts.current), len(parts.total))):
                number, total = map(int, parsed.groups())
                method = "full_counter_ocr"
                if matches_reference and total != known_total:
                    raise Pause("Type 1 complete counter disagrees with its verified total image")
            else:
                number = local(parts.current, "question_number")
                total = known_total if matches_reference else local(parts.total, "total_questions")
                method = "local_ocr_verified_total" if matches_reference else "separate_counter_ocr"
        if (number is None or total is None or not 1 <= number <= total
                or (expected is not None and (number, total) not in expected)
                or (start is not None and number != start)):
            raise Pause(f"Type 1 counter identity unconfirmed: observed {(number, total)}, "
                        f"expected {sorted(expected) if expected else start}")

        if not matches_reference:
            reference = parts.evidence(total)
        if self.path is not None and (not matches_reference or self.reference is None and not self.path.exists()):
            atomic_json(self.path, {"scope": self.scope, "counter": reference})
        self.reference = reference
        return (number, total), {"method": method, "total_sha256": reference["sha256"], **audit}
