"""Bounded re-reads of the Type 2 counter on the verified top viewport."""

from dataclasses import asdict
import logging
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps

from .atomic_files import atomic_json
from .pipeline_state import Pause, digest, read_json
from .type1_counter import same_total
from .vision_ocr import make_request, recognize_pixels


LOG = logging.getLogger(__name__)
FRACTION = re.compile(r"(?<![0-9/])([0-9]+)\s*/\s*([0-9]+)\s*$")
NUMERATOR = re.compile(r"(?<![0-9/])([0-9]+)\s*/\s*$")


class CounterUnavailable(Pause):
    """The current frame did not supply a corroborated counter."""


def counter_lane(frame):
    # The Type 2 counter is in the right-hand lane of the question heading.
    # Read the rendered fraction directly without assuming an icon or split glyphs.
    roi = (max(0, frame.right - 115), frame.top + 46, frame.right - 4, frame.top + 70)
    box = [round(value * scale) for value, scale in zip(roi, (frame.sx, frame.sy) * 2)]
    lane = frame.original.crop(box).convert("L")
    return lane, [*frame.original.size, frame.top, frame.footer_top, frame.sx, frame.sy, *box]


def total_evidence(lane, geometry, total):
    # A known denominator can still be compared with its rightmost digit
    # pixels. The numerator and separator are deliberately not segmented.
    gray = np.asarray(lane)
    ink = gray < np.percentile(gray, 90) - 70
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    sx, sy = geometry[4:6]
    components = sorted([int(x), int(y), int(w), int(h)] for x, y, w, h, area in stats[1:]
                        if h >= round(4 * sy) and area >= round(2 * sx * sy))
    count = len(str(total))
    if len(components) <= count:
        return None
    glyphs = [{"box": [x, y, w, h], "ink": np.packbits(ink[y:y+h, x:x+w]).tobytes().hex()}
              for x, y, w, h in components[-count:]]
    evidence = {"total": total, "geometry": geometry, "glyphs": glyphs}
    return {**evidence, "sha256": digest(evidence)}


def read_digits(document, expression):
    matches = [tuple(map(int, match.groups()))
               for line in document["lines"] if line["confidence"] >= .5
               for match in expression.finditer(unicodedata.normalize("NFKC", line["text"]))]
    return matches[0] if len(matches) == 1 else None


class Type2Counter:
    def __init__(self, scope, path):
        self.scope, self.path = asdict(scope), path
        self.reference = None

    def remember(self, frame, total):
        if self.reference is None and self.path.exists():
            saved = read_json(self.path)
            evidence = saved["counter"]
            signed = {field: evidence[field] for field in ("total", "geometry", "glyphs")}
            if (saved["scope"] != self.scope or evidence["total"] != total
                    or evidence["sha256"] != digest(signed)):
                raise Pause("Type 2 总题数缓存身份冲突")
            self.reference = evidence
        if self.reference is not None:
            return
        self.reference = total_evidence(*counter_lane(frame), total)
        if self.reference is not None:
            atomic_json(self.path, {"scope": self.scope, "counter": self.reference})

    @staticmethod
    def read_twice(lane, label):
        request = make_request(("en-US",))
        padded = ImageOps.expand(lane, border=5, fill=255)
        inputs = (lane.resize((lane.width * 2, lane.height * 2), Image.Resampling.LANCZOS),
                  padded.resize((padded.width * 3, padded.height * 3), Image.Resampling.LANCZOS))
        return [recognize_pixels(image, request, label) for image in inputs]

    def recheck(self, frame, raw, expected):
        totals = {total for _, total in expected}
        if len(totals) != 1:
            raise Pause("Type 2 总题数待核")
        expected_total = next(iter(totals))
        if self.reference is None and self.path.exists():
            self.remember(frame, expected_total)
        lane, geometry = counter_lane(frame)
        reads = self.read_twice(lane, "Type 2 題號")
        first, second = (read_digits(result, FRACTION) for result in reads)
        cached = False
        if first is not None and second is not None:
            if first != second:
                raise CounterUnavailable(f"Type 2 两次题号局部读数不一致 {first}、{second}")
            counter = first
        else:
            suffix = total_evidence(lane, geometry, expected_total)
            if suffix is None or not same_total(self.reference, suffix):
                raise CounterUnavailable("Type 2 当前视口无法独立核验题号和总题数")
            edge = suffix["glyphs"][0]["box"][0] - 2
            numerator = self.read_twice(lane.crop((0, 0, edge, lane.height)), "Type 2 題號分子")
            one, two = (read_digits(result, NUMERATOR) for result in numerator)
            if one is None or one != two:
                raise CounterUnavailable(f"Type 2 两次题号局部读数不一致 {one}、{two}")
            counter = (one[0], self.reference["total"])
            if any(value is not None and value != counter for value in (first, second)):
                raise Pause("Type 2 完整题号与总数像素复核冲突")
            reads.extend(numerator)
            cached = True
        if counter not in expected:
            raise Pause(f"Type 2 题号或总题数待核，实读 {counter}，预期 {sorted(expected)}")
        return self.corrected(raw, counter, geometry, reads, cached)

    def cached_number(self, frame, raw, expected):
        if self.reference is None:
            return None
        total = self.reference["total"]
        lane, geometry = counter_lane(frame)
        suffix = total_evidence(lane, geometry, total)
        if suffix is None or not same_total(self.reference, suffix):
            return None
        edge = suffix["glyphs"][0]["box"][0] - 2
        prefix = lane.crop((0, 0, edge, lane.height))
        crop = prefix.resize((prefix.width * 2, prefix.height * 2), Image.Resampling.LANCZOS)
        reading = recognize_pixels(crop, make_request(("en-US",)), "Type 2 当前题号")
        value = read_digits(reading, NUMERATOR)
        if value is None or (value[0], total) not in expected:
            return None
        return self.corrected(raw, (value[0], total), geometry, [reading], True)

    @staticmethod
    def corrected(raw, counter, geometry, reads, cached):
        number, total = counter
        # Replace only the counter lane for layout parsing and retain the
        # original observations alongside both independent crops for audit.
        left, top, right, bottom = geometry[-4:]
        def in_lane(line):
            x, y, width, height = line["bbox_px"]
            return left <= x + width / 2 <= right and top <= y + height / 2 <= bottom

        previous = [line for line in raw["lines"] if in_lane(line)]
        line = {"text": f"{number}/{total}", "bbox_px": [left, top, right - left, bottom - top],
                "confidence": .5}
        proof = {"counter": list(counter), "cached_total": cached, "reads": reads,
                 "original_lines": previous, "window_bbox_px": [left, top, right, bottom]}
        corrected = {**raw, "lines": [row for row in raw["lines"] if not in_lane(row)] + [line],
                     "counter_verification": proof}
        return corrected, proof
