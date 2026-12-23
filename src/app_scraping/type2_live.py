"""Opt-in Type 2 driver with bounded reuse of verified viewport evidence."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from time import monotonic, sleep

import numpy as np

from .atomic_files import atomic_json
from .case_navigation import case_name_matches, visual_cards
from .pipeline_state import Pause
from .practice_navigation import navigation_strip
from .practice_trial import Frame
from .type2_question import SafetyPause, build_reading, resolve_case, secondary_identity
from .unified_live import Live
from .unified_pipeline import Screen, read_field
from .vision_ocr import recognize_pixels


@dataclass(frozen=True)
class Viewport:
    frame: Frame
    captured_at: float
    file_id: tuple


def same_scrolled_view(recorded, current):
    if recorded.original.size != current.original.size or recorded.next_enabled != current.next_enabled:
        return False
    previous_tabs, current_tabs = navigation_strip(recorded), navigation_strip(current)
    if (previous_tabs is None or current_tabs is None or previous_tabs.size != current_tabs.size
            or previous_tabs.tobytes() != current_tabs.tobytes()):
        return False
    left, top, right, bottom = (recorded.left + 4, recorded.top, recorded.right - 4, recorded.footer_top)
    box = tuple(round(coord * scale) for coord, scale in zip(
        (left, top, right, bottom), (recorded.sx, recorded.sy) * 2))
    before, after = (np.asarray(frame.original.crop(box)) for frame in (recorded, current))
    changed = np.any(before != after, axis=2)
    count = np.count_nonzero(changed)
    if count == 0:
        return True
    if count > 64:
        return False
    # Ignore only isolated, low-amplitude render noise on light pixels.
    # Text, colored marks, navigation and the recorded scroll position must agree.
    a, b = before[changed].astype(np.int16), after[changed].astype(np.int16)
    return min(a.min(), b.min()) >= 200 and np.max(np.abs(a - b)) <= 2


class Type2Live(Live):
    MAX_FRAME_AGE = .5
    type2_only = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.viewport = self.pending = self.raw_view = None
        self.bound_case = None
        self.scrolled_anchor = None

    def require_window(self):
        from .estate_scraper import find_window
        practice = self.trial.practice
        practice.require_foreground()
        if find_window(practice.app_config) != practice.window:
            raise Pause("window geometry changed")

    def file_id(self):
        stat = self.trial.scratch.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def frame_record(self, frame, *, before=None):
        return Viewport(frame, monotonic() if before is None else before, self.file_id())

    def recent(self, record):
        if record is None or monotonic() - record.captured_at > self.MAX_FRAME_AGE:
            return False
        try:
            return self.file_id() == record.file_id
        except FileNotFoundError:
            return False

    @staticmethod
    def same_view(one, two):
        # Include the fixed chrome and scrollable body from the same capture.
        return one is two or (one.original.size == two.original.size
                              and one.original.tobytes() == two.original.tobytes())

    def local_reading(self, frame):
        # Use the physical region that the established Type 2 layout consumes.
        # It contains the case breadcrumb, counter, complete card, stem and
        # visible options, while skipping other columns and fixed UI.
        x, y, right, bottom = (round(value * scale) for value, scale in zip(
            (frame.left - 8, frame.top, frame.right + 8, frame.footer_top),
            (frame.sx, frame.sy, frame.sx, frame.sy)))
        if not (0 <= x < right <= frame.original.width and 0 <= y < bottom <= frame.original.height):
            return None
        region = frame.original.crop((x, y, right, bottom))
        try:
            raw = recognize_pixels(region, self.request, "Type 2 question viewport")
        except RuntimeError:
            return None
        raw["size_px"] = list(frame.original.size)
        raw["source_region_window_px"] = [x, y, right, bottom]
        for line in raw["lines"]:
            left, top, width, height = line["bbox_px"]
            box = [left + x, top + y, width, height]
            line["bbox_px"] = box
            line["bbox_normalized"] = [box[0] / frame.original.width,
                                       1 - (box[1] + height) / frame.original.height,
                                       width / frame.original.width, height / frame.original.height]
        try:
            reading = build_reading([self.trial.scratch], [raw], self.scale, self.trial.settings, self.trial.templates)
            if reading.answered or not reading.complete_options:
                return None
            first_option = reading.detection.option_boxes[0][1]
            possible_entries = visual_cards(region, 0, self.scale, first_option)
            if possible_entries != [reading.detection.card_box]:
                return None
            if not secondary_identity(self.trial.scratch, reading, self.request)["matches"]:
                return None
        except SafetyPause:
            return None
        stem = reading.stem_ink
        fingerprint = sha256(str(stem.shape).encode() + stem.tobytes()).hexdigest()
        screen = Screen(self.scope, "type2", *reading.counter, fingerprint, False,
                        case_number=reading.detection.number)
        return screen, reading, raw

    def capture_top(self, frame):
        layout = self.practice_layout(frame)
        quick = self.local_reading(frame) if layout != "type1" and not frame.answered() else None
        result = quick if quick is not None else super().capture_top(frame)
        self.raw_view = frame
        return result

    def same_answered_scroll(self, frame):
        return (self.scrolled_anchor is not None and self.current is not None and self.current.answered
                and self.current.same_question(self.scrolled_anchor[0])
                and same_scrolled_view(self.scrolled_anchor[1], frame))

    def observe(self):
        self.open()
        if not self.must_read_top and self.recent(self.viewport):
            self.require_window()
            return self.current
        pending, self.pending = self.pending, None
        if self.recent(pending):
            self.require_window()
            record = pending
        else:
            record = self.frame_record(self.trial.frame())
        if not self.must_read_top and self.same_answered_scroll(record.frame):
            self.last_body = record.frame.body()
            result = self.current
        else:
            self.scrolled_anchor = None
            if self.viewport is not None and not self.same_view(self.viewport.frame, record.frame):
                self.must_read_top = True
            if self.must_read_top:
                record = self.normalize_top(record)
            result = self.observe_frame(record.frame)
        self.viewport = record
        return result

    def normalize_top(self, record):
        return record

    def case_for(self, store, screen):
        version = super().case_for(store, screen, reuse_evidence=True)
        self.bound_case = (screen.uid, self.reading.detection)
        return version

    def verify_case_before_answer(self, screen):
        current = self.reading.detection
        if self.bound_case is not None and self.bound_case[0] == screen.uid:
            prior = self.bound_case[1]
            if (current.case_key != prior.case_key or not case_name_matches(prior.name, current.name)
                    or not case_name_matches(prior.card_title, current.card_title)):
                raise Pause("case identity changed before answer")
        else:
            # The ledger owns the version on resume, even if another case is
            # currently held in memory by this driver.
            if self.active is None:
                raise Pause("Type 2 answer requires a bound case")
            ledger, _ = self.active
            row = ledger.question(screen.uid)
            case = read_field(row, "case_ref") if row is not None else None
            if case is None or case["number"] != screen.case_number:
                raise Pause("Type 2 answer requires a bound case")
            resolve_case(Path(case["capture_dir"]), Path(case["ocr_dir"]) / "ocr.json", current)

    def save_before(self, screen, out):
        live = self.observe()
        if not live.same_question(screen) or live.answered != screen.answered:
            raise Pause("question changed while saving its pre-answer evidence")
        if self.raw_view is None or not self.same_view(self.raw_view, self.viewport.frame):
            raise Pause("pre-answer screenshot and OCR no longer match")
        copy2(self.trial.scratch, out / "window.png")
        atomic_json(out / "ocr.json", self.raw)
        if screen.kind == "type2":
            atomic_json(out / "reading.json", self.reading.summary())

    def input_frame(self, screen, *, answered):
        live = self.observe()
        if not live.same_question(screen) or live.answered != answered:
            raise Pause("current Type 2 question or answer state changed")
        current = self.frame_record(self.trial.frame())
        if not self.same_view(self.viewport.frame, current.frame):
            if not answered or not self.same_answered_scroll(current.frame):
                raise Pause("Type 2 viewport changed before input")
            self.last_body = current.frame.body()
        self.viewport = current
        return current.frame

    def answer(self, screen):
        frame = self.input_frame(screen, answered=False)
        self.verify_case_before_answer(screen)
        self.trial.practice.click(*self.answer_point(screen, frame))
        self.must_read_top = True
        self.pending = self.frame_record(self.wait_for_answered_frame())

    def capture(self, screen, out):
        current = self.observe()
        if not current.same_question(screen) or not current.answered:
            raise Pause("only the same confirmed answer can be captured")
        frame = self.viewport.frame
        # Only a whole-window OCR document from exactly this image can be
        # reused for the first (unstitched) answered screenshot.
        first_ocr = self.raw if (self.raw_view is not None and self.same_view(self.raw_view, frame)
                                 and "source_region_window_px" not in self.raw) else None
        # Use the start as a conservative freshness bound when capture scrolls.
        bound = monotonic()
        final = self.save_type2_capture(screen, out, frame, first_ocr=first_ocr,
                                        before_scroll=self.confirm_scroll_origin)
        if final is not frame:
            self.scrolled_anchor = (current, final)
            self.viewport = self.frame_record(final, before=bound)

    def confirm_scroll_origin(self, frame):
        for attempt in range(3):
            if self.same_view(frame, self.trial.frame()):
                return
            if attempt < 2:
                sleep(0.15)
        raise Pause("Type 2 viewport changed before explanation scroll")

    def next(self, screen):
        frame = self.input_frame(screen, answered=True)
        self.scrolled_anchor = None
        self.pending = self.frame_record(self.turn(frame))
