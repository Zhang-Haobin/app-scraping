"""Main-thread app driver for the unified entry. Use only for approved live runs."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2, copytree
from time import monotonic

import numpy as np
import yaml

from atomic_files import atomic_json
from case_navigation import CASE_MARK, PDF_LINK, run_navigation
from ocr_layout import capture_overlap_hints, load_templates
from ocr_risk import footer_event, summarize, type2_passes
from pipeline_state import Pause, read_json
from practice_trial import wait_for_probe
from type2_question import (SafetyPause, build_reading, capture_answered, explanation_probe, explanation_region,
                            ocr_result, open_trial, resolve_case, secondary_identity)
from unified_pipeline import Screen
from unified_replay import normalize_result, type1_result
from vision_ocr import make_request, recognize_image


class JournaledPractice:
    def __init__(self, wrapped, driver):
        self.wrapped, self.driver = wrapped, driver

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def scroll(self, distance, *, method="quartz"):
        ledger, screen = self.driver.active
        event = ledger.scroll_intent(screen.uid, asdict(screen), distance, method)
        self.wrapped.scroll(distance, method=method)
        ledger.scroll_sent(event)


class Live:
    def __init__(self, scope, config, scratch, start, resume=None):
        self.scope, self.config, self.scratch = scope, config, scratch
        self.start = start
        self.resume = resume
        self.trial = None
        self.current = None
        self.last_body = None
        self.must_read_top = True
        self.initial = True
        self.case = None
        self.active = None

    def bind_ledger(self, ledger, screen):
        self.active = ledger, screen

    def capture_top(self, frame):
        raw = recognize_image(self.trial.scratch, self.request)
        try:
            reading = build_reading([self.trial.scratch], [raw], self.scale, self.trial.settings, self.trial.templates)
        except SafetyPause as error:
            # A partial or uncertain case page must never fall through to Type 1.
            limit = frame.top * frame.sy
            is_case = any((CASE_MARK.search(line["text"]) or PDF_LINK.search(line["text"]))
                          and limit <= line["bbox_px"][1] < (frame.top + 150) * frame.sy for line in raw["lines"])
            content = frame.question_content()
            counter = frame.counter() if content is not None and not is_case else None
            if counter is None or is_case:
                raise Pause(f"unable to classify current window: {error}") from error
            kind, number, stem, answered = "type1", None, content.stem, frame.answered()
            reading = content
        else:
            counter = reading.counter
            evidence = secondary_identity(self.trial.scratch, reading, self.request)
            if not evidence["matches"]:
                raise Pause("case and counter recheck disagrees")
            kind, number, stem, answered = "type2", reading.detection.number, reading.stem_ink, reading.answered
        fingerprint = sha256(str(stem.shape).encode() + stem.tobytes()).hexdigest()
        return Screen(self.scope, kind, *counter, fingerprint, bool(answered), case_number=number), reading, raw

    def observe(self):
        if self.trial is None:
            self.scratch.mkdir(parents=True, exist_ok=True)
            self.trial, self.scale, _ = open_trial(self.config, self.scratch)
            self.trial.practice = JournaledPractice(self.trial.practice, self)
            self.request = make_request()
        frame = self.trial.frame()
        body = frame.body()
        if not self.must_read_top and self.last_body is not None and np.array_equal(body, self.last_body):
            return self.current
        screen, self.reading, self.raw = self.capture_top(frame)
        if self.initial:
            allowed = {(self.start, screen.total)}
            if self.resume:
                previous = Screen.decode(self.resume["screen"])
                allowed = {(previous.number, previous.total), (previous.number + 1, previous.total)}
            if (screen.number, screen.total) not in allowed:
                raise Pause("current app position differs from the approved starting question")
        self.initial = False
        self.current, self.last_body, self.must_read_top = screen, body, False
        return screen

    def case_for(self, store, screen):
        current = self.observe()
        if not screen.same_question(current) or current.kind != "type2":
            raise Pause("case capture requires the verified Type 2 question")
        detected = self.reading.detection
        def navigate(work, previous):
            destination = work / "cache" / detected.case_key
            if previous:
                destination.parent.mkdir(parents=True)
                # Copy the incomplete generation for the existing isolate/repair logic.
                copytree(previous, destination, ignore=lambda path, names: {"commit.json"} & set(names))
            result = run_navigation(self.config, destination.parent, work / "navigation")
            if result["status"] not in ("completed", "cache_hit"):
                raise Pause("case navigation failed")
            return destination
        value = store.resolve(detected, navigate)
        self.case = asdict(value)
        self.must_read_top = True
        return value

    def save_before(self, screen, out):
        if not screen.same_question(self.observe()):
            raise Pause("question changed while saving its pre-answer evidence")
        copy2(self.trial.scratch, out / "window.png")
        atomic_json(out / "ocr.json", self.raw)
        if screen.kind == "type2":
            atomic_json(out / "reading.json", self.reading.summary())

    def proved_no_effect(self, action, screen):
        # Neither timeout nor unchanged pixels alone prove a native click failed.
        return False

    def answer(self, screen):
        live = self.observe()
        frame = self.trial.frame()
        if not live.same_question(screen) or live.answered or not np.array_equal(self.last_body, frame.body()):
            raise Pause("answer target changed")
        if screen.kind == "type2" and not self.reading.complete_options:
            raise Pause("complete Type 2 options not in verified view")
        point = frame.option_a()
        if point is None or not 0 <= point[1] < frame.footer_top:
            raise Pause("A option location unconfirmed")
        if screen.kind == "type2":
            dx, dy, _, _ = self.reading.first_crop
            left, top, right, bottom = self.reading.detection.option_boxes[0]
            if not (left + dx < point[0] * self.scale < right + dx
                    and top + dy < point[1] * self.scale < bottom + dy):
                raise Pause("A click is outside the Type 2 option card")
        self.trial.practice.click(*point)
        self.must_read_top = True
        deadline = monotonic() + 3
        while True:
            frame = self.trial.frame()
            if frame.answer_marker_visible():
                first = frame.body()
                if wait_for_probe(deadline) and np.array_equal(first, self.trial.frame().body()):
                    return
            if not wait_for_probe(deadline):
                raise Pause("answer was not confirmed within its observation window")

    def capture(self, screen, out):
        original = self.observe()
        if not screen.same_question(original) or not original.answered:
            raise Pause("only the same confirmed answer can be captured")
        frame = self.trial.frame()
        if not np.array_equal(frame.body(), self.last_body):
            raise Pause("answered viewport changed before capture")
        if screen.kind == "type1":
            folder = out / "originals"
            current, count, pairs = self.trial.save_question(frame, self.reading, screen.number, folder)
            metadata = {"capture_complete": True, "sequence": screen.number, "original_question_number": screen.number,
                        "original_total_questions": screen.total, "pixel_scale": self.scale,
                        "screenshots": [f"{index:02d}.png" for index in range(1, count + 1)], "scroll_pairs": pairs}
            atomic_json(folder / "metadata.json", metadata)
            names = [f"originals/{name}" for name in metadata["screenshots"]]
        else:
            # Reconstruct the reference from the committed ledger on process recovery.
            if self.case is None or self.case["number"] != screen.case_number:
                raise Pause("live Type 2 capture needs its verified case version")
            ref = resolve_case(Path(self.case["capture_dir"]), Path(self.case["ocr_dir"]) / "ocr.json", self.reading.detection)
            before_raw = read_json(self.before_evidence / "ocr.json")
            before = build_reading([self.before_evidence / "window.png"], [before_raw], self.scale,
                                   self.trial.settings, self.trial.templates)
            report = {"before": before.summary()}
            current, _, region, images, pairs, _ = capture_answered(
                self.trial, out, frame, before, (screen.number, screen.total), ref, self.request, self.scale, report)
            names = [p.name for p in images]
            atomic_json(out / "before-ocr.json", before_raw)
            atomic_json(out / "layout.json", {"report": report, "pairs": pairs, "box": region.box, "scale": self.scale})
        self.last_body = current.body()
        self.must_read_top = False
        atomic_json(out / "capture.json", {"screenshots": names, "capture_complete": True, "scale": self.scale})

    def restore_evidence(self, before, case):
        self.before_evidence = before
        self.case = case

    @staticmethod
    def validate_capture(path, screen):
        from PIL import Image
        value = read_json(path / "capture.json")
        if value["capture_complete"] is not True or not value["screenshots"]:
            raise Pause("capture is incomplete")
        for relative in value["screenshots"]:
            image = (path / relative).resolve()
            if not image.is_relative_to(path.resolve()):
                raise Pause("invalid capture path")
            with Image.open(image) as picture:
                picture.verify()

    def recognize(self, capture, screen, case):
        if screen.kind == "type1":
            from question_ocr import process_question
            folder = capture / "originals"
            metadata = read_json(folder / "metadata.json")
            request = make_request()
            record, meta = process_question(folder, capture_overlap_hints(metadata), self.config["collection"]["trial"],
                                           load_templates(), metadata["pixel_scale"], request, False, 0)
            meta["vision_revision"] = int(request.revision())
            return type1_result(screen, record, meta)
        meta = read_json(capture / "layout.json")
        screenshots = read_json(capture / "capture.json")["screenshots"]
        paths = [capture / name for name in screenshots]
        raw = [read_json(path.with_name(f"{path.stem}-ocr.json")) for path in paths]
        reading = build_reading(paths, raw, meta["scale"], self.config["collection"]["trial"], load_templates(), meta["pairs"])
        reference = resolve_case(Path(case["capture_dir"]), Path(case["ocr_dir"]) / "ocr.json", reading.detection)
        reading.complete_options = meta["report"]["after"]["options_complete"]
        probe = explanation_probe(reading, meta["scale"])
        region = explanation_region(reading, probe, meta["scale"])
        result = ocr_result(reading, reference, make_request(), meta["scale"], region)
        risk = summarize(type2_passes(result, meta["report"], read_json(capture / "before-ocr.json"), raw[0]),
                         [*result["needs_review"], *footer_event(meta["report"]["after"], raw[0])])
        return normalize_result(screen, {"stem": result["stem"], "options": result["options"],
                                         "answer": result["correct_answer"], "explanation": result["explanation"]},
                                risk, case, checked_answer=True, checked_explanation=True, original=result)

    def next(self, screen):
        frame = self.trial.frame()
        point = frame.next_button()
        if (point is None or not np.array_equal(self.last_body, frame.body())
                or not frame.footer_top <= point[1] < frame.height):
            raise Pause("safe next click is unconfirmed")
        self.trial.practice.click(*point)
        self.must_read_top = True
        deadline = monotonic() + self.trial.wait
        prior = None
        while True:
            current = self.trial.frame().body()
            if not np.array_equal(current, self.last_body) and prior is not None and np.array_equal(current, prior):
                return
            prior = current
            if not wait_for_probe(deadline):
                raise Pause("next candidate viewport did not settle")


def live_driver(args, scope):
    from pipeline_state import component
    folder = args.data_root.resolve() / scope.bank_id / scope.edition
    # Only read when resuming. The Session owns all action transitions and locks.
    from pipeline_state import Ledger
    ledger = Ledger(args.data_root, scope, "route" if args.mode == "auto" else args.mode)
    try:
        cursor = ledger.cursor(args.run_id)
    finally:
        ledger.close()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mode = "route" if args.mode == "auto" else args.mode
    return Live(scope, config, folder / mode / "runs" / component(args.run_id) / "scratch", args.start_at, cursor)
