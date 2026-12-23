"""Main-thread app driver for the unified entry. Use only for approved live runs."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2, copytree
from time import monotonic
from uuid import uuid4

import numpy as np
import Vision
import yaml

from .atomic_files import atomic_json
from .case_navigation import CASE_MARK, PDF_LINK, run_navigation
from .estate_scraper import find_window
from .ocr_layout import LayoutError, capture_overlap_hints, load_templates
from .ocr_risk import footer_event, summarize, type2_passes
from .pipeline_state import Pause, read_json
from .practice_navigation import PracticeNavigation
from .practice_trial import Frame, wait_for_probe
from .type1_counter import CounterVerifier
from .type2_question import (SafetyPause, build_reading, capture_answered, explanation_probe, explanation_region,
                            ocr_result, open_trial, read_before, require_question, resolve_case, secondary_identity,
                            write_capture_layout)
from .unified_pipeline import Screen
from .unified_replay import normalize_result, type1_result
from .vision_ocr import make_request, recognize_image, recognize_pixels


def recognize_type1_capture(capture, screen, settings, templates, request, *, offline=False):
    from .question_ocr import OCROptions, process_question
    folder = capture / "originals"
    metadata = read_json(folder / "metadata.json")
    record, meta = process_question(folder, capture_overlap_hints(metadata), settings,
                                   templates, metadata["pixel_scale"], request, False, 0)
    if offline and meta["status"] != "complete" and meta["stitch"] is not None:
        earlier = meta
        record, meta = process_question(folder, capture_overlap_hints(metadata), settings,
                                        templates, metadata["pixel_scale"], request, False, 0,
                                        OCROptions(ocr_input_mode="grayscale", retry_policy="selective"))
        meta["offline_initial_attempts"] = earlier["attempts"]
    meta["vision_revision"] = int(request.revision())
    return type1_result(screen, record, meta)


def make_type1_recognizer(settings, *, offline=False):
    request, templates = make_request(), load_templates()

    def recognize(capture, screen):
        return recognize_type1_capture(capture, screen, settings, templates, request, offline=offline)

    return recognize


def recognize_type2_capture(capture, screen, case, settings, *, offline=False):
    from .question_ocr import OCROptions

    meta = read_json(capture / "layout.json")
    scale, report = meta["scale"], meta["report"]
    paths = [capture / name for name in read_json(capture / "capture.json")["screenshots"]]
    raw = [read_json(path.with_name(f"{path.stem}-ocr.json")) for path in paths]
    templates = load_templates()
    try:
        reading = build_reading(paths, raw, scale, settings, templates, meta["pairs"])
    except LayoutError:
        if not offline:
            raise
        reading = build_reading(paths, raw, scale, settings, templates, meta["pairs"], recovery=True)
    reference = resolve_case(Path(case["capture_dir"]), Path(case["ocr_dir"]) / "ocr.json", reading.detection)
    require_question(reading, (screen.number, screen.total), reference)
    reading.complete_options = report["after"]["options_complete"]
    region = explanation_region(reading, explanation_probe(reading, scale), scale)
    if (reading.layout.answer != report["after"]["correct_answer"]
            or reading.summary()["visible_options"] != report["after"]["visible_options"]):
        raise Pause("Type 2 OCR layout changed the verified answer or options")
    request = make_request()
    try:
        result = ocr_result(reading, reference, request, scale, region)
    except SafetyPause as error:
        if not offline or error.code != "ocr_fields_missing":
            raise
        result = ocr_result(reading, reference, request, scale, region,
                            OCROptions(ocr_input_mode="grayscale", retry_policy="selective"))
        result["offline_initial_failure"] = str(error)
    risk = summarize(type2_passes(result, report, read_json(capture / "before-ocr.json"), raw[0]),
                     [*result["needs_review"], *footer_event(report["after"], raw[0])])
    return normalize_result(screen, {"stem": result["stem"], "options": result["options"],
                                     "answer": result["correct_answer"], "explanation": result["explanation"]},
                            risk, case, checked_answer=True, checked_explanation=True, original=result)


class JournaledPractice:
    def __init__(self, wrapped, driver):
        self.wrapped, self.driver = wrapped, driver

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def scroll(self, distance, *, method="quartz", point=None):
        ledger, screen = self.driver.active
        event = ledger.scroll_intent(screen.uid, asdict(screen), distance, method)
        placement = {"point": point} if point is not None else {}
        self.wrapped.scroll(distance, method=method, **placement)
        ledger.scroll_sent(event)


class Live:
    fast_case_scroll = False
    type2_only = False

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
        self.practice_navigation = None

    def bind_ledger(self, ledger, screen):
        self.active = ledger, screen

    def practice_layout(self, frame):
        if self.practice_navigation is None:
            self.practice_navigation = PracticeNavigation()
        return self.practice_navigation.read(frame, self.request)

    def capture_top(self, frame):
        layout = self.practice_layout(frame) if self.type2_only else None
        raw = recognize_image(self.trial.scratch, self.request)
        try:
            reading = build_reading([self.trial.scratch], [raw], self.scale, self.trial.settings, self.trial.templates)
        except SafetyPause as error:
            if self.type2_only:
                if layout == "type1":
                    raise Pause("当前固定导航栏为 Type 1 三栏，请回到已核验的 Type 2 练习") from error
                raise SafetyPause("type2_top_unconfirmed", str(error)) from error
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
            if layout == "type1":
                raise Pause("固定导航栏与题面案例证据冲突")
            counter = reading.counter
            evidence = secondary_identity(self.trial.scratch, reading, self.request)
            if not evidence["matches"]:
                if self.type2_only:
                    raise SafetyPause("type2_identity_recheck_disagrees")
                raise Pause("case and counter recheck disagrees")
            kind, number, stem, answered = "type2", reading.detection.number, reading.stem_ink, reading.answered
        fingerprint = sha256(str(stem.shape).encode() + stem.tobytes()).hexdigest()
        return Screen(self.scope, kind, *counter, fingerprint, bool(answered), case_number=number), reading, raw

    def open(self):
        if self.trial is None:
            self.scratch.mkdir(parents=True, exist_ok=True)
            self.trial, self.scale, _ = open_trial(self.config, self.scratch)
            self.trial.practice = JournaledPractice(self.trial.practice, self)
            self.request = make_request()

    def navigation_options(self, screen, work, evidence):
        return {}

    def observe(self):
        self.open()
        return self.observe_frame(self.trial.frame())

    def observe_frame(self, frame):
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

    def case_for(self, store, screen, *, reuse_evidence=False):
        current = self.observe()
        if not screen.same_question(current) or current.kind != "type2":
            raise Pause("case capture requires the verified Type 2 question")
        detected = self.reading.detection
        navigated = False

        def navigate(work, previous):
            nonlocal navigated
            navigated = True
            destination = work / "cache" / detected.case_key
            evidence = work / "navigation"
            if previous == destination:
                evidence = work / "navigation-resumes" / uuid4().hex
            elif previous:
                destination.parent.mkdir(parents=True)
                # Copy the incomplete generation for the existing isolate/repair logic.
                copytree(previous, destination, ignore=lambda path, names: {"commit.json"} & set(names))
            result = run_navigation(self.config, destination.parent, evidence,
                                    fast_case_scroll=self.fast_case_scroll,
                                    **self.navigation_options(screen, work, evidence))
            if result["status"] not in ("completed", "cache_hit"):
                raise Pause("case navigation failed")
            return destination
        value = (store.resolve(detected, navigate, reuse_capture_evidence=True) if reuse_evidence
                 else store.resolve(detected, navigate))
        self.case = asdict(value)
        if navigated or not reuse_evidence:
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
        self.trial.practice.click(*self.answer_point(screen, frame))
        self.must_read_top = True
        self.wait_for_answered_frame()

    def answer_point(self, screen, frame, *, options_verified=False):
        if screen.kind == "type2" and not (self.reading.complete_options or options_verified):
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
        return point

    def wait_for_answered_frame(self):
        deadline = monotonic() + 3
        while True:
            frame = self.trial.frame()
            if frame.answer_marker_visible():
                first = frame.body()
                if wait_for_probe(deadline):
                    confirmed = self.trial.frame()
                    if np.array_equal(first, confirmed.body()):
                        return confirmed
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
            self.save_type1_capture(screen, out, frame)
            return
        self.save_type2_capture(screen, out, frame)

    def save_type2_capture(self, screen, out, frame, *, first_ocr=None, before_scroll=None):
        # Reconstruct the reference from the committed ledger on process recovery.
        if self.case is None or self.case["number"] != screen.case_number:
            raise Pause("live Type 2 capture needs its verified case version")
        ref = resolve_case(Path(self.case["capture_dir"]), Path(self.case["ocr_dir"]) / "ocr.json", self.reading.detection)
        before, before_raw, preflight_scrolled = read_before(
            self.before_evidence, self.scale, self.trial.settings, self.trial.templates)
        report = {"before": before.summary()}
        current, _, region, images, pairs, _ = capture_answered(
            self.trial, out, frame, before, (screen.number, screen.total), ref, self.request, self.scale, report,
            first_ocr=first_ocr, before_scroll=before_scroll, preflight_scrolled=preflight_scrolled,
            scroll_point=self.type2_scroll_point(frame))
        names = [p.name for p in images]
        write_capture_layout(out, names, before_raw, report, pairs, region, self.scale)
        self.last_body = current.body()
        self.must_read_top = False
        return current

    def type2_scroll_point(self, frame):
        return None

    def save_type1_capture(self, screen, out, frame):
        if not frame.answered():
            raise Pause("Type 1 capture requires a visibly answered frame")
        folder = out / "originals"
        current, count, pairs = self.trial.save_question(frame, self.reading, screen.number, folder)
        screenshots = [f"{index:02d}.png" for index in range(1, count + 1)]
        if not frame.answer_marker_visible(correct_only=True):
            if not any(Frame(folder / name, self.trial.practice.window, self.trial.settings,
                             self.trial.templates).answer_marker_visible(correct_only=True)
                       for name in screenshots[1:]):
                raise Pause("Type 1 scroll capture did not show the correct answer mark")
        metadata = {"capture_complete": True, "sequence": screen.number, "original_question_number": screen.number,
                    "original_total_questions": screen.total, "pixel_scale": self.scale,
                    "screenshots": screenshots, "scroll_pairs": pairs}
        atomic_json(folder / "metadata.json", metadata)
        self.last_body = current.body()
        self.must_read_top = False
        atomic_json(out / "capture.json", {"screenshots": [f"originals/{name}" for name in metadata["screenshots"]],
                                          "capture_complete": True, "scale": self.scale})
        return current, pairs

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
            return self.recognize_type1(capture, screen, load_templates(), make_request())
        return recognize_type2_capture(capture, screen, case, self.config["collection"]["trial"])

    def recognize_type1(self, capture, screen, templates, request):
        return recognize_type1_capture(capture, screen, self.config["collection"]["trial"], templates, request)

    def next(self, screen):
        self.turn(self.trial.frame())

    def turn(self, frame):
        point = frame.next_button()
        if (point is None or not np.array_equal(self.last_body, frame.body())
                or not frame.footer_top <= point[1] < frame.height):
            raise Pause("safe next click is unconfirmed")
        self.trial.practice.click(*point)
        self.must_read_top = True
        deadline = monotonic() + self.trial.wait
        prior = None
        while True:
            observed = self.trial.frame()
            current = observed.body()
            if not np.array_equal(current, self.last_body) and prior is not None and np.array_equal(current, prior):
                return observed
            prior = current
            if not wait_for_probe(deadline):
                raise Pause("next candidate viewport did not settle")


class Type1Live(Live):
    """Reuse fresh evidence from the Type 1 state machine on the UI thread."""

    MAX_FRAME_AGE = .5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.navigation = None
        self.ordinary_tabs = None
        self.last_header = None
        self.frame_record = None
        self.pending_frame = None
        self.expected_next = None
        self.ocr_request = None
        self.counter_request = None
        self.digit_request = None
        self.stem_return = None
        self.counter_identity = CounterVerifier(self.scope)

    def read_ordinary_tabs(self, frame):
        # The practice tabs sit above the scrollable content. A three-tab
        # layout needs positive OCR evidence in all three expected positions.
        box = (0, round((frame.top - 35) * frame.sy), frame.original.width, round((frame.top - 7) * frame.sy))
        if box[1] < 0 or box[3] <= box[1]:
            return None
        strip = frame.original.crop(box)
        signature = (box, strip.tobytes())
        if self.navigation is not None and signature == self.navigation:
            return self.ordinary_tabs

        raw = recognize_pixels(strip, self.request, "Type 1 practice tabs")
        labels = sorted(raw["lines"], key=lambda row: row["bbox_px"][0])
        names = ["".join(row["text"].split()) for row in labels]
        if (names != ["題目", "筆記", "統計"] or any(
                row["confidence"] < .3 or abs((row["bbox_px"][0] + row["bbox_px"][2] / 2) / strip.width - center) > .06
                for row, center in zip(labels, (1 / 6, 1 / 2, 5 / 6)))):
            return None
        self.navigation = signature
        self.ordinary_tabs = {"source_region": "practice_tabs", "bbox_window_px": box, **raw}
        return self.ordinary_tabs

    def expected_counters(self):
        if self.expected_next is not None:
            return {self.expected_next}
        if self.current is not None:
            return {(self.current.number, self.current.total)}
        if self.initial and self.resume:
            previous = Screen.decode(self.resume["screen"])
            return {(previous.number, previous.total), (previous.number + 1, previous.total)}
        return None

    def read_counter(self, image, field):
        if field == "single_digit":
            if self.digit_request is None:
                self.digit_request = make_request(("en-US",))
                self.digit_request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast)
            return recognize_pixels(image, self.digit_request, "Type 1 single digit")
        if self.counter_request is None:
            self.counter_request = make_request(("en-US",))
        return recognize_pixels(image, self.counter_request, f"Type 1 {field}")

    def capture_top(self, frame):
        prior_tabs = self.navigation
        tabs = self.read_ordinary_tabs(frame)
        content = frame.question_content() if tabs is not None else None
        force_full = self.initial or prior_tabs != self.navigation
        if content is None:
            screen, content, tabs = super().capture_top(frame)
            if screen.kind != "type1":
                return screen, content, tabs
            force_full = True
        expected = self.expected_counters()
        previous = Screen.decode(self.resume["screen"]) if self.initial and self.resume else None
        counter, proof = self.counter_identity.verify(
            frame, self.read_counter, expected=expected, previous=previous,
            start=self.start if self.initial and previous is None else None, force_full=force_full)
        stem = content.stem
        fingerprint = sha256(str(stem.shape).encode() + stem.tobytes()).hexdigest()
        screen = Screen(self.scope, "type1", *counter, fingerprint, bool(frame.answered()))
        return screen, content, {**tabs, "counter": list(counter), "counter_verification": proof}

    @staticmethod
    def observation_header(frame):
        # Include the entire counter line, which extends past Frame.body().
        return frame.gray[:frame.top + 74]

    def require_window(self):
        practice = self.trial.practice
        practice.require_foreground()
        if find_window(practice.app_config) != practice.window:
            raise Pause("window geometry changed")

    def fresh(self, record):
        return record is not None and monotonic() - record[1] <= self.MAX_FRAME_AGE

    def observe(self):
        self.open()
        pending, self.pending_frame = self.pending_frame, None
        if self.fresh(pending):
            self.require_window()
            frame, captured_at = pending
        else:
            frame, captured_at = self.trial.frame(), monotonic()
        # Include the tabs in the cache comparison. Frame.body() begins below
        # them, so body equality alone cannot establish the current view.
        header = self.observation_header(frame)
        if (self.current is not None and
                (not np.array_equal(self.last_header, header) or bool(frame.answered()) != self.current.answered)):
            self.must_read_top = True
        current = self.observe_frame(frame)
        self.expected_next = None
        self.last_header = header
        self.frame_record = (frame, captured_at)
        return current

    def verified_frame(self, screen, *, answered):
        if not self.fresh(self.frame_record) or not self.trial.scratch.is_file():
            self.observe()
        frame = self.frame_record[0]
        if (not self.current.same_question(screen) or self.current.answered != answered
                or bool(frame.answered()) != answered):
            raise Pause("current Type 1 question or answer state changed")
        self.require_window()
        return frame

    def save_before(self, screen, out):
        self.verified_frame(screen, answered=screen.answered)
        copy2(self.trial.scratch, out / "window.png")
        atomic_json(out / "ocr.json", self.raw)

    def answer(self, screen):
        frame = self.verified_frame(screen, answered=False)
        point = frame.option_a()
        if point is None or not 0 <= point[1] < frame.footer_top:
            raise Pause("A option location unconfirmed")
        self.trial.practice.click(*point)
        self.must_read_top = True
        self.frame_record = None
        answered = self.trial.wait_for_answer(self.reading, screen.number)
        self.pending_frame = (answered, monotonic())

    def capture(self, screen, out):
        frame = self.verified_frame(screen, answered=True)
        origin = frame.main_scroll_point(self.reading)
        final_frame, pairs = self.save_type1_capture(screen, out, frame)
        self.stem_return = None
        if pairs and origin is not None:
            shift = sum(pair["shift_points"] for pair in pairs)
            x, y = origin
            if shift > 0 and final_frame.top + 12 < y - shift and y + 45 < final_frame.footer_top:
                self.stem_return = screen.uid, (x, y - shift), shift + 45
        # The verified scroll chain can move content against the edge of the
        # header crop. Compare the next observation to the same final frame
        # that supplied last_body, even when the question counter is offscreen.
        self.last_header = self.observation_header(final_frame)
        self.frame_record = None

    def recognize(self, capture, screen, case):
        if self.ocr_request is None:
            self.ocr_request = make_request()
        return self.recognize_type1(capture, screen, self.trial.templates, self.ocr_request)

    def next(self, screen):
        frame = self.verified_frame(screen, answered=True)
        restore, self.stem_return = self.stem_return, None
        if frame.next_button() is None and restore is not None and restore[0] == screen.uid:
            # A long reference question can hide the footer after scrolling.
            # The capture is durable. Return via the same stem and require a fresh
            # identity check before clicking the restored Next button.
            self.trial.practice.scroll(-restore[2], method="drag", point=restore[1])
            self.must_read_top = True
            self.frame_record = None
            deadline = monotonic() + self.trial.wait
            previous = None
            while True:
                candidate = self.trial.frame()
                if candidate.question_content() is not None and candidate.next_button() is not None:
                    body = candidate.body()
                    if previous is not None and np.array_equal(previous, body):
                        self.pending_frame = (candidate, monotonic())
                        break
                    previous = body
                else:
                    previous = None
                if not wait_for_probe(deadline):
                    raise Pause("the reference question did not return to a stable top and Next button")
            frame = self.verified_frame(screen, answered=True)
        self.frame_record = None
        observed = self.turn(frame)
        self.expected_next = (screen.number + 1, screen.total)
        self.pending_frame = (observed, monotonic())


def live_driver(args, scope):
    from .pipeline_state import component
    folder = args.data_root.resolve() / scope.bank_id / scope.edition
    # Only read when resuming. The Session owns all action transitions and locks.
    from .pipeline_state import Ledger
    ledger = Ledger(args.data_root, scope, "route" if args.mode == "auto" else args.mode)
    try:
        cursor = ledger.cursor(args.run_id)
    finally:
        ledger.close()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mode = "route" if args.mode == "auto" else args.mode
    driver = Type1Live if args.mode == "type1" and not getattr(args, "conservative_type1", False) else Live
    if args.mode == "type2" and getattr(args, "fast_type2", False):
        from .type2_live import Type2Live
        driver = Type2Live
    instance = driver(scope, config, folder / mode / "runs" / component(args.run_id) / "scratch", args.start_at, cursor)
    if isinstance(instance, Type1Live):
        instance.counter_identity.path = instance.scratch.parent / "counter-identity.json"
        if cursor is not None:
            previous = Screen.decode(cursor["screen"]).validate(scope)
            instance.counter_identity.legacy_before = folder / mode / "questions" / previous.uid / "before"
    if args.mode == "type2":
        instance.type2_only = True
        instance.fast_case_scroll = getattr(args, "fast_case_scroll", False)
    return instance
