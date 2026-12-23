"""Additional safety checks for the fixed 424-question Type 2 run."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import logging
from pathlib import Path
from shutil import copy2
from time import monotonic
import unicodedata
from uuid import uuid4

from PIL import Image

from .atomic_files import atomic_json
from .case_navigation import (CASE_HEADER, case_name_matches, center_of_line_y, detect_reference, ink_fingerprint,
                              observations, recover_interrupted_return, reread_case_lines)
from .pipeline_cases import CaseVersion, capture_file_stamps
from .pipeline_state import COMPLETE, Pause, file_hash, fsync_dir, read_json, verify_bundle
from .practice_trial import Frame, overlap_fraction, same_text, scroll_displacement, wait_for_probe
from .practice_navigation import PracticeNavigation
from .reference_layout import PDF_SOURCE
from .type2_counter import CounterUnavailable, Type2Counter
from .type2_live import Type2Live, same_scrolled_view
from .type2_question import (Reading, SafetyPause, build_reading, capture_summary, read_before, resolve_case,
                             same_visible_stem, secondary_identity, verify_answered_explanation, write_capture_layout)
from .unified_pipeline import Screen, read_field
from .vision_ocr import RecognitionError, recognize_image, recognize_pixels


LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecoveredCapture:
    screen: Screen
    last_frame: Frame
    reading: Reading
    last_ocr: dict
    files: dict[Path, str]
    layout: dict


class ProductionLive(Type2Live):
    fast_case_scroll = True

    def __init__(self, *args, total, **kwargs):
        super().__init__(*args, **kwargs)
        self.total = total
        self.expected_next = None
        self.counter = Type2Counter(self.scope, self.scratch.parent / "counter.json")
        self.pdf_open = self.scratch.parent / "pdf-open.json"
        self.recovered = None
        self.verified_card = None
        self.verified_version = None
        self.version_stamps = None
        self.practice_navigation = PracticeNavigation(layout_only=True)
        self.confirmed_layout = None

    def settle_top(self, record):
        deadline = monotonic() + self.trial.wait
        prior = record.frame
        while wait_for_probe(deadline):
            current = self.trial.frame()
            if self.same_view(prior, current):
                return self.frame_record(current)
            prior = current
        raise SafetyPause("type2_transition_not_stable")

    def normalize_top(self, record):
        if self.recovered is not None:
            return record
        navigation = self.practice_layout(record.frame)
        if (self.initial and self.resume is not None
                or self.confirmed_layout and navigation and navigation != self.confirmed_layout):
            record = self.settle_top(record)
            navigation = self.practice_layout(record.frame)
        if navigation == "four_tabs":
            return record
        frame = record.frame
        raw = recognize_image(self.trial.scratch, self.request)
        detected = detect_reference(frame.original, raw, round(frame.top * frame.sy), self.scale)
        if detected.kind != "type2" or not detected.reference["expanded"]:
            return record
        expected = self.expected_counters()
        if (detected.current, detected.total) not in expected or frame.bottom != frame.footer_top:
            raise Pause("折叠參考資料前，题号或作答状态未核验")
        _, proof = self.counter.recheck(frame, raw, expected)
        if tuple(proof["counter"]) != (detected.current, detected.total):
            raise Pause("折叠參考資料前，两次题号证据不一致")
        self.require_window()
        if not self.same_view(frame, self.trial.frame()):
            raise SafetyPause("reference_view_not_stable")
        left, top, right, bottom = detected.reference["toggle"]
        self.trial.practice.click((left + right) / (2 * frame.sx), (top + bottom) / (2 * frame.sy))
        deadline = monotonic() + self.trial.wait
        previous = None
        while wait_for_probe(deadline):
            after = self.trial.frame()
            if previous is not None and self.same_view(previous, after):
                screen, reading, _ = self.read_production_top(after, expected)
                if (reading.detection.reference and screen.number == detected.current
                        and screen.case_number == detected.number
                        and case_name_matches(reading.detection.name, detected.name)
                        and screen.answered == frame.next_enabled):
                    return self.frame_record(after)
                raise Pause("折叠參考資料后，题号、案例或作答状态有变")
            if not self.same_view(frame, after):
                previous = after
        raise Pause("未能确认參考資料已折叠")

    def capture_top(self, frame):
        if self.recovered is not None:
            if self.expected_next is None and same_scrolled_view(self.recovered.last_frame, frame):
                expected_tabs = "three_tabs" if self.recovered.reading.detection.reference else "four_tabs"
                if self.practice_layout(frame) in (None, expected_tabs):
                    self.scrolled_anchor = (self.recovered.screen, self.recovered.last_frame)
                    self.raw_view = None
                    return self.recovered.screen, self.recovered.reading, self.recovered.last_ocr
            self.recovered = None
        screen, reading, raw = self.read_production_top(frame, self.expected_counters())
        self.counter.remember(frame, screen.total)
        if self.current is not None and not self.current.same_question(screen):
            self.bound_case = None
        self.confirmed_layout = "three_tabs" if reading.detection.reference else "four_tabs"
        self.raw_view = frame
        self.expected_next = None
        return screen, reading, raw

    def expected_counters(self):
        if self.expected_next is not None:
            return {(self.expected_next, self.total)}
        if self.current is not None:
            return {(self.current.number, self.total)}
        if self.resume:
            number = self.resume["screen"]["number"]
            return {(number, self.total), (number + 1, self.total)}
        return {(self.start, self.total)}

    def observe(self):
        # A turn's intent is already journaled. Retry observation only, never
        # the click. Keep identity conflicts outside this recovery path.
        for attempt in range(3):
            try:
                return super().observe()
            except SafetyPause as error:
                transitioning = self.expected_next is not None or (self.initial and self.resume is not None)
                transient = (error.code in {"option_geometry_disagrees", "missing_stem",
                                            "missing_stem_ink", "identity_recheck_region_ambiguous",
                                            "reference_view_not_stable", "type2_transition_not_stable"}
                             or error.code == "type2_unconfirmed" and str(error).endswith((
                                 "insufficient_case_evidence", "question_counter_ambiguous",
                                 "type2_case_card_unconfirmed", "header_card_name_unconfirmed",
                                 "question_options_not_fully_visible",
                                 "reference_controls_unconfirmed", "reference_question_identity_unconfirmed")))
                if not transitioning or not transient or attempt == 2:
                    raise
            except (RecognitionError, CounterUnavailable):
                if (self.expected_next is None and not (self.initial and self.resume)) or attempt == 2:
                    raise
            self.pending = None
            self.must_read_top = True
            wait_for_probe(monotonic() + self.trial.wait)

    def read_production_top(self, frame, expected):
        navigation = self.practice_layout(frame)
        if self.counter.reference is None and self.counter.path.is_file():
            self.counter.remember(frame, self.total)
        try:
            cached = self.counter.cached_number(frame, {"lines": []}, expected) if navigation else None
        except RecognitionError:
            cached = None
        if cached is None:
            raw = recognize_image(self.trial.scratch, self.request)
            raw, proof = self.counter.recheck(frame, raw, expected)
        else:
            counter, proof = cached
            question = frame.original.copy()
            question.paste("white", tuple(proof["window_bbox_px"]))
            raw = recognize_pixels(question, self.request, "Type 2 题面")
            raw["lines"].extend(counter["lines"])
            raw["counter_verification"] = proof
        reference = navigation == "three_tabs" or (navigation is None and detect_reference(
            frame.original, raw, round(frame.top * frame.sy), self.scale).kind == "type2")
        raw = dict(raw)
        raw.pop("case_card", None)
        raw.pop("reference_layout", None)
        card = self.card_for_frame(frame, raw, reference)
        if card is not None:
            raw["case_card"] = card
        if reference:
            raw["reference_layout"] = True
        reading = build_reading([self.trial.scratch], [raw], self.scale, self.trial.settings, self.trial.templates,
                                reread_title=self.reread_card_title, reread_breadcrumb=self.reread_case_breadcrumb)
        if reading.counter not in expected or not secondary_identity(
                self.trial.scratch, reading, self.request, counter_proof=proof,
                case_card=card)["matches"]:
            raise Pause("Type 2 案例或题号复核未通过")
        stem = reading.stem_ink
        fingerprint = sha256(str(stem.shape).encode() + stem.tobytes()).hexdigest()
        screen = Screen(self.scope, "type2", *reading.counter, fingerprint, reading.answered,
                        case_number=reading.detection.number)
        return screen, reading, {**raw, "case_card": reading.detection.card_proof}

    def card_for_frame(self, frame, raw, reference):
        top = frame.top * frame.sy
        headers = [match[1].upper() for line in observations(raw)
                   if top <= center_of_line_y(line) < top + 70 * frame.sy
                   and (match := CASE_HEADER.search(unicodedata.normalize("NFKC", line["text"])))]
        card = self.verified_card
        layout = "three_tabs" if reference else "four_tabs"
        prior_layout = self.confirmed_layout
        last_case = self.current.case_number if self.current is not None else None
        if card is not None:
            last_case = card["number"]
            prior_layout = "three_tabs" if card.get("source") == PDF_SOURCE else "four_tabs"
        changed_layout = prior_layout is not None and prior_layout != layout
        changed_case = last_case is not None and len(headers) == 1 and headers[0] != last_case
        if changed_layout or changed_case:
            self.verified_card = self.verified_version = self.version_stamps = None
            self.bound_case = self.case = self.raw_view = self.scrolled_anchor = None
            return None
        return card if card and headers == [card["number"]] else None

    def reread_card_title(self, image, lines):
        return reread_case_lines(image, lines, self.scale, self.request, "案例卡片标题复核")

    def reread_case_breadcrumb(self, image, lines):
        return reread_case_lines(image, lines, self.scale, self.request, "案例题头复核")

    @staticmethod
    def case_stamps(version):
        return tuple(capture_file_stamps(Path(path)) for path in (version.capture_dir, version.ocr_dir))

    def restore_case_version(self, ledger, screen, verify_case):
        row = ledger.question(screen.uid)
        if row is None or not row["case_ref"]:
            return
        before = ledger.root / "questions" / screen.uid / "before"
        if not before.is_dir():
            return
        verify_bundle(before, {"uid": screen.uid})
        summary = read_json(before / "reading.json")
        case = read_field(row, "case_ref")
        verify_case(ledger, screen, case, summary)
        self.verified_card = summary.get("reference_proof") or summary.get("case_card_proof")
        if self.verified_card is None:
            with Image.open(before / "window.png") as image:
                fingerprint = ink_fingerprint(image, summary["pdf_card_window_px"])
            self.verified_card = {"number": case["number"], "ink": fingerprint,
                                  "name": summary["case_name"], "title": summary["pdf_card_title"]}
        self.verified_version = CaseVersion(**case)
        self.version_stamps = self.case_stamps(self.verified_version)

    def case_for(self, store, screen):
        live = self.observe()
        if not screen.same_question(live) or screen.answered != live.answered:
            raise Pause("案例绑定前题目有变")
        detected = self.reading.detection
        if (self.verified_version is not None and self.verified_version.number == screen.case_number
                and self.verified_card == detected.card_proof):
            if self.version_stamps != self.case_stamps(self.verified_version):
                raise Pause("已核验案例的存档文件有变，请检查后再续跑")
            self.case = asdict(self.verified_version)
            self.bound_case = (screen.uid, detected)
            return self.verified_version
        before_card = detected.card_proof
        version = super().case_for(store, screen)
        self.verified_card = before_card
        self.verified_version = version
        self.version_stamps = self.case_stamps(version)
        return version

    def next(self, screen):
        super().next(screen)
        self.expected_next = screen.number + 1

    def prepare_next(self, screen):
        live = self.observe()
        if not screen.same_question(live) or not live.answered:
            raise Pause("翻题前无法确认当前作答题")
        frame = self.viewport.frame
        if frame.next_button() is not None:
            return
        ledger, _ = self.active
        capture = Path(ledger.question(screen.uid)["capture"])
        verify_bundle(capture, {"uid": screen.uid})
        proof = read_json(capture / "layout.json")
        names = read_json(capture / "capture.json")["screenshots"]
        original = self.saved_frame(capture / names[0])
        if (not proof["pairs"] or original.next_button() is None
                or not same_scrolled_view(self.saved_frame(capture / names[-1]), frame)):
            raise Pause("无法核验补图位置和题首的下一题按钮")
        displacement = sum(pair["shift_points"] for pair in proof["pairs"])
        answered = proof["report"]["after"]
        _, top, _, bottom = answered["stem_window_px"]
        x = round(frame.left + .78 * (frame.right - frame.left))
        y = round((top + bottom) / (2 * self.scale) - displacement)
        distance = displacement + 45
        if not frame.top + 12 <= y < y + distance < frame.footer_top:
            raise Pause("当前位置没有可核验的题干拖动起点，请在同一题内回到题首")

        LOG.info("题 %d 的下一题按钮被评价区遮盖，返回同一题首核验", screen.number)
        self.confirm_scroll_origin(frame)
        self.trial.practice.scroll(-distance, method="drag", point=(x, y))
        self.recovered = None
        self.must_read_top = True
        deadline = monotonic() + self.trial.wait
        previous = None
        while True:
            candidate = self.trial.frame()
            if candidate.next_button() is not None:
                if previous is not None and self.same_view(previous, candidate):
                    self.pending = self.frame_record(candidate)
                    break
                previous = candidate
            else:
                previous = None
            if not wait_for_probe(deadline):
                raise Pause("回到题首后未能核验下一题按钮")
        confirmed = self.observe()
        if (not screen.same_question(confirmed) or not confirmed.answered
                or self.reading.layout.answer != answered["correct_answer"]
                or not case_name_matches(self.reading.detection.name, answered["case_name"])
                or not case_name_matches(self.reading.detection.card_title, answered["pdf_card_title"])):
            raise Pause("回到题首后的题目、案例或作答证据不一致")

    def navigation_options(self, screen, work, evidence):
        def journal(detected, snapshot):
            current = self.reading.detection
            original = self.viewport.frame.original
            with Image.open(evidence / "pre_open.png") as latest:
                same_stem = (original.size == latest.size and ink_fingerprint(original, detected.stem_box)
                             == ink_fingerprint(latest, detected.stem_box))
            if ((detected.current, detected.total, detected.number, snapshot["answered"])
                    != (screen.number, screen.total, screen.case_number, screen.answered)
                    or not same_stem or not case_name_matches(current.name, detected.name)
                    or not case_name_matches(current.card_title, detected.card_title)):
                raise Pause("打开 PDF 前题目、案例或作答状态改变")
            atomic_json(self.pdf_open, {"screen": asdict(screen), "work": str(work), "evidence": str(evidence),
                                        "window_sha256": file_hash(evidence / "pre_open.png"),
                                        "snapshot_sha256": file_hash(evidence / "pre_open_snapshot.json")})
            fsync_dir(self.pdf_open.parent)
        return {"before_open": journal, "case_card": self.reading.detection.card_proof,
                "reference_layout": bool(self.reading.detection.reference)}

    def recover_pdf(self, ledger, screen):
        if not self.pdf_open.is_file():
            return
        action = ledger.operation(screen.uid, "case_navigation")
        if action is None or action["resolved"]:
            return
        saved = read_json(self.pdf_open)
        original = Screen.decode(saved["screen"])
        if not original.same_question(screen) or original.answered != screen.answered:
            return
        work, previous = (Path(saved[key]).resolve(strict=True) for key in ("work", "evidence"))
        if (work.parent != ledger.root / "cases" / self.scope.case_uid(screen.case_number) / "work"
                or not previous.is_relative_to(work)
                or file_hash(previous / "pre_open.png") != saved["window_sha256"]
                or file_hash(previous / "pre_open_snapshot.json") != saved["snapshot_sha256"]):
            raise Pause("中断 PDF 的原题证据未通过完整性检查")
        recovery = work / "return-recovery" / uuid4().hex
        LOG.info("恢复 %d/%d 案例 %s 的 PDF 返回核验", screen.number, screen.total, screen.case_number)
        recover_interrupted_return(self.config, work / "cache", previous, recovery,
                                   fast_case_scroll=self.fast_case_scroll)

    def saved_frame(self, path):
        frame = Frame(path, self.trial.practice.window, self.trial.settings, self.trial.templates)
        frame.bottom = frame.footer_top
        return frame

    def recover_capture(self, ledger, screen):
        row = ledger.question(screen.uid)
        if (row is None or row["state"] not in ("answered", "capture_saved", "ocr_pending", *COMPLETE)
                or ledger.operation(screen.uid, "next") is not None):
            return
        directory = ledger.root / "questions" / screen.uid
        stages = sorted(path.parent for path in directory.glob(".capture.stage-*/supplement-01.png")
                        if not path.parent.is_symlink())
        committed = directory / "capture"
        if (committed / "supplement-01.png").is_file():
            stages.append(committed)
        if not stages:
            return
        answer = ledger.operation(screen.uid, "answer")
        if answer is None or answer["resolved"] is None:
            raise Pause("恢复补图缺少已确认的作答记录")
        confirmed = Screen.decode(read_field(answer, "resolved")).validate(self.scope)
        if not confirmed.answered or not screen.same_question(confirmed):
            raise Pause("恢复补图与已确认的作答不一致")
        self.open()
        current = self.trial.frame()
        for stage in reversed(stages):
            supplements = sorted(stage.glob("supplement-*.png"))
            if not 1 <= len(supplements) <= 8 or [p.name for p in supplements] != [
                    f"supplement-{step:02d}.png" for step in range(1, len(supplements) + 1)]:
                continue
            images = [stage / "after.png", *supplements]
            raw_paths = [path.with_name(f"{path.stem}-ocr.json") for path in images]
            if any(not path.is_file() or path.is_symlink() for path in images + raw_paths):
                continue
            with Image.open(images[-1]) as image:
                if image.size != current.original.size:
                    continue
            last = self.saved_frame(images[-1])
            if not same_scrolled_view(last, current):
                continue
            if stage == committed:
                verify_bundle(committed, {"uid": screen.uid})
            files = {path: file_hash(path) for path in images + raw_paths}
            frames = [self.saved_frame(path) for path in images[:-1]] + [last]
            pairs = []
            for previous, after in zip(frames, frames[1:]):
                shift = scroll_displacement(previous, after)
                if shift is None or shift <= 0:
                    raise Pause("保留补图的原始位移未核验")
                pairs.append({"shift_points": shift, "overlap": overlap_fraction(previous, after, shift)})
            verify_bundle(directory / "before", {"uid": screen.uid})
            settings, templates = self.trial.settings, self.trial.templates
            before, before_raw, preflight = read_before(directory / "before", self.scale, settings, templates)
            raw = [read_json(path) for path in raw_paths]
            reading = build_reading(images, raw, self.scale, settings, templates, pairs)
            stem = reading.stem_ink
            if sha256(str(stem.shape).encode() + stem.tobytes()).hexdigest() != screen.fingerprint:
                raise Pause("保留补图的题干与断点不一致")
            case = read_field(row, "case_ref")
            reference = resolve_case(Path(case["capture_dir"]), Path(case["ocr_dir"]) / "ocr.json", reading.detection)
            report = {"before": before.summary(), "scroll_pairs": pairs}
            region = verify_answered_explanation(before, reading, (screen.number, screen.total), reference,
                                                  self.scale, report, preflight_scrolled=preflight)
            layout = {"names": [image.name for image in images], "before_ocr": before_raw,
                      "report": report, "pairs": pairs, "region": region, "scale": self.scale}
            self.recovered = RecoveredCapture(confirmed, last, reading, raw[-1], files, layout)
            LOG.info("已核验题 %d/%d 的保留补图和解析末端", screen.number, screen.total)
            return

    def type2_scroll_point(self, frame):
        # Keep the input below the heading where a bounded drag can stay
        # within the content if both wheel methods confirm zero movement.
        return (frame.left + frame.right) / 2, frame.footer_top - 32

    def capture(self, screen, out):
        retained = self.recovered
        if retained is None:
            super().capture(screen, out)
        else:
            frame = self.input_frame(screen, answered=True)
            if not screen.same_question(retained.screen) or not same_scrolled_view(retained.last_frame, frame):
                raise Pause("画面与恢复的已作答补图不一致")
            for source, digest in retained.files.items():
                target = out / source.name
                copy2(source, target)
                if file_hash(target) != digest:
                    raise Pause(f"恢复补图的文件有变 {source.name}")
            write_capture_layout(out, **retained.layout)
        self.validate_capture(out, screen)
        capture_summary(out, screen)

    def save_before(self, screen, out):
        super().save_before(screen, out)
        before = self.reading
        if before.complete_options:
            return
        if before.answered:
            raise Pause("长题的未作答选项末端证据缺失")
        paths = [out / "window.png"]
        raw = [self.raw]
        pairs = []
        top = current = self.viewport.frame
        LOG.info("题 %d/%d 采集长题干或选项补图", screen.number, screen.total)
        for step in range(1, 9):
            self.confirm_scroll_origin(current)
            _, distance = self.trial.scroll_plan(current)
            after, shift = self.trial.scroll_frame(current, distance, point=self.type2_scroll_point(current))
            path = out / f"options-{step:02d}.png"
            copy2(self.trial.scratch, path)
            raw.append(recognize_image(path, self.request))
            atomic_json(path.with_suffix(".json"), raw[-1])
            paths.append(path)
            pairs.append({"shift_points": shift, "overlap": overlap_fraction(current, after, shift)})
            reading = build_reading(paths, raw, self.scale, self.trial.settings, self.trial.templates, pairs)
            current = after
            if (reading.counter != before.counter or reading.detection.number != before.detection.number
                    or not case_name_matches(reading.detection.name, before.detection.name)
                    or not same_visible_stem(before, reading) or reading.answered):
                raise Pause("长题补图身份或作答状态有变")
            if reading.complete_options:
                self.return_to_top(top, current, pairs)
                atomic_json(out / "options.json", {"pairs": pairs})
                return
        raise Pause("已达长题补图上限，选项末端仍未核验")

    def return_to_top(self, top, current, pairs):
        for step in range(len(pairs) + 2):
            self.confirm_scroll_origin(current)
            if self.same_view(top, current):
                self.viewport = self.frame_record(current)
                return
            if step >= len(pairs) + 1:
                break
            point = self.type2_scroll_point(current)
            if step < len(pairs):
                self.trial.practice.scroll(-pairs[-step - 1]["shift_points"], point=point)
            else:
                self.trial.practice.scroll(-2, method="pyautogui", point=point)
            deadline = monotonic() + self.trial.wait
            current = self.trial.frame()
            while wait_for_probe(deadline):
                settled = self.trial.frame()
                if self.same_view(current, settled):
                    current = settled
                    break
                current = settled
            else:
                raise Pause("长题回到题首时画面未能稳定")
        raise Pause("长题补图后无法重新确认原始题首")

    def answer_point(self, screen, frame):
        if self.reading.complete_options:
            return super().answer_point(screen, frame)
        ledger, _ = self.active
        before = ledger.root / "questions" / screen.uid / "before"
        verify_bundle(before, {"uid": screen.uid})
        reading, _, scrolled = read_before(before, self.scale, self.trial.settings, self.trial.templates)
        if (not scrolled or not reading.complete_options or reading.answered
                or reading.counter != self.reading.counter or reading.detection.number != screen.case_number
                or not case_name_matches(reading.detection.name, self.reading.detection.name)
                or not same_visible_stem(self.reading, reading)):
            raise Pause("长题完整选项与当前作答位置不匹配")
        point = frame.option_a()
        left, top, right, bottom = reading.detection.option_boxes[0]
        dx, dy, _, _ = reading.first_crop
        if (point is None or not 0 <= point[1] < frame.footer_top
                or not left + dx < point[0] * self.scale < right + dx
                or not top + dy < point[1] * self.scale < bottom + dy):
            raise Pause("补采后题首仍无可核验的 A 选项点击位置")
        return point
