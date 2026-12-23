from dataclasses import dataclass
from io import BytesIO
import logging
from pathlib import Path
from random import uniform
import re
from shutil import copyfile
import tempfile
import time

import cv2
import numpy as np
from Foundation import NSData, NSDictionary
from PIL import Image
import Quartz
import Vision

from .atomic_files import atomic_json


LOG = logging.getLogger("estate_scraper")
TEMPLATE_DIR = Path(__file__).with_name("practice_templates")
COUNTER = re.compile(r"(?<![0-9/])([0-9]+)\s*/\s*([0-9]+)(?![0-9/])")
FRAME_POLL_DELAY = 0.12
ANSWER_POLL_DELAY = 0.1
ANSWER_TIMEOUT = 3
MIN_SCROLL_OVERLAP = 0.30


def template_position(image, template, box, threshold, *, unique=False):
    left, top, right, bottom = box
    search = image[top:bottom, left:right]
    height, width = template.shape
    if search.shape[0] < height or search.shape[1] < width:
        return None
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < threshold:
        return None
    if unique:
        scores[max(0, y - height // 2):y + height // 2 + 1] = -1
        if scores.max() >= score - 0.04:
            raise RuntimeError("画面上出现多个相似的 A 选项标记。")
    return left + x + width / 2, top + y + height / 2


@dataclass(frozen=True)
class QuestionContent:
    stem: np.ndarray
    options: tuple[np.ndarray, ...]
    options_bottom: int
    option_a_y: float | None = None


def text_mask(gray):
    ink = (gray < 145).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(ink)
    return ink[y:y + height, x:x + width]


def same_text(first, second):
    return first.shape == second.shape and np.count_nonzero(first != second) <= 12


def same_question(first, second):
    return same_text(first.stem, second.stem) and all(
        same_text(before, after) for before, after in zip(first.options, second.options)
    )


class Frame:
    def __init__(self, path, window, settings, templates):
        with Image.open(path) as raw:
            self.original = raw.convert("RGB")
        self.width, self.height = round(window.width), round(window.height)
        self.sx = self.original.width / self.width
        self.sy = self.original.height / self.height
        if abs(self.sx - self.sy) > 0.02:
            raise RuntimeError("练习窗口尺寸已变化。请保持窗口大小并重新开始试跑。")
        self.rgb = np.asarray(self.original.resize((self.width, self.height), Image.Resampling.BOX))
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.mid = self.width // 2
        self.left = self.mid - min(231, self.mid - 10)
        self.right = self.width - self.left
        self.top = settings["header_height"]
        self.footer_top = self.height - settings["footer_height"]
        bar = self.gray[self.footer_top + 8:self.footer_top + 27, self.mid + 88:self.mid + 137]
        self.next_enabled = bar.size > 0 and np.mean((bar >= 25) & (bar <= 85)) > 0.9
        footer_visible = self.next_enabled or (bar.size > 0 and np.mean((bar >= 205) & (bar <= 239)) > 0.9)
        self.bottom = self.footer_top if footer_visible else self.height
        self.templates = templates
        if self.bottom - self.top < 200 or self.width - 2 * self.left < 240:
            raise RuntimeError("练习窗口可视区域过小。")

    def counter(self, timings=None):
        box = (self.right - 92, self.top + 43, self.right - 5, self.top + 74)
        coordinates = tuple(round(value * scale) for value, scale in zip(box, (self.sx, self.sy, self.sx, self.sy)))
        crop = self.original.crop(coordinates)
        stream = BytesIO()
        crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS).save(stream, format="PNG")
        payload = stream.getvalue()
        data = NSData.dataWithBytes_length_(payload, len(payload))
        source = Quartz.CGImageSourceCreateWithData(data, None)
        image = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setRecognitionLanguages_(["en-US"])
        request.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, NSDictionary.dictionary())
        start_vision = time.monotonic()
        try:
            ok, error = handler.performRequests_error_([request], None)
        finally:
            if timings is not None:
                timings["capture_vision_ms"] = round((time.monotonic() - start_vision) * 1000, 3)
        if not ok:
            message = error.localizedDescription() if error is not None else "Vision 未返回题号识别结果"
            raise RuntimeError(f"题号区域识别失败。{message}。")
        matches = set()
        for observation in request.results() or ():
            candidates = observation.topCandidates_(1)
            if not candidates or candidates[0].confidence() < 0.8:
                continue
            for current, total in COUNTER.findall(str(candidates[0].string())):
                first, last = int(current), int(total)
                if 1 <= first <= last:
                    matches.add((first, last))
        return next(iter(matches)) if len(matches) == 1 else None

    def question_content(self):
        # The category icon is visible at the top of the question, above the stem.
        heading = template_position(
            self.gray, self.templates["question-heading"],
            (self.left + 8, self.top + 23, self.left + 29, self.top + 44), 0.86,
        )
        if heading is None:
            return None
        top = round(heading[1] + 37)
        search = (self.left + 12, top, self.left + 53, self.bottom)
        badges = [
            point for name in ("option-a", "option-a-filled")
            if (point := template_position(self.gray, self.templates[name], search, 0.85)) is not None
        ]
        if not badges:
            return None
        badge_y = min(point[1] for point in badges) - top

        # The upper edge of A separates the stem from the answer cards.
        body = self.gray[top:self.bottom, self.left + 8:self.right - 8]
        contours, _ = cv2.findContours((body < 246).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cards = sorted(
            (y, y + height) for x, y, width, height in map(cv2.boundingRect, contours)
            if 2 <= x <= 7 and width >= body.shape[1] - 13 and height >= 41
        )
        first = next((i for i, (y, end) in enumerate(cards) if y + 8 < badge_y < end - 8), None)
        if first is None:
            return None
        option_cards = cards[first:first + 5]
        stem = text_mask(body[:option_cards[0][0], 4:-4])
        if np.count_nonzero(stem) < 30:
            return None

        # Choice text can distinguish identical stems in two unanswered views.
        # Leave out the badges and the column containing percentages.
        options = ()
        if not self.answered():
            options = tuple(
                text_mask(body[y + 5:end - 5, 42:-49])
                for y, end in option_cards if end < body.shape[0]
            )
        return QuestionContent(stem, options, top + option_cards[-1][1], top + badge_y)

    def main_scroll_point(self, content):
        # When a long reference panel pushes A down, the center of the window
        # can belong to a nested scroll view. Aim above the option in the stem.
        middle = (self.top + self.footer_top) / 2
        if content.option_a_y is not None and middle < content.option_a_y < self.bottom:
            return round(self.left + 0.78 * (self.right - self.left)), round(content.option_a_y - 66)
        return None

    def option_a(self):
        return template_position(
            self.gray,
            self.templates["option-a"],
            (self.left + 12, self.top + 63, self.left + 53, self.bottom),
            0.85,
            unique=True,
        )

    def answered(self):
        return self.next_enabled or self.answer_marker_visible() or any(
            self.explanation_title_visible(top, stop) for top, stop in self.explanation_bands()
        )

    def answer_marker_visible(self, *, correct_only=False):
        # The check and cross appear at the right edge of an option.
        red, green, blue = np.moveaxis(
            self.rgb[self.top + 65:self.bottom, self.right - 38:self.right - 19].astype(np.int16), -1, 0
        )
        correct = (green >= 115) & (green - red >= 65) & (green - blue >= 11)
        incorrect = (red >= 170) & (red - green >= 60) & (red - blue >= 45)
        return np.count_nonzero(correct if correct_only else correct | incorrect) >= 24

    def next_button(self):
        if not self.next_enabled:
            return None
        return template_position(
            self.gray,
            self.templates["next-question"],
            (max(0, self.mid - 90), self.footer_top + 6, min(self.width, self.mid + 150), self.height - 3),
            0.84,
        )

    def explanation_bands(self):
        # Sample both gutters, away from text and outside the answer cards.
        left = self.rgb[:, self.left + 4:self.left + 10]
        right = self.rgb[:, self.right - 10:self.right - 4]
        rails = np.concatenate((left, right), axis=1)
        neutral = rails.max(axis=2) - rails.min(axis=2) <= 4
        grey = ((rails[:, :, 1] >= 237) & (rails[:, :, 1] <= 248)) & neutral
        grey_rows = (grey[:, :6].mean(axis=1) >= 0.83) & (grey[:, 6:].mean(axis=1) >= 0.83)
        outside = self.gray[:, [self.left - 5, self.right + 4]]
        grey_rows &= (outside >= 251).all(axis=1)
        pixels = np.flatnonzero(grey_rows[self.top:self.bottom]) + self.top
        spans = np.split(pixels, np.flatnonzero(np.diff(pixels) > 2) + 1)
        return [(int(span[0]), int(span[-1]) + 1) for span in spans if len(span) >= 10]

    def explanation_title_visible(self, top, stop):
        return template_position(
            self.gray,
            self.templates["explanation"],
            (self.left + 5, top + 4, self.left + 48, min(stop, top + 39)),
            0.85,
        ) is not None

    def explanation_ready(self, options_bottom):
        for top, end in self.explanation_bands():
            if top < options_bottom:
                continue
            title_visible = self.explanation_title_visible(top, end)
            if end >= self.bottom - 3 and end - top < 54:
                # A clipped title or body will be checked during the existing scroll capture.
                return end - top < 36 or title_visible
            text = self.gray[top + 36:end, self.left + 11:self.right - 11]
            return title_visible and np.count_nonzero(text < 145) >= 12
        return self.bottom - options_bottom <= 50

    def answered_question_ready(self, previous):
        if not self.answer_marker_visible():
            return False
        content = self.question_content()
        if content is None or not same_text(previous.stem, content.stem):
            return False
        if self.explanation_ready(content.options_bottom):
            return True
        # A tall reference panel can keep the entire explanation out of view.
        # An enabled Next button and the same visibly answered stem allow the
        # capture loop to scroll from the original top frame.
        return self.next_enabled and not any(top >= content.options_bottom
                                             for top, _ in self.explanation_bands())

    def white_below(self, row):
        # A visible white gap proves the grey panel ends inside the viewport.
        left = self.gray[row:row + 6, self.left + 4:self.left + 10]
        right = self.gray[row:row + 6, self.right - 10:self.right - 4]
        return (left >= 250).mean() >= 0.9 and (right >= 250).mean() >= 0.9

    def body(self):
        return self.gray[self.top:self.bottom, self.left + 15:self.right - 15]


def capture_frame(practice, path, settings, templates=None):
    window = practice.window
    practice.save_window_png(
        window.id, practice.app_config["bundle_id"], path, practice.capture_settings["timeout_seconds"]
    )
    return Frame(path, window, settings, templates or {})


def read_optional_counter(frame, timings=None):
    started = time.monotonic()
    try:
        return frame.counter(timings)
    except Exception as exc:
        LOG.warning("原始题号 OCR 失败。%s", exc)
        return None
    finally:
        if timings is not None:
            timings["capture_counter_ms"] = round((time.monotonic() - started) * 1000, 3)


def wait_for_probe(deadline, interval=FRAME_POLL_DELAY):
    if deadline - time.monotonic() <= interval:
        return False
    time.sleep(interval)
    return time.monotonic() < deadline


class Explanation:
    def __init__(self):
        self.start = None

    def complete(self, frame, offset):
        bands = frame.explanation_bands()
        if self.start is None:
            for top, end in bands:
                if frame.explanation_title_visible(top, end):
                    self.start = top + offset
                    break
                if end - top >= 38:
                    raise RuntimeError("检测到灰色区域，但无法确认「解釋」标题。")
            else:
                return False
        else:
            expected = max(frame.top, self.start - offset)
            for top, end in bands:
                if abs(top - expected) <= 5:
                    if top > frame.top + 3:
                        self.start = top + offset
                    break
            else:
                raise RuntimeError("滚动后无法追踪已识别的灰色解析区域。")

        if any(row + 6 <= frame.bottom and frame.white_below(row) for row in range(end, end + 3)):
            return True
        if end + 8 > frame.bottom:
            return False
        raise RuntimeError("灰色解析区域的下边界不清晰。")


def scroll_displacement(previous, current):
    before, after = previous.body(), current.body()
    if before.shape[1] != after.shape[1] or previous.top != current.top:
        return None
    if np.array_equal(before, after):
        return 0

    height = before.shape[0]
    band_height = round(height * 0.08)
    starts = [round(height * fraction) for fraction in (0.50, 0.62, 0.74, 0.83, 0.91)]
    shifts = []
    for start in starts:
        band = before[start:start + band_height]
        if band.std() < 7:
            continue
        scores = cv2.matchTemplate(after, band, cv2.TM_CCOEFF_NORMED).ravel()
        best = int(scores.argmax())
        confidence = float(scores[best])
        scores[max(0, best - 6):best + 7] = -1
        if confidence >= 0.82 and scores.max() < confidence - 0.04:
            shifts.append(start - best)
    if len(shifts) < 2:
        return None

    # Long option cards and grey panels can repeat locally. Require agreement
    # from several vertically separated strips of the content.
    agreeing = max(([other for other in shifts if abs(other - shift) <= 2] for shift in shifts), key=len)
    if len(agreeing) < 2 or len(agreeing) * 2 <= len(shifts):
        return None
    return round(float(np.median(agreeing)))


def overlap_fraction(previous, current, shift):
    previous_height = previous.bottom - previous.top
    current_height = current.bottom - current.top
    return max(0, min(previous_height - shift, current_height)) / previous_height


class Trial:
    def __init__(self, practice, settings, scratch):
        self.practice = practice
        self.scratch = scratch / "probe.png"
        self.debug = scratch.parent / "debug"
        self.settings = settings["trial"]
        self.wait = self.settings["transition_timeout_seconds"]
        self.answer_wait = settings["answer_wait_seconds"]
        self.answer_wait_range = settings.get("answer_wait_range_seconds")
        self.scroll_mode = self.settings.get("scroll_mode", "legacy")
        if self.scroll_mode not in ("adaptive", "legacy"):
            raise ValueError("collection.trial.scroll_mode 必须是 adaptive 或 legacy。")
        self.scroll_overlap = (
            MIN_SCROLL_OVERLAP if self.scroll_mode == "legacy" else self.settings.get("scroll_overlap", 0.40)
        )
        if type(self.scroll_overlap) not in (int, float) or not MIN_SCROLL_OVERLAP <= self.scroll_overlap < 1:
            raise ValueError("collection.trial.scroll_overlap 必须大于或等于 0.30 且小于 1。")
        self.templates = {
            name: cv2.imread(str(TEMPLATE_DIR / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            for name in ("option-a", "option-a-filled", "question-heading", "explanation", "next-question")
        }
        if not all(template is not None for template in self.templates.values()):
            raise RuntimeError("缺少练习页的图像识别模板。")

    def frame(self):
        self.scratch.unlink(missing_ok=True)
        return capture_frame(self.practice, self.scratch, self.settings, self.templates)

    def publish(self, folder, index, source=None):
        (self.scratch if source is None else source).rename(folder / f"{index:02d}.png")

    def save_debug_window(self, filename):
        self.debug.mkdir(exist_ok=True)
        path = self.debug / filename
        copyfile(self.scratch, path)
        return path

    def starting_frame(self):
        frame, content = self.wait_for_question_top()
        if content is None:
            LOG.info("起始页面尚未显示完整题干和选项位置，尝试向上滚动。")
            viewport = frame.footer_top - frame.top
            step = max(1, min(220, round(viewport * self.settings.get("scroll_probe_fraction", 0.32))))
            frame, content = self.wait_for_question_top(scroll_step=-step)
        if content is None:
            path = self.save_debug_window("start-window.png")
            raise RuntimeError(f"无法确认已显示题目顶部。调试截图 {path}")
        return frame, content

    def wait_for_question_top(self, *, scroll_step=0):
        deadline = time.monotonic() + self.wait
        while True:
            if scroll_step:
                self.practice.scroll(scroll_step)
            frame = self.frame()
            content = frame.question_content()
            if content is not None or not wait_for_probe(deadline):
                return frame, content

    def wait_for_answer(self, previous, sequence):
        delay = uniform(*self.answer_wait_range) if self.answer_wait_range is not None else self.answer_wait
        started = time.monotonic()
        time.sleep(delay)
        probe_start = time.monotonic()
        deadline = probe_start + ANSWER_TIMEOUT
        retries = 0
        try:
            while True:
                frame = self.frame()
                if frame.answered_question_ready(previous) and time.monotonic() <= deadline:
                    return frame
                if not wait_for_probe(deadline, ANSWER_POLL_DELAY):
                    raise RuntimeError("作答结果检测超时，无法确认当前题的答案标记和解析。")
                retries += 1
        finally:
            LOG.info("采集序号 %d 作答后实际初始等待 %.0f ms，视觉重试 %d 次，点击至检测结束 %.0f ms。",
                     sequence, (probe_start - started) * 1000, retries, (time.monotonic() - started) * 1000)

    def wait_for_next(self, previous, sequence):
        deadline = time.monotonic() + self.wait
        candidate = None
        while True:
            frame = self.frame()
            content = frame.question_content()
            if content is None or same_question(previous, content):
                candidate = None
            elif candidate is not None and same_question(candidate, content):
                return frame, content
            else:
                candidate = content
            if not wait_for_probe(deadline):
                path = self.save_debug_window(f"next-{sequence:03d}-unverified.png")
                raise RuntimeError(f"点击「下一題」后无法确认已切换到新题。调试截图 {path}")

    def scroll_plan(self, frame):
        viewport = frame.bottom - frame.top
        desired = max(1, int(viewport * (1 - self.scroll_overlap)))
        if self.scroll_mode == "legacy":
            limit = round((frame.footer_top - frame.top) * self.settings.get("scroll_probe_fraction", 0.32))
            return desired, max(1, min(220, limit))
        step = min(400, desired)
        return step, step

    def wait_for_scroll(self, previous, expected=None, *, below=None):
        deadline = time.monotonic() + self.wait
        last_shift = None
        stationary = 0
        saw_motion = False
        while True:
            frame = self.frame()
            shift = scroll_displacement(previous, frame)
            if shift:
                saw_motion = True
            if shift is not None and shift > 0 and (below is None or shift < below):
                reached_step = expected is not None and shift >= expected * 0.9
                stable = last_shift is not None and last_shift > 0 and abs(shift - last_shift) <= 2
                if reached_step or stable:
                    return frame, shift
            stationary = stationary + 1 if shift == 0 else 0
            last_shift = shift
            if time.monotonic() >= deadline:
                if stationary >= 2 and not saw_motion:
                    return None
                raise RuntimeError("滚动后无法可靠确认正向位移和画面重叠。")

    def scroll_frame(self, previous, distance, *, point=None):
        placement = {"point": point} if point is not None else {}
        self.practice.scroll(distance, **placement)
        result = self.wait_for_scroll(previous, expected=distance)
        if result is None:
            LOG.warning("Quartz 后确认内容位移为 0，改用 PyAutoGUI 向下滚轮 2 格。")
            self.practice.scroll(2, method="pyautogui", **placement)
            result = self.wait_for_scroll(previous)
            if result is None and point is not None:
                step = min(distance, 145, round(point[1] - previous.top - 2))
                if step > 0:
                    LOG.warning("主内容滚轮位移为 0，从题干发起短拖动 %d 逻辑点。", step)
                    self.practice.scroll(step, method="drag", **placement)
                    result = self.wait_for_scroll(previous)
                    if result is not None:
                        LOG.info("题干短拖动实测位移 %d 逻辑点", result[1])
            if result is None:
                raise RuntimeError("可用的滚动方式均确认内容位移为 0。")
            LOG.info("备用滚动实测位移 %d 逻辑点", result[1])
        else:
            LOG.info("Quartz 请求 %d 滚动单位，实测位移 %d 逻辑点", distance, result[1])

        frame, shift = result
        overlap = overlap_fraction(previous, frame, shift)
        if overlap >= MIN_SCROLL_OVERLAP:
            return result

        target, limit = self.scroll_plan(previous)
        correction = shift - min(target, limit)
        if correction > 0:
            LOG.warning("滚动重叠仅 %.1f%%，尝试向上回滚 %d 逻辑点。", 100 * overlap, correction)
            self.practice.scroll(-correction, **placement)
            recovered = self.wait_for_scroll(previous, below=shift)
            if recovered is not None:
                recovered_frame, recovered_shift = recovered
                overlap = overlap_fraction(previous, recovered_frame, recovered_shift)
                if overlap >= MIN_SCROLL_OVERLAP:
                    LOG.info("回滚后实测位移 %d 逻辑点，重叠 %.1f%%", recovered_shift, 100 * overlap)
                    return recovered
        raise RuntimeError(f"未能恢复至少 {MIN_SCROLL_OVERLAP:.0%} 的截图重叠，最后实测 {overlap:.1%}。")

    def save_question(self, current, content, sequence, folder):
        if not current.answered():
            point = current.option_a()
            if point is None:
                raise RuntimeError("无法可靠定位当前题的 A 选项。")
            self.practice.click(*point)
            current = self.wait_for_answer(content, sequence)

        folder.mkdir()
        offset = 0
        saved_offset = 0
        saved_frame = current
        explanation = Explanation()
        index = 1
        supplements = []
        pending = self.scratch.with_name("previous-probe.png")
        stem_point = current.main_scroll_point(content) if content is not None else None
        self.publish(folder, index)
        if explanation.complete(current, offset):
            return current, index, supplements

        while True:
            if offset > saved_offset:
                self.scratch.replace(pending)
            desired, step_limit = self.scroll_plan(saved_frame)
            distance = min(step_limit, max(1, desired - (offset - saved_offset)))
            try:
                point = stem_point
                if point is not None:
                    # Track the same stem with the measured displacement, while it is visible.
                    x, y = point
                    point = (x, y - offset) if y - offset > current.top + 32 else None
                placement = {"point": point} if point is not None else {}
                next_frame, shift = self.scroll_frame(current, distance, **placement)
            except RuntimeError:
                if self.scratch.is_file():
                    before = folder / f"{index:02d}.png"
                    if offset > saved_offset:
                        before = pending.rename(folder.parent / f"{folder.name}-scroll-before.png")
                    after = self.scratch.rename(folder.parent / f"{folder.name}-scroll-unverified.png")
                    LOG.warning("滚动未通过验证。前图 %s，后图 %s", before, after)
                raise
            overlap = overlap_fraction(saved_frame, next_frame, offset + shift - saved_offset)
            if offset > saved_offset and overlap < MIN_SCROLL_OVERLAP:
                # Retain the last verified probe if a wheel event moved farther than requested.
                index += 1
                self.publish(folder, index, pending)
                retained_overlap = overlap_fraction(saved_frame, current, offset - saved_offset)
                supplements.append({"shift_points": offset - saved_offset, "overlap": retained_overlap})
                LOG.info("采集序号 %d 补图重叠 %.1f%%", sequence, 100 * retained_overlap)
                saved_frame = current
                saved_offset = offset
                desired, _ = self.scroll_plan(saved_frame)

            current = next_frame
            offset += shift
            try:
                complete = explanation.complete(current, offset)
            except RuntimeError:
                self.publish(folder, index + 1)
                raise
            if complete or offset - saved_offset >= desired * 0.9:
                index += 1
                self.publish(folder, index)
                saved_overlap = overlap_fraction(saved_frame, current, offset - saved_offset)
                supplements.append({"shift_points": offset - saved_offset, "overlap": saved_overlap})
                LOG.info("采集序号 %d 补图重叠 %.1f%%", sequence, 100 * saved_overlap)
                saved_frame = current
                saved_offset = offset
            if complete:
                return current, index, supplements


def collect_trial(practice, settings, run, first_question, count, *, on_ready=None, check=None):
    started = time.monotonic()
    completed = 0
    sequence = 0
    folder = None
    last_reading = None
    padding = max(3, len(str(count)))
    LOG.info("开始连续 %d 题试跑，截图目录 %s", count, run)
    try:
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            trial = Trial(practice, settings, Path(tmp))
            frame, content = trial.starting_frame()
            for sequence in range(1, count + 1):
                if check is not None:
                    check()
                folder = run / f"question-{sequence:0{padding}d}"
                start_question = time.monotonic()
                timings = {}
                counter = read_optional_counter(frame, timings)
                if counter is not None:
                    if sequence == 1 and first_question is not None and counter[0] != first_question:
                        LOG.warning("起始题号提示为 %d，实际 OCR 为 %d / %d。", first_question, *counter)
                    if last_reading is not None:
                        last_sequence, last_number, last_total = last_reading
                        if counter != (last_number + sequence - last_sequence, last_total):
                            LOG.warning("原始题号或总题数异常。采集序号 %d 读到 %d / %d，序号 %d 读到 %d / %d。",
                                        last_sequence, last_number, last_total, sequence, *counter)
                    last_reading = (sequence, *counter)
                frame, images, supplements = trial.save_question(frame, content, sequence, folder)
                number, total = counter if counter is not None else (None, None)
                metadata = {
                    "capture_complete": True, "sequence": sequence, "original_question_number": number,
                    "original_total_questions": total, "screenshots": [f"{i:02d}.png" for i in range(1, images + 1)],
                    "scroll_pairs": supplements, "pixel_scale": round(frame.sx, 4), **timings,
                    "capture_ms": round((time.monotonic() - start_question) * 1000, 3),
                }
                atomic_json(folder / "metadata.json", metadata)
                completed += 1
                LOG.info("采集序号 %d 完整保存 %d 张截图，耗时 %.2f 秒",
                         sequence, images, time.monotonic() - start_question)
                if on_ready is not None:
                    on_ready(folder, metadata)
                if completed < count:
                    if check is not None:
                        check()
                    point = frame.next_button()
                    if point is None:
                        raise RuntimeError("解析已完整保存，当前画面无法确认「下一題」按钮。")
                    practice.click(*point)
                    frame, content = trial.wait_for_next(content, sequence + 1)
                    LOG.info("画面已切换到采集序号 %d", sequence + 1)
    except (OSError, ValueError, RuntimeError) as exc:
        saved = sum(1 for _ in folder.glob("*.png")) if folder is not None else 0
        location = f"采集序号 {sequence}" if folder is not None else "起始检查"
        raise RuntimeError(f"试跑停在{location}。已保存 {saved} 张。{exc}") from exc
    finally:
        images = sum(1 for _ in run.glob("question-*/*.png"))
        LOG.info("试跑完成 %d/%d 题，共 %d 张原图，总耗时 %.2f 秒，目录 %s",
                 completed, count, images, time.monotonic() - started, run)
