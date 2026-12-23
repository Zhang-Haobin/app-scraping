"""Closed-loop navigation for the case PDF viewport."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
from PIL import Image
import pyautogui
import Quartz

from .atomic_files import atomic_json
from .case_reader import Paper
from .estate_scraper import find_window, save_window_png
from .practice_capture import PracticeCapture, activate_practice_app
from .reference_layout import VIEWER_TOP as REFERENCE_VIEWER_TOP
from .vision_ocr import make_request


LOG = logging.getLogger("case_reader")
MAX_REFINEMENTS = 5
MAX_MOVES_PER_PAGE = 12
SETTLE_SECONDS = 0.42


class PdfTiming:
    def __init__(self):
        self.counts = Counter()
        self.seconds = Counter()

    def call(self, label, operation, *args, **kwargs):
        start = time.monotonic()
        try:
            return operation(*args, **kwargs)
        finally:
            self.counts[label] += 1
            self.seconds[label] += time.monotonic() - start

    def snapshot(self):
        return {"calls": dict(self.counts), "seconds": {k: round(v, 6) for k, v in self.seconds.items()},
                "screenshot_calls": self.counts["screenshot"],
                "ocr_calls": sum(v for k, v in self.counts.items() if k.startswith("ocr."))}


def measure_shift(before, after):
    """Measure signed vertical travel in physical pixels using several distinct ink bands."""
    if before.shape != after.shape:
        return None
    if np.array_equal(before, after):
        return 0
    height, width = before.shape
    resized_w = min(360, width)
    resized_h = max(1, round(height * resized_w / width))
    scale = height / resized_h
    first, second = (cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
                     for frame in (before, after))
    band_h = max(8, round(resized_h * 0.08))
    votes = []
    for fraction in (0.07, 0.18, 0.29, 0.40, 0.51, 0.62, 0.73, 0.84):
        top = round(fraction * resized_h)
        strip = first[top:top + band_h]
        if strip.std() < 8:
            continue
        scores = cv2.matchTemplate(second, strip, cv2.TM_CCOEFF_NORMED).ravel()
        best = int(scores.argmax())
        confidence = scores[best]
        scores[max(0, best - 4):best + 5] = -1
        if confidence >= 0.86 and confidence - scores.max() >= 0.025:
            votes.append(top - best)
    if not votes:
        return None

    # Some probes scroll offscreen. Rank distinct band candidates by their full native overlap.
    # Repeated text and table rules may win on a single band but must also fit the other ink.
    scores = []
    tolerance = max(2, round(scale * 1.5))
    offsets = {offset for vote in votes
               for offset in range(round(vote * scale) - tolerance, round(vote * scale) + tolerance + 1)
               if abs(offset) <= height * 0.72}
    for offset in offsets:
        left, right = overlap_frames(before, after, offset)
        error = ink_error(left, right)
        if error is not None:
            scores.append((error, offset))
    if scores:
        error, offset = min(scores)
        alternate = min((value for value, other in scores if abs(other - offset) > tolerance), default=100)
        if 32 < error < 65 and alternate - error >= 4:
            # At the top/bottom clamp the renderer can settle between native pixel rows.
            # Recheck that candidate with fractional vertical alignment of the same ink.
            left, right = overlap_frames(before, after, offset)
            variants = (
                (cv2.addWeighted(left[:-1], 0.65, left[1:], 0.35, 0), right[:-1]),
                (left[:-1], cv2.addWeighted(right[:-1], 0.65, right[1:], 0.35, 0)),
                (cv2.addWeighted(left[1:], 0.65, left[:-1], 0.35, 0), right[1:]),
                (left[1:], cv2.addWeighted(right[1:], 0.65, right[:-1], 0.35, 0)),
            )
            error = min(value for value in [error, *(ink_error(*pair) for pair in variants)] if value is not None)
        if error <= 32 and alternate - error >= 4:
            return offset
    return None


def overlap_frames(before, after, offset):
    height = before.shape[0]
    return before[max(offset, 0):height + min(offset, 0)], after[max(-offset, 0):height - max(offset, 0)]


def ink_error(left, right):
    ink = np.minimum(left, right) < 190
    return float(cv2.absdiff(left, right)[ink].mean()) if np.count_nonzero(ink) >= 100 else None


@dataclass(frozen=True)
class Profile:
    method: str
    points_per_unit: float


def select_profile(probe, requested=None):
    """Use only a method verified in both directions in the authorized probe."""
    measurements = json.loads(probe.read_text(encoding="utf-8"))
    rankings = []
    for method in ("quartz", "pyautogui", "drag"):
        if requested is not None and method != requested:
            continue
        trials = [row for row in measurements if row["method"] == method]
        good = [row for row in trials if row["stable"] and row["shift_points"] is not None
                and row["shift_points"] * row["signed_request"] > 0]
        if sum(row["signed_request"] > 0 for row in good) < 2 or sum(row["signed_request"] < 0 for row in good) < 2:
            continue
        ratios = [abs(row["shift_points"] / row["signed_request"]) for row in good]
        gain = median(ratios)
        spread = median(abs(value - gain) for value in ratios) / gain
        rankings.append((-len(good) / len(trials), spread, median(row["settle_seconds"] for row in good),
                         method, gain))
    if not rankings:
        raise ValueError("实测记录中没有在正反两个方向稳定移动的方式。请先完成授权 Terminal 的滚动测试。")
    _, _, _, method, gain = min(rankings)
    return Profile(method, gain)


@dataclass(frozen=True)
class View:
    gray: np.ndarray
    top: int
    scale: float
    footer: int = 0

    @property
    def height(self):
        return self.gray.shape[0] - self.top

    @property
    def bottom(self):
        return self.gray.shape[0] - self.footer

    @property
    def visible_height(self):
        return self.bottom - self.top

    def content(self):
        width = self.gray.shape[1]
        return self.gray[self.top:self.bottom, round(width * 0.15):round(width * 0.85)]


class LiveReader:
    def __init__(self, config, viewer_top, source):
        if not Quartz.CGPreflightPostEventAccess():
            raise RuntimeError("当前进程没有发送鼠标事件的权限。请在已授权的 Terminal 中运行自动模式。")
        self.app = config["app"]
        self.viewer_top = viewer_top
        self.footer_height = config.get("collection", {}).get("trial", {}).get("footer_height", 0)
        if viewer_top == REFERENCE_VIEWER_TOP:
            self.footer_height = 0
        self.timeout = config["capture"]["timeout_seconds"]
        self.source = source
        self.fast_case_scroll = False
        self.timing = None
        self.last_screenshot_seconds = None
        pid = activate_practice_app(self.app, find_window, 3)
        self.window = find_window(self.app)
        self.guard = PracticeCapture(config, self.window, save_window_png, pid)
        pyautogui.FAILSAFE = True

    def frame(self):
        self.guard.require_foreground()
        if find_window(self.app) != self.window:
            raise RuntimeError("PDF 窗口位置或尺寸发生变化。")
        started = time.monotonic()
        capture = (self.window.id, self.app["bundle_id"], self.source, self.timeout)
        width, height = (save_window_png(*capture) if self.timing is None
                         else self.timing.call("screenshot", save_window_png, *capture))
        self.last_screenshot_seconds = time.monotonic() - started
        with Image.open(self.source) as image:
            scale = image.width / width
            top = round(self.viewer_top * scale)
            footer = round(self.footer_height * scale)
            reader_height = image.height - top - (footer if self.fast_case_scroll else 0)
            if abs(scale - image.height / height) > 0.02 or reader_height < 160 * scale:
                raise RuntimeError("PDF 阅读区尺寸或像素倍率无效。")
            return View(np.asarray(image.convert("L")), top, scale, footer=footer)

    def stable(self, previous=None):
        started = time.monotonic()
        last = None
        changed = previous is None
        consecutive = 0
        while time.monotonic() - started < 4.5:
            frame = self.frame()
            if previous is not None and (frame.scale != previous.scale or frame.gray.shape != previous.gray.shape):
                raise RuntimeError("滚动期间 PDF 渲染尺寸发生变化。")
            thumbnail = cv2.resize(frame.content(), (240, 192), interpolation=cv2.INTER_AREA)
            now = time.monotonic()
            changed = changed or not np.array_equal(frame.content(), previous.content())
            if last is None or not np.array_equal(last, thumbnail):
                same_since, consecutive = now, 1
            else:
                consecutive += 1
            last = thumbnail
            if (consecutive >= 3 and now - same_since >= SETTLE_SECONDS
                    and (changed or now - started >= 1.45)):
                return frame
            time.sleep(0.09)
        raise RuntimeError("滚动后未观察到足够的连续稳定帧。")

    def send(self, method, signed_units):
        self.guard.require_foreground()
        pyautogui.failSafeCheck()
        x = round(self.window.left + self.window.width * 0.72)
        footer = self.footer_height if self.fast_case_scroll else 0
        middle = self.window.top + (self.viewer_top + self.window.height - footer) / 2
        if method == "drag":
            y = round(middle + signed_units / 2)
        else:
            y = round(middle)
        pyautogui.moveTo(x, y, _pause=False)
        deadline = time.monotonic() + 0.6
        while max(abs(a - b) for a, b in zip(pyautogui.position(), (x, y))) > 2:
            if time.monotonic() >= deadline:
                raise RuntimeError("鼠标未到达 PDF 阅读区的输入位置。")
            time.sleep(0.025)
        self.guard.require_foreground()
        if method == "drag":
            try:
                pyautogui.mouseDown(button="left", _pause=False)
                pyautogui.dragTo(x, y - signed_units, duration=0.38, button="left", _pause=False, mouseDownUp=False)
            finally:
                # Release our button even if Ctrl+C or the fail-safe interrupted a drag.
                current = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
                release = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp,
                                                         current, Quartz.kCGMouseButtonLeft)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, release)
        elif method == "pyautogui":
            pyautogui.scroll(-signed_units, x=x, y=y, _pause=False)
        elif method == "quartz":
            event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, -signed_units)
            if event is None:
                raise RuntimeError("Quartz 未创建滚动事件。")
            Quartz.CGEventSetLocation(event, (x, y))
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        else:
            raise ValueError(f"未知滚动方式 {method}。")


def adjacent_paper(papers, anchor, position, target, scale):
    if anchor is None:
        paper = papers[0] if papers else None
        direction = -1 if paper is not None and not paper.top_edge else 1
        goal = target
    else:
        number, top, bottom = anchor
        direction = 1 if target > number else -1
        goal = number + direction
        slack = round(5 * scale)
        if direction > 0:
            paper = next((item for item in papers if item.box[1] + position >= bottom - slack), None)
        else:
            paper = next((item for item in reversed(papers) if item.box[3] + position <= top + slack), None)
    return paper, direction, goal


def plan_move(view, papers, anchor, position, target):
    """Choose the adjacent visible paper and bring its clipped edge into the viewport."""
    margin = round(max(8 * view.scale, 0.07 * view.height))
    step = round(0.29 * view.height)
    paper, direction, goal = adjacent_paper(papers, anchor, position, target, view.scale)
    if paper is None:
        return direction * step, False, goal
    _, top, _, bottom = paper.box
    if paper.top_edge and not paper.bottom_edge:
        desired = top - view.top - margin
    elif paper.bottom_edge and not paper.top_edge:
        desired = bottom - view.gray.shape[0] + margin
    elif paper.top_edge and paper.bottom_edge:
        raise RuntimeError("目标纸张四边已可见，但未取得可信的双语页码。")
    else:
        raise RuntimeError("目标纸张同时超出 PDF 阅读区上下边界。请缩小显示比例。")
    if abs(desired) < 3 * view.scale:
        raise RuntimeError("目标纸张靠近阅读区边界，当前缩放下无法安全定位整页。")
    requested = max(-step, min(step, desired))
    return requested, abs(desired) < step or desired * direction < 0, goal


def plan_viewport_move(view, papers, anchor, position, target):
    """Aim the observed paper edge inside the usable physical-pixel viewport."""
    step = round(0.29 * view.visible_height)
    minimum_guard = round(8 * view.scale)
    guard = max(minimum_guard, round(0.025 * view.visible_height))
    paper, direction, goal = adjacent_paper(papers, anchor, position, target, view.scale)
    if paper is None:
        return direction * step, False, goal
    _, top, _, bottom = paper.box
    if paper.top_edge and paper.bottom_edge:
        raise RuntimeError("目标纸张四边已可见，但未取得可信的双语页码。")
    if not paper.top_edge and not paper.bottom_edge:
        raise RuntimeError("目标纸张同时超出 PDF 阅读区上下边界。请缩小显示比例。")
    available = top - view.top if paper.top_edge else view.bottom - bottom
    minimum_step = round(3 * view.scale)
    # A clipped sheet with no room to move farther inside cannot be accepted.
    if available < minimum_guard + minimum_step:
        raise RuntimeError("目标纸张靠近有效阅读区边界，当前缩放下无法安全定位整页。")
    distance = available - min(guard, available - minimum_step)
    desired = distance if paper.top_edge else -distance
    return max(-step, min(step, desired)), abs(desired) < step or desired * direction < 0, goal


def needs_portrait_capture(view, papers):
    """Use vertical stitching when the first visible sheet cannot safely fit in the viewport."""
    if not papers:
        return False
    paper = papers[0]
    if not paper.top_edge or paper.bottom_edge:
        return False
    _, top, _, bottom = paper.box
    minimum_guard = round(8 * view.scale)
    guard = max(minimum_guard, round(0.025 * view.visible_height))
    return (top - view.top <= round(0.10 * view.visible_height)
            or (bottom - top) >= view.visible_height - 2 * guard)


class NoScrollProgress(RuntimeError):
    def __init__(self, view):
        super().__init__("滚动后实测位移为零。")
        self.view = view


class PortraitPaper:
    """Assemble the native rows of one PDF sheet from verified adjacent views."""

    def __init__(self):
        self.image = None
        self.bounds = None

    def add(self, image, paper, position):
        left, top, right, bottom = paper.box
        start, stop = position + top, position + bottom
        chunk = image.crop((0, top, image.width, bottom))
        if paper.top_edge:
            if self.bounds is not None:
                first_left, first_right, first_top = self.bounds
                if (left, right) != (first_left, first_right) or abs(first_top - start) > 2:
                    raise RuntimeError("上一张 PDF 的底边尚未核验，已出现另一张纸的顶边。")
                start, stop = first_top, first_top + chunk.height
            else:
                self.bounds = left, right, start
                self.image = chunk
        if self.bounds is None:
            return None
        orig_left, orig_right, orig_top = self.bounds
        old_stop = orig_top + self.image.height
        if (left, right) != (orig_left, orig_right) or start >= old_stop or stop <= orig_top:
            raise RuntimeError("PDF 合页的左右纸边或纵向重叠无法核验。")
        if stop > old_stop:
            overlap = old_stop - start
            if overlap < 48 or start < orig_top:
                raise RuntimeError("PDF 合页的相邻原图重叠不足。")
            a = np.asarray(self.image.crop((left, start - orig_top, right, self.image.height)).convert("L"))
            b = np.asarray(chunk.crop((left, 0, right, overlap)).convert("L"))
            # The viewport has independently passed measure_shift. Pick the
            # seam in a light row to keep text strokes on one source image.
            ink = np.count_nonzero(np.minimum(a, b) < 190, axis=1)
            middle = overlap // 2
            seam = min(range(overlap // 3, 2 * overlap // 3), key=lambda y: (ink[y], abs(y - middle)))
            joined = Image.new(image.mode, (image.width, stop - orig_top))
            joined.paste(self.image.crop((0, 0, image.width, start - orig_top + seam)))
            joined.paste(chunk.crop((0, seam, image.width, chunk.height)), (0, start - orig_top + seam))
            self.image = joined
        if not paper.bottom_edge:
            return None
        if abs(stop - orig_top - self.image.height) > 2:
            raise RuntimeError("PDF 合页高度与原图底边不一致。")
        complete = self.image, Paper((left, 0, right, self.image.height), True, True)
        self.image = self.bounds = None
        return complete


class Navigator:
    def __init__(self, session, profile, run_directory, *, fast_case_scroll=False, timing=None):
        self.session = session
        self.run_directory = run_directory
        self.profile = profile
        self.gain = profile.points_per_unit
        self.started = time.monotonic()
        self.anchor = None
        self.position = 0
        self.moves = []
        self.refinements = {}
        self.coarse_moves = {}
        self.saved = []
        self.status = "running"
        self.message = None
        self.fast_case_scroll = fast_case_scroll
        self.timing = timing if timing is not None else (PdfTiming() if fast_case_scroll else None)
        self.page_started = self.started
        self.page_timings = []
        self.inspect_count = 0
        self.home_position_seconds = None

    def motion_height(self, view):
        return view.visible_height if self.fast_case_scroll else view.height

    def report(self):
        atomic_json(self.run_directory / "navigation.json", {
            "method": self.profile.method, "initial_points_per_input_unit": self.profile.points_per_unit,
            "elapsed_seconds": round(time.monotonic() - self.started, 3), "status": self.status,
            "message": self.message, "moves": self.moves, "saved_order": self.saved,
            "missing_pages": self.session.missing, "max_refinements_per_page": MAX_REFINEMENTS,
            "strategy": "effective_viewport" if self.fast_case_scroll else "original",
            "forward_moves": sum(event["requested_px"] > 0 for event in self.moves),
            "reverse_moves": sum(event["requested_px"] < 0 for event in self.moves),
            "page_timings": self.page_timings, "viewport_inspections": self.inspect_count,
            "home_position_seconds": self.home_position_seconds,
            "timing": self.timing.snapshot() if self.timing is not None else None,
        })

    def inspect(self, source, view, request, first_check=None, *, papers=None, screenshot_seconds=None,
                sources=None):
        self.inspect_count += 1
        with Image.open(source) as image:
            audit = []
            if self.timing is None and papers is None:
                verified = list(self.session.identify(image, view.gray, view.top, view.scale, request))
            else:
                verified = list(self.session.identify(image, view.gray, view.top, view.scale, request,
                                                      papers=papers, audit=audit, timing=self.timing))
            if verified and self.session.expected_pages is None:
                self.session.confirm_total(verified[0].total)
            if self.home_position_seconds is None and any(page.number == 1 for page in verified):
                self.home_position_seconds = round(time.monotonic() - self.started, 6)
            if first_check is not None:
                first = next((page for page in verified if page.number == 1), None)
                if first is not None:
                    first_check(image, first, request)
                    first_check = None
            while first_check is None and not self.session.complete:
                target = (self.session.missing or [1])[0]
                current = next((page for page in verified if page.number == target), None)
                if current is None:
                    break
                if self.timing is None:
                    self.session.accept(source, image, current)
                else:
                    page = next((entry for entry in audit if entry["page"] == current.number
                                 and entry["box_window_px"] == current.box), {})
                    page.update(page=current.number,
                                location_through_verification_seconds=round(time.monotonic() - self.page_started, 6),
                                final_screenshot_seconds=screenshot_seconds, moves_through_this_page=len(self.moves))
                    if sources is not None:
                        page["native_source_frames"] = sources
                    self.session.accept(source, image, current, audit=page)
                    self.page_timings.append(page)
                    self.page_started = time.monotonic()
                self.saved.append(current.number)
            if verified and (first_check is not None or not self.session.complete):
                target = 1 if first_check is not None else self.session.missing[0]
                nearby = min(verified, key=lambda page: abs(page.number - target))
                self.anchor = (nearby.number, nearby.box[1] + self.position, nearby.box[3] + self.position)
            return first_check

    def adjusted(self, requested, refining, goal, view):
        if refining:
            previous = self.refinements.get(goal, 0)
            if previous >= MAX_REFINEMENTS:
                raise RuntimeError(f"第 {goal} 页已达到 {MAX_REFINEMENTS} 次定位微调上限。")
            self.refinements[goal] = previous + 1
            limit = round(self.motion_height(view) * 0.29 * 0.65**previous)
            return max(-limit, min(limit, requested))
        count = self.coarse_moves.get(goal, 0)
        if count >= MAX_MOVES_PER_PAGE:
            raise RuntimeError(f"第 {goal} 页已达到定位滚动上限。")
        self.coarse_moves[goal] = count + 1
        return requested

    def scroll(self, reader, view, goal, requested, refining, before_png):
        copyfile(reader.source, before_png)
        points = requested / view.scale
        units = max(1, round(abs(points) / self.gain))
        if self.profile.method == "drag":
            units = min(units, round(self.motion_height(view) / view.scale * 0.38))
        units *= 1 if points > 0 else -1
        started = time.monotonic()
        event = {"goal": goal, "method": self.profile.method, "phase": "refine" if refining else "coarse",
                 "viewport_height_px": self.motion_height(view),
                 "comparison_height_px": view.visible_height,
                 "scale": view.scale, "requested_px": requested, "requested_input_units": units,
                 "verification_retries": 0}
        self.moves.append(event)
        screenshots_before = self.timing.counts["screenshot"] if self.timing is not None else None

        def stable_after_drag():
            tick = time.monotonic()
            try:
                return reader.stable(view)
            finally:
                event["stable_wait_seconds"] = round(event.get("stable_wait_seconds", 0) + time.monotonic() - tick, 6)

        try:
            reader.send(self.profile.method, units)
            event["input_seconds"] = round(time.monotonic() - started, 6)
            after = stable_after_drag()
            tick = time.monotonic()
            shift = measure_shift(view.content(), after.content())
            event["overlap_check_seconds"] = round(time.monotonic() - tick, 6)
            if shift is None:
                event["verification_retries"] = 1
                after = stable_after_drag()
                tick = time.monotonic()
                shift = measure_shift(view.content(), after.content())
                event["overlap_check_seconds"] += round(time.monotonic() - tick, 6)
            event["verified_shift_px"] = shift
            if shift == 0:
                raise NoScrollProgress(after)
            if shift is None or shift * requested < 0:
                raise RuntimeError("滚动后无法可靠核验位移及方向。")
            event["verified_overlap_fraction"] = round(1 - abs(shift) / view.visible_height, 6)
            event["status"] = "verified"
            self.position += shift
            measured_gain = abs(shift / view.scale / units)
            if 0.35 * self.gain <= measured_gain <= 2.5 * self.gain:
                self.gain = 0.70 * self.gain + 0.30 * measured_gain
            return after
        except (OSError, ValueError, RuntimeError, pyautogui.FailSafeException, KeyboardInterrupt) as error:
            event.update(status="failed", message=str(error))
            raise
        finally:
            if screenshots_before is not None:
                event["screenshot_calls"] = self.timing.counts["screenshot"] - screenshots_before
            event["seconds"] = round(time.monotonic() - started, 3)

    def inspect_stationary_last(self, source, before, after, request, papers, paper_positions):
        total = self.session.expected_pages
        if (not self.fast_case_scroll or not before.footer or total is None or self.session.missing != [total]
                or self.anchor is None or self.anchor[0] != total - 1
                or not np.array_equal(before.gray, after.gray)):
            return False

        # A PDF can reach its real bottom with the final sheet extending into
        # the strip reserved for the question footer. Only recover a whole
        # sheet on the stationary frame, immediately after the verified anchor.
        previous_bottom = self.anchor[2] - self.position
        slack = round(5 * before.scale)
        if not any(paper.bottom_edge and abs(paper.box[3] - previous_bottom) <= slack for paper in papers):
            return False
        clipped = [paper.box[:3] for paper in papers if paper.top_edge and not paper.bottom_edge
                   and paper.box[1] >= previous_bottom and paper.box[3] == before.bottom]
        if len(clipped) != 1:
            return False
        full = paper_positions(after.gray, after.top, after.scale)
        candidates = [paper for paper in full if paper.top_edge and paper.bottom_edge
                      and paper.box[:3] == clipped[0] and paper.box[3] > before.bottom]
        if len(candidates) != 1:
            return False
        self.inspect(source, after, request, papers=candidates)
        if not self.session.complete:
            return False
        self.moves[-1].update(status="stationary_last_page", stationary_paper_box_px=candidates[0].box)
        return True

    def capture_portrait(self, reader, view, request, before, paper_positions, *, first_check):
        assembly = PortraitPaper()
        source = reader.source
        evidence = []
        last_bottom = None
        verified = 0
        while (first_check is not None or self.session.expected_pages is None
               or verified < self.session.expected_pages):
            papers = paper_positions(view.gray, view.top, view.scale, viewport_bottom=view.bottom)
            if not evidence and self.position == 0 and (not papers or not papers[0].top_edge):
                raise RuntimeError("參考資料 PDF 未在可核验的首页上边缘。请回到 PDF 开头再试。")
            raw = self.run_directory / f"frame-{len(self.moves):03d}.png"
            copyfile(source, raw)
            entry = {"file": raw.relative_to(self.session.directory).as_posix(),
                     "sha256": sha256(raw.read_bytes()).hexdigest(),
                     "scroll_position_px": self.position}
            evidence.append(entry)
            with Image.open(source) as image:
                for paper in papers:
                    bottom = self.position + paper.box[3]
                    if last_bottom is not None and bottom <= last_bottom + 2:
                        continue
                    if self.session.expected_pages is not None and verified == self.session.expected_pages:
                        raise RuntimeError("參考資料 PDF 已到双语页脚声明的末页，但下方仍出现纸面。")
                    if assembly.image is None and not paper.top_edge:
                        raise RuntimeError("參考資料 PDF 出现没有顶边证据的纸面，可能跳过了页面。")
                    complete = assembly.add(image, paper, self.position)
                    if complete is None:
                        continue
                    joined, box = complete
                    path = source.with_name("assembled-paper.png")
                    joined.save(path)
                    final = View(np.asarray(joined.convert("L")), 0, view.scale)
                    pages = self.session.identify(joined, final.gray, 0, view.scale, request, papers=[box])
                    actual, *others = list(pages) or [None]
                    if actual is None or others or actual.number != verified + 1:
                        raise RuntimeError("參考資料 PDF 纸边已齐，但双语页码缺失、重复或不连续。")
                    first_check = self.inspect(path, final, request, first_check, papers=[box], sources=list(evidence))
                    evidence = [entry]
                    last_bottom = bottom
                    verified = actual.number
            if first_check is None and verified == self.session.expected_pages and self.session.complete:
                return
            goal = verified + 1
            requested = self.adjusted(round(.27 * view.visible_height), False, goal, view)
            for attempt in range(2):
                try:
                    view = self.scroll(reader, view, goal, requested, False, before)
                    break
                except NoScrollProgress as stopped:
                    if attempt or not np.array_equal(view.gray, stopped.view.gray):
                        raise
                    if self.profile.method == "drag":
                        self.profile = Profile("quartz", 1)
                        self.gain = 1
                        self.moves[-1]["retry_reason"] = "unchanged_frame_try_quartz"
                    else:
                        self.moves[-1]["retry_reason"] = "unchanged_frame"
            self.report()

    def run(self, config, viewer_top, paper_positions, *, first_check=None):
        self.run_directory.mkdir(parents=True)
        with TemporaryDirectory(prefix="case-navigate-") as temporary:
            before = Path(temporary) / "before.png"
            source = Path(temporary) / "view.png"
            try:
                reader = LiveReader(config, viewer_top, source)
                reader.fast_case_scroll = self.fast_case_scroll
                reader.timing = self.timing
                request = make_request()
                view = reader.stable()
                if viewer_top == REFERENCE_VIEWER_TOP:
                    self.capture_portrait(reader, view, request, before, paper_positions, first_check=first_check)
                    self.status = "captured"
                    return
                initial_papers = (self.timing.call("paper_boundaries", paper_positions, view.gray, view.top,
                                                   view.scale, viewport_bottom=view.bottom)
                                  if self.fast_case_scroll else None)
                if self.fast_case_scroll and needs_portrait_capture(view, initial_papers):
                    self.capture_portrait(reader, view, request, before, paper_positions, first_check=first_check)
                    self.status = "captured"
                    return
                while first_check is not None or not self.session.complete:
                    if initial_papers is not None:
                        papers, initial_papers = initial_papers, None
                    else:
                        papers = (self.timing.call("paper_boundaries", paper_positions, view.gray, view.top,
                                                   view.scale, viewport_bottom=view.bottom)
                                  if self.fast_case_scroll else None)
                    first_check = self.inspect(source, view, request, first_check, papers=papers,
                                               screenshot_seconds=getattr(reader, "last_screenshot_seconds", None))
                    if first_check is None and self.session.complete:
                        break
                    target = 1 if first_check is not None else (self.session.missing or [1])[0]
                    if self.fast_case_scroll:
                        requested, refining, goal = plan_viewport_move(view, papers, self.anchor, self.position, target)
                    else:
                        if self.timing is None:
                            papers = paper_positions(view.gray, view.top, view.scale)
                        else:
                            papers = self.timing.call("paper_boundaries", paper_positions, view.gray, view.top, view.scale)
                        requested, refining, goal = plan_move(view, papers, self.anchor, self.position, target)
                    requested = self.adjusted(requested, refining, goal, view)
                    for attempt in range(2):
                        try:
                            view = self.scroll(reader, view, goal, requested, refining, before)
                        except NoScrollProgress as stopped:
                            if first_check is None and self.inspect_stationary_last(
                                    source, view, stopped.view, request, papers, paper_positions):
                                break
                            if (attempt or not self.fast_case_scroll
                                    or not np.array_equal(view.gray, stopped.view.gray)):
                                raise
                            self.moves[-1]["retry_reason"] = "unchanged_frame"
                            continue
                        break
                    if self.session.complete and first_check is None:
                        break
                    self.report()
                self.status = "captured"
            except (OSError, ValueError, RuntimeError, pyautogui.FailSafeException, KeyboardInterrupt) as error:
                self.status = "interrupted" if isinstance(error, (KeyboardInterrupt, pyautogui.FailSafeException)) else "paused"
                self.message = str(error) or "用户中断"
                for path in (before, source):
                    if path.exists():
                        copyfile(path, self.run_directory / path.name)
                raise
            finally:
                self.report()


def navigate(session, config, viewer_top, paper_positions, probe=None, *, first_check=None,
             fast_case_scroll=False, timing=None):
    # 140 logical points of drag moved the approved viewer by 120 logical points
    # in all six calibration trials. Each runtime move still measures the actual ratio.
    profile = select_profile(probe, "drag") if probe is not None else Profile("drag", 120 / 140)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = session.directory / "navigation" / run_id
    LOG.info("PDF 自动采集采用实测方式 %s。诊断目录 %s", profile.method, directory)
    Navigator(session, profile, directory, fast_case_scroll=fast_case_scroll,
              timing=timing or PdfTiming()).run(config, viewer_top, paper_positions, first_check=first_check)
