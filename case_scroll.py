"""Closed-loop navigation for the case PDF viewport."""

from dataclasses import dataclass
from datetime import datetime, timezone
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

from atomic_files import atomic_json
from estate_scraper import find_window, save_window_png
from practice_capture import PracticeCapture, activate_practice_app
from vision_ocr import make_request


LOG = logging.getLogger("case_reader")
MAX_REFINEMENTS = 5
MAX_MOVES_PER_PAGE = 12
SETTLE_SECONDS = 0.42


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

    def content(self):
        width = self.gray.shape[1]
        bottom = self.gray.shape[0] - self.footer
        return self.gray[self.top:bottom, round(width * 0.15):round(width * 0.85)]


class LiveReader:
    def __init__(self, config, viewer_top, source):
        if not Quartz.CGPreflightPostEventAccess():
            raise RuntimeError("当前进程没有发送鼠标事件的权限。请在已授权的 Terminal 中运行自动模式。")
        self.app = config["app"]
        self.viewer_top = viewer_top
        self.footer_height = config.get("collection", {}).get("trial", {}).get("footer_height", 0)
        self.timeout = config["capture"]["timeout_seconds"]
        self.source = source
        pid = activate_practice_app(self.app, find_window, 3)
        self.window = find_window(self.app)
        self.guard = PracticeCapture(config, self.window, save_window_png, pid)
        pyautogui.FAILSAFE = True

    def frame(self):
        self.guard.require_foreground()
        if find_window(self.app) != self.window:
            raise RuntimeError("PDF 窗口位置或尺寸发生变化。")
        width, height = save_window_png(self.window.id, self.app["bundle_id"], self.source, self.timeout)
        with Image.open(self.source) as image:
            scale = image.width / width
            top = round(self.viewer_top * scale)
            footer = round(self.footer_height * scale)
            if abs(scale - image.height / height) > 0.02 or image.height - top < 160 * scale:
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
        middle = self.window.top + (self.viewer_top + self.window.height) / 2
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


def plan_move(view, papers, anchor, position, target):
    """Choose the adjacent visible paper and bring its clipped edge into the viewport."""
    margin = round(max(8 * view.scale, 0.07 * view.height))
    step = round(0.29 * view.height)
    if anchor is None:
        paper = papers[0] if papers else None
        direction = -1 if paper is not None and not paper.top_edge else 1
        goal = target
    else:
        number, top, bottom = anchor
        direction = 1 if target > number else -1
        goal = number + direction
        slack = round(5 * view.scale)
        if direction > 0:
            paper = next((item for item in papers if item.box[1] + position >= bottom - slack), None)
        else:
            paper = next((item for item in reversed(papers) if item.box[3] + position <= top + slack), None)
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


class Navigator:
    def __init__(self, session, profile, run_directory):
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

    def report(self):
        atomic_json(self.run_directory / "navigation.json", {
            "method": self.profile.method, "initial_points_per_input_unit": self.profile.points_per_unit,
            "elapsed_seconds": round(time.monotonic() - self.started, 3), "status": self.status,
            "message": self.message, "moves": self.moves, "saved_order": self.saved,
            "missing_pages": self.session.missing, "max_refinements_per_page": MAX_REFINEMENTS,
        })

    def inspect(self, source, view, request, first_check=None):
        with Image.open(source) as image:
            verified = list(self.session.identify(image, view.gray, view.top, view.scale, request))
            if verified and self.session.expected_pages is None:
                self.session.confirm_total(verified[0].total)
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
                self.session.accept(source, image, current)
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
            limit = round(view.height * 0.29 * 0.65**previous)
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
            units = min(units, round(view.height / view.scale * 0.38))
        units *= 1 if points > 0 else -1
        started = time.monotonic()
        event = {"goal": goal, "phase": "refine" if refining else "coarse", "viewport_height_px": view.height,
                 "scale": view.scale, "requested_px": requested, "requested_input_units": units,
                 "verification_retries": 0}
        self.moves.append(event)
        try:
            reader.send(self.profile.method, units)
            after = reader.stable(view)
            shift = measure_shift(view.content(), after.content())
            if shift is None:
                event["verification_retries"] = 1
                after = reader.stable(view)
                shift = measure_shift(view.content(), after.content())
            event["verified_shift_px"] = shift
            if shift == 0:
                raise RuntimeError("滚动后实测位移为零。")
            if shift is None or shift * requested < 0:
                raise RuntimeError("滚动后无法可靠核验位移及方向。")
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
            event["seconds"] = round(time.monotonic() - started, 3)

    def run(self, config, viewer_top, paper_positions, *, first_check=None):
        self.run_directory.mkdir(parents=True)
        with TemporaryDirectory(prefix="case-navigate-") as temporary:
            before = Path(temporary) / "before.png"
            source = Path(temporary) / "view.png"
            try:
                reader = LiveReader(config, viewer_top, source)
                request = make_request()
                view = reader.stable()
                while first_check is not None or not self.session.complete:
                    first_check = self.inspect(source, view, request, first_check)
                    if first_check is None and self.session.complete:
                        break
                    target = 1 if first_check is not None else (self.session.missing or [1])[0]
                    papers = paper_positions(view.gray, view.top, view.scale)
                    requested, refining, goal = plan_move(view, papers, self.anchor, self.position, target)
                    requested = self.adjusted(requested, refining, goal, view)
                    view = self.scroll(reader, view, goal, requested, refining, before)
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


def navigate(session, config, viewer_top, paper_positions, probe=None, *, first_check=None):
    # 140 logical points of drag moved the approved viewer by 120 logical points
    # in all six calibration trials. Each runtime move still measures the actual ratio.
    profile = select_profile(probe, "drag") if probe is not None else Profile("drag", 120 / 140)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = session.directory / "navigation" / run_id
    LOG.info("PDF 自动采集采用实测方式 %s。诊断目录 %s", profile.method, directory)
    Navigator(session, profile, directory).run(config, viewer_top, paper_positions, first_check=first_check)
