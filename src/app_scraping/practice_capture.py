from datetime import datetime
import logging
import math
from pathlib import Path
import tempfile
import time

import AppKit
from Foundation import NSDate, NSRunLoop
import Quartz
import pyautogui


LOG = logging.getLogger("estate_scraper")


def matches_app(app, bundle_id, pid):
    return app is not None and (app.bundleIdentifier() == bundle_id or app.processIdentifier() == pid)


def describe_app(app):
    if app is None:
        return "名称=未知，Bundle ID=未知，PID=未知"
    return f"名称={app.localizedName() or '未知'}，Bundle ID={app.bundleIdentifier() or '未知'}，PID={app.processIdentifier()}"


def wait_for_foreground(workspace, bundle_id, pid, deadline):
    run_loop = NSRunLoop.currentRunLoop()
    while True:
        actual = workspace.frontmostApplication()
        remaining = deadline - time.monotonic()
        if matches_app(actual, bundle_id, pid) or remaining <= 0:
            return actual
        # AppKit refreshes activation state as the main run loop advances.
        run_loop.runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(min(remaining, 0.05)))


def activate_practice_app(app_config, find_window, timeout):
    bundle_id = app_config["bundle_id"]
    workspace = AppKit.NSWorkspace.sharedWorkspace()
    running = AppKit.NSRunningApplication.runningApplicationsWithBundleIdentifier_(bundle_id)
    if not running:
        raise RuntimeError(
            f"请先打开「{app_config['window_title']}」的练习题。实际前台 {describe_app(workspace.frontmostApplication())}。"
        )
    if len(running) == 1:
        target = running[0]
    else:
        window = find_window(app_config)
        infos = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionIncludingWindow, window.id) or ()
        owner_pid = next((info["kCGWindowOwnerPID"] for info in infos if info["kCGWindowNumber"] == window.id), None)
        target = next((app for app in running if app.processIdentifier() == owner_pid), None)
        if target is None:
            raise RuntimeError(f"无法确定练习窗口所属的进程。实际前台 {describe_app(workspace.frontmostApplication())}。")

    pid = target.processIdentifier()
    if matches_app(workspace.frontmostApplication(), bundle_id, pid):
        return pid

    deadline = time.monotonic() + timeout
    if target.activateWithOptions_(0):
        actual = wait_for_foreground(workspace, bundle_id, pid, min(deadline, time.monotonic() + 0.4))
        if matches_app(actual, bundle_id, pid):
            return pid

    url = target.bundleURL()
    if url is not None:
        configuration = AppKit.NSWorkspaceOpenConfiguration.configuration()
        configuration.setActivates_(True)
        configuration.setCreatesNewApplicationInstance_(False)
        workspace.openApplicationAtURL_configuration_completionHandler_(url, configuration, None)
    actual = wait_for_foreground(workspace, bundle_id, pid, deadline)
    if not matches_app(actual, bundle_id, pid):
        raise RuntimeError(f"未能激活目标 App（Bundle ID={bundle_id}，PID={pid}）。实际前台 {describe_app(actual)}。")
    return pid


class PracticeCapture:
    def __init__(self, config, window, save_window_png, app_pid):
        self.window = window
        self.app_config = config["app"]
        self.app_pid = app_pid
        self.capture_settings = config["capture"]
        self.scroll_layout = config.get("collection", {}).get("trial", {})
        self.save_window_png = save_window_png

    def require_foreground(self):
        actual = AppKit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if not matches_app(actual, self.app_config["bundle_id"], self.app_pid):
            raise RuntimeError(f"练习窗口已失去前台焦点。实际前台 {describe_app(actual)}。")

    def click(self, x, y):
        window = self.window
        screen_x = round(window.left + x)
        screen_y = round(window.top + y)
        if not (window.left <= screen_x < window.left + window.width
                and window.top <= screen_y < window.top + window.height):
            raise ValueError("点击位置超出练习窗口。")
        self.require_foreground()
        pyautogui.click(screen_x, screen_y, _pause=False)

    def scroll(self, distance, *, method="quartz", point=None):
        self.require_foreground()
        window = self.window
        top = self.scroll_layout.get("header_height", 130)
        bottom = window.height - self.scroll_layout.get("footer_height", 49)
        local_x, local_y = (window.width / 2, (top + bottom) / 2) if point is None else point
        if not (0 <= local_x < window.width and top <= local_y < bottom):
            raise ValueError("滚动位置超出练习内容区域。")
        x, y = round(window.left + local_x), round(window.top + local_y)
        pyautogui.moveTo(x, y, _pause=False)
        pyautogui.failSafeCheck()
        if method == "pyautogui":
            pyautogui.scroll(-distance, x=x, y=y, _pause=False)
            return
        if method == "drag":
            end_y = y - distance
            if not (window.top + top <= end_y < window.top + bottom):
                raise ValueError("拖动终点超出练习内容区域。")
            deadline = time.monotonic() + 0.6
            while max(abs(a - b) for a, b in zip(pyautogui.position(), (x, y))) > 2:
                if time.monotonic() >= deadline:
                    raise RuntimeError("鼠标未到达题干拖动起点。")
                time.sleep(0.025)
            self.require_foreground()
            try:
                pyautogui.mouseDown(button="left", _pause=False)
                pyautogui.dragTo(x, end_y, duration=0.6, button="left", _pause=False, mouseDownUp=False)
                # Dampen momentum before releasing, so the next frame still overlaps.
                time.sleep(0.16)
            finally:
                current = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
                release = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp,
                                                         current, Quartz.kCGMouseButtonLeft)
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, release)
            return
        event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, -distance)
        if event is None:
            raise RuntimeError("Quartz 未能创建滚动事件。")
        Quartz.CGEventSetLocation(event, (x, y))
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def collect_practice(config, config_dir, find_window, save_window_png, question_number=None, count=1, *,
                     with_ocr=False, ocr_output=None, cp950_review=None):
    if type(count) is not int or count < 1:
        raise ValueError("--count 必须是正整数。")
    if question_number is not None and question_number < 1:
        raise ValueError("--question 必须填写当前题目的正整数题号。")
    settings = config["collection"]
    activation_timeout = settings.get("activation_timeout_seconds", 3)
    for key, value in (("activation_timeout_seconds", activation_timeout),
                       ("answer_wait_seconds", settings["answer_wait_seconds"])):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"collection.{key} 必须是大于或等于零的秒数。")
    wait_range = settings.get("answer_wait_range_seconds")
    if wait_range is not None and (
        not isinstance(wait_range, (list, tuple)) or len(wait_range) != 2
        or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in wait_range)
        or wait_range[0] > wait_range[1]
    ):
        raise ValueError("collection.answer_wait_range_seconds 须为 null 或按升序填写两个非负秒数。")

    root = config_dir / config["capture"]["directory"]
    from .practice_trial import collect_trial

    def create_run():
        root.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("trial-%Y%m%d-%H%M%S-")
        return Path(tempfile.mkdtemp(prefix=prefix, dir=root))

    def capture(pipeline=None):
        app = config["app"]
        app_pid = activate_practice_app(app, find_window, activation_timeout)
        window = find_window(app)
        practice = PracticeCapture(config, window, save_window_png, app_pid)
        run = pipeline.captures if pipeline else create_run()
        collect_trial(practice, settings, run, question_number, count,
                      on_ready=pipeline.submit if pipeline else None, check=pipeline.check if pipeline else None)

    if with_ocr:
        from .pipeline import run_pipeline

        limits = config.get("pipeline", {})
        run = create_run()
        output = ocr_output or config_dir / "data" / "trials" / f"pipeline-{run.name}"
        run_pipeline(run, output, settings["trial"], capture, live=True, cp950_review=cp950_review,
                     scale=limits.get("pixel_scale", 2), reserve_mib=limits.get("min_free_mib", 512),
                     max_rss_mib=limits.get("max_rss_mib", 2048), stall_seconds=limits.get("stall_seconds", 60))
    else:
        capture()
