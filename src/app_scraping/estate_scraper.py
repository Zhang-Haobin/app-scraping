import argparse
from dataclasses import dataclass
import fcntl
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import re
import sys
import tempfile
from threading import Event
import time

import AppKit
from Foundation import NSURL
from PIL import Image
import Quartz
import ScreenCaptureKit
import pyautogui
import yaml

from .paths import PROJECT_ROOT as PROJECT_DIR


LOG = logging.getLogger("estate_scraper")


@dataclass(frozen=True)
class Window:
    id: int
    left: int
    top: int
    width: int
    height: int


def seconds(value, key, *, allow_zero=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{key} 必须是有效的秒数。")
    if value < 0 or (value == 0 and not allow_zero):
        comparison = "大于或等于" if allow_zero else "大于"
        raise ValueError(f"{key} 必须{comparison}零。")
    return value


def display_size():
    width, height = pyautogui.size()
    if width <= 0 or height <= 0:
        raise RuntimeError("当前进程看不到 Mac 显示器。请从已登录的 macOS 桌面会话运行。")
    return width, height


def find_window(app):
    if not Quartz.CGPreflightScreenCaptureAccess():
        raise RuntimeError("请在系统设置的「屏幕与系统音频录制」中授权运行脚本的应用。")

    processes = AppKit.NSRunningApplication.runningApplicationsWithBundleIdentifier_(app["bundle_id"])
    pids = {process.processIdentifier() for process in processes}
    if not pids:
        raise RuntimeError(f"请先打开「{app['window_title']}」并进入练习题。")

    filters = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    windows = Quartz.CGWindowListCopyWindowInfo(filters, Quartz.kCGNullWindowID) or ()
    candidates = [
        window for window in windows
        if window["kCGWindowOwnerPID"] in pids and window["kCGWindowLayer"] == 0
    ]
    matches = [window for window in candidates if window.get("kCGWindowName") == app["window_title"]]
    if not matches and len(candidates) == 1 and not candidates[0].get("kCGWindowName"):
        matches = candidates
    if len(matches) != 1:
        raise RuntimeError(f"无法唯一定位「{app['window_title']}」的窗口。请显示一个练习窗口。")

    match = matches[0]
    bounds = match["kCGWindowBounds"]
    return Window(match["kCGWindowNumber"], bounds["X"], bounds["Y"], bounds["Width"], bounds["Height"])


def log_bounds(window):
    LOG.info(
        "窗口左上角 (%g, %g)，右下边界 (%g, %g)，大小 %g×%g 逻辑点",
        window.left, window.top, window.left + window.width, window.top + window.height,
        window.width, window.height,
    )


def inspect_environment(config):
    LOG.info("Python %s，解释器 %s", sys.version.split()[0], sys.executable)
    LOG.info("屏幕录制权限 %s", "可用" if Quartz.CGPreflightScreenCaptureAccess() else "待授权")
    LOG.info("鼠标控制权限 %s", "可用" if Quartz.CGPreflightPostEventAccess() else "待授权")
    LOG.info("PyAutoGUI 主屏幕 %d×%d 逻辑点", *display_size())
    log_bounds(find_window(config["app"]))


def show_coordinates(config, once):
    LOG.info("PyAutoGUI 主屏幕 %d×%d 逻辑点", *display_size())
    window = find_window(config["app"])
    log_bounds(window)
    interval = seconds(config["calibration"]["refresh_seconds"], "calibration.refresh_seconds")
    LOG.info("移动鼠标查看坐标，按 Ctrl+C 退出。窗口位置或大小改变后重新运行此命令。")
    try:
        while True:
            x, y = pyautogui.position()
            relative_x, relative_y = x - window.left, y - window.top
            coordinates = f"屏幕 ({x}, {y})"
            if 0 <= relative_x < window.width and 0 <= relative_y < window.height:
                coordinates += f"  窗口内 ({relative_x:g}, {relative_y:g})"
            print(f"\r{coordinates:<64}", end="", flush=True)
            if once:
                return
            time.sleep(interval)
    finally:
        print()


def test_mouse(settings):
    width, height = display_size()
    target = settings["target"]
    if not isinstance(target, list) or len(target) != 2 or any(type(coord) is not int for coord in target):
        raise ValueError("mouse_test.target 应为两个整数 [x, y]。")
    x, y = target
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("mouse_test.target 必须在主屏幕内。")

    duration = seconds(settings["duration_seconds"], "mouse_test.duration_seconds", allow_zero=True)
    LOG.info("鼠标当前位置 %s，测试目标 (%d, %d)", tuple(pyautogui.position()), x, y)
    pyautogui.moveTo(x, y, duration=duration)
    actual = tuple(pyautogui.position())
    if actual != (x, y):
        if not Quartz.CGPreflightPostEventAccess():
            raise RuntimeError("鼠标未到达目标。请在系统设置的「辅助功能」中授权运行脚本的应用。")
        raise RuntimeError(f"移动后实际位置为 {actual}，未到达设置的目标 ({x}, {y})。")
    LOG.info("鼠标已到达 %s", actual)


def wait_for_screen_capture(start, timeout):
    done = Event()
    result = []

    def complete(value, error):
        result.append((value, error))
        done.set()

    start(complete)
    if not done.wait(timeout):
        raise TimeoutError("等待 macOS 窗口截图超时。")
    value, error = result[0]
    if error is not None:
        raise RuntimeError(f"macOS 窗口截图失败。{error.localizedDescription()}")
    if value is None:
        raise RuntimeError("macOS 没有返回可用的窗口图像。")
    return value


def save_window_png(window_id, bundle_id, path, timeout):
    # Initialize the WindowServer connection for the command-line process.
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyProhibited)

    get_content = ScreenCaptureKit.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_
    content = wait_for_screen_capture(
        lambda complete: get_content(True, True, complete),
        timeout,
    )
    target = next((item for item in content.windows() if item.windowID() == window_id), None)
    owner = target.owningApplication() if target is not None else None
    if owner is None or owner.bundleIdentifier() != bundle_id:
        raise RuntimeError("练习窗口已离开可截图列表。请重新显示窗口后再试。")

    window_filter = ScreenCaptureKit.SCContentFilter.alloc().initWithDesktopIndependentWindow_(target)
    size = window_filter.contentRect().size
    scale = window_filter.pointPixelScale()
    settings = ScreenCaptureKit.SCStreamConfiguration.new()
    settings.setWidth_(round(size.width * scale))
    settings.setHeight_(round(size.height * scale))
    settings.setShowsCursor_(False)
    settings.setIgnoreShadowsSingleWindow_(True)
    image = wait_for_screen_capture(
        lambda complete: ScreenCaptureKit.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
            window_filter, settings, complete
        ),
        timeout,
    )
    output = Quartz.CGImageDestinationCreateWithURL(NSURL.fileURLWithPath_(str(path)), "public.png", 1, None)
    if output is None:
        raise RuntimeError(f"无法创建 PNG 文件 {path}。")
    Quartz.CGImageDestinationAddImage(output, image, None)
    if not Quartz.CGImageDestinationFinalize(output):
        raise RuntimeError(f"保存 PNG 失败 {path}。")
    return size.width, size.height


def crop_box(region, window_size, image):
    if not isinstance(region, list) or len(region) != 4 or any(type(coord) is not int for coord in region):
        raise ValueError("capture.region 应为四个整数 [左, 上, 右, 下] 或 null。")
    left, top, right, bottom = region
    width, height = window_size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("capture.region 必须完全位于当前窗口内，并且宽高都大于零。")
    scale_x = image.width / width
    scale_y = image.height / height
    return (
        math.floor(left * scale_x), math.floor(top * scale_y),
        math.ceil(right * scale_x), math.ceil(bottom * scale_y),
    )


def capture_window(config, config_dir, group):
    if not re.fullmatch(r"[\w-]+", group):
        raise ValueError("截图分组名只接受字母、数字、下划线和连字符。")
    display_size()
    settings = config["capture"]
    wait = seconds(settings["wait_seconds"], "capture.wait_seconds", allow_zero=True)
    timeout = seconds(settings["timeout_seconds"], "capture.timeout_seconds")
    time.sleep(wait)
    app = config["app"]
    window = find_window(app)
    log_bounds(window)

    destination = (config_dir / settings["directory"] / group).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=destination) as temp_dir:
        staging = Path(temp_dir)
        raw_path = staging / "window.png"
        window_size = save_window_png(window.id, app["bundle_id"], raw_path, timeout)

        with Image.open(raw_path) as image:
            if all(low == high for low, high in image.convert("RGB").getextrema()):
                raise RuntimeError("截图为纯色。请确认练习题窗口可见并检查屏幕录制权限。")
            LOG.info("截图为 %d×%d 像素", *image.size)
            if settings["region"] is not None:
                image.crop(crop_box(settings["region"], window_size, image)).save(staging / "region.png")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        saved = staging.rename(destination / f"{stamp}-{staging.name.removeprefix('.capture-')}")

    LOG.info("原始截图 %s", saved / "window.png")
    if settings["region"] is not None:
        LOG.info("区域截图 %s", saved / "region.png")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("必须是正整数。")
    return number


def main():
    parser = argparse.ArgumentParser(description="「10分鐘地產」窗口截图与坐标校准")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="检查屏幕、权限和窗口位置")
    coords = commands.add_parser("coords", help="显示鼠标的屏幕坐标和窗口内坐标")
    coords.add_argument("--once", action="store_true", help="采样一次后退出")
    commands.add_parser("move-test", help="用 PyAutoGUI 移动一次鼠标")
    capture = commands.add_parser("capture", help="拍摄当前 App 窗口一次")
    capture.add_argument("--group", default="preview", help="同一道题的截图使用相同分组名")
    scroll_test = commands.add_parser("scroll-test", help="单独测试向下滚动并保存前后截图")
    scroll_test.add_argument("--method", choices=("pyautogui", "quartz", "drag"), default="pyautogui")
    collect = commands.add_parser("collect", help="从当前练习题开始连续采集指定题数")
    collect.add_argument("--question", type=int, help="可选的原始起始题号提示，OCR 不符时记录日志")
    collect.add_argument("--count", type=positive_int, default=1, help="采集题数，默认 1")
    collect.add_argument("--with-ocr", action="store_true", help="采集期间启动单个后台 OCR Worker")
    collect.add_argument("--ocr-output", type=Path, help="流水线状态和导出目录")
    collect.add_argument("--cp950-review", type=Path, help="仅用于流水线 CP950 导出的核验记录")
    args = parser.parse_args()
    if args.command == "collect" and (args.ocr_output or args.cp950_review) and not args.with_ocr:
        parser.error("--ocr-output 和 --cp950-review 须与 --with-ocr 搭配。")

    try:
        log_dir = PROJECT_DIR / "data" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / "estate_scraper.log", encoding="utf-8")],
        )
        config_path = args.config.resolve()
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise ValueError("config.yaml 必须包含键值配置。")
        pyautogui.FAILSAFE = True

        if args.command == "doctor":
            inspect_environment(config)
        elif args.command == "coords":
            show_coordinates(config, args.once)
        elif args.command == "move-test":
            test_mouse(config["mouse_test"])
        elif args.command == "capture":
            capture_window(config, config_path.parent, args.group)
        elif args.command in ("collect", "scroll-test"):
            with (log_dir / ".collect.lock").open("a") as run_lock:
                try:
                    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("已有采集或滚动测试在运行。") from None
                if args.command == "scroll-test":
                    from .scroll_diagnostic import run_scroll_test

                    run_scroll_test(config, config_path.parent, find_window, save_window_png, args.method)
                else:
                    from .practice_capture import collect_practice

                    collect_practice(config, config_path.parent, find_window, save_window_png, args.question, args.count,
                                     with_ocr=args.with_ocr, ocr_output=args.ocr_output, cp950_review=args.cp950_review)
    except (KeyboardInterrupt, pyautogui.FailSafeException):
        LOG.warning("操作已停止。")
        return 130
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, yaml.YAMLError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
