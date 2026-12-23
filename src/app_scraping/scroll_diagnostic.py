from datetime import datetime
import logging
from pathlib import Path
import tempfile
import time

from PIL import Image, ImageChops
import Quartz
import pyautogui

from .practice_capture import PracticeCapture, activate_practice_app


LOG = logging.getLogger("estate_scraper")


def report_content_change(before_path, after_path, window, top, bottom):
    with Image.open(before_path) as before, Image.open(after_path) as after:
        if before.size != after.size:
            LOG.warning("两张截图的尺寸不同，请对照原图确认滚动结果。")
            return
        sx, sy = before.width / window.width, before.height / window.height
        center = window.width / 2
        half_width = min(200, center - 4)
        box = (
            round((center - half_width) * sx), round(top * sy),
            round((center + half_width) * sx), round(bottom * sy),
        )
        diff = ImageChops.difference(before.crop(box).convert("L"), after.crop(box).convert("L"))
        pixels = diff.width * diff.height
        changed = pixels - diff.histogram()[0]
        if changed:
            LOG.info("中央内容区有 %.2f%% 的像素亮度发生变化。对照两张图中同一行文字的位置确认位移。",
                     100 * changed / pixels)
        else:
            LOG.warning("滚动前后中央内容区的像素亮度相同。")


def run_scroll_test(config, config_dir, find_window, save_window_png, method):
    app = config["app"]
    collection = config["collection"]
    app_pid = activate_practice_app(app, find_window, collection.get("activation_timeout_seconds", 3))
    window = find_window(app)
    practice = PracticeCapture(config, window, save_window_png, app_pid)

    layout = collection.get("trial", {})
    top = layout.get("header_height", 130)
    bottom = window.height - layout.get("footer_height", 49)
    if bottom - top < 100:
        raise RuntimeError("练习窗口的可滚动内容区过小。")
    x = round(window.left + window.width / 2)
    y = round(window.top + (top + bottom) / 2)
    distance = min(220, round((bottom - top) * 0.32))

    practice.require_foreground()
    pyautogui.moveTo(x, y, _pause=False)
    deadline = time.monotonic() + 0.5
    while True:
        actual = tuple(pyautogui.position())
        if abs(actual[0] - x) <= 2 and abs(actual[1] - y) <= 2:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"鼠标未到达内容区中央。目标屏幕坐标 ({x}, {y})，实际位置 {actual}。")
        time.sleep(0.025)
    LOG.info("鼠标已到达可滚动内容区中央。窗口内 (%g, %g)，实际屏幕位置 %s",
             actual[0] - window.left, actual[1] - window.top, actual)

    capture_settings = config["capture"]
    root = config_dir / capture_settings["directory"]
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(tempfile.mkdtemp(prefix=f"scroll-test-{method}-{stamp}-", dir=root))
    before_path = folder / "before.png"
    after_path = folder / "after.png"
    save_window_png(window.id, app["bundle_id"], before_path, capture_settings["timeout_seconds"])
    LOG.info("滚动前原图 %s", before_path)

    practice.require_foreground()
    current_x, current_y = pyautogui.position()
    if abs(current_x - x) > 2 or abs(current_y - y) > 2:
        raise RuntimeError("截图期间鼠标已离开测试点，请重新运行滚动测试。")
    pyautogui.failSafeCheck()
    if method == "pyautogui":
        LOG.info("发送 PyAutoGUI 向下滚轮 8 格。")
        pyautogui.scroll(-8, x=x, y=y, _pause=False)
    elif method == "quartz":
        LOG.info("发送 Quartz 向下像素滚轮事件，距离 %d。", distance)
        event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, -distance)
        if event is None:
            raise RuntimeError("Quartz 未能创建滚动事件。")
        Quartz.CGEventSetLocation(event, (x, y))
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
    else:
        LOG.info("用鼠标左键从内容区中央向上拖动 %d 个逻辑点。", distance)
        pyautogui.dragTo(x, y - distance, duration=0.4, button="left", _pause=False)

    time.sleep(capture_settings["wait_seconds"])
    save_window_png(window.id, app["bundle_id"], after_path, capture_settings["timeout_seconds"])
    LOG.info("滚动后原图 %s", after_path)
    report_content_change(before_path, after_path, window, top, bottom)
