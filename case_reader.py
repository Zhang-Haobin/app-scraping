"""Capture complete PDF pages while an operator scrolls the case viewer."""

import argparse
import fcntl
from hashlib import sha256
import json
import logging
import math
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
import time
import unicodedata

import cv2
import numpy as np
from PIL import Image
import yaml

from atomic_files import atomic_json
from estate_scraper import PROJECT_DIR, find_window, save_window_png
from vision_ocr import make_request, recognize_pixels


LOG = logging.getLogger("case_reader")
CHINESE_FOOTER = re.compile(r"第\s*([0-9]+)\s*[頁页][\s,、，]*共\s*([0-9]+)\s*[頁页]")
# At screen resolution Vision can read the O in the fixed word OF as zero.
# Only the delimiter has this allowance. Both page numbers must match unchanged.
ENGLISH_FOOTER = re.compile(r"(?<![A-Z0-9])PAGE\s*([0-9]+)\s*[O0]\s*F\s*([0-9]+)(?![A-Z0-9])")
FOOTER_CONFIDENCE = 0.30
POLL_SECONDS = 0.25
STABLE_SECONDS = 0.5
VIEWER_TOP_POINTS = 168


def find_paper(gray, viewport_top, scale):
    """Find white rectangles bordered on all four sides by the viewer's gray gutter."""
    height, width = gray.shape
    margin = max(3, round(4 * scale))
    if not 0 <= viewport_top < height - 2 * margin:
        return []
    viewport = gray[viewport_top:]
    # Bridge ink and antialiasing in the candidate mask only. Preserve the source pixels.
    kernel_size = 2 * max(1, round(1.5 * scale)) + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    white = cv2.morphologyEx((viewport >= 249).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        top = y + viewport_top
        right, bottom = x + w, top + h
        if (w < 0.24 * width or h < 0.25 * height or not 0.52 <= w / h <= 2.05
                or cv2.contourArea(contour) < 0.90 * w * h):
            continue
        if x < margin or y < margin or right + margin > width or bottom + margin > height:
            continue
        # Skip the shadow nearest the boundary by measuring the outer half of the gutter.
        offset = margin // 2
        side_y = slice(top + margin, bottom - margin)
        side_x = slice(x + margin, right - margin)
        gutters = (
            gray[side_y, x - margin:x - offset],
            gray[side_y, right + offset:right + margin],
            gray[top - margin:top - offset, side_x],
            gray[bottom + offset:bottom + margin, side_x],
        )
        if all(np.mean((strip >= 185) & (strip <= 248)) >= 0.78 for strip in gutters):
            boxes.append((x, top, right, bottom))
    return sorted(boxes, key=lambda box: box[1])


def footer_numbers(reading):
    """Require one unambiguous number/total pair, independently supported in both languages."""
    text = " ".join(line["text"] for line in reading["lines"] if line["confidence"] >= FOOTER_CONFIDENCE)
    text = unicodedata.normalize("NFKC", text).upper()
    zh = {tuple(map(int, match)) for match in CHINESE_FOOTER.findall(text)}
    en = {tuple(map(int, match)) for match in ENGLISH_FOOTER.findall(text)}
    if zh == en and len(zh) == 1:
        current, total = next(iter(zh))
        if 1 <= current <= total:
            return current, total
    return None


def inspect_footer(page, request):
    width, height = page.size
    box = (0, round(0.86 * height), width, height)
    footer = page.crop(box)
    enlarged = footer.resize((footer.width * 2, footer.height * 2), Image.Resampling.LANCZOS)
    reading = recognize_pixels(enlarged, request, "個案 PDF 頁腳")
    return {"bbox_page_px": box, "ocr_scale": 2, "reading": reading}


def page_digest(page):
    # Include dimensions so identically sized pixel streams cannot hide a geometry change.
    return sha256(f"{page.width}x{page.height}:".encode() + page.tobytes()).hexdigest()


class StableView:
    def __init__(self, seconds=STABLE_SECONDS):
        self.seconds = seconds
        self.previous = None
        self.since = 0
        self.inspected = False

    def ready(self, gray, viewport_top, now):
        thumbnail = cv2.resize(gray[viewport_top:], (240, 192), interpolation=cv2.INTER_AREA)
        signature = (gray.shape, viewport_top, thumbnail.tobytes())
        if signature != self.previous:
            self.previous, self.since, self.inspected = signature, now, False
            return False
        if self.inspected or now - self.since < self.seconds:
            return False
        self.inspected = True
        return True


class CaseCapture:
    def __init__(self, directory, case_label, expected_pages):
        self.directory = directory
        self.labels = {"version": 1, "case_label": case_label, "expected_pages": expected_pages,
                       "source": "window_png"}
        self.expected_pages = expected_pages
        self.manifest = directory / "manifest.json"
        self.pages_root = directory / "pages"
        self.pages_root.mkdir(exist_ok=True)
        if self.manifest.exists():
            saved = json.loads(self.manifest.read_text(encoding="utf-8"))
            if any(saved.get(key) != value for key, value in self.labels.items()):
                raise ValueError("此目录的案例标签、总页数或格式不符，请使用正确的案例目录。")
        self.pages = {}
        try:
            self.recover()
        except ValueError:
            self.update_manifest()
            raise
        self.attempted = {meta["page_sha256"] for meta in self.pages.values()}
        self.view = StableView()
        self.update_manifest()

    @property
    def missing(self):
        return [page for page in range(1, self.expected_pages + 1) if page not in self.pages]

    def recover(self):
        # A page directory can survive an interruption between publishing it and updating the manifest.
        for path in sorted(self.pages_root.glob("page-*")):
            try:
                meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
                page = meta["page"]
                if (type(page) is not int or not 1 <= page <= self.expected_pages or path.name != f"page-{page:03d}"
                        or meta["case_label"] != self.labels["case_label"] or meta["total"] != self.expected_pages
                        or footer_numbers(meta["footer"]["reading"]) != (page, self.expected_pages)):
                    raise ValueError("案例或双语页码不匹配")
                x, y, right, bottom = meta["paper_bbox_window_px"]
                with Image.open(path / "window.png") as raw:
                    if (list(raw.size) != meta["window_size_px"]
                            or not (0 <= x < right <= raw.width and 0 <= y < bottom <= raw.height)):
                        raise ValueError("整窗截图或裁切坐标不符")
                    raw.verify()
                with Image.open(path / "page.png") as crop:
                    if (crop.size != (right - x, bottom - y) or list(crop.size) != meta["page_size_px"]
                            or page_digest(crop) != meta["page_sha256"]):
                        raise ValueError("裁切图片尺寸或内容校验失败")
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"已保存页无法核验 {path}。{error}") from error
            self.pages[page] = meta

    def update_manifest(self):
        missing = self.missing
        atomic_json(self.manifest, {
            **self.labels, "status": "partial" if missing else "captured", "missing_pages": missing,
            "pages": [
                {"page": page, "path": f"pages/page-{page:03d}", "page_size_px": meta["page_size_px"],
                 "orientation": meta["orientation"]}
                for page, meta in sorted(self.pages.items())
            ],
            "pending_checks": ["case_identity_cross_check", "return_to_question_page"],
        })

    def observe(self, source, viewport_top, scale, now, request):
        with Image.open(source) as window:
            gray = np.asarray(window.convert("L"))
            if viewport_top >= window.height or not self.view.ready(gray, viewport_top, now):
                return
            for box in find_paper(gray, viewport_top, scale):
                page = window.crop(box)
                digest = page_digest(page)
                if digest in self.attempted:
                    continue
                self.attempted.add(digest)
                footer = inspect_footer(page, request)
                numbers = footer_numbers(footer["reading"])
                if numbers is None or numbers[1] != self.expected_pages:
                    LOG.warning("纸边完整，但双语页码或总页数无法核验。%s",
                                " ".join(footer["reading"]["text"].split()))
                    continue
                number, total = numbers
                if number not in self.pages:
                    self.publish(source, window.size, page, number, total, box, digest, footer)
                    LOG.info("已采集 %d/%d，纸面 %d×%d px，缺页 %s",
                             number, total, *page.size, self.missing)

    def publish(self, source, window_size, page, number, total, box, digest, footer):
        destination = self.pages_root / f"page-{number:03d}"
        meta = {
            "case_label": self.labels["case_label"], "page": number, "total": total,
            "window_size_px": list(window_size), "paper_bbox_window_px": box,
            "page_size_px": list(page.size), "orientation": "landscape" if page.width >= page.height else "portrait",
            "page_sha256": digest, "footer": footer, "captured_at_unix": time.time(),
        }
        with TemporaryDirectory(dir=self.pages_root, prefix=".page-") as staging:
            staging = Path(staging)
            copyfile(source, staging / "window.png")
            page.save(staging / "page.png", format="PNG")
            atomic_json(staging / "metadata.json", meta)
            staging.rename(destination)
        self.pages[number] = meta
        self.update_manifest()


def watch(session, config, viewport_top_points):
    settings = config["capture"]
    request = make_request()
    previous_window = None
    # Reuse a scratch path. Only verified pages get permanent PNGs.
    with TemporaryDirectory(prefix="case-reader-") as directory:
        source = Path(directory) / "watch.png"
        while session.missing:
            window = find_window(config["app"])
            if window != previous_window:
                previous_window = window
                session.view = StableView()
            width, _ = save_window_png(window.id, config["app"]["bundle_id"], source, settings["timeout_seconds"])
            with Image.open(source) as image:
                scale = image.width / width
            session.observe(source, round(viewport_top_points * scale), scale, time.monotonic(), request)
            if session.missing:
                time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description="手动滚动个案 PDF 时采集经双语页码核验的整页截图。")
    parser.add_argument("--case", required=True, help="操作者确认的案例名称")
    parser.add_argument("--expected-pages", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path, help="案例输出及恢复目录")
    parser.add_argument("--config", default=PROJECT_DIR / "config.yaml", type=Path)
    parser.add_argument("--viewer-top", type=float, default=VIEWER_TOP_POINTS, help="阅读区顶部的窗口内逻辑点")
    args = parser.parse_args()
    if (not args.case.strip() or args.expected_pages < 1 or not math.isfinite(args.viewer_top)
            or args.viewer_top < 0):
        parser.error("案例名不能为空，总页数须为正整数，阅读区顶部须为非负有限值。")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    session = None
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".capture.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("已有 Case Reader 使用此目录。") from None
            session = CaseCapture(output, args.case.strip(), args.expected_pages)
            if session.missing:
                LOG.info("请在同一个案内手动滚动，每个完整页面停稳。缺页 %s", session.missing)
                watch(session, config, args.viewer_top)
            LOG.info("完整案例 %s", session.manifest)
    except KeyboardInterrupt:
        LOG.info("采集停止。用相同参数恢复缺页 %s", session.missing if session is not None else "尚未读取")
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, yaml.YAMLError) as error:
        LOG.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
