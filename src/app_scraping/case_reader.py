"""Capture verified PDF pages from the case viewer."""

import argparse
from dataclasses import dataclass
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
import pyautogui
import yaml

from .atomic_files import atomic_json
from .estate_scraper import PROJECT_DIR, find_window, save_window_png
from .vision_ocr import make_request, recognize_pixels


LOG = logging.getLogger("case_reader")
CHINESE_FOOTER = re.compile(r"第\s*([0-9]+)\s*[頁页][\s,、，]*共\s*([0-9]+)\s*[頁页]")
# At screen resolution Vision can read the O in the fixed word OF as zero.
# Only the delimiter has this allowance. Both page numbers must match unchanged.
ENGLISH_FOOTER = re.compile(r"(?<![A-Z0-9])PAGE\s*([0-9]+)\s*[O0]\s*F\s*([0-9]+)(?![A-Z0-9])")
FOOTER_CONFIDENCE = 0.30
POLL_SECONDS = 0.25
STABLE_SECONDS = 0.5
VIEWER_TOP_POINTS = 168


@dataclass(frozen=True)
class Paper:
    box: tuple[int, int, int, int]
    top_edge: bool
    bottom_edge: bool


def paper_positions(gray, viewport_top, scale, *, viewport_bottom=None):
    """Find papers in physical window coordinates, including clipped papers."""
    height, width = gray.shape
    if viewport_bottom is not None:
        if not viewport_top < viewport_bottom <= height:
            return []
        height = viewport_bottom
    margin = max(3, round(4 * scale))
    if not 0 <= viewport_top < height - 2 * margin:
        return []
    viewport = gray[viewport_top:height]
    # Bridge ink and antialiasing in the candidate mask only. Preserve the source pixels.
    kernel_size = 2 * max(1, round(1.5 * scale)) + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    white = cv2.morphologyEx((viewport >= 249).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    papers = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        top = y + viewport_top
        right, bottom = x + w, top + h
        if w < 0.24 * width or h < max(4 * margin, 0.04 * len(viewport)) or cv2.contourArea(contour) < 0.90 * w * h:
            continue
        if x < margin or right + margin > width:
            continue
        # Skip the shadow nearest the boundary by measuring the outer half of the gutter.
        offset = margin // 2
        side_y = slice(top + margin, bottom - margin)
        side_x = slice(x + margin, right - margin)
        if not (is_gutter(gray[side_y, x - margin:x - offset])
                and is_gutter(gray[side_y, right + offset:right + margin])):
            continue
        top_edge = y >= margin and is_gutter(gray[top - margin:top - offset, side_x])
        bottom_edge = bottom + margin <= height and is_gutter(gray[bottom + offset:bottom + margin, side_x])
        # An unverified edge is usable for positioning only when it meets the viewport.
        if (top_edge or y < margin) and (bottom_edge or bottom + margin > height):
            papers.append(Paper((x, top, right, bottom), top_edge, bottom_edge))
    return sorted(papers, key=lambda paper: paper.box[1])


def is_gutter(strip):
    return np.mean((strip >= 185) & (strip <= 248)) >= 0.78


def find_paper(gray, viewport_top, scale):
    """Find only complete papers with all four edges and a plausible page size."""
    return complete_paper_boxes(paper_positions(gray, viewport_top, scale), gray.shape[0])


def complete_paper_boxes(papers, window_height):
    boxes = []
    for paper in papers:
        x, y, right, bottom = paper.box
        if (paper.top_edge and paper.bottom_edge and bottom - y >= 0.25 * window_height
                and 0.52 <= (right - x) / (bottom - y) <= 2.05):
            boxes.append(paper.box)
    return boxes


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


@dataclass(frozen=True)
class VerifiedPage:
    number: int
    total: int
    box: tuple[int, int, int, int]
    digest: str
    footer: dict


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
            if any(saved.get(key) != self.labels[key] for key in ("version", "case_label", "source")):
                raise ValueError("此目录的案例标签、总页数或格式不符，请使用正确的案例目录。")
            if saved.get("expected_pages") is not None:
                self.confirm_total(saved["expected_pages"])
        self.pages = {}
        try:
            self.recover()
        except ValueError:
            self.update_manifest()
            raise
        self.footers = {meta["page_sha256"]: meta["footer"] for meta in self.pages.values()}
        self.view = StableView()
        self.update_manifest()

    @property
    def missing(self):
        if self.expected_pages is None:
            return None
        return [page for page in range(1, self.expected_pages + 1) if page not in self.pages]

    @property
    def complete(self):
        return self.missing == []

    def confirm_total(self, total):
        if type(total) is not int or total < 1 or (self.expected_pages is not None and total != self.expected_pages):
            raise ValueError("双语页脚总页数与当前案例的校验值不符。")
        self.expected_pages = self.labels["expected_pages"] = total

    def recover(self):
        # A page directory can survive an interruption between publishing it and updating the manifest.
        for path in sorted(self.pages_root.glob("page-*")):
            try:
                meta = self.recover_page(path)
                self.confirm_total(meta["total"])
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"已保存页无法核验 {path}。{error}") from error
            self.pages[meta["page"]] = meta

    def recover_page(self, path):
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        page, total = meta["page"], meta["total"]
        if (type(page) is not int or path.name != f"page-{page:03d}"
                or meta["case_label"] != self.labels["case_label"]
                or footer_numbers(meta["footer"]["reading"]) != (page, total)):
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
        return meta

    def update_manifest(self):
        atomic_json(self.manifest, self.manifest_data())

    def manifest_data(self):
        missing = self.missing
        return {
            **self.labels, "status": "captured" if self.complete else "partial", "missing_pages": missing,
            "pages": [
                {"page": page, "path": f"pages/page-{page:03d}", "page_size_px": meta["page_size_px"],
                 "orientation": meta["orientation"]}
                for page, meta in sorted(self.pages.items())
            ],
            "pending_checks": ["case_identity_cross_check", "return_to_question_page"],
        }

    def observe(self, source, viewport_top, scale, now, request):
        with Image.open(source) as window:
            gray = np.asarray(window.convert("L"))
            if viewport_top >= window.height or not self.view.ready(gray, viewport_top, now):
                return
            for page in self.identify(window, gray, viewport_top, scale, request):
                self.accept(source, window, page)

    def identify(self, window, gray, viewport_top, scale, request, *, papers=None, audit=None, timing=None):
        boxes = (find_paper(gray, viewport_top, scale) if papers is None
                 else complete_paper_boxes(papers, gray.shape[0]))
        for box in boxes:
            tick = time.monotonic()
            page = window.crop(box)
            cropped = time.monotonic()
            digest = page_digest(page)
            footer_start = time.monotonic()
            ran_ocr = digest not in self.footers
            if ran_ocr:
                footer = (inspect_footer(page, request) if timing is None
                          else timing.call("ocr.page_footer", inspect_footer, page, request))
                self.footers[digest] = footer
                if footer_numbers(footer["reading"]) is None:
                    LOG.warning("纸边完整，但双语页码无法核验。%s", " ".join(footer["reading"]["text"].split()))
            footer_done = time.monotonic()
            footer = self.footers[digest]
            numbers = footer_numbers(footer["reading"])
            if audit is not None:
                audit.append({"box_window_px": box, "page": numbers[0] if numbers is not None else None,
                              "crop_seconds": round(cropped - tick, 6), "footer_ocr_calls": int(ran_ocr),
                              "footer_ocr_seconds": round(footer_done - footer_start, 6) if ran_ocr else 0,
                              "verification_seconds": round(footer_start - cropped + time.monotonic() - footer_done, 6)})
            if numbers is not None:
                if self.expected_pages is not None and numbers[1] != self.expected_pages:
                    raise ValueError(f"双语页脚显示 {numbers[1]} 页，校验值为 {self.expected_pages} 页。")
                yield VerifiedPage(*numbers, box, digest, footer)

    def accept(self, source, window, page, *, audit=None):
        self.confirm_total(page.total)
        if page.number not in self.pages:
            tick = time.monotonic()
            crop = window.crop(page.box)
            cropped = time.monotonic()
            self.publish(source, window.size, crop, page.number, page.total, page.box, page.digest, page.footer,
                         **({"source_frames": audit["native_source_frames"]}
                            if audit is not None and "native_source_frames" in audit else {}))
            if audit is not None:
                audit.update(final_crop_seconds=round(cropped - tick, 6),
                             publish_seconds=round(time.monotonic() - cropped, 6))
            LOG.info("已采集 %d/%d，纸面 %d×%d px，缺页 %s", page.number, page.total, *crop.size, self.missing)

    def publish(self, source, window_size, page, number, total, box, digest, footer, *, source_frames=None):
        destination = self.pages_root / f"page-{number:03d}"
        meta = {
            "case_label": self.labels["case_label"], "page": number, "total": total,
            "window_size_px": list(window_size), "paper_bbox_window_px": box,
            "page_size_px": list(page.size), "orientation": "landscape" if page.width >= page.height else "portrait",
            "page_sha256": digest, "footer": footer, "captured_at_unix": time.time(),
        }
        if source_frames is not None:
            meta["paper_source"] = "pdf_verified_vertical_overlap"
            meta["native_source_frames"] = source_frames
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
        while not session.complete:
            window = find_window(config["app"])
            if window != previous_window:
                previous_window = window
                session.view = StableView()
            width, _ = save_window_png(window.id, config["app"]["bundle_id"], source, settings["timeout_seconds"])
            with Image.open(source) as image:
                scale = image.width / width
            session.observe(source, round(viewport_top_points * scale), scale, time.monotonic(), request)
            if not session.complete:
                time.sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description="采集经双语页码核验的个案 PDF 整页截图。")
    parser.add_argument("--case", required=True, help="操作者确认的案例名称")
    parser.add_argument("--expected-pages", type=int, help="可选总页数校验值，默认从双语页脚读取")
    parser.add_argument("--output", required=True, type=Path, help="案例输出及恢复目录")
    parser.add_argument("--config", default=PROJECT_DIR / "config.yaml", type=Path)
    parser.add_argument("--viewer-top", type=float, default=VIEWER_TOP_POINTS, help="阅读区顶部的窗口内逻辑点")
    parser.add_argument("--auto", action="store_true", help="按已验证的滚动方式自动定位。默认手动滚动")
    parser.add_argument("--fast-case-scroll", action="store_true", help="使用排除固定底栏的自适应滚动")
    parser.add_argument("--scroll-probe", type=Path, help="可选的实测拖动校准 JSON")
    args = parser.parse_args()
    if args.fast_case_scroll and not args.auto:
        parser.error("--fast-case-scroll requires --auto")
    if (not args.case.strip() or (args.expected_pages is not None and args.expected_pages < 1) or not math.isfinite(args.viewer_top)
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
            if not session.complete:
                if args.auto:
                    from .case_scroll import navigate

                    navigate(session, config, args.viewer_top, paper_positions, args.scroll_probe,
                             fast_case_scroll=args.fast_case_scroll)
                else:
                    LOG.info("请在同一个案内手动滚动，每个完整页面停稳。缺页 %s",
                             session.missing if session.missing is not None else "待识别总页数")
                    watch(session, config, args.viewer_top)
            LOG.info("完整案例 %s", session.manifest)
    except (KeyboardInterrupt, pyautogui.FailSafeException):
        LOG.info("采集停止。用相同参数恢复缺页 %s", session.missing if session is not None else "尚未读取")
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, yaml.YAMLError) as error:
        LOG.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
