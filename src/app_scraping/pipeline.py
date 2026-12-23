"""Single-worker OCR pipeline with disk-backed capture and result checkpoints."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import logging
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import resource
from shutil import disk_usage
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from types import SimpleNamespace

import cv2
import objc
from PIL import Image
import yaml

from .atomic_files import atomic_json
from .ocr_layout import capture_overlap_hints, load_templates, read_scroll_hints
from .practice_trial import Frame, read_optional_counter
from .paths import BANK_SCHEMA
from .question_ocr import (COLUMNS, GROUP_NAME, ROOT, empty_record, load_cp950_review, load_schema,
                          process_question, screenshot_paths, write_outputs)
from .vision_ocr import make_request


LOG = logging.getLogger("estate_scraper")
MIB = 1024**2
POLL_SECONDS = 0.1
STALL_SECONDS = 60


class ResourceLimit(RuntimeError):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summary(values):
    if not values:
        return {"count": 0, "total": 0, "mean": None, "p50": None, "p95": None, "max": None}
    values = sorted(values)
    count = len(values)
    total = sum(values)
    return {"count": count, "total": round(total, 3), "mean": round(total / count, 3),
            "p50": values[math.ceil(count * 0.50) - 1], "p95": values[math.ceil(count * 0.95) - 1],
            "max": values[-1]}


def require_disk(path, reserve_mib):
    if disk_usage(path).free < reserve_mib * MIB:
        raise ResourceLimit(f"{path} 可用空间低于 {reserve_mib:g} MiB。已提交的题目可续跑。")


class Resources:
    def __init__(self, paths, reserve_mib, max_rss_mib):
        self.paths = paths
        self.reserve_mib = reserve_mib
        self.max_rss_mib = max_rss_mib
        self.started = self.sampled_at = time.monotonic()
        self.cpu_started = self.sample_cpu = time.process_time()
        self.samples = []

    def sample(self, *, force=False):
        now, cpu = time.monotonic(), time.process_time()
        if not force and self.samples and now - self.sampled_at < 1:
            return
        interval = now - self.sampled_at
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = round(peak / (MIB if sys.platform == "darwin" else 1024), 2)
        self.samples.append({
            "at_seconds": round(now - self.started, 3),
            "cpu_percent": round((cpu - self.sample_cpu) * 100 / interval, 2) if self.samples and interval >= 0.1 else None,
            "peak_rss_mib": peak_mib,
            "disk_free_mib": {str(path): round(disk_usage(path).free / MIB, 2) for path in self.paths},
        })
        self.sampled_at, self.sample_cpu = now, cpu

    def check(self):
        self.sample()
        if self.samples[-1]["peak_rss_mib"] >= self.max_rss_mib:
            raise ResourceLimit(f"进程内存峰值达到 {self.max_rss_mib:g} MiB，停止提交新题。")
        for path in self.paths:
            require_disk(path, self.reserve_mib)


@dataclass(frozen=True)
class Task:
    folder: Path
    sequence: int
    hints: tuple
    timings: dict


def make_task(folder, metadata, legacy_hints, scale):
    sequence = int(GROUP_NAME.fullmatch(folder.name)[1])
    names = [path.name for path in screenshot_paths(folder)]
    if sequence != metadata.get("sequence") or not names or names != [f"{i:02d}.png" for i in range(1, len(names) + 1)]:
        raise ValueError(f"{folder} 的采集序号或截图清单无效。")
    if metadata.get("capture_complete") is True:
        pairs = metadata.get("scroll_pairs")
        if (metadata.get("screenshots") != names or not isinstance(pairs, list) or len(pairs) != len(names) - 1
                or not isinstance(metadata.get("pixel_scale"), (float, int))
                or not math.isfinite(metadata["pixel_scale"]) or abs(metadata["pixel_scale"] - scale) > 0.03):
            raise ValueError(f"{folder} 的截图清单、位移记录或像素倍率不匹配。")
        hints = capture_overlap_hints(metadata)
        if any(not 0 < fraction < 1 for fraction in hints):
            raise ValueError(f"{folder} 的补图重叠率无效。")
    elif legacy_hints is not None:
        hints = tuple(legacy_hints.get(str(sequence), ()))
    else:
        raise ValueError(f"{folder} 缺少采集完成标记。")
    timings = {key: metadata[key] for key in ("capture_ms", "capture_counter_ms", "capture_vision_ms")
               if key in metadata}
    return Task(folder, sequence, hints, timings)


class TaskQueue(Queue):
    def __init__(self):
        super().__init__(maxsize=20)
        self.peak = 0
        self.accepted = 0

    def _put(self, task):
        super()._put((time.monotonic(), task))
        self.peak = max(self.peak, self._qsize())
        self.accepted += 1


class Pipeline:
    def __init__(self, captures, output, manifest, resources, *, stall_seconds=STALL_SECONDS):
        self.captures = captures
        self.output = output
        self.manifest = manifest
        self.resources = resources
        self.stall_seconds = stall_seconds
        self.queue = TaskQueue()
        self.ready = Event()
        self.closing = Event()
        self.stop_work = Event()
        self.cancel_commit = Event()
        self.active_since = time.monotonic()
        self.current_task = None
        self.failure = None
        self.revision = None
        self.enqueued = set()
        self.skipped_existing = 0
        self.skipped_duplicate = 0
        self.max_put_wait_ms = 0
        self.worked = []
        self.thread = Thread(target=self.work, name="vision-ocr", daemon=True)

    def check(self):
        self.check_worker()
        self.resources.check()

    def check_worker(self):
        if self.failure is not None:
            raise RuntimeError(f"OCR Worker 退出。{self.failure}") from self.failure
        if not self.thread.is_alive():
            if self.closing.is_set():
                return
            raise RuntimeError("OCR Worker 已停止。")
        active_since = self.active_since
        if active_since is not None and time.monotonic() - active_since >= self.stall_seconds:
            self.cancel_commit.set()
            raise RuntimeError(f"OCR Worker 长时间无进展（{self.current_task or '初始化'}）。可从已保存截图续跑。")

    def start(self):
        self.resources.check()
        self.thread.start()
        while not self.ready.wait(POLL_SECONDS):
            self.check()
        self.check()

    def submit(self, folder, metadata):
        self.check()
        if folder.parent.resolve() != self.captures:
            raise ValueError(f"{folder} 不属于当前采集批次。")
        task = make_task(folder, metadata, self.manifest["legacy_hints"], self.manifest["pixel_scale"])
        self.enqueue(task)

    def enqueue(self, task):
        path = self.output / "items" / f"{task.folder.name}.json"
        if path.exists():
            self.skipped_existing += 1
            return
        if task.sequence in self.enqueued:
            self.skipped_duplicate += 1
            return
        started = time.monotonic()
        while True:
            self.check()
            try:
                self.queue.put(task, timeout=POLL_SECONDS)
                break
            except Full:
                continue
        self.max_put_wait_ms = max(self.max_put_wait_ms, round((time.monotonic() - started) * 1000, 3))
        self.enqueued.add(task.sequence)

    def work(self):
        try:
            with objc.autorelease_pool():
                request = make_request()
                templates = load_templates()
                self.revision = int(request.revision())
                expected = self.manifest.get("vision_revision")
                if expected is not None and expected != self.revision:
                    raise RuntimeError(f"续跑要求 Vision revision {expected}，当前为 {self.revision}。")
                if expected is None:
                    self.manifest["vision_revision"] = self.revision
                    atomic_json(self.output / "run.json", self.manifest)
                self.active_since = None
                self.ready.set()
                while not self.stop_work.is_set():
                    try:
                        queued_at, task = self.queue.get(timeout=POLL_SECONDS)
                    except Empty:
                        if self.closing.is_set() and self.queue.empty():
                            return
                        continue
                    self.current_task = task.folder.name
                    self.active_since = time.monotonic()
                    try:
                        if self.stop_work.is_set() or self.cancel_commit.is_set():
                            return
                        require_disk(self.output, self.resources.reserve_mib)
                        self.recognize(task, queued_at, templates, request)
                    finally:
                        self.active_since = self.current_task = None
                        self.queue.task_done()
        except BaseException as error:
            self.failure = error
        finally:
            self.ready.set()

    def recognize(self, task, queued_at, templates, request):
        started = time.monotonic()
        with objc.autorelease_pool():
            try:
                record, metadata = process_question(
                    task.folder, task.hints, self.manifest["settings"], templates,
                    self.manifest["pixel_scale"], request, False, task.sequence - 1,
                )
            except Exception as error:
                LOG.exception("单题 OCR 失败 %s", task.folder)
                record = empty_record()
                metadata = {"question": f"{self.captures.name}/{task.folder.name}", "status": "exception",
                            "screenshots": [{"path": str(path)} for path in screenshot_paths(task.folder)],
                            "attempts": {}, "notes": [{"code": "pipeline_task_failed", "message": str(error)}],
                            "modes": {}, "fallback_attempted": False}
        timings = {
            **task.timings, "question": metadata["question"], "status": metadata["status"],
            "queue_wait_ms": round((started - queued_at) * 1000, 3),
            "ocr_ms": round((time.monotonic() - started) * 1000, 3),
            "vision_ms": round(sum(mode["initial_ocr_ms"] + mode["retry_ocr_ms"]
                                   for mode in metadata["modes"].values()), 3),
            "vision_calls": sum(len(mode["documents"]) + len(mode["retries"]) for mode in metadata["modes"].values()),
        }
        if self.cancel_commit.is_set():
            return
        atomic_json(self.output / "items" / f"{task.folder.name}.json",
                    {"sequence": task.sequence, "record": record, "metadata": metadata, "timings": timings})
        self.worked.append(timings)
        LOG.info("%s OCR %.0f ms，%s", metadata["question"], timings["ocr_ms"], metadata["status"])

    def finish(self):
        self.closing.set()
        while self.thread.is_alive():
            self.thread.join(POLL_SECONDS)
            self.check_worker()
            self.resources.sample()
        if self.failure is not None:
            self.check_worker()

    def report(self, producer_seconds, exports, problem):
        self.resources.sample(force=True)
        elapsed = time.monotonic() - self.resources.started
        cpu = time.process_time() - self.resources.cpu_started
        return {
            "wall_seconds": round(elapsed, 3), "producer_wall_seconds": round(producer_seconds, 3),
            "process_cpu_seconds": round(cpu, 3), "process_cpu_percent": round(cpu * 100 / elapsed, 2),
            "peak_sampled_cpu_percent": max((sample["cpu_percent"] or 0 for sample in self.resources.samples), default=0),
            "peak_rss_mib": self.resources.samples[-1]["peak_rss_mib"],
            "resource_samples": self.resources.samples,
            "queue_capacity": self.queue.maxsize, "queue_peak": self.queue.peak,
            "max_put_wait_ms": self.max_put_wait_ms, "enqueued": self.queue.accepted,
            "skipped_existing": self.skipped_existing, "skipped_duplicate": self.skipped_duplicate,
            "completed_this_run": len(self.worked), "pending_enqueued": self.queue.accepted - len(self.worked),
            "phase_ms": {key: summary([item[key] for item in self.worked if key in item])
                         for key in ("capture_ms", "capture_counter_ms", "capture_vision_ms",
                                     "queue_wait_ms", "ocr_ms", "vision_ms")},
            "worker_vision_calls": sum(item["vision_calls"] for item in self.worked),
            "questions": list(self.worked), "export": str(exports) if exports else None,
            "interrupted": type(problem).__name__ if problem is not None else None,
        }


def export_checkpoints(captures, output, revision, review, run_id):
    records = []
    for item in sorted((output / "items").glob("question-*.json"), key=lambda path: int(GROUP_NAME.fullmatch(path.stem)[1])):
        saved = read_json(item)
        record, metadata = saved["record"], saved["metadata"]
        if (saved["sequence"] != int(GROUP_NAME.fullmatch(item.stem)[1]) or set(record) != set(COLUMNS)
                or metadata["question"] != f"{captures.name}/{item.stem}"
                or metadata["status"] not in ("complete", "exception")):
            raise ValueError(f"{item} 的 OCR 完成记录无效。")
        records.append((record, metadata))
    if not records:
        return None
    schema = load_schema(BANK_SCHEMA)
    exports = output / "exports" / run_id
    exports.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=exports.parent, prefix=".staging-") as stage:
        write_outputs(Path(stage), records, schema, revision, review)
        Path(stage).rename(exports)
    atomic_json(output / "latest.json", {"export": str(exports), "processed": len(records),
                                         "valid": sum(meta["status"] == "complete" for _, meta in records)})
    return exports


def run_pipeline(captures, output, settings, producer, *, scale=2, legacy_hints=None, cp950_review=None,
                 live=False, reserve_mib=512, max_rss_mib=2048, stall_seconds=STALL_SECONDS):
    captures, output = captures.resolve(), output.resolve()
    if output.is_relative_to(captures) or captures.is_relative_to(output):
        raise ValueError("OCR 状态目录须与截图批次目录分开。")
    if type(scale) is not int or scale not in (1, 2, 3) or any(
        not math.isfinite(value) or value <= 0 for value in (reserve_mib, max_rss_mib, stall_seconds)
    ):
        raise ValueError("像素倍率须为 1、2 或 3，资源限制和 Worker 超时须为正数。")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".ocr.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已有 OCR 进程使用此状态目录。") from None
        manifest_path = output / "run.json"
        expected = {"captures": str(captures), "pixel_scale": scale, "settings": settings}
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            saved_captures = manifest.get("captures")
            if (not isinstance(saved_captures, str) or not Path(saved_captures).is_absolute()
                    or Path(saved_captures).resolve() != captures
                    or manifest.get("pixel_scale") != scale or manifest.get("settings") != settings):
                raise ValueError("续跑的截图批次、像素倍率或版面配置与状态目录不一致。")
        else:
            if (output / "items").exists() or (output / "latest.json").exists():
                raise ValueError("OCR 状态目录缺少 run.json。请使用原状态目录或一个新目录。")
            manifest = {**expected, "legacy_hints": legacy_hints, "cp950_review": load_cp950_review(cp950_review)}
            atomic_json(manifest_path, manifest)
        review = load_cp950_review(cp950_review) if cp950_review else manifest["cp950_review"]
        return execute(Pipeline(captures, output, manifest, Resources((output, captures) if live else (output,),
                                                                       reserve_mib, max_rss_mib),
                                stall_seconds=stall_seconds), producer, review)


def execute(pipeline, producer, review):
    run_id = str(time.time_ns())
    exports, problem = None, None
    cv2.setNumThreads(1)
    try:
        pipeline.start()
        producer(pipeline)
    except BaseException as error:
        if isinstance(error, ResourceLimit) or isinstance(error.__cause__, ResourceLimit):
            pipeline.stop_work.set()
        problem = error
    producer_seconds = time.monotonic() - pipeline.resources.started
    try:
        pipeline.finish()
        if pipeline.revision is not None and not pipeline.cancel_commit.is_set() and not pipeline.stop_work.is_set():
            require_disk(pipeline.output, pipeline.resources.reserve_mib)
            exports = export_checkpoints(pipeline.captures, pipeline.output, pipeline.revision, review, run_id)
    except BaseException as error:
        pipeline.cancel_commit.set()
        if problem is None:
            problem = error
        else:
            LOG.error("结束 OCR 时发生错误。%s", error)
    metrics = pipeline.output / "metrics" / f"{run_id}.json"
    try:
        atomic_json(metrics, pipeline.report(producer_seconds, exports, problem))
        LOG.info("流水线指标 %s，汇总 %s", metrics, exports or "暂无")
    except Exception:
        if problem is None:
            raise
        LOG.exception("无法写入流水线指标")
    if problem is not None:
        raise problem
    return exports


def replay_captures(pipeline, interval, simulate_counter):
    folders = sorted((path for path in pipeline.captures.iterdir() if path.is_dir() and GROUP_NAME.fullmatch(path.name)),
                     key=lambda path: int(GROUP_NAME.fullmatch(path.name)[1]))
    schedule = time.monotonic()
    for folder in folders:
        source = folder / "metadata.json"
        if not source.is_file():
            continue
        metadata = read_json(source)
        if metadata.get("capture_complete") is not True and pipeline.manifest["legacy_hints"] is None:
            continue
        if simulate_counter and not (pipeline.output / "items" / f"{folder.name}.json").exists():
            path = screenshot_paths(folder)[0]
            scale = pipeline.manifest["pixel_scale"]
            with Image.open(path) as image:
                window = SimpleNamespace(width=image.width / scale, height=image.height / scale)
            read_optional_counter(Frame(path, window, pipeline.manifest["settings"], {}), metadata)
        pipeline.submit(folder, metadata)
        schedule += interval
        while (remaining := schedule - time.monotonic()) > 0:
            pipeline.check()
            time.sleep(min(remaining, POLL_SECONDS))
    if not pipeline.enqueued and not pipeline.skipped_existing:
        raise ValueError("此批次没有已提交的题目。历史批次可显式使用 --legacy-captures。")


def main():
    parser = argparse.ArgumentParser(description="从磁盘续跑或离线重放 OCR。")
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-captures", action="store_true", help="仅对已核验完成的历史批次启用")
    parser.add_argument("--capture-log", type=Path, default=ROOT / "data" / "logs" / "estate_scraper.log")
    parser.add_argument("--cp950-review", type=Path)
    parser.add_argument("--interval", type=float, default=0, help="离线提交间隔，单位为秒")
    parser.add_argument("--simulate-counter", action="store_true", help="从原图在主线程执行题号 Vision")
    parser.add_argument("--min-free-mib", type=int, default=512)
    parser.add_argument("--max-rss-mib", type=int, default=2048)
    parser.add_argument("--stall-seconds", type=float, default=STALL_SECONDS)
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval < 0 or min(args.min_free_mib, args.max_rss_mib) <= 0:
        parser.error("提交间隔应为非负数，资源限制应为正数。")
    if not args.captures.is_dir():
        parser.error(f"找不到截图目录 {args.captures}。")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        saved = args.output / "run.json"
        manifest = read_json(saved) if saved.is_file() else {}
        settings = manifest.get("settings")
        if settings is None:
            settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["collection"]["trial"]
        legacy = None
        if args.legacy_captures and not manifest:
            legacy = {str(seq): hints for seq, hints in read_scroll_hints(args.capture_log, args.captures.name).items()}
        run_pipeline(args.captures, args.output, settings,
                     lambda p: replay_captures(p, args.interval, args.simulate_counter),
                     scale=manifest.get("pixel_scale", 2), legacy_hints=legacy, cp950_review=args.cp950_review,
                     reserve_mib=args.min_free_mib, max_rss_mib=args.max_rss_mib, stall_seconds=args.stall_seconds)
    except KeyboardInterrupt:
        LOG.warning("OCR 已停止，可用相同批次和状态目录续跑。")
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        LOG.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
