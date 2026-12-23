"""Run Apple Vision on saved, full-resolution practice screenshots."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from Foundation import NSData, NSDictionary, NSURL
import objc
from PIL import Image
import Vision


LANGUAGES = ("zh-Hant", "en-US")


class RecognitionError(RuntimeError):
    """Vision could not recognize an otherwise readable image."""


def make_request(languages=LANGUAGES):
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(languages)
    request.setUsesLanguageCorrection_(False)
    return request


def recognize_request(handler, request, size, started, label):
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        message = error.localizedDescription() if error is not None else "Vision 未返回识别结果"
        raise RecognitionError(f"{label} 识别失败。{message}。")

    width, height = size
    lines = []
    for observation in request.results() or ():
        candidates = observation.topCandidates_(1)
        if not candidates:
            continue
        candidate = candidates[0]
        box = observation.boundingBox()
        x, y = box.origin.x, box.origin.y
        w, h = box.size.width, box.size.height
        lines.append({
            "text": str(candidate.string()),
            "confidence": float(candidate.confidence()),
            "bbox_normalized": [round(value, 8) for value in (x, y, w, h)],
            "bbox_px": [round(value, 2) for value in (x * width, (1 - y - h) * height, w * width, h * height)],
        })

    return {
        "size_px": [width, height],
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        "text": "\n".join(line["text"] for line in lines),
        "lines": lines,
    }


def recognize_image(path, request):
    started = perf_counter()
    with Image.open(path) as image:
        size = image.size
    with objc.autorelease_pool():
        url = NSURL.fileURLWithPath_(str(path))
        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, NSDictionary.dictionary())
        return recognize_request(handler, request, size, started, path)


def recognize_pixels(image, request, label="内存图像"):
    started = perf_counter()
    stream = BytesIO()
    image.save(stream, format="PNG", compress_level=1)
    payload = stream.getvalue()
    with objc.autorelease_pool():
        data = NSData.dataWithBytes_length_(payload, len(payload))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, NSDictionary.dictionary())
        return recognize_request(handler, request, image.size, started, label)


def recognize_questions(captures, groups):
    started = perf_counter()
    request = make_request()

    questions = []
    for group, paths in groups:
        question_started = perf_counter()
        metadata = group / "metadata.json"
        images = []
        for path in paths:
            image = recognize_image(path, request)
            images.append({"source": path.relative_to(captures).as_posix(), **image})
        elapsed_ms = round((perf_counter() - question_started) * 1000, 3)
        questions.append({
            "question": group.name,
            "metadata": json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else None,
            "elapsed_ms": elapsed_ms,
            "images": images,
        })

    return {
        "captures": str(captures),
        "engine": "Apple Vision VNRecognizeTextRequest",
        "revision": int(request.revision()),
        "recognition_level": "accurate",
        "recognition_languages": LANGUAGES,
        "uses_language_correction": False,
        "bbox_normalized": "[x, y, width, height], origin at bottom left",
        "bbox_px": "[x, y, width, height], origin at top left of the original screenshot",
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        "questions": questions,
    }


def main():
    parser = argparse.ArgumentParser(description="对本地练习题原图运行 Apple Vision 繁体中文全文 OCR。")
    parser.add_argument("--captures", type=Path, required=True, help="包含 question-*/ 目录的采集批次")
    parser.add_argument("--questions", type=int, nargs="+", required=True, help="要识别的采集序号")
    parser.add_argument("--output", type=Path, required=True, help="新建的结果目录，必须位于采集批次之外")
    args = parser.parse_args()
    captures = args.captures.resolve()
    output = args.output.resolve()
    if not captures.is_dir():
        parser.error(f"找不到采集目录 {captures}")
    if output.is_relative_to(captures) or output.exists():
        parser.error("--output 须指定采集目录之外尚未存在的目录。")
    if any(number < 1 for number in args.questions) or len(set(args.questions)) != len(args.questions):
        parser.error("--questions 须填写互不重复的正整数。")

    groups = []
    for number in args.questions:
        group = captures / f"question-{number:03d}"
        paths = sorted(
            (path for path in group.glob("*.png") if path.stem.isdecimal()),
            key=lambda path: int(path.stem),
        )
        if not paths:
            parser.error(f"找不到 {group} 的编号截图。")
        groups.append((group, paths))

    try:
        result = recognize_questions(captures, groups)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
            staged = Path(directory)
            (staged / "results.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            with (staged / "raw-text.txt").open("w", encoding="utf-8") as file:
                for question in result["questions"]:
                    for image in question["images"]:
                        file.write(f"===== {image['source']} =====\n{image['text']}\n\n")
            staged.rename(output)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1

    for question in result["questions"]:
        print(f"{question['question']}  {len(question['images'])} 张  {question['elapsed_ms']:.1f} ms")
    total_images = sum(len(question["images"]) for question in result["questions"])
    print(f"共 {len(result['questions'])} 题 {total_images} 张，识别耗时 {result['elapsed_ms'] / 1000:.2f} 秒。{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
