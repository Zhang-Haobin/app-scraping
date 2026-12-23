"""Score both OCR paths against separately transcribed original screenshots."""

import argparse
import json
from pathlib import Path

from .question_ocr import CORE, normalized, write_json


def edit_distance(left, right):
    if left == right:
        return 0
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def summarize(questions):
    fields = [result for question in questions for result in question["fields"].values()]
    chars = sum(item["reference_chars"] for item in fields)
    errors = sum(item["edits"] for item in fields)
    exact = sum(item["exact"] for item in fields)
    totals = {name: round(sum(item[name] for item in questions), 3)
              for name in ("initial_ocr_ms", "retry_ocr_ms", "elapsed_ms", "preprocess_ms")}
    return {"cer": errors / chars, "edits": errors, "reference_chars": chars,
            "field_accuracy": exact / len(fields), "exact_fields": exact, "fields": len(fields),
            "exact_visual_answers": sum(question["fields"]["real_answer"]["exact"] for question in questions), **totals}


def evaluate(results, reference):
    report = {"normalization": "NFKC and whitespace removal for metrics only. CER excludes the visual answer field.",
              "field_accuracy_definition": "Exact match under the same normalization; includes null E and visual answer.",
              "modes": {}}
    for mode in ("stitched", "per_image"):
        questions = []
        for key, expected in reference.items():
            meta = json.loads((results / "metadata" / f"{key}.json").read_text(encoding="utf-8"))
            data = meta["modes"][mode]
            fields = {}
            for field in CORE:
                reference_text = normalized(expected[field] or "")
                actual = data["record"][field]
                actual_text = normalized(actual or "")
                fields[field] = {
                    "exact": reference_text == actual_text and (expected[field] is None) == (actual is None),
                    "reference_chars": len(reference_text) if field != "real_answer" else 0,
                    "edits": edit_distance(reference_text, actual_text) if field != "real_answer" else 0,
                }
            questions.append({"question": key, "images": len(meta["screenshots"]), "preprocess_ms": meta["preprocess_ms"],
                              **{name: data[name] for name in ("initial_ocr_ms", "retry_ocr_ms", "elapsed_ms")},
                              "fields": fields})
        report["modes"][mode] = {"all": summarize(questions),
                                 "two_images": summarize([item for item in questions if item["images"] == 2])
                                 if any(item["images"] == 2 for item in questions) else None,
                                 "questions": questions}
    return report


def main():
    parser = argparse.ArgumentParser(description="比较统一 OCR 和逐图 OCR 的 CER、字段准确率和耗时。")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    report = evaluate(args.results, reference)
    write_json(args.output, report)
    for mode, result in report["modes"].items():
        summary = result["all"]
        print(f"{mode}  CER {summary['cer']:.2%}  字段 {summary['exact_fields']}/{summary['fields']}"
              f"  OCR 路径耗时 {summary['elapsed_ms'] / 1000:.2f} s")


if __name__ == "__main__":
    main()
