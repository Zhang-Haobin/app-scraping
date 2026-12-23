"""Evidence required to defer a Type 1 OCR task without skipping capture."""

from math import isclose
from types import SimpleNamespace

from PIL import Image

from .ocr_layout import load_templates
from .pipeline_state import Pause, read_json
from .practice_trial import Explanation, Frame, MIN_SCROLL_OVERLAP, overlap_fraction, scroll_displacement


def verify_capture_content(capture, screen, *, settings):
    raw = read_json(capture / "capture.json")
    original = capture / "originals"
    recorded = read_json(original / "metadata.json")
    names = recorded["screenshots"]
    pairs = recorded["scroll_pairs"]
    scale = recorded["pixel_scale"]
    if (raw["capture_complete"] is not True or recorded["capture_complete"] is not True
            or (recorded["original_question_number"], recorded["original_total_questions"]) != (screen.number, screen.total)
            or not names or names != [f"{i:02d}.png" for i in range(1, len(names) + 1)]
            or raw["screenshots"] != [f"originals/{name}" for name in names]
            or len(pairs) != len(names) - 1 or scale != raw["scale"]
            or type(scale) not in (int, float) or scale not in (1, 2, 3)):
        raise Pause(f"Type 1 capture inventory or question identity is incomplete for question {screen.number}")
    with Image.open(original / names[0]) as image:
        size = image.size
    window = SimpleNamespace(width=size[0] // int(scale), height=size[1] // int(scale))
    templates = load_templates()
    explanation = Explanation()
    previous = None
    offset = 0
    for index, name in enumerate(names):
        frame = Frame(original / name, window, settings, templates)
        if frame.original.size != size or frame.sx != scale or frame.sy != scale:
            raise Pause(f"Type 1 capture geometry changed on question {screen.number}")
        if previous is None:
            if not frame.answer_marker_visible() or frame.question_content() is None:
                raise Pause(f"Type 1 question or answer mark is incomplete on question {screen.number}")
        else:
            pair = pairs[index - 1]
            shift = pair["shift_points"]
            measured = scroll_displacement(previous, frame)
            if (type(shift) is not int or shift <= 0 or measured is None or measured <= 0
                    or abs(measured - shift) > 2):
                raise Pause(f"Type 1 capture displacement is unconfirmed on question {screen.number}")
            overlap = overlap_fraction(previous, frame, shift)
            if overlap < MIN_SCROLL_OVERLAP or not isclose(overlap, pair["overlap"]):
                raise Pause(f"Type 1 capture overlap is unconfirmed on question {screen.number}")
            offset += shift
        if explanation.complete(frame, offset) != (index == len(names) - 1):
            raise Pause(f"Type 1 explanation capture is incomplete on question {screen.number}")
        previous = frame


def describe_failure(result):
    meta = result.get("legacy_metadata", {})
    attempts = meta.get("attempts", {})
    notes = meta.get("notes", [])
    if meta.get("stitch") is None and any(note["code"] == "stitch_failed" for note in notes):
        category = "stitch_failed"
    elif any(attempt["status"] == "ocr_failed" for attempt in attempts.values()) and not any(
            attempt["status"] in ("incomplete", "complete") for attempt in attempts.values()):
        category = "ocr_failed"
    else:
        category = "structure_incomplete"
    return {"category": category, "attempts": attempts,
            "notes": [note for note in notes if note["code"] in
                      ("stitch_failed", "recovery_layout_failed", "layout_unconfirmed", "ocr_failed")]}
