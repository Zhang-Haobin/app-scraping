"""Disk-backed offline question simulator and readers for previously approved runs."""

from dataclasses import asdict
from pathlib import Path
import re
from shutil import copy2

from PIL import Image

from .atomic_files import atomic_json
from .case_navigation import Detection
from .ocr_risk import footer_event, summarize, type2_passes
from .pipeline_state import Pause, component, digest, read_json


def normalize_result(screen, record, risk, case=None, **extra):
    return {"uid": screen.uid, "kind": screen.kind, "number": screen.number, "total": screen.total,
            **record, **risk, "case": case, **extra}


class Replay:
    def __init__(self, fixture, data_root, scope, run_id, mode):
        self.base = fixture.resolve(strict=True).parent
        self.payload = read_json(fixture)
        if self.payload["scope"] != asdict(scope):
            raise Pause("fixture bank and sequence must match explicit configuration")
        self.scope = scope
        self.rows = self.payload["questions"]
        if not self.rows:
            raise Pause("empty fixture")
        self.path = (data_root.resolve() / scope.bank_id / scope.edition / component(mode) /
                     "runs" / component(run_id) / "offline-viewport.json")
        self.fixture_id = digest(self.payload)

    def source(self, path):
        return (self.base / path).resolve(strict=True)

    def progress(self):
        if self.path.is_file():
            data = read_json(self.path)
            if data["fixture"] != self.fixture_id:
                raise Pause("different replay fixture for this run")
            return data
        return {"fixture": self.fixture_id, "index": 0, "answers": [], "turns": []}

    @property
    def item(self):
        return self.rows[self.progress()["index"]]

    def observe(self):
        from .unified_pipeline import Screen
        row = self.item
        return Screen(self.scope, row["kind"], row["number"], row["total"], row["fingerprint"],
                      row.get("already_answered", False) or row["number"] in self.progress()["answers"],
                      row.get("source_id"), row.get("case_number"))

    def proved_no_effect(self, action, old):
        state = self.progress()
        if not old.same_question(self.observe()):
            return False
        return old.number not in state["answers" if action == "answer" else "turns"]

    def answer(self, screen):
        state = self.progress()
        if self.observe().answered or not screen.same_question(self.observe()):
            raise Pause("duplicate or mismatched simulated answer")
        state["answers"].append(screen.number)
        atomic_json(self.path, state)

    def next(self, screen):
        state = self.progress()
        if state["index"] + 1 >= len(self.rows) or not self.observe().answered or not screen.same_question(self.observe()):
            raise Pause("simulated turn lacks a verified next fixture")
        state["turns"].append(screen.number)
        state["index"] += 1
        atomic_json(self.path, state)

    def case_for(self, store, screen):
        info = self.payload["cases"][screen.case_number]
        detection = Detection("type2", number=screen.case_number, name=info["name"], card_title=info["card_title"])
        return store.resolve(detection, lambda work, prior: self.source(info["capture"]),
                             self.source(info["ocr"]) if info.get("ocr") else None)

    def save_before(self, screen, destination):
        source = self.source(self.item["directory"])
        name = self.item.get("before", "before.png" if screen.kind == "type2" else "01.png")
        copy2(source / name, destination / "window.png")

    def capture(self, screen, destination):
        source = self.source(self.item["directory"])
        if screen.kind == "type2":
            from .type2_question import completed_question
            result = completed_question(source, (screen.number, screen.total))
            for name in [*result["screenshots"], "before-ocr.json", "after-ocr.json", "run.json", "question.json"]:
                copy2(source / name, destination / name)
            atomic_json(destination / "capture.json", {"screenshots": result["screenshots"], "capture_complete": True})
        else:
            meta = read_json(source / "metadata.json")
            if (meta["original_question_number"], meta["original_total_questions"]) != (screen.number, screen.total):
                raise Pause("Type 1 fixture counter does not match its screenshot metadata")
            for name in meta["screenshots"]:
                if not re.fullmatch(r"[0-9]+\.png", name):
                    raise Pause("invalid Type 1 screenshot name")
                copy2(source / name, destination / name)
            copy2(source / "metadata.json", destination / "metadata.json")
            atomic_json(destination / "capture.json", meta)

    @staticmethod
    def validate_capture(path, screen):
        data = read_json(path / "capture.json")
        screens = data["screenshots"]
        if data.get("capture_complete") is not True or not screens or len(screens) != len(set(screens)):
            raise Pause("screenshot set incomplete")
        for name in screens:
            if Path(name).name != name or not name.endswith(".png"):
                raise Pause("invalid screenshot name")
            with Image.open(path / name) as image:
                image.verify()

    def recognize(self, capture, screen, case):
        if screen.kind == "type2":
            sample = read_json(capture / "question.json")
            run = read_json(capture / "run.json")
            if (sample["case_key"] != f"case-{case['number']}" or sample["correct_answer"] != run["correct_answer"]):
                raise Pause("replayed case/answer proof conflicts")
            original_ref = sample["case_reference"]
            if original_ref["ocr_json_sha256"] != self.case_ocr_hash(case):
                raise Pause("replayed question links to another case OCR version")
            after = read_json(capture / "after-ocr.json")
            risk = summarize(type2_passes(sample, run, read_json(capture / "before-ocr.json"), after),
                             [*sample["needs_review"], *footer_event(run["after"], after)])
            return normalize_result(screen, {"stem": sample["stem"], "options": sample["options"],
                                             "answer": sample["correct_answer"], "explanation": sample["explanation"]},
                                    risk, case, checked_answer=True, checked_explanation=True,
                                    source_ocr="capture/question.json", source_window_ocr="capture/after-ocr.json")
        return self.recognize_type1(capture, screen)

    @staticmethod
    def case_ocr_hash(case):
        from .pipeline_state import file_hash
        return file_hash(Path(case["ocr_dir"]) / "ocr.json")

    def recognize_type1(self, capture, screen):
        from .ocr_layout import capture_overlap_hints, load_templates
        from .question_ocr import process_question
        from .vision_ocr import make_request

        metadata = read_json(capture / "metadata.json")
        scale = int(metadata["pixel_scale"])
        if not 1 <= scale <= 3 or abs(metadata["pixel_scale"] - scale) > .03:
            raise Pause("Type 1 fixture pixel scale is unconfirmed")
        settings = self.payload["type1_layout"]
        request = make_request()
        out, meta = process_question(capture, capture_overlap_hints(metadata), settings,
                                     load_templates(), scale, request, False, 0)
        meta["vision_revision"] = int(request.revision())
        return type1_result(screen, out, meta)


def type1_result(screen, out, meta):
    selected = meta.get("modes", {}).get(meta.get("selected_mode")) or {}
    risk = summarize({field: {"fields": lines} for field, lines in selected.get("selected_lines", {}).items()},
                     [*meta.get("notes", ()), *selected.get("notes", ())])
    return normalize_result(screen, {"stem": out["test_content"],
                                     "options": {letter: out[f"test_answer_{letter.lower()}"] for letter in "ABCDE"
                                                 if out[f"test_answer_{letter.lower()}"]},
                                     "answer": out["real_answer"], "explanation": out["real_answer_description"]},
                            risk, checked_answer=meta.get("layout_answer") == out["real_answer"] and bool(out["real_answer"]),
                            checked_explanation=meta["status"] == "complete",
                            legacy_record=out, legacy_metadata={**meta, "question": screen.uid})
