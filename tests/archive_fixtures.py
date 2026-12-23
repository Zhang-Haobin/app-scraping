"""Load the archived Type 2 records without changing their provenance on disk."""

from pathlib import Path

from src.app_scraping.pipeline_state import read_json


ANALYSIS_ARCHIVE = Path(__file__).resolve().parents[1] / "archive" / "analysis"
CASE_ROOTS = {
    "substep6b-pilot": ANALYSIS_ARCHIVE / "substep6b-pilot",
    "unified-substep6a": ANALYSIS_ARCHIVE / "03-type2-archive" / "unified-substep6a",
    "type2-performance": ANALYSIS_ARCHIVE / "type2-performance",
}


def read_archived_question(path):
    question = read_json(path)
    case = question["case"]
    for field in ("capture_dir", "ocr_dir"):
        _, separator, relative = case[field].rpartition("/analysis/")
        if not separator:
            raise ValueError(f"Unexpected archived case path in {path}: {case[field]}")
        group, *parts = Path(relative).parts
        root = CASE_ROOTS[group]
        target = root.joinpath(*parts).resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_dir():
            raise ValueError(f"Invalid archived case path in {path}: {target}")
        case[field] = str(target)
    return question
