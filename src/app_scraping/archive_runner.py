"""Run a historical analysis entry point with its original imports."""

import argparse
from importlib import import_module
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory

from .paths import BANK_SCHEMA, PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = args.script.resolve()
    roots = (PROJECT_ROOT / "analysis", PROJECT_ROOT / "archive" / "analysis")
    if not script.is_file() or not any(script.is_relative_to(root) for root in roots):
        parser.error("provide a Python script in an analysis archive")

    if script.parent.name != "baseline" or script.name not in {"question_ocr.py", "ocr_review.py", "vision_ocr.py"}:
        parser.error("provide a baseline command entry point")
    # Sibling OCR modules come from this archived version.
    sys.path.insert(0, str(script.parent))
    for name in ("practice_trial", "vision_ocr"):
        if not script.with_name(f"{name}.py").exists():
            sys.modules[name] = import_module(f"src.app_scraping.{name}")
    sys.argv[:] = [str(script), *args.arguments]
    if script.name == "question_ocr.py":
        entry = run_path(str(script))["main"]
        with TemporaryDirectory(prefix="estate-baseline-") as directory:
            resources = Path(directory)
            (resources / BANK_SCHEMA.name).symlink_to(BANK_SCHEMA)
            for name in ("config.yaml", "logs"):
                (resources / name).symlink_to(PROJECT_ROOT / name)
            entry.__globals__["ROOT"] = resources
            return entry()
    run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    raise SystemExit(main())
