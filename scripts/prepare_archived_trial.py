"""Prepare a working copy of an archived trial's OCR checkpoint."""

import argparse
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path, help="archived trial state directory containing run.json")
    parser.add_argument("--output", type=Path, required=True, help="new OCR checkpoint directory")
    args = parser.parse_args()
    state, output = args.state.resolve(), args.output.resolve()
    if not state.is_relative_to(ROOT / "archive" / "analysis"):
        parser.error("state must be under archive/analysis")
    if args.output.is_symlink() or output.exists() or (output.is_relative_to(ROOT)
            and not output.is_relative_to(ROOT / "data" / "trials")):
        parser.error("output must be a new directory under data/trials or outside the repository")

    try:
        manifest = json.loads((state / "run.json").read_text(encoding="utf-8"))
        saved = Path(manifest["captures"])
        if not saved.is_absolute() or saved.parent.name != "captures" or not saved.name.startswith("trial-"):
            raise ValueError(f"unexpected recorded capture path: {saved}")
        archive = ROOT / "archive" / "captures" / "trial-archive"
        captures = (archive / saved.name).resolve(strict=True)
        if not captures.is_relative_to(archive) or not captures.is_dir():
            raise ValueError(f"invalid archived capture batch: {captures}")
        manifest["captures"] = str(captures)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".trial-checkpoint-", dir=output.parent) as temp:
            stage = Path(temp)
            if (state / "items").is_dir():
                copytree(state / "items", stage / "items")
            (stage / "run.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
            stage.rename(output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(captures)


if __name__ == "__main__":
    main()
