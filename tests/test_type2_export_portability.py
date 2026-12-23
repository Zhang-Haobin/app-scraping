from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from archive_fixtures import read_archived_question
from src.app_scraping.pipeline_state import file_hash, read_json
from src.app_scraping.type2_excel import SHEETS, portable_question, workbook_data, write_xlsx


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = ROOT / "archive/old_exports/outputs/substep6a-92207b17"


class PortableExportTests(unittest.TestCase):
    def test_packaged_paths_survive_relocation_and_unbundled_evidence_is_explicit(self):
        inputs = sorted((ACCEPTED / "questions").glob("*.json"))
        records = sorted(map(read_archived_question, inputs), key=lambda row: row["number"])
        self.assertEqual(len(records), 3)
        case = records[0]["case"]
        history_ocr = Path(case["ocr_dir"]) / "ocr.json"
        history_manifest = Path(case["capture_dir"]) / "manifest.json"
        originals = {path: file_hash(path) for path in [*inputs, history_ocr, history_manifest]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / "staging"
            cases = root / "moved" / "by-reviewer"
            origins = {item["uid"]: root / "historical" / item["uid"] for item in records}
            rows = workbook_data(staging, records, origins)
            cases.parent.mkdir()
            staging.rename(cases)
            self.assertEqual(tuple(rows), tuple(SHEETS))
            self.assertEqual([row[11] for row in rows["Questions"][1:]], list("DEC"))
            self.assertEqual([len(rows[name]) - 1 for name in SHEETS], [3, 1, 6])
            for raw, row in zip(records, rows["Questions"][1:]):
                delivered = read_json(cases / row[14])
                for key in ("stem", "options", "explanation", "needs_review", "audit_events"):
                    self.assertEqual(delivered[key], raw[key])
                packaged = delivered["case"]["package_files"]
                self.assertEqual(packaged["scope"], "package_relative")
                for field in ("manifest", "ocr_json", "ocr_markdown", "cropped_pages_dir"):
                    ref = Path(packaged[field])
                    self.assertFalse(ref.is_absolute())
                    self.assertTrue((cases / ref).exists())
                self.assertEqual(file_hash(cases / packaged["ocr_json"]), originals[history_ocr])
                self.assertEqual(file_hash(cases / packaged["manifest"]), originals[history_manifest])
                self.assertNotIn("capture_dir", delivered["case"])
                self.assertEqual(delivered["case"]["historical_source"]["capture_dir"]["path"], case["capture_dir"])
                for field in ("source_ocr", "source_window_ocr"):
                    ref = delivered[field]
                    self.assertEqual(ref, {"scope": "external_historical", "path": raw[field],
                                           "base": str(origins[raw["uid"]])})
                    self.assertFalse((cases / ref["path"]).exists())
            for row in rows["Case_Pages"][1:]:
                self.assertEqual((cases / row[7]).read_text(encoding="utf-8"), row[3])
                self.assertTrue((cases / row[6].split("#", 1)[0]).is_file())
            self.assertEqual(originals, {path: file_hash(path) for path in originals})

    def test_live_nested_references_are_marked_without_modifying_source_record(self):
        record = {"case": {"capture_dir": "/capture", "ocr_dir": "/ocr"},
                  "original": {"case_reference": {"cache_dir": "/capture", "ocr_json": "/ocr/ocr.json",
                                                  "ocr_markdown": "/ocr/ocr.md", "page_count": 6},
                               "ocr_documents": [{"source": "/capture/after.png", "text": "保留原文"}]}}
        row = ["", "", "", "", 6, "cases/manifest.json", "", "", 0,
               "cases/ocr.json", "cases/ocr.md", "cases/pages"]
        exported = portable_question(record, row)
        self.assertEqual(record["original"]["ocr_documents"][0]["source"], "/capture/after.png")
        self.assertEqual(exported["original"]["ocr_documents"][0]["source"],
                         {"scope": "external_historical", "path": "/capture/after.png"})
        self.assertEqual(exported["original"]["historical_case_reference"]["page_count"], 6)
        self.assertEqual(exported["original"]["ocr_documents"][0]["text"], "保留原文")

    def test_builder_sidecars_cannot_enter_published_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "delivery"
            out.mkdir()
            fake_node = root / "node"
            fake_node.touch()
            packages = root / "packages"
            packages.mkdir()
            def build(command, **kwargs):
                target = Path(command[-1])
                copyfile(ACCEPTED / "Type2.xlsx", target)
                for name in (".DS_Store", "._Type2.xlsx", "~$Type2.xlsx", "Type2.xlsx.inspect.ndjson"):
                    (target.parent / name).write_text("internal")
                return SimpleNamespace(returncode=0, stderr="")
            with (patch.dict("os.environ", {"ESTATE_NODE": str(fake_node), "ESTATE_NODE_MODULES": str(packages)}),
                  patch("src.app_scraping.type2_excel.subprocess.run", side_effect=build),
                  patch("src.app_scraping.type2_excel.verify_xlsx") as checked):
                write_xlsx(out, {})
            checked.assert_called_once()
            self.assertEqual([p.name for p in out.iterdir()], ["Type2.xlsx"])
            self.assertEqual(file_hash(out / "Type2.xlsx"), file_hash(ACCEPTED / "Type2.xlsx"))


if __name__ == "__main__":
    unittest.main()
