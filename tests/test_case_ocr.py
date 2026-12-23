import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from src.app_scraping.case_ocr import (FILE_NAMES, check_document, choose_retry, file_hash, load_cache, markdown, page_structure,
                      retry_line, validation)


def box(ident, text, x, y, w=45, h=12, confidence=1.0):
    return {"id": ident, "text": text, "bbox_px": [x, y, w, h], "confidence": confidence}


def no_retry(*args):
    raise AssertionError("unexpected Vision retry")


def process(image, rows, recognize=no_retry):
    raw = {"lines": rows, "text": "\n".join(row["text"] for row in rows)}
    return page_structure(image, raw, 1, 2, None, recognize)


def grid(horizontal, vertical):
    image = Image.new("RGB", (400, 420), "white")
    pen = ImageDraw.Draw(image)
    for x1, x2, y in horizontal:
        pen.line((x1, y, x2, y), fill="black", width=2)
    for y1, y2, x in vertical:
        pen.line((x, y1, x, y2), fill="black", width=2)
    return image


class LayoutTests(unittest.TestCase):
    def test_grid_mapping_and_multiple_lines_in_one_cell(self):
        image = grid([(20, 380, y) for y in (120, 155, 210)], [(120, 210, x) for x in (20, 175, 380)])
        rows = [box("a", "項目 Item", 28, 130), box("b", "內容 Details", 180, 130),
                box("c", "地址 Address", 28, 165), box("d", "第一行", 180, 164),
                box("e", "Second line", 180, 183)]
        table = process(image, rows)["tables"][0]
        self.assertEqual((table["layout"], table["row_count"], table["column_count"]), ("grid", 2, 2))
        self.assertEqual([cell["text"] for cell in table["cells"]], ["項目 Item", "內容 Details", "地址 Address", "第一行\nSecond line"])

    def test_merged_cell_spans_are_only_from_grid(self):
        image = grid([(20, 380, y) for y in (120, 158, 200)], [(120, 200, 20), (120, 200, 380), (158, 200, 175)])
        rows = [box("a", "Merged title", 30, 130), box("b", "一", 30, 168), box("c", "Two", 182, 168)]
        table = process(image, rows)["tables"][0]
        first = table["cells"][0]
        self.assertEqual((first["row"], first["column"], first["rowspan"], first["colspan"]), (1, 1, 1, 2))

    def test_vertical_span_from_partial_horizontal_rule(self):
        image = grid([(20, 380, 120), (176, 380, 161), (20, 380, 202)],
                     [(120, 202, x) for x in (20, 175, 380)])
        rows = [box("a", "一", 30, 155), box("b", "Top", 185, 135), box("c", "Bottom", 185, 180)]
        table = process(image, rows)["tables"][0]
        self.assertEqual(table["row_count"], 2)
        self.assertEqual(table["cells"][0]["rowspan"], 2)

    def test_borderless_alignment_and_bilingual_text(self):
        image = grid([], [])
        rows = [box(f"k{i}", f"項目 {i}", 24, y) for i, y in enumerate((140, 170, 200))]
        rows += [box(f"v{i}", f"English {i}", 180, y) for i, y in enumerate((141, 171, 201))]
        page = process(image, rows)
        table, = page["tables"]
        self.assertEqual((table["layout"], table["kind"], table["row_count"]), ("alignment", "key_value", 3))
        self.assertIn("English 2", markdown({"case_label": "Test", "pages": [page]}))
        self.assertEqual(page["raw_text"].count("English"), 3)

    def test_borderless_value_only_baseline_stays_with_its_key(self):
        image = grid([], [])
        rows = [box(f"k{i}", f"項目 {i}", 24, y) for i, y in enumerate((130, 165, 200))]
        rows += [box(f"v{i}", f"English {i}", 180, y) for i, y in enumerate((130, 165, 200))]
        rows.append(box("wrap", "Continued", 180, 149, h=12))
        table, = process(image, rows)["tables"]
        self.assertEqual(table["cells"][1]["text"], "English 0\nContinued")

    def test_crossing_line_split_by_word_boxes(self):
        image = grid([(20, 380, y) for y in (120, 155, 210)], [(120, 210, x) for x in (20, 175, 380)])
        datum = box("c", "English 中文", 30, 170, 240)
        datum["words"] = [box(None, "English", 30, 170), box(None, "中文", 205, 170)]
        page = process(image, [box("a", "項目", 30, 130), box("b", "內容", 180, 130), datum])
        cells = page["tables"][0]["cells"]
        self.assertEqual([cell["text"] for cell in cells[2:]], ["English", "中文"])
        self.assertEqual(page["raw_boxes"][-1]["text"], "English 中文")
        self.assertTrue(all(cell["lines"][0]["word_fragment"] for cell in cells[2:]))

    def test_unlocated_crossing_box_is_preserved_for_review(self):
        image = grid([(20, 380, y) for y in (120, 155, 210)], [(120, 210, x) for x in (20, 175, 380)])
        page = process(image, [box("a", "項目", 30, 130), box("b", "內容", 180, 130),
                               box("c", "Uncertain placement", 30, 170, 240)])
        self.assertEqual(page["tables"][0]["unassigned"][0]["line_id"], "c")
        self.assertTrue(any(issue["code"] == "ambiguous_cell" for issue in page["needs_review"]))

    def test_bilingual_footer_is_excluded_from_tables_and_body(self):
        image = grid([(20, 380, y) for y in (95, 125, 156, 361)], [])
        rows = [box("a", "ITEM", 28, 101), box("b", "VALUE", 180, 101),
                box("c", "Date", 28, 135), box("d", "2026-08-20", 180, 135),
                box("e", "PRN: 78-42", 28, 373), box("f", "第1頁，共2頁 PAGE 1 OF 2", 220, 373, 145)]
        page = process(image, rows)
        self.assertEqual(page["footer"]["page_numbers"], {"zh": [1, 2], "en": [1, 2]})
        self.assertEqual({row["line_id"] for row in page["footer"]["lines"]}, {"e", "f"})
        cell_ids = {line["line_id"] for cell in page["tables"][0]["cells"] for line in cell["lines"]}
        self.assertEqual(cell_ids, {"a", "b", "c", "d"})

    def test_disagreeing_footer_is_flagged(self):
        page = process(grid([], []), [box("f", "第1頁，共2頁 PAGE 3 OF 2", 220, 369, 145)])
        self.assertEqual(page["footer"]["page_numbers"]["en"], [3, 2])
        self.assertIn("footer_page_number", {issue["code"] for issue in page["needs_review"]})


class RetryTests(unittest.TestCase):
    def test_generic_validators(self):
        self.assertEqual(validation("2026-02-30；HK$7,50,000"), ["amount_format", "date_format"])
        self.assertEqual(validation("ABC1?9", "MEMORIAL NO."), ["document_id_format"])
        self.assertEqual(validation("2024-02-29；HK$7,050,000"), [])
        self.assertEqual(validation("AB-2020-201", "文書編號"), [])

    def test_local_crop_retries_critical_low_confidence_and_flags_conflict(self):
        def recognize(crop, request, label):
            self.assertEqual(label, "low")
            self.assertEqual(crop.size, (176 * 2, 18 * 2))
            return {"lines": [box("roi", "2026-01-19", 6, 6, w=300, h=24, confidence=.99)], "elapsed_ms": 1}
        row = box("low", "2026-01-18", 40, 130, w=167, confidence=.4)
        page = process(grid([], []), [row], recognize)
        self.assertEqual(page["blocks"][0]["text"], "2026-01-18")
        retry, = page["retries"]
        self.assertIn("critical_low_confidence", retry["reasons"])
        self.assertEqual(retry["candidate"]["text"], "2026-01-19")
        self.assertFalse(retry["adopted"])
        self.assertIn("retry_conflict", {issue["code"] for issue in page["needs_review"]})

    def test_only_non_substantive_changes_can_be_adopted(self):
        src = box("a", "HK$ 12,000", 10, 20, confidence=.3)
        candidate = {"text": "HK$12,000", "confidence": .7}
        self.assertEqual(choose_retry(src, candidate, [], "")[0], True)
        candidate["text"] = "HK$17,000"
        self.assertEqual(choose_retry(src, candidate, [], ""), (False, "unresolved_conflict", True))

    def test_empty_retry_remains_auditable(self):
        row = box("a", "HK$O", 20, 130, confidence=.3)
        read = lambda *args: {"lines": [], "elapsed_ms": .2}
        result = retry_line(grid([], []), row, ["amount_format"], "", None, read)
        self.assertEqual((result["scale"], result["decision"], result["needs_review"]), (2, "no_spatial_match", True))

    def test_document_id_change_requires_local_roi_and_matching_repeated_headers(self):
        pages = []
        for number, value, heading in ((1, "A11", "First bundle"), (2, "A11", "First bundle"),
                                       (3, "A1I", "First bundle"), (4, "B23", "Second bundle")):
            ident = f"head{number}"
            lines = [{"line_id": ident, **box(ident, f"PRINT CONTROL: {value}", 250, 20)},
                     box("title", heading, 150, 20), box("issuer", heading + " publisher", 20, 20)]
            pages.append({"page": number, "size_px": [400, 420], "header": {"lines": lines},
                          "warnings": [], "needs_review": [], "tables": [],
                          "retries": [{"line_id": ident, "candidate": {"text": "PRINT CONTROL: A11", "confidence": .5},
                                       "decision": "unresolved_conflict"}] if number == 3 else []})
        check_document(pages)
        retry, = pages[2]["retries"]
        self.assertTrue(retry["adopted"])
        self.assertEqual([item["page"] for item in retry["supporting_readings"]], [1, 2])
        self.assertEqual(pages[3]["header"]["lines"][0]["text"], "PRINT CONTROL: B23")


class CacheTests(unittest.TestCase):
    def make_cache(self, root):
        pages = []
        for number in (1, 2):
            directory = root / "pages" / f"p{number}"
            directory.mkdir(parents=True)
            for name in FILE_NAMES - {"metadata.json"}:
                Image.new("RGB", (2, 2), (0, 0, number)).save(directory / name)
            (directory / "metadata.json").write_text(json.dumps(
                {"page": number, "total": 2, "page_sha256": str(number), "page_size_px": [2, 2]}))
            pages.append({"page": number, "path": directory.relative_to(root).as_posix(),
                          "files_sha256": {name: file_hash(directory / name) for name in FILE_NAMES}})
        manifest = {"expected_pages": 2, "actual_pages": 2, "status": "captured",
                    "identity": {"status": "verified"}, "pages": pages}
        (root / "manifest.json").write_text(json.dumps(manifest))
        return manifest

    def test_verified_cache_is_read_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self.make_cache(root)
            before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
            _, inputs, hashes = load_cache(root)
            self.assertEqual([source[0] for source in inputs], [1, 2])
            self.assertEqual(len(hashes), 7)
            self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()})

    def test_wrong_manifest_order_or_actual_count_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.make_cache(root)
            manifest["pages"].reverse()
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "page order"):
                load_cache(root)

    def test_corrupted_page_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_cache(root)
            (root / "pages/p2/page.png").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "hash or path mismatch"):
                load_cache(root)


if __name__ == "__main__":
    unittest.main()
