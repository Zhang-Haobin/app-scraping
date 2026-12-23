from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.app_scraping import case_navigation


class CaseNavigationCliTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name).resolve()
        (self.project / "config.yaml").write_text("{}", encoding="utf-8")

    def invoke(self, *args):
        def capture(config, cache, evidence, viewer_top, *, fast_case_scroll):
            cache.mkdir(parents=True, exist_ok=True)
            evidence.mkdir(parents=True)
            (evidence / "marker").write_text("new attempt", encoding="utf-8")
            return {"case_directory": str(cache), "fast": fast_case_scroll}

        out = StringIO()
        with (patch.object(case_navigation, "PROJECT_DIR", self.project),
              patch("sys.argv", ["case_navigation.py", *args]),
              patch.object(case_navigation, "run_navigation", side_effect=capture),
              redirect_stdout(out)):
            self.assertEqual(case_navigation.main(), 0)
        return json.loads(out.getvalue())

    def test_same_evidence_parent_can_be_reused_without_touching_old_files(self):
        evidence = self.project / "old-evidence"
        evidence.mkdir()
        marker = evidence / "marker"
        marker.write_text("original", encoding="utf-8")
        first, second = [self.invoke("--evidence", str(evidence)) for _ in range(2)]
        self.assertEqual(marker.read_text(encoding="utf-8"), "original")
        self.assertEqual(first["case_directory"], second["case_directory"])
        self.assertNotEqual(first["evidence_directory"], second["evidence_directory"])
        for result in (first, second):
            location = Path(result["evidence_directory"])
            self.assertEqual(location.parent.parent, evidence)
            self.assertRegex(location.parent.name, r"^\d{8}T\d{6}\.\d{6}Z-")
            self.assertTrue((location / "marker").is_file())

    def test_fresh_cache_is_unique_and_under_the_attempt_directory(self):
        first, second = [self.invoke("--fresh-cache", "--fast-case-scroll") for _ in range(2)]
        self.assertNotEqual(first["case_directory"], second["case_directory"])
        for result in (first, second):
            self.assertTrue(result["fast"])
            self.assertEqual(Path(result["case_directory"]).parent, Path(result["evidence_directory"]).parent)

    def test_existing_cache_keeps_new_evidence_under_runs(self):
        cache = self.project / "persistent"
        result = self.invoke("--cache", str(cache))
        self.assertEqual(Path(result["case_directory"]), cache)
        self.assertEqual(Path(result["evidence_directory"]).parent.parent, cache / "runs")


if __name__ == "__main__":
    unittest.main()
