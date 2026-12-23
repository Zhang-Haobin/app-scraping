import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image

from src.app_scraping.case_reader import Paper
from src.app_scraping.case_scroll import Navigator, Profile, View, measure_shift, plan_move, select_profile


class CaseScrollTests(unittest.TestCase):
    def test_actual_signed_pixel_movement_and_zero(self):
        rng = np.random.default_rng(51)
        doc = np.full((1600, 450), 244, dtype=np.uint8)
        for y in range(20, 1560, 17):
            for x in rng.integers(4, 400, size=9):
                doc[y:y + 5, x:x + 11] = rng.integers(5, 160)
        first = doc[60:760]
        after = doc[197:897]
        self.assertEqual(measure_shift(first, after), 137)
        self.assertEqual(measure_shift(after, first), -137)
        self.assertEqual(measure_shift(first, first.copy()), 0)
        self.assertIsNone(measure_shift(first, first[:-1]))
        subpixel = cv2.warpAffine(doc, np.float32(((1, 0, 0), (0, 1, -137.35))),
                                  (doc.shape[1], doc.shape[0]), flags=cv2.INTER_LINEAR)
        self.assertIn(measure_shift(first, subpixel[60:760]), (137, 138))

    def test_choose_only_bidirectionally_verified_method(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "probe.json"
            rows = []
            for method, values in (("quartz", [0, 0, 0, 0]), ("drag", [100, 100, -100, -100])):
                for shift, sign in zip(values, (1, 1, -1, -1)):
                    rows.append({"method": method, "shift_points": shift, "signed_request": sign * 100,
                                 "stable": True, "settle_seconds": 0.6})
            path.write_text(json.dumps(rows))
            self.assertEqual(select_profile(path), Profile("drag", 1))
            with self.assertRaisesRegex(ValueError, "正反"):
                select_profile(path, "quartz")

    def test_realign_relative_to_pdf_viewport(self):
        view = View(np.zeros((1688, 1718), dtype=np.uint8), 336, 2)
        page2 = Paper((168, 1380, 1551, 1688), True, False)
        amount, refining, goal = plan_move(view, [page2], (1, 400, 1370), 0, 2)
        self.assertEqual(amount, round(0.29 * (1688 - 336)))
        self.assertFalse(refining)
        self.assertEqual(goal, 2)
        cut_top = Paper((168, 336, 1551, 1310), False, True)
        amount, refining, goal = plan_move(view, [cut_top], (1, -670, 310), 0, 2)
        self.assertLess(amount, 0)
        self.assertTrue(refining)
        self.assertEqual(goal, 2)

    def test_refinement_is_decreasing_and_has_strict_cap(self):
        view = View(np.zeros((1688, 1718), dtype=np.uint8), 336, 2)
        nav = Navigator(SimpleNamespace(), Profile("drag", 1), Path("."))
        amounts = [abs(nav.adjusted(-400, True, 2, view)) for _ in range(5)]
        self.assertTrue(all(left > right for left, right in zip(amounts, amounts[1:])))
        with self.assertRaisesRegex(RuntimeError, "微调上限"):
            nav.adjusted(20, True, 2, view)

    def test_zero_displacement_stops_after_one_event(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "view.png"
            source.write_bytes(b"fixture")
            view = View(np.zeros((900, 800), dtype=np.uint8), 180, 2)
            events = []
            reader = SimpleNamespace(source=source, stable=lambda previous: view,
                                     send=lambda method, units: events.append(units))
            nav = Navigator(SimpleNamespace(), Profile("drag", 1), root)
            with self.assertRaisesRegex(RuntimeError, "位移为零"):
                nav.scroll(reader, view, 2, 128, False, root / "before.png")
            self.assertEqual(len(events), 1)
            self.assertEqual(nav.moves[0]["status"], "failed")
            self.assertEqual(nav.moves[0]["verification_retries"], 0)

    def test_stage_c_fixed_footer_excluded_measures_exact_shift(self):
        evidence = Path(
            "archive/analysis/case-reader-substep3/terminal-runs/20261222T061808.384690Z/"
            "repair-cache/case-1/navigation/20261222T062015.376828Z"
        )
        before_gray = np.asarray(Image.open(evidence / "before.png").convert("L"))
        after_gray = np.asarray(Image.open(evidence / "view.png").convert("L"))
        top, footer = 168 * 2, 49 * 2
        self.assertIsNone(measure_shift(View(before_gray, top, 2).content(), View(after_gray, top, 2).content()))
        self.assertEqual(
            measure_shift(View(before_gray, top, 2, footer=footer).content(),
                          View(after_gray, top, 2, footer=footer).content()),
            434,
        )


if __name__ == "__main__":
    unittest.main()
