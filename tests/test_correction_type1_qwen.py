#!/usr/bin/env python3
"""Unit tests for proofread_qwen.py."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

from src.app_scraping.correction import type1_rules as ct
from src.app_scraping.correction import type1_qwen as pq


def make_row(row_id: str = "T-1", **overrides: str) -> Dict[str, str]:
    row = {col: "" for col in ct.EXPECTED_COLUMNS}
    row["test_property_id"] = row_id
    row["test_content"] = "代理替賣方準備文件，並須核對查冊紀錄。"
    row["test_answer_a"] = "選項甲"
    row["test_answer_b"] = "選項乙"
    row["test_answer_c"] = "選項丙"
    row["test_answer_d"] = "選項丁"
    row["real_answer"] = "A"
    row["real_answer_description"] = "解析內容提及訂金不計算在內。"
    row["answer_wrong"] = "0"
    row["remark"] = "raw"
    row["create_time"] = "2026-01-01"
    row["update_time"] = "2026-01-02"
    row["isDelete"] = "0"
    row["type"] = "1"
    row.update(overrides)
    return row


def write_rows(path: Path, rows: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ct.EXPECTED_COLUMNS))
        w.writeheader()
        w.writerows(rows)


class TestJsonAndMagnitudeGuards(unittest.TestCase):
    def test_parse_patches_with_code_fences(self) -> None:
        raw = '```json\n{"patches": [{"row_id": 1, "field": "test_content", "old": "準備文件", "new": "準備的文件"}]}\n```'
        patches = pq.parse_patches_json(raw)
        self.assertEqual(len(patches), 1)
        self.assertEqual(patches[0]["row_id"], 1)

    def test_edit_magnitude_guard(self) -> None:
        self.assertIsNone(pq.check_edit_magnitude("準備文件，並須", "準備的文件，並須"))
        self.assertEqual(
            pq.check_edit_magnitude("一" * 31, "一" * 30)[0],  # type: ignore[index]
            "edit_len_limit",
        )
        self.assertEqual(
            pq.check_edit_magnitude("一" * 20, "一" * 36)[0],  # type: ignore[index]
            "edit_len_limit",
        )
        self.assertEqual(
            pq.check_edit_magnitude(
                "根據條例必須於七日內通知對方",
                "依照法規需要在一周裡告知對方",
            )[0],  # type: ignore[index]
            "edit_magnitude",
        )
        # Two tiny separated '的' insertions inside one short snippet remain allowed.
        self.assertIsNone(
            pq.check_edit_magnitude("賣方簽署合約及提交文件副本", "賣方簽署的合約及提交的文件副本")
        )

    def test_sanitize_error_text(self) -> None:
        scrubbed = pq.sanitize_error_text("bad auth sk-ws-12345.abc_DEF-9 end")
        self.assertNotIn("sk-ws-", scrubbed)
        self.assertIn("[REDACTED]", scrubbed)


class TestPatchApplicationAndInvariants(unittest.TestCase):
    def test_apply_skip_not_unique_and_reject_invariants(self) -> None:
        row = make_row(
            test_content="重複片段與重複片段。查閱送讓契及公契。稅率4.25%。\t附表欄",
            real_answer_description="普通解析",
        )
        batch_map = {1: dict(row)}
        orig_map = {1: dict(row)}
        patches = [
            # Valid local fix
            {"row_id": 1, "field": "real_answer_description", "old": "普通解析", "new": "普通的解析"},
            # Non-unique match
            {"row_id": 1, "field": "test_content", "old": "重複片段", "new": "重複的片段"},
            # Numeric invariant violation
            {"row_id": 1, "field": "test_content", "old": "稅率4.25%。", "new": "稅率4.50%。"},
            # Whitelist 送讓契 violation
            {"row_id": 1, "field": "test_content", "old": "查閱送讓契及公契", "new": "查閱送贈契及公契"},
            # Tab removal violation
            {"row_id": 1, "field": "test_content", "old": "。\t附表欄", "new": "。附表欄"},
            # Edit magnitude violation
            {
                "row_id": 1,
                "field": "test_content",
                "old": "重複片段與重複片段。",
                "new": "完全改寫的一段不同文字。",
            },
            # Invalid row_id / field
            {"row_id": 99, "field": "test_content", "old": "a", "new": "b"},
            {"row_id": 1, "field": "real_answer", "old": "A", "new": "B"},
        ]
        updates, diffs = pq._apply_batch_patches([1], batch_map, orig_map, patches)
        self.assertEqual(updates[1]["real_answer_description"], "普通的解析")
        self.assertNotIn("test_content", updates[1])

        statuses = [d.status for d in diffs]
        self.assertEqual(statuses.count("llm"), 1)
        self.assertIn("skipped_not_unique", statuses)
        self.assertIn("llm_rejected:numeric_invariant", statuses)
        self.assertIn("llm_rejected:whitelist_term", statuses)
        self.assertIn("llm_rejected:tab_structure", statuses)
        self.assertIn("llm_rejected:edit_magnitude", statuses)
        self.assertIn("skipped_invalid_row", statuses)
        self.assertIn("skipped_invalid_field", statuses)
        # Tab-bearing row flagged correctly
        tab_diffs = [d for d in diffs if d.field == "test_content" and d.tab_context == "field"]
        self.assertEqual(len(tab_diffs), 5)

    def test_division_hyphen_patch_allowed_without_weakening_numeric_guard(self) -> None:
        row = make_row(real_answer_description="倒數：1-0.04=25。通告15-04。")
        batch_map = {1: dict(row)}
        orig_map = {1: dict(row)}
        patches = [
            {"row_id": 1, "field": "real_answer_description", "old": "1-0.04=25", "new": "1÷0.04=25"},
            {"row_id": 1, "field": "real_answer_description", "old": "1÷0.04=25", "new": "1÷0.05=25"},
            {"row_id": 1, "field": "real_answer_description", "old": "通告15-04", "new": "通告15÷04"},
        ]
        updates, diffs = pq._apply_batch_patches([1], batch_map, orig_map, patches)
        self.assertEqual(updates[1]["real_answer_description"], "倒數：1÷0.04=25。通告15-04。")
        self.assertEqual([d.status for d in diffs], [
            "llm",
            "llm_rejected:numeric_invariant",
            "llm_rejected:numeric_invariant",
        ])

        # Changing '-' to '+' must still be rejected.
        row2 = make_row(real_answer_description="倒數：1-0.04=25。")
        _, diffs2 = pq._apply_batch_patches(
            [1],
            {1: dict(row2)},
            {1: dict(row2)},
            [{"row_id": 1, "field": "real_answer_description", "old": "1-0.04=25", "new": "1+0.04=25"}],
        )
        self.assertEqual(diffs2[0].status, "llm_rejected:numeric_invariant")

        # Prompt must mention duplicate chars and curly quotes while forbidding guessing garbled text.
        self.assertIn("把把", pq.SYSTEM_PROMPT)
        self.assertIn("不要硬猜", pq.SYSTEM_PROMPT)


class TestRunnerCheckpointQuotaAndMock(unittest.TestCase):
    def test_checkpoint_resume_skips_completed_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            inp, out, diff, ckpt = t / "in.csv", t / "out.csv", t / "diff.csv", t / "ckpt.json"
            write_rows(inp, [make_row("ID-1"), make_row("ID-2")])

            calls: List[int] = []

            def fake_caller(prompt: str) -> Tuple[str, int, int, int]:
                calls.append(1)
                return json.dumps({"patches": []}), 10, 2, 12

            res1 = pq.run_proofread(
                input_path=inp,
                output_path=out,
                diff_path=diff,
                checkpoint_path=ckpt,
                rows_arg="1",
                batch_size=1,
                sleep_seconds=0.0,
                caller=fake_caller,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(res1.completed_rows, [1])
            self.assertEqual(res1.usage.total_tokens, 12)

            # Now resume with rows 1,2 -> only row 2 should trigger an API call.
            res2 = pq.run_proofread(
                input_path=inp,
                output_path=out,
                diff_path=diff,
                checkpoint_path=ckpt,
                rows_arg="1,2",
                batch_size=1,
                sleep_seconds=0.0,
                caller=fake_caller,
            )
            self.assertEqual(len(calls), 2)
            self.assertEqual(res2.completed_rows, [1, 2])
            self.assertEqual(res2.usage.total_tokens, 24)

    def test_quota_403_stops_gracefully_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            inp, out, diff, ckpt = t / "in.csv", t / "out.csv", t / "diff.csv", t / "ckpt.json"
            write_rows(inp, [make_row("ID-1"), make_row("ID-2")])

            attempts = {"n": 0}

            def quota_caller(prompt: str) -> Tuple[str, int, int, int]:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    return (
                        json.dumps(
                            {
                                "patches": [
                                    {
                                        "row_id": 1,
                                        "field": "real_answer_description",
                                        "old": "提及訂金不計算",
                                        "new": "提及的訂金不計算",
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        ),
                        20,
                        5,
                        25,
                    )
                raise pq.QuotaStopError("HTTP 403 AllocationQuota.FreeTierOnly")

            res = pq.run_proofread(
                input_path=inp,
                output_path=out,
                diff_path=diff,
                checkpoint_path=ckpt,
                batch_size=1,
                sleep_seconds=0.0,
                caller=quota_caller,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(attempts["n"], 2)  # No retry on 403!
            self.assertEqual(res.stopped_reason, "quota_403")
            self.assertEqual(res.completed_rows, [1])
            self.assertEqual(res.applied_count, 1)
            self.assertTrue(ckpt.exists())
            ckpt_text = ckpt.read_text(encoding="utf-8")
            self.assertEqual(json.loads(ckpt_text)["stopped_reason"], "quota_403")
            self.assertNotIn("sk-", ckpt_text)

    def test_mock_end_to_end_and_preserved_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            inp, out, diff, ckpt = t / "in.csv", t / "out.csv", t / "diff.csv", t / "ckpt.json"
            r1 = make_row("ID-1")
            r2 = make_row("ID-2", real_answer_description="無需改動。")
            write_rows(inp, [r1, r2])

            res = pq.run_proofread(
                input_path=inp,
                output_path=out,
                diff_path=diff,
                checkpoint_path=ckpt,
                mock=True,
                batch_size=2,
                sleep_seconds=0.0,
            )
            self.assertIsNone(res.stopped_reason)
            self.assertEqual(res.applied_count, 1)
            with out.open("r", encoding="utf-8-sig", newline="") as f:
                out_rows = list(csv.DictReader(f))
            self.assertEqual(len(out_rows), 2)
            self.assertIn("提及的訂金不計算", out_rows[0]["real_answer_description"])
            for col in ct.PRESERVED_COLS:
                self.assertEqual(out_rows[0][col], r1[col])
                self.assertEqual(out_rows[1][col], r2[col])
            with diff.open("r", encoding="utf-8-sig", newline="") as f:
                d_rows = list(csv.DictReader(f))
            self.assertEqual(len(d_rows), 1)
            self.assertEqual(d_rows[0]["status"], "llm")


if __name__ == "__main__":
    unittest.main()
