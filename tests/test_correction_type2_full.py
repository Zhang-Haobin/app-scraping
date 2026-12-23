"""Offline unit tests for Stage 2C short-ID mapping, 2B reuse, budget cap, re-OCR helpers, and exports."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.app_scraping.correction.type2_full import _export_case_markdown_docs
from src.app_scraping.correction.type2_image_patches import (
    STAGE2C_EXTRA_PILOT_CASE_PATCHES,
    apply_post_qwen_image_verified_case_patches,
)
from src.app_scraping.correction import type2_qwen as q2b
from src.app_scraping.correction.type2_qwen_v2 import (
    DEFAULT_MAX_NEW_TOKENS_BUDGET,
    PROMPT_SHA256_2C,
    PROMPT_VERSION_2C,
    TYPE2_SYSTEM_PROMPT_2C,
    build_case_batch_prompt_2c,
    build_question_batch_prompt_2c,
    build_stage2c_schedule,
    run_stage2c_qwen,
    verify_and_extract_2b_pilot_reuse,
)
from src.app_scraping.correction.type2_reocr_full import (
    _has_valid_date,
    _has_valid_hk_amount,
    _has_valid_memorial_id,
    _is_short_hyphen,
)
from src.app_scraping.correction.type2_rules import text_sha256


def _mk_q(num: int, stem: str = "題目準備文件。") -> dict:
    return {
        "uid": f"q-{num:064x}",
        "number": num,
        "case": ("case-a", "cap", "ocr"),
        "answer": "A",
        "screenshots": [],
        "fields": {
            "stem": stem,
            "options": {"A": "甲", "B": "乙", "C": "丙", "D": "丁", "E": "戊"},
            "explanation": "解析。",
        },
    }


def _mk_case(uid: str, pages_text: list[str]) -> tuple[tuple[str, str, str], list[dict]]:
    ck = (uid, "cap1", "ocr1")
    pages = []
    for p, txt in enumerate(pages_text, start=1):
        pages.append({
            "page": p,
            "image": {"path": f"/tmp/p{p}.png", "sha256": f"{p:064x}"},
            "blocks": [{"type": "paragraph", "text": txt, "lines": [{"line_id": f"p{p}-l0", "text": "舊文"}]}],
            "tables": [{
                "id": "T1", "kind": "table", "layout": "grid", "row_count": 1, "column_count": 2, "unassigned": [],
                "cells": [
                    {"row": 1, "column": 1, "rowspan": 1, "colspan": 1, "text": "地址New Teritories", "lines": [{"line_id": f"p{p}-c1", "text": "地址New Teritories"}]},
                    {"row": 1, "column": 2, "rowspan": 1, "colspan": 1, "text": "—", "lines": []},
                ],
            }],
            "reading_order": [{"type": "block", "index": 0}, {"type": "table", "index": 0}],
        })
    return ck, pages


class TestStage2CShortIdAndPrompt(unittest.TestCase):
    def test_prompt_2c_is_isolated_from_frozen_2b(self) -> None:
        self.assertEqual(q2b.PROMPT_VERSION, "type2-pilot-v1")
        self.assertEqual(PROMPT_VERSION_2C, "type2-full-v2")
        self.assertNotEqual(PROMPT_SHA256_2C, q2b.PROMPT_SHA256)
        self.assertIn("20 字", TYPE2_SYSTEM_PROMPT_2C)
        self.assertIn("『』", TYPE2_SYSTEM_PROMPT_2C)
        self.assertIn("\\n", TYPE2_SYSTEM_PROMPT_2C)
        self.assertEqual(DEFAULT_MAX_NEW_TOKENS_BUDGET, 500_000)

    def test_short_id_bijection_and_omit_readonly_false(self) -> None:
        qs = [_mk_q(1), _mk_q(2)]
        q_prompt, q_map, _ = build_question_batch_prompt_2c(qs)
        self.assertEqual(list(q_map.keys()), ["q1", "q2"])
        self.assertEqual(q_map["q1"]["target_id"], qs[0]["uid"])
        self.assertEqual(q_map["q2"]["target_id"], qs[1]["uid"])
        self.assertNotIn(qs[0]["uid"], q_prompt)

        ck, pages = _mk_case("case-" + "a" * 64, ["段落內容。"])
        c_prompt, c_map, _ = build_case_batch_prompt_2c(ck[0], pages)
        self.assertNotIn(ck[0], c_prompt)
        self.assertNotIn('"readonly": false', c_prompt)
        self.assertIn('"readonly": true', c_prompt)
        self.assertEqual(c_map["p1:b0"]["target_id"], f"{ck[0]}:p1:block:0")
        self.assertEqual(c_map["p1:T1:r1c1"]["target_id"], f"{ck[0]}:p1:T1:r1c1")
        self.assertEqual(c_map["p1:T1:r1c2"]["target_id"], f"{ck[0]}:p1:T1:r1c2")


class TestStage2CReuseBudgetAndReplay(unittest.TestCase):
    def _write_fake_pilot(self, pilot_dir: Path, pq: dict, ck: tuple, pages: list, *, stopped=None, n_batches=11):
        (pilot_dir / "qwen_pilot").mkdir(parents=True, exist_ok=True)
        (pilot_dir / "pre_qwen_input.json").write_text(json.dumps({
            "questions": [pq],
            "cases": {"|".join(ck): pages},
        }, ensure_ascii=False), encoding="utf-8")
        (pilot_dir / "qwen_pilot" / "checkpoint.json").write_text(json.dumps({
            "prompt_version": "type2-pilot-v1",
            "system_prompt_sha256": q2b.PROMPT_SHA256,
            "completed_batches": [f"b-{i:02d}" for i in range(1, n_batches + 1)],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
            "decisions": [{
                "target_id": pq["uid"], "number": pq["number"], "field": "stem",
                "status": "applied", "old": "準備文件", "new": "準備的文件",
                "before_sha256": text_sha256(pq["fields"]["stem"]),
                "after_sha256": text_sha256(pq["fields"]["stem"].replace("準備文件", "準備的文件")),
                "batch_id": "q-01", "kind": "question",
            }],
            "stopped_reason": stopped,
        }, ensure_ascii=False), encoding="utf-8")

    def test_pilot_reuse_verifies_sha256_and_rejects_drift(self) -> None:
        pq = _mk_q(1, stem="題目準備文件。")
        q2 = _mk_q(2, stem="新題目。")
        ck_p, pg_p = _mk_case("case-" + "1" * 64, ["試點頁。"])
        ck_n, pg_n = _mk_case("case-" + "2" * 64, ["新增頁。"])
        with TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "pilot"
            self._write_fake_pilot(pdir, pq, ck_p, pg_p)
            reused = verify_and_extract_2b_pilot_reuse([pq, q2], {ck_p: pg_p, ck_n: pg_n}, pdir)
            self.assertEqual(reused["pilot_q_uids"], [pq["uid"]])
            self.assertEqual(reused["pilot_case_uids"], [ck_p[0]])

            sched = build_stage2c_schedule(
                [pq, q2], {ck_p: pg_p, ck_n: pg_n},
                exclude_q_uids=reused["pilot_q_uids"], exclude_case_uids=reused["pilot_case_uids"],
            )
            self.assertEqual([s[0] for s in sched], ["q2c-001", "c2c-001"])

            # Mutating 1 char invalidates reuse immediately.
            pq_bad = _mk_q(1, stem="題目準備改動。")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_and_extract_2b_pilot_reuse([pq_bad, q2], {ck_p: pg_p, ck_n: pg_n}, pdir)

            # Incomplete pilot checkpoint rejected.
            self._write_fake_pilot(pdir, pq, ck_p, pg_p, n_batches=10)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify_and_extract_2b_pilot_reuse([pq, q2], {ck_p: pg_p, ck_n: pg_n}, pdir)

    def test_budget_hard_cap_atomic_resume_cross_batch_isolation_and_replay(self) -> None:
        pq = _mk_q(1, stem="試點準備文件。")
        q2 = _mk_q(2, stem="新增題遺曬認證。")
        ck_p, pg_p = _mk_case("case-" + "1" * 64, ["試點。"])
        ck_n, pg_n = _mk_case("case-" + "2" * 64, ["新案例鄧個珊。"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "pilot"
            self._write_fake_pilot(pdir, pq, ck_p, pg_p)
            reused = verify_and_extract_2b_pilot_reuse([pq, q2], {ck_p: pg_p, ck_n: pg_n}, pdir)
            run_dir = root / "full"

            # First run hits 100-token new budget after q2c-001; also injects a bad cross-batch ID 'q99'.
            calls = []
            def caller_cap(prompt: str):
                calls.append(prompt)
                return json.dumps({"patches": [
                    {"id": "q1", "field": "stem", "old": "遺曬認證", "new": "遺囑認證"},
                    {"id": "q99", "field": "stem", "old": "新題目", "new": "壞改動"},
                ]}, ensure_ascii=False), 90, 20, 110, 1.0, "stop"

            r1 = run_stage2c_qwen(
                [pq, q2], {ck_p: pg_p, ck_n: pg_n}, run_dir,
                reused_pilot=reused, max_new_total_tokens=100, sleep_seconds=0.0, caller=caller_cap,
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(r1["stopped_reason"], "token_budget_exceeded")
            self.assertEqual(r1["completed_batches"], ["q2c-001"])
            self.assertEqual(list(run_dir.glob(".checkpoint*.tmp*")), [])
            # Canonical target_id restored; bad short_id skipped; reused 2B edit preserved.
            statuses = {(d.get("short_id"), d.get("status"), d.get("target_id")) for d in r1["new_decisions"]}
            self.assertIn(("q1", "applied", q2["uid"]), statuses)
            self.assertIn(("q99", "skipped_invalid_target", None), statuses)
            self.assertEqual(r1["questions"][0]["fields"]["stem"], "試點準備的文件。")
            self.assertEqual(r1["questions"][1]["fields"]["stem"], "新增題遺囑認證。")

            # Resume with higher budget calls ONLY c2c-001.
            calls2 = []
            def caller_resume(prompt: str):
                calls2.append(prompt)
                return json.dumps({"patches": [
                    {"id": "p1:b0", "field": "text", "old": "鄧個珊", "new": "鄧佩珊"},
                    {"id": "p1:T1:r1c1", "field": "text", "old": "New Teritories", "new": "New Territories"},
                ]}, ensure_ascii=False), 60, 15, 75, 1.0, "stop"

            r2 = run_stage2c_qwen(
                [pq, q2], {ck_p: pg_p, ck_n: pg_n}, run_dir,
                reused_pilot=reused, max_new_total_tokens=500_000, sleep_seconds=0.0, caller=caller_resume,
            )
            self.assertEqual(len(calls2), 1)
            self.assertIsNone(r2["stopped_reason"])
            self.assertEqual(r2["completed_batches"], ["c2c-001", "q2c-001"])
            self.assertEqual(r2["new_usage"], {"prompt_tokens": 150, "completion_tokens": 35, "total_tokens": 185})
            self.assertEqual(r2["combined_usage"]["total_tokens"], 1100 + 185)
            self.assertEqual(r2["cases"][ck_n][0]["blocks"][0]["text"], "新案例鄧佩珊。")
            self.assertEqual(r2["cases"][ck_n][0]["tables"][0]["cells"][0]["text"], "地址New Territories")

            # Offline replay reproduces exact decisions & usage with zero network calls.
            rep_dir = root / "replay"
            rep = run_stage2c_qwen(
                [pq, q2], {ck_p: pg_p, ck_n: pg_n}, rep_dir,
                reused_pilot=reused, sleep_seconds=0.0, replay_dir=run_dir,
            )
            self.assertEqual(rep["mode"], "replay")
            self.assertEqual(rep["new_usage"], r2["new_usage"])
            self.assertEqual(rep["new_decisions"], r2["new_decisions"])
            self.assertEqual(rep["cases"][ck_n][0]["blocks"][0]["text"], "新案例鄧佩珊。")

            # Corrupted short_id_map on replay fails loudly.
            bad_b = json.loads((run_dir / "batches" / "c2c-001.json").read_text(encoding="utf-8"))
            bad_b["short_id_map"]["p1:b0"]["target_id"] = "tampered"
            (run_dir / "batches" / "c2c-001.json").write_text(json.dumps(bad_b, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "short_id_map mismatch"):
                run_stage2c_qwen([pq, q2], {ck_p: pg_p, ck_n: pg_n}, root / "rep_bad", reused_pilot=reused, replay_dir=run_dir)


class TestStage2CReocrHelpersAndExports(unittest.TestCase):
    def test_format_and_hyphen_helpers(self) -> None:
        self.assertTrue(_has_valid_date("06/08/2021"))
        self.assertTrue(_has_valid_date("2026-07-14 09:18"))
        self.assertFalse(_has_valid_date("32/13/2021"))
        self.assertTrue(_has_valid_memorial_id("21082301567"))
        self.assertTrue(_has_valid_memorial_id("180629031\n43"))
        self.assertFalse(_has_valid_memorial_id("f:KS6062805"))
        self.assertTrue(_has_valid_hk_amount("成交價達HK$8,000,000或以上"))
        self.assertFalse(_has_valid_hk_amount("HK$3,180,000,0\n00"))
        self.assertTrue(_is_short_hyphen({"classification": "has_text_ink", "ink_ratio": 0.001, "ink_bbox": [8, 18, 4, 1]}))
        self.assertFalse(_is_short_hyphen({"classification": "has_text_ink", "ink_ratio": 0.14, "ink_bbox": [5, 5, 60, 18]}))

    def test_extra_pilot_patches_defined_and_case_markdown_exports_synced_text(self) -> None:
        self.assertEqual(len(STAGE2C_EXTRA_PILOT_CASE_PATCHES), 2)
        ck1, pg1 = _mk_case("case-" + "b" * 64, ["修正後正文"])
        ck2, pg2 = _mk_case("case-" + "c" * 64, ["第二案"])
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "delivery"
            meta = _export_case_markdown_docs({ck1: pg1, ck2: pg2}, {ck1: "案一", ck2: "案二"}, out)
            self.assertEqual(meta["case_docs"], 2)
            self.assertEqual(meta["page_docs"], 2)
            md1 = (out / "cases" / ck1[0] / ck1[1] / ck1[2] / "ocr.md").read_text(encoding="utf-8")
            self.assertIn("修正後正文", md1)
            self.assertNotIn("舊文", md1)
            self.assertTrue((out / "cases" / "INDEX.md").exists())
