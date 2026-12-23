"""Offline tests for Stage 2B Type 2 rules, image patches, review queue, replayable Qwen, and exports."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from src.app_scraping.correction import type2_rules as t2
from src.app_scraping.correction.type2_exports import (
    READABLE_SHEETS,
    build_qwen_pilot_dry_run,
    build_readable_workbook_data,
    build_standard_workbook_data,
)
from src.app_scraping.correction.type2_image_patches import (
    ImageBoundCasePatch,
    ImageBoundQuestionPatch,
    apply_image_verified_question_patches,
    apply_post_qwen_image_verified_case_patches,
)
from src.app_scraping.correction.type2_qwen import (
    PROMPT_SHA256,
    parse_type2_patches_json,
    run_pilot_qwen,
)
from src.app_scraping.correction.type2_reocr import crop_ink_stats
from src.app_scraping.correction.type2_review import build_review_queue
from src.app_scraping.correction.validation import (
    TYPE2_CORRECTION_DELIVERY,
    check_work_outputs,
)
from src.app_scraping.paths import PROJECT_ROOT
from src.app_scraping.pipeline_state import Pause
from src.app_scraping.type2_excel import SHEETS


def _sample_question(number=1, stem="題目", explanation="解析", options=None, sha="a" * 64):
    return {
        "uid": f"q-test-{number}",
        "number": number,
        "case": ("case-test-1", "cap1", "ocr1"),
        "answer": "A",
        "screenshots": [{"path": "/tmp/after.png", "sha256": sha}],
        "fields": {
            "stem": stem,
            "options": options or {"A": "甲", "B": "乙", "C": "丙", "D": "丁", "E": "戊"},
            "explanation": explanation,
        },
    }


class TestType2RulePromotionAndIsolation(unittest.TestCase):
    def test_safe_only_excludes_promoted_and_unverified_patterns(self) -> None:
        q = _sample_question(
            stem="電様與電嚣及本頻題目；處理貨款餘額；先議定用金。",
            explanation="反而多了新負\n□。物業涉及輕轕。信託戶口ー《常規規例》。",
            options={
                "A": "選項一 30%\n小旳選擇",
                "B": "選項二 30%",
                "C": "選項三 40%",
                "D": "法院發出旳遺囑",
                "E": "表格3内大廈",
            },
        )
        safe_q, safe_patches = t2.apply_question_rules(q, include_promoted=False, include_candidates=False)
        self.assertEqual(safe_q["fields"]["stem"], q["fields"]["stem"])
        self.assertEqual(safe_q["fields"]["explanation"], q["fields"]["explanation"])
        self.assertEqual(safe_q["fields"]["options"]["A"], q["fields"]["options"]["A"])
        self.assertEqual(safe_q["fields"]["options"]["D"], q["fields"]["options"]["D"])
        self.assertEqual(safe_q["fields"]["options"]["E"], "表格3內大廈")
        self.assertEqual(len([p for p in safe_patches if p.status == "applied"]), 1)

        # Safe rules must NOT blindly turn OCR misreads 剧本 (->副本) or 保險雑 (->保險箱) into plausible wrong words.
        c_pages = [{
            "page": 6, "image": {"path": "/tmp/p6.png", "sha256": "0" * 64},
            "blocks": [],
            "tables": [{"id": "T2", "cells": [{"row": 3, "column": 2, "bbox_px": [0, 0, 10, 10], "lines": [], "text": "已於簽署當日提供剧本；暫存辦公室保險雑"}]}],
        }]
        c_out, c_patches = t2.apply_case_rules(("c1", "cap", "ocr"), c_pages, include_promoted=True, include_candidates=False)
        self.assertEqual(c_out[0]["tables"][0]["cells"][0]["text"], "已於簽署當日提供剧本；暫存辦公室保險雑")
        self.assertEqual(c_patches, [])

    def test_promoted_rules_exact_scope_and_exclusions(self) -> None:
        q = _sample_question(
            stem="頻繁、頻道、頻率、頻密不可改；本頻題目與同頻事件須改；電様、電嚣、ー不自動改。",
            explanation="物業涉及輕轕。獨家選擇與讓租客選擇不可改。其他用金及某貨款不可泛化改。",
            options={
                "A": "思源設計有限公司\n小旳選擇",
                "B": "處理貨款餘額",
                "C": "先議定用金",
                "D": "甲 30%",
                "E": "乙 70%",
            },
        )
        out_q, _ = t2.apply_question_rules(q, include_promoted=True, include_candidates=False)
        self.assertIn("頻繁、頻道、頻率、頻密", out_q["fields"]["stem"])
        self.assertIn("本類題目與同類事件", out_q["fields"]["stem"])
        # 電様, 電嚣, ー must NOT be changed by promoted global rules.
        self.assertIn("電様、電嚣、ー", out_q["fields"]["stem"])
        self.assertIn("物業涉及轇轕", out_q["fields"]["explanation"])
        self.assertIn("獨家選擇與讓租客選擇", out_q["fields"]["explanation"])
        # Unapproved broad phrases must stay untouched.
        self.assertIn("其他用金及某貨款", out_q["fields"]["explanation"])
        self.assertEqual(out_q["fields"]["options"]["A"], "思源設計有限公司")
        self.assertEqual(out_q["fields"]["options"]["B"], "處理貸款餘額")
        self.assertEqual(out_q["fields"]["options"]["C"], "先議定佣金")
        # Percentage badges remain untouched (disabled heuristic rule).
        self.assertEqual(out_q["fields"]["options"]["D"], "甲 30%")
        self.assertEqual(out_q["fields"]["options"]["E"], "乙 70%")

    def test_image_verified_targeted_patch_requires_hash_match(self) -> None:
        q = _sample_question(1, explanation="反而多了新負\n□", sha="b" * 64)
        spec = ImageBoundQuestionPatch("q-test-1", 1, "explanation", "反而多了新負\n□", "反而多了新的負\n擔。", "r_img", "after.png", "b" * 64, (0, 0, 1, 1), "tester")
        out_qs, events = apply_image_verified_question_patches([q], [spec])
        self.assertEqual(out_qs[0]["fields"]["explanation"], "反而多了新的負\n擔。")
        self.assertEqual(events[0].tier, "image_verified")
        bad_spec = ImageBoundQuestionPatch("q-test-1", 1, "explanation", "反而多了新負\n□", "x", "r_img", "after.png", "c" * 64, (0, 0, 1, 1), "tester")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            apply_image_verified_question_patches([q], [bad_spec])

    def test_layered_evidence_guardrails(self) -> None:
        self.assertEqual(
            t2.check_type2_edit("2026-03-01", "2026-03-02", "r1")[0],  # type: ignore[index]
            "numeric_requires_image_evidence",
        )
        ev = {"kind": "image_verified", "image_sha256": "a" * 64, "bbox_px": [10, 20, 100, 30], "reviewer": "pilot-check"}
        self.assertIsNone(t2.check_type2_edit("2026-03-01", "2026-03-02", "r1", evidence=ev))
        self.assertEqual(
            t2.check_type2_edit("", "補填內容", "ai_fill", is_table_cell=True)[0],  # type: ignore[index]
            "empty_cell_autofill_forbidden",
        )
        self.assertEqual(
            t2.check_type2_edit("查閱送讓契及公契", "查閱送贈契及公契", "r2")[0],  # type: ignore[index]
            "whitelist_term",
        )


class TestCrossPageReocrAndQwenReplay(unittest.TestCase):
    def test_cross_page_table_classifier(self) -> None:
        lr_8 = {"kind": "table", "column_count": 8, "cells": [{"row": 1, "column": 1, "text": "註冊摘要編號 MEMORIAL NO."}, {"row": 1, "column": 8, "text": "備註 REMARKS"}]}
        lr_6 = {"kind": "table", "column_count": 6, "cells": [{"row": 1, "column": 1, "text": "註冊摘要編號"}, {"row": 1, "column": 6, "text": "備註 REMARKS"}]}
        val_6 = {"kind": "table", "column_count": 6, "cells": [{"row": 1, "column": 1, "text": "單位"}, {"row": 1, "column": 2, "text": "成交日期"}]}
        self.assertEqual(t2.classify_cross_page_table_pair(lr_8, lr_8), "same_table_continuation")
        self.assertEqual(t2.classify_cross_page_table_pair(lr_6, lr_8), "column_count_mismatch")
        self.assertEqual(t2.classify_cross_page_table_pair(lr_8, val_6), "different_table")

    def test_crop_ink_stats_blank_dash_and_text(self) -> None:
        blank = Image.new("L", (80, 30), 255)
        self.assertEqual(crop_ink_stats(blank)["classification"], "blank")
        dash = Image.new("L", (80, 30), 255)
        ImageDraw.Draw(dash).line([(30, 15), (48, 15)], fill=80, width=2)
        self.assertEqual(crop_ink_stats(dash)["classification"], "dash_symbol")
        text_img = Image.new("L", (80, 30), 255)
        ImageDraw.Draw(text_img).rectangle([10, 5, 45, 24], fill=40)
        self.assertEqual(crop_ink_stats(text_img)["classification"], "has_text_ink")

    def test_post_qwen_case_image_patch_verifies_hash_and_applies(self) -> None:
        ck = ("case-x", "cap", "ocr")
        cases = {
            ck: [{
                "page": 1,
                "image": {"path": "/tmp/page.png", "sha256": "c" * 64},
                "blocks": [{"text": "鄧個珊與授予害。"}],
                "tables": [],
            }]
        }
        spec = ImageBoundCasePatch(
            case_uid="case-x", page=1, target_type="block", target_id="block:0",
            row=None, column=None, old_fragment="鄧個珊與授予害", new_fragment="鄧佩珊與授予書",
            rule_name="test_case_img_patch", image_filename="page.png", image_sha256="c" * 64,
            bbox_px=(0, 0, 1, 1), reviewer="test",
        )
        out_cases, events = apply_post_qwen_image_verified_case_patches(cases, (spec,))
        self.assertEqual(out_cases[ck][0]["blocks"][0]["text"], "鄧佩珊與授予書。")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].evidence["image_sha256"], "c" * 64)
        bad_spec = ImageBoundCasePatch(**{**spec.__dict__, "image_sha256": "d" * 64})
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            apply_post_qwen_image_verified_case_patches(cases, (bad_spec,))

    def test_qwen_pilot_injected_and_offline_replay_and_guards(self) -> None:
        q = _sample_question(1, stem="代理替賣方準備文件，並核對。")
        ck = ("c-1", "cap", "ocr")
        cases = {ck: [{
            "page": 1, "image": {"path": "/tmp/p1.png", "sha256": "0" * 64},
            "blocks": [{"text": "段落文字。"}],
            "tables": [{"id": "T1", "cells": [
                {"row": 1, "column": 1, "text": "—"},
                {"row": 1, "column": 2, "text": "金額HK$100"},
            ]}],
        }]}
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            run_dir = t / "run1"
            replay_out = t / "replay"

            def fake_caller(prompt: str):
                if "Type 2 題目" in prompt:
                    payload = {"patches": [{"target_id": "q-test-1", "field": "stem", "old": "準備文件", "new": "準備的文件"}]}
                else:
                    payload = {"patches": [
                        {"target_id": "c-1:p1:T1:r1c1", "field": "text", "old": "—", "new": "100"},
                        {"target_id": "c-1:p1:T1:r1c2", "field": "text", "old": "HK$100", "new": "HK$200"},
                    ]}
                return json.dumps(payload, ensure_ascii=False), 50, 20, 70, 5.0

            res = run_pilot_qwen([q], cases, run_dir, sleep_seconds=0.0, caller=fake_caller)
            self.assertEqual(res["questions"][0]["fields"]["stem"], "代理替賣方準備的文件，並核對。")
            self.assertEqual(res["cases"][ck][0]["tables"][0]["cells"][0]["text"], "—")
            self.assertEqual(res["cases"][ck][0]["tables"][0]["cells"][1]["text"], "金額HK$100")
            statuses = [d["status"] for d in res["decisions"]]
            self.assertIn("applied", statuses)
            self.assertIn("rejected:readonly_cell", statuses)
            self.assertIn("rejected:numeric_requires_image_evidence", statuses)

            # 100% offline replay reproduces exact same output & decisions without caller!
            rep = run_pilot_qwen([q], cases, replay_out, sleep_seconds=0.0, replay_dir=run_dir)
            self.assertEqual(rep["mode"], "replay")
            self.assertEqual(rep["questions"][0]["fields"]["stem"], res["questions"][0]["fields"]["stem"])
            self.assertEqual(rep["decisions"], res["decisions"])
            self.assertEqual(rep["usage"], res["usage"])

    def test_parse_bare_array_fences_think_and_wrapped_prose(self) -> None:
        bare = '[{"target_id": "x", "field": "text", "old": "New Teritories", "new": "New Territories"}]'
        self.assertEqual(len(parse_type2_patches_json(bare)), 1)
        fenced_think = '<think>check</think>\n```json\n{"patches": [{"target_id": "x", "field": "text", "old": "a", "new": "b"}]}\n```'
        self.assertEqual(len(parse_type2_patches_json(fenced_think)), 1)
        wrapped = '以下是修正補丁：\n[{"target_id": "x", "field": "text", "old": "a", "new": "b"}]\n完成。'
        self.assertEqual(len(parse_type2_patches_json(wrapped)), 1)
        with self.assertRaises(ValueError):
            parse_type2_patches_json('[{"truncated": ')

    def test_invalid_json_retry_logs_failed_attempts_and_finish_reason(self) -> None:
        q = _sample_question(1, stem="代理替賣方準備文件。")
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            calls = {"n": 0}

            def flaky_caller(prompt: str):
                calls["n"] += 1
                if calls["n"] == 1:
                    return '[{"broken": ', 10, 5, 15, 2.0, "length"
                return '[{"target_id": "q-test-1", "field": "stem", "old": "準備文件", "new": "準備的文件"}]', 10, 8, 18, 2.0, "stop"

            res = run_pilot_qwen([q], {}, t / "ok_after_retry", sleep_seconds=0.0, max_json_retries=2, caller=flaky_caller)
            self.assertEqual(calls["n"], 2)
            self.assertIsNone(res["stopped_reason"])
            self.assertEqual(res["usage"]["total_tokens"], 33)
            saved = json.loads((t / "ok_after_retry" / "batches" / "q-01.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["finish_reason"], "stop")
            self.assertEqual(len(saved["failed_attempts"]), 1)
            self.assertEqual(saved["failed_attempts"][0]["finish_reason"], "length")

            # Exhaust retries -> saves raw response + finish_reason and stops cleanly.
            res2 = run_pilot_qwen(
                [q], {}, t / "always_bad", sleep_seconds=0.0, max_json_retries=1,
                caller=lambda _p: ('{"patches": [', 10, 20, 30, 1.0, "length"),
            )
            self.assertEqual(res2["stopped_reason"], "invalid_json:q-01")
            bad_saved = json.loads((t / "always_bad" / "batches" / "q-01.json").read_text(encoding="utf-8"))
            self.assertEqual(bad_saved["raw_response_content"], '{"patches": [')
            self.assertEqual(bad_saved["finish_reason"], "length")
            self.assertEqual(len(bad_saved["failed_attempts"]), 2)

    def test_resume_skips_completed_question_batches_and_reapplies_edits(self) -> None:
        qs = [_sample_question(i, stem=f"題目{i}準備文件。") for i in range(1, 7)]
        ck = ("c-1", "cap", "ocr")
        cases = {ck: [{"page": 1, "image": {"path": "/tmp/p1.png", "sha256": "0" * 64}, "blocks": [{"text": "段落。"}], "tables": []}]}
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            seen = []

            def step1(prompt: str):
                seen.append("q" if "Type 2 題目" in prompt else "c")
                if "Type 2 題目" in prompt:
                    if "q-test-1" in prompt:
                        return '{"patches": [{"target_id": "q-test-1", "field": "stem", "old": "準備文件", "new": "準備的文件"}]}', 20, 5, 25, 1.0, "stop"
                    return '{"patches": []}', 20, 2, 22, 1.0, "stop"
                return '{"bad":', 30, 10, 40, 1.0, "length"

            r1 = run_pilot_qwen(qs, cases, run_dir, batch_size_q=5, sleep_seconds=0.0, max_json_retries=0, caller=step1)
            self.assertEqual(r1["completed_batches"], ["q-01", "q-02"])
            self.assertEqual(r1["stopped_reason"], "invalid_json:c-01")
            seen.clear()

            # Resume from c-01: q-01 & q-02 must NOT be called again, and q-test-1 edit must remain applied!
            r2 = run_pilot_qwen(
                qs, cases, run_dir, batch_size_q=5, sleep_seconds=0.0, max_json_retries=0,
                caller=lambda p: (seen.append("q" if "Type 2 題目" in p else "c") or '[{"target_id": "c-1:p1:block:0", "field": "text", "old": "段落。", "new": "段落文字。"}]', 30, 12, 42, 1.0, "stop"),
            )
            self.assertEqual(seen, ["c"])
            self.assertEqual(r2["completed_batches"], ["c-01", "q-01", "q-02"])
            self.assertEqual(r2["questions"][0]["fields"]["stem"], "題目1準備的文件。")
            self.assertEqual(r2["cases"][ck][0]["blocks"][0]["text"], "段落文字。")

    def test_mixed_request_params_resume_remaining_only_and_replay_preserves_params(self) -> None:
        qs = [_sample_question(i, stem=f"題目{i}準備文件。") for i in range(1, 21)]
        # 4 cases (6+6+5+1 = 18 pages) -> 7 case batches (2+2+2+1 = c-01..c-07).
        ck1 = ("c-1", "cap", "ocr")
        ck2 = ("c-2", "cap", "ocr")
        ck3 = ("c-3", "cap", "ocr")
        ck4 = ("c-4", "cap", "ocr")
        def _mk_pages(n: int, prefix: str):
            return [
                {"page": p, "blocks": [{"text": f"{prefix}第{p}頁遺曬認證摘錄。"}], "tables": []}
                for p in range(1, n + 1)
            ]
        cases = {ck1: _mk_pages(6, "一"), ck2: _mk_pages(6, "二"), ck3: _mk_pages(5, "三"), ck4: _mk_pages(1, "四")}
        legacy_params = {
            "model": "qwen3.8-27b", "temperature": 0.0,
            "response_format": {"type": "json_object"}, "enable_thinking": False,
            "prompt_version": "type2-pilot-v1", "system_prompt_sha256": PROMPT_SHA256,
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "pilot"
            batches = run_dir / "batches"
            batches.mkdir(parents=True)
            for bid in ("q-01", "q-02", "q-03", "q-04"):
                (batches / f"{bid}.json").write_text(json.dumps({
                    "batch_id": bid, "kind": "question", "request_params": legacy_params,
                    "raw_response_content": '{"patches": []}',
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                }, ensure_ascii=False), encoding="utf-8")
            (batches / "c-01.json").write_text(json.dumps({
                "batch_id": "c-01", "kind": "case", "request_params": legacy_params,
                "raw_response_content": '[{"target_id": "c-1:p1:block:0", "field": "text", "old": "一第1頁遺曬認證摘錄。", "new": "一第1頁遺囑認證摘錄。"}]',
                "usage": {"prompt_tokens": 11959, "completion_tokens": 381, "total_tokens": 12340},
            }, ensure_ascii=False), encoding="utf-8")
            (run_dir / "checkpoint.json").write_text(json.dumps({
                "model": "qwen3.8-27b", "prompt_version": "type2-pilot-v1",
                "system_prompt_sha256": PROMPT_SHA256,
                "completed_batches": ["c-01", "q-01", "q-02", "q-03", "q-04"],
                "usage": {"prompt_tokens": 21054, "completion_tokens": 995, "total_tokens": 22049},
                "decisions": [{
                    "target_id": "c-1:p1:block:0", "field": "text", "status": "applied",
                    "old": "一第1頁遺曬認證摘錄。", "new": "一第1頁遺囑認證摘錄。",
                    "batch_id": "c-01", "kind": "case",
                }],
                "stopped_reason": None,
            }, ensure_ascii=False), encoding="utf-8")

            calls = []
            def fake_caller(prompt: str):
                calls.append(prompt)
                return '{"patches": []}', 50, 5, 55, 1.0, "stop"

            res = run_pilot_qwen(qs, cases, run_dir, sleep_seconds=0.0, caller=fake_caller)
            # Only remaining 6 case batches (c-02..c-07) are called; c-01 is never re-billed.
            self.assertEqual(len(calls), 6)
            self.assertEqual(len(res["completed_batches"]), 11)
            self.assertEqual(res["usage"], {
                "prompt_tokens": 21054 + 6 * 50,
                "completion_tokens": 995 + 6 * 5,
                "total_tokens": 22049 + 6 * 55,
            })
            self.assertEqual(res["cases"][ck1][0]["blocks"][0]["text"], "一第1頁遺囑認證摘錄。")
            # Legacy batches preserve request_params without max_tokens; new batches record max_tokens=2048.
            self.assertNotIn("max_tokens", json.loads((batches / "c-01.json").read_text())["request_params"])
            self.assertEqual(json.loads((batches / "c-02.json").read_text())["request_params"]["max_tokens"], 2048)

            # Replaying mixed legacy/new batches into a fresh directory succeeds without error and preserves params.
            replay_out = root / "replay"
            rep = run_pilot_qwen(qs, cases, replay_out, sleep_seconds=0.0, replay_dir=run_dir)
            self.assertEqual(len(rep["completed_batches"]), 11)
            self.assertEqual(rep["usage"], {
                "prompt_tokens": 4 * 100 + 11959 + 6 * 50,
                "completion_tokens": 4 * 10 + 381 + 6 * 5,
                "total_tokens": 4 * 110 + 12340 + 6 * 55,
            })
            self.assertNotIn("max_tokens", json.loads((replay_out / "batches" / "q-01.json").read_text())["request_params"])
            self.assertNotIn("max_tokens", json.loads((replay_out / "batches" / "c-01.json").read_text())["request_params"])
            self.assertEqual(json.loads((replay_out / "batches" / "c-02.json").read_text())["request_params"]["max_tokens"], 2048)
            self.assertEqual(rep["cases"][ck1][0]["blocks"][0]["text"], "一第1頁遺囑認證摘錄。")


class TestReviewQueueExportsAndIsolation(unittest.TestCase):
    def test_output_guard_allows_type2_corrected_only(self) -> None:
        with self.assertRaisesRegex(Pause, "outside a permitted directory"):
            check_work_outputs(PROJECT_ROOT / "delivery/Type2/Type2.xlsx", delivery=True)
        check_work_outputs(TYPE2_CORRECTION_DELIVERY / "pilot-test" / "Type2.xlsx", delivery=True)

    def test_review_queue_deduplication_and_p0_tiering(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_json = root / "q.json"
            c_json = root / "ocr.json"
            q_json.write_text(json.dumps({
                "needs_review": [
                    {"code": "low_confidence", "field": "stem"},
                    {"code": "low_confidence", "field": "stem"},
                    {"code": "unreadable_character", "field": "explanation", "text": "□"},
                    {"code": "roman_verification_inconclusive", "field": "explanation", "text": "（1）"},
                    {"code": "ocr_readings_differ", "field": "stem"},
                    {"code": "ocr_readings_differ", "field": "stem"},
                ]
            }), encoding="utf-8")
            c_json.write_text(json.dumps({
                "case_label": "測試個案",
                "pages": [{
                    "page": 1,
                    "needs_review": [
                        {"code": "low_confidence_cell", "line_ids": ["p001-l001"]},
                        {"code": "faint_ink", "line_ids": ["p001-l002"]},
                        {"code": "possible_missing_cell", "detail": "T1 第 2 行第 8 列為空"},
                    ],
                }],
            }), encoding="utf-8")

            class FakeSrc:
                questions = [{
                    "uid": "q-1", "number": 1, "case": ("c-1", "cap", "ocr"),
                    "raw_ocr": {"path": str(q_json)},
                    "screenshots": [{"path": "/tmp/s.png"}],
                    "fields": {"stem": "（未閉合", "options": {"A": "a"}, "explanation": ""},
                }]
                cases = {
                    ("c-1", "cap", "ocr"): [{
                        "page": 1, "image": {"path": "/tmp/p1.png"}, "ocr": {"path": str(c_json)},
                        "blocks": [],
                        "tables": [{"id": "T1", "kind": "table", "row_count": 2, "column_count": 8,
                                    "cells": [{"row": 2, "column": 8, "text": ""}],
                                    "unassigned": [{"text": "HK$80,000"}]}],
                    }]
                }

            items, summary = build_review_queue(FakeSrc())
            self.assertEqual(summary["stats_only_total"], 3)
            diff_items = [i for i in items if "ocr_readings_differ" in i["codes"]]
            self.assertEqual(len(diff_items), 1)
            self.assertEqual(diff_items[0]["merged_count"], 2)
            p0_codes = {i["codes"] for i in items if i["priority"] == "P0"}
            self.assertIn("unreadable_character", p0_codes)
            self.assertIn("roman_verification_inconclusive", p0_codes)
            self.assertIn("faint_ink", p0_codes)
            self.assertIn("possible_missing_cell", p0_codes)
            self.assertIn("unassigned_line", p0_codes)
            self.assertIn("empty_cell", p0_codes)

    def test_standard_and_readable_workbook_schemas_and_dry_run(self) -> None:
        q = _sample_question(1, stem="題幹", explanation="解析")
        ck = ("case-test-1", "cap1", "ocr1")
        cases = {ck: [{
            "page": 1, "image": {"path": "/tmp/p1.png"},
            "blocks": [{"type": "paragraph", "text": "鄧佩珊已修正", "lines": [{"line_id": "p1-l1", "text": "鄧個珊舊文"}]}],
            "tables": [{
                "id": "T1", "kind": "table", "layout": "grid", "row_count": 1, "column_count": 2,
                "unassigned": [],
                "cells": [
                    {"row": 1, "column": 1, "rowspan": 1, "colspan": 1, "text": "New Territories", "lines": [{"line_id": "p1-c1", "text": "New Teritories"}]},
                    {"row": 1, "column": 2, "rowspan": 1, "colspan": 1, "text": "HK$80,000現金", "lines": []},
                ],
            }],
            "reading_order": [{"type": "block", "index": 0}, {"type": "table", "index": 0}],
        }]}
        labels = {ck: "測試個案"}
        with TemporaryDirectory() as tmp:
            std = build_standard_workbook_data([q], cases, labels, {}, {}, {}, Path(tmp))
            for sheet, cols in SHEETS.items():
                self.assertEqual(tuple(std[sheet][0]), cols)
            std_page_md = std["Case_Pages"][1][3]
            self.assertIn("鄧佩珊已修正", std_page_md)
            self.assertNotIn("鄧個珊舊文", std_page_md)
            self.assertIn("New Territories", std_page_md)
            self.assertIn("HK$80,000現金", std_page_md)
            readable = build_readable_workbook_data([q], cases, labels, {}, {}, {}, {}, {}, {}, {})
            for sheet, cols in READABLE_SHEETS.items():
                self.assertEqual(tuple(readable[sheet][0]), cols)
            self.assertEqual(readable["Questions"][0][:6], ["题号", "案例名称", "题干", "选项A", "选项B", "选项C"])
            self.assertIn("鄧佩珊已修正", readable["Case_Pages"][1][2])
            dry = build_qwen_pilot_dry_run([q], cases, labels)
            self.assertEqual(dry["mode"], "dry_run_offline_no_api_call")
            self.assertEqual(dry["total_requests"], 2)
