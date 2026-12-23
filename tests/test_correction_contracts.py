"""Offline isolation, source identity and correction checkpoint tests."""

from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.app_scraping.correction import store, type1_qwen
from src.app_scraping.correction.baseline import EVIDENCE, STAGE_EVIDENCE, read_baseline
from src.app_scraping.correction.engine import Stage
from src.app_scraping.correction.formats import EXPECTED_COLUMNS, byte_hash, type1_bytes
from src.app_scraping.correction.source_ledger import PRODUCTION_SCOPES, frozen_ledger
from src.app_scraping.correction.type1_patches import PatchSpec, apply_bound_patches, bind_patches
from src.app_scraping.correction.type1_source import Type1Snapshot, bind_reviewed_rows
from src.app_scraping.correction.validation import check_work_outputs
from src.app_scraping.paths import PROJECT_ROOT
from src.app_scraping.pipeline_state import Pause, Scope, file_hash


def question(stem):
    return {**dict.fromkeys(EXPECTED_COLUMNS, ""), "test_content": stem}


class BoundPatches(unittest.TestCase):
    def test_sequential_patches_target_uid_even_if_rows_reorder(self):
        rows = [question("原文合法"), question("保持原文")]
        specs = (PatchSpec(1, "test_content", "test", "原文", "修訂"),
                 PatchSpec(1, "test_content", "test", "修訂合法", "定稿"))
        patches = bind_patches(rows, ["uid-a", "uid-b"], specs)
        actual = apply_bound_patches(rows[::-1], ["uid-b", "uid-a"], patches)
        self.assertEqual([r["test_content"] for r in actual], ["保持原文", "定稿"])
        self.assertEqual(rows[0]["test_content"], "原文合法")
        self.assertEqual(patches[0].after_sha256, patches[1].before_sha256)

    def test_wrong_uid_hash_nonunique_and_patched_input_conflict(self):
        spec = PatchSpec(1, "test_content", "test", "原文", "修訂")
        rows = [question("驗證原文")]
        bound, = bind_patches(rows, ["uid"], [spec])
        with self.assertRaisesRegex(Pause, "unknown UID"):
            apply_bound_patches(rows, ["other"], [bound])
        with self.assertRaisesRegex(Pause, "input hash conflict"):
            apply_bound_patches([question("另有原文")], ["uid"], [bound])
        with self.assertRaisesRegex(Pause, "output hash conflict"):
            apply_bound_patches(rows, ["uid"], [replace(bound, after_sha256="incorrect")])
        with self.assertRaisesRegex(Pause, "found 2"):
            bind_patches([question("原文原文")], ["uid"], [spec])
        revised = apply_bound_patches(rows, ["uid"], [bound])
        with self.assertRaisesRegex(Pause, "input hash conflict"):
            apply_bound_patches(revised, ["uid"], [bound])


class SourceIsolation(unittest.TestCase):
    def test_output_guard_refuses_production_paths_input_and_hard_links(self):
        with self.assertRaisesRegex(Pause, "outside a permitted directory"):
            check_work_outputs(PROJECT_ROOT / "data/production/eaqe/production/type1/state.sqlite3")
        with TemporaryDirectory() as temp:
            source = Path(temp) / "original.csv"
            source.write_bytes(b"original")
            with self.assertRaisesRegex(Pause, "distinct from their input"):
                check_work_outputs(source, source=source)
            alias = Path(temp) / "alias.csv"
            alias.hardlink_to(source)
            with self.assertRaisesRegex(Pause, "hard-linked"):
                check_work_outputs(alias)

    def test_review_binding_checks_actual_field_content_and_image(self):
        raw = [question("題目"), question("原文")]
        ref = [{"uid": "u1", "number": 1, "screenshots": []},
               {"uid": "u2", "number": 2, "screenshots": [{"path": "image.png", "sha256": "image-sha"}]}]
        review = [{"number": 2, "source": "image.png", "source_sha256": "image-sha", "reviewed_transcription": "校訂"}]
        reviewed = [raw[0], question("校訂")]
        self.assertEqual([item["uid"] for item in bind_reviewed_rows(raw, reviewed, ref, review)], ["u1", "u2"])
        with self.assertRaisesRegex(Pause, "unexpected pre-reviewed text"):
            bind_reviewed_rows(raw, reviewed[::-1], ref, review)
        with self.assertRaisesRegex(Pause, "unexpected pre-reviewed text"):
            bind_reviewed_rows(raw, reviewed, ref, [{**review[0], "source_sha256": "incorrect"}])

    def test_frozen_ledger_is_read_only_and_refuses_active_writer_or_wal(self):
        scope = Scope("fixture", "edition", "sequence")
        with TemporaryDirectory() as temp, patch.dict(PRODUCTION_SCOPES, {"type1": (scope, "run", 1)}):
            root = Path(temp).resolve()
            directory = root / "fixture" / "edition" / "type1"
            directory.mkdir(parents=True)
            database = directory / "state.sqlite3"
            (root / ".ui.lock").touch()
            (directory / ".export.lock").touch()
            with sqlite3.connect(database) as db:
                db.executescript("CREATE TABLE runs(id, scope); CREATE TABLE questions(uid, evidence, state);")
                raw_scope = {"bank_id": "fixture", "edition": "edition", "sequence_id": "sequence"}
                db.execute("INSERT INTO runs VALUES (?,?)", ("run", json.dumps(raw_scope)))
                evidence = {"scope": raw_scope, "kind": "type1", "number": 1, "total": 1, "source_id": None}
                db.execute("INSERT INTO questions VALUES (?,?,?)",
                           (scope.question_uid("type1", 1), json.dumps(evidence), "exported"))
            db.close()
            before = file_hash(database)
            with frozen_ledger(root, "type1") as (_, db, rows, sha):
                self.assertEqual(sha, before)
                self.assertEqual(len(rows), 1)
                with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                    db.execute("DELETE FROM questions")
            self.assertEqual(file_hash(database), before)
            self.assertFalse(database.with_name(database.name + "-shm").exists())
            with (root / ".ui.lock").open("rb") as active:
                fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(Pause, "production operation holds"), frozen_ledger(root, "type1"):
                    self.fail("must not read while production lock is held")
            database.with_name(database.name + "-wal").write_bytes(b"uncheckpointed")
            with self.assertRaisesRegex(Pause, "live WAL"), frozen_ledger(root, "type1"):
                self.fail("must not read while a WAL contains data")


class OfflineCheckpoints(unittest.TestCase):
    def test_no_default_qwen_transport_even_with_api_key(self):
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"DASHSCOPE_API_KEY": "fixture-only"}):
            root = Path(temp)
            csv = root / "in.csv"
            csv.write_bytes(type1_bytes([question("原文")]))
            with (patch("socket.socket", side_effect=AssertionError("network forbidden")) as network,
                  self.assertRaisesRegex(ValueError, "Offline proofreader requires")):
                type1_qwen.run_proofread(input_path=csv, output_path=root / "out.csv", diff_path=root / "diff.csv",
                                         checkpoint_path=root / "checkpoint.json")
            network.assert_not_called()
            self.assertFalse((root / "out.csv").exists())

    def test_corrupt_history_is_not_used_or_replaced(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            invalid = root / EVIDENCE["rules_csv"][0]
            invalid.parent.mkdir(parents=True)
            invalid.write_bytes(b"wrong")
            with (patch("socket.socket", side_effect=AssertionError("network forbidden")),
                  self.assertRaisesRegex(Pause, "historical benchmark hash differs")):
                read_baseline(root, ("rules",))
            self.assertEqual(invalid.read_bytes(), b"wrong")

    def test_checkpoint_reuse_and_conflicts(self):
        snapshot = Type1Snapshot({"input_sha256": "reviewed"}, [question("原文")],
                                 [{"uid": "u1", "number": 1, "input_row_sha256": "row"}])
        corrected = [question("修訂")]
        data, diff = type1_bytes(corrected), b"frozen diff"
        archive = dict.fromkeys({key for keys in STAGE_EVIDENCE.values() for key in keys}, data)
        evidence = dict(EVIDENCE)
        for keys in STAGE_EVIDENCE.values():
            csv_key, diff_key = keys[:2]
            archive[diff_key] = diff
            evidence[csv_key] = evidence[csv_key][0], byte_hash(data)
            evidence[diff_key] = evidence[diff_key][0], byte_hash(diff)
        with (TemporaryDirectory() as temp, patch.object(store, "read_baseline", return_value=archive),
              patch.object(store, "_compute", return_value=Stage(corrected, diff, [], {})) as compute,
              patch.object(store, "EVIDENCE", evidence)):
            root = Path(temp).resolve()
            first = store.run_type1(root, "test", snapshot, root, "all")
            self.assertEqual(set(first["stages"].values()), {"verified"})
            again = store.run_type1(root, "test", snapshot, root, "all")
            self.assertEqual(set(again["stages"].values()), {"reused"})
            self.assertEqual(compute.call_count, 3)
            self.assertEqual(store.verified_final(root, "test", snapshot)[0], data)
            changed_source = replace(snapshot, identity={"input_sha256": "different"})
            with self.assertRaisesRegex(Pause, "commit verification"):
                store.run_type1(root, "test", changed_source, root, "all")
            (root / "test" / "rules" / "diff.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(Pause, "commit verification"):
                store.verified_final(root, "test", snapshot)
