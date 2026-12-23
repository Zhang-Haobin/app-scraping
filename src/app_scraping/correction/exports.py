"""Publish versioned Type 1 correction deliverables."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..atomic_files import atomic_json
from ..pipeline_state import Pause, component, lock, publish
from .baseline import EVIDENCE, FINAL_NAME, PROFILE
from .formats import EXPECTED_COLUMNS, byte_hash, type1_rows
from .store import safe_output, verified_final
from .validation import check_work_outputs


RELEASE_NOTE = (
    "Offline reproduction of the historical accepted Type 1 CSV. "
    "Known OCR wording risks are retained. See docs/ocr-correction-migration.md."
)


def write_type1_xlsx(output, rows):
    """Use the existing local writer and read-back verification with Type 1 cells."""
    check_work_outputs(output, delivery=True)
    from ..type2_excel import write_xlsx

    data = {"Questions": [list(EXPECTED_COLUMNS), *[[row[col] for col in EXPECTED_COLUMNS] for row in rows]]}
    with TemporaryDirectory(prefix=".type1-xlsx-", dir=output.parent) as work:
        directory = Path(work)
        write_xlsx(directory, data)
        (directory / "Type2.xlsx").rename(output)


def publish_type1(root, delivery, run_id, snapshot, *, xlsx=False):
    destination = safe_output(delivery / component(run_id))
    check_work_outputs(destination, delivery=True)
    check_work_outputs(root / run_id)
    with lock(safe_output(root / run_id / ".run.lock")):
        data, stage_commit = verified_final(root, run_id, snapshot)
        if byte_hash(data) != EVIDENCE["final_csv"][1]:
            raise Pause("Type 1 publication requires the accepted historical final CSV")
        identity = {"profile": PROFILE, "run": run_id, "stage_commit_sha256": stage_commit, "xlsx": xlsx}

        def build(out):
            (out / FINAL_NAME).write_bytes(data)
            if xlsx:
                write_type1_xlsx(out / "Type1-970-final.xlsx", type1_rows(data))
            atomic_json(out / "provenance.json", {
                **identity, "source_kind": snapshot.identity["source_kind"],
                "csv_sha256": EVIDENCE["final_csv"][1], "notice": RELEASE_NOTE,
            })

        publish(destination, identity, build, phase="correction_delivery")
    return destination / FINAL_NAME
