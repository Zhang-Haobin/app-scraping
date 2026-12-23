"""Deterministic serialization for the frozen 15-column Type 1 export."""

import csv
import io
from hashlib import sha256

from ..pipeline_state import Pause
from .type1_rules import EXPECTED_COLUMNS


def byte_hash(data):
    return sha256(data).hexdigest()


def csv_bytes(columns, rows):
    with io.StringIO(newline="") as stream:
        writer = csv.writer(stream, lineterminator="\r\n")
        writer.writerow(columns)
        writer.writerows(rows)
        return stream.getvalue().encode("utf-8-sig")


def type1_bytes(rows):
    return csv_bytes(EXPECTED_COLUMNS, ([row[key] for key in EXPECTED_COLUMNS] for row in rows))


def type1_rows(data):
    with io.StringIO(data.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != EXPECTED_COLUMNS:
            raise Pause("Type 1 source does not have the frozen 15-column header")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise Pause("Type 1 source contains a row with the wrong number of columns")
    return rows
