"""Repository paths shared by CLI entry points and data loaders."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BANK_SCHEMA = PROJECT_ROOT / "resources" / "大牌題庫.csv"
_LEGACY_BANK_SCHEMA = PROJECT_ROOT / "deliverables" / BANK_SCHEMA.name
if not BANK_SCHEMA.is_file() and _LEGACY_BANK_SCHEMA.is_file():
    BANK_SCHEMA = _LEGACY_BANK_SCHEMA
