#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' '缺少 .venv/bin/python，请按 README 配置项目环境。' >&2
    exit 1
fi
exec /usr/bin/caffeinate -di .venv/bin/python -u -m src.app_scraping.type2_production resume "$@"
