#!/bin/zsh
set -eu
cd "${0:A:h:h}"
run_dir="$PWD/data/production/eaqe/production/type1/runs/type1-production-970"
log="$(mktemp "$run_dir/final-resume-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
args=(--data-root "$PWD/data/production" --bank-id eaqe --edition production
      --sequence-id standard-practice-970 --mode type1)
echo "续跑日志 $log"
/usr/bin/time -l .venv/bin/python -m src.app_scraping.unified_pipeline "${args[@]}"   live --run-id type1-production-970 --start-at 1 --stop-at 970   --async-ocr --ocr-queue-limit 20 > "${log}.json" 2> "$log" || {
  tail -n 25 "$log" >&2
  exit 1
}
.venv/bin/python -m src.app_scraping.unified_pipeline "${args[@]}" drain-ocr > "${log}.offline.json" 2> "${log}.offline.log" || {
  tail -n 25 "${log}.offline.log" >&2
  exit 1
}
echo "续跑与离线 OCR 已结束"
cat "${log}.offline.json"
