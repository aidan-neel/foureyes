#!/usr/bin/env bash
set -euo pipefail

MAX_LINES=500
FAILED=0

while IFS= read -r -d '' file; do
  lines=$(wc -l < "$file")
  if (( lines > MAX_LINES )); then
    echo "FAIL: $file has $lines lines (limit $MAX_LINES)" >&2
    FAILED=1
  fi
done < <(find src tests -type f -name '*.py' -print0)

if (( FAILED != 0 )); then
  exit 1
fi

echo "OK: all Python files are <= $MAX_LINES lines."
