#!/usr/bin/env bash
# Clean-run rehearsal: regenerate results twice and confirm byte-identical outputs.
# run_record.json is excluded only because it stores wall-clock runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
hashes() { find results -type f ! -name run_record.json ! -name output_hashes.sha256.txt -print0 | sort -z | xargs -0 sha256sum; }
$PY src/run_all.py > /dev/null
hashes > /tmp/run1.sha
$PY src/run_all.py > /dev/null
hashes > /tmp/run2.sha
if diff -q /tmp/run1.sha /tmp/run2.sha > /dev/null; then
  echo "REPRODUCIBLE: $(wc -l < /tmp/run1.sha) output files identical across two clean runs"
  cp /tmp/run1.sha results/output_hashes.sha256.txt 2>/dev/null || true
else
  echo "NOT REPRODUCIBLE:"; diff /tmp/run1.sha /tmp/run2.sha; exit 1
fi
