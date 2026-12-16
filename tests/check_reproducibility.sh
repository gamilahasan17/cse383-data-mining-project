#!/usr/bin/env bash
# Clean-run rehearsal: regenerate results twice and confirm byte-identical outputs.
# run_record.json is excluded only because it stores wall-clock runtime.
# Writes results/output_hashes.sha256.txt and verification/reproducibility_check.txt
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p verification
TMP=$(mktemp -d)
hashes() { find results -type f ! -name run_record.json ! -name output_hashes.sha256.txt -print0 | sort -z | xargs -0 sha256sum; }
$PY src/run_all.py > /dev/null
hashes > "$TMP/run1.sha"
$PY src/run_all.py > /dev/null
hashes > "$TMP/run2.sha"
{
  echo "Reproducibility check: $(date -u +%Y-%m-%dT%H:%MZ) | $($PY --version 2>&1) | $(uname -sm)"
  echo "Commit at start of check: $(git rev-parse --short HEAD 2>/dev/null || echo 'not a git checkout')"
  if diff -q "$TMP/run1.sha" "$TMP/run2.sha" > /dev/null; then
    echo "REPRODUCIBLE: $(wc -l < "$TMP/run1.sha") output files byte-identical across two clean runs"
  else
    echo "NOT REPRODUCIBLE:"; diff "$TMP/run1.sha" "$TMP/run2.sha" || true
  fi
} | tee verification/reproducibility_check.txt
cp "$TMP/run1.sha" results/output_hashes.sha256.txt
grep -q "^REPRODUCIBLE" verification/reproducibility_check.txt
