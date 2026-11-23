#!/bin/bash
# Apply our patches (patches/<repo>_*.patch) to the clean third_party clones. Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
declare -A REPO=( [pangaea]=pangaea-bench [anyup]=anyup [naf]=NAF )
for p in "$ROOT"/patches/*.patch; do
  repo="${REPO[$(basename "$p" | cut -d_ -f1)]}"
  if git -C "$ROOT/third_party/$repo" apply --reverse --check "$p" 2>/dev/null; then
    echo "already applied: $(basename "$p")"
  else
    git -C "$ROOT/third_party/$repo" apply "$p" && echo "applied: $(basename "$p")"
  fi
done
