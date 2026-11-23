#!/bin/bash
# Extract PANGAEA's single BioMassters date (month index 06 = March) from the Hugging Face
# split archives into the layout pangaea.datasets.biomassters expects:
#   data/biomassters/{train_features,test_features,train_agbm,test_agbm}/
# then delete the archives (D14 in docs/decisions.md).
#
#   bash scripts/extract_biomassters.sh [month=06]

set -euo pipefail
MONTH="${1:-06}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data/biomassters"
ARCH="$ROOT/_archives"
cd "$ARCH"

merge_and_extract() {  # $1 = split archive (last part), $2 = output dir name
  local merged="${1%.zip}_merged.zip"
  [[ -f "$merged" ]] || zip -q -s 0 "$1" --out "$merged"
  mkdir -p "$ROOT/$2"
  unzip -q -j -o "$merged" "*_S1_${MONTH}.tif" "*_S2_${MONTH}.tif" -d "$ROOT/$2"
  rm -f "$merged"
}

merge_and_extract train_features.zip train_features
merge_and_extract test_features_splits.zip test_features
unzip -q -j -o train_agbm.zip "train_agbm/*.tif" -d "$ROOT/train_agbm"
mkdir -p "$ROOT/test_agbm" && tar -xf test_agbm.tar -C "$ROOT/test_agbm" --strip-components=1

for d in train_features test_features train_agbm test_agbm; do
  echo "$d: $(ls "$ROOT/$d" | wc -l) files"
done
