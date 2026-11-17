#!/usr/bin/env bash
set -uo pipefail

MANIFEST="data/raw/tcga_prad/gdc_manifest.2026-11-17.101040.txt"
OUTPUT="data/raw/tcga_prad/expression"

mkdir -p "$OUTPUT"

total=$(($(wc -l < "$MANIFEST") - 1))
count=0
failed=0

while IFS=$'\t' read -r id filename md5 size state; do
    [[ "$id" == "id" || -z "$id" ]] && continue

    count=$((count + 1))
    target="$OUTPUT/$id/$filename"

    mkdir -p "$OUTPUT/$id"

    echo "[$count/$total] $filename"

    # Skip verified files
    if [[ -f "$target" ]] &&
       echo "$md5  $target" | md5sum -c --status; then
        echo "Already verified — skipping"
        continue
    fi

    url="https://api.gdc.cancer.gov/data/$id"

    # Try resuming existing download
    if curl -fL \
        --connect-timeout 20 \
        --retry 5 \
        --retry-delay 5 \
        --continue-at - \
        --output "$target" \
        "$url" &&
       echo "$md5  $target" | md5sum -c --status; then

        echo "Verified OK"
        continue
    fi

    echo "Resume failed or checksum mismatch. Trying fresh download."

    # Remove corrupted/incomplete file
    rm -f "$target"

    if curl -fL \
        --connect-timeout 20 \
        --retry 5 \
        --retry-delay 5 \
        --output "$target" \
        "$url" &&
       echo "$md5  $target" | md5sum -c --status; then

        echo "Fresh download verified OK"
    else
        echo "FAILED: $filename ($id)"
        failed=$((failed + 1))
    fi

done < "$MANIFEST"

echo "================================"
echo "Total files: $total"
echo "Failed or unverified: $failed"
echo "================================"

if (( failed > 0 )); then
    exit 1
fi
