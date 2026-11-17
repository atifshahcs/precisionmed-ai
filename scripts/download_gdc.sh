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

    # Skip files already downloaded and verified
    if [[ -f "$target" ]] &&
       echo "$md5  $target" | md5sum -c --status; then
        echo "Already verified — skipping"
        continue
    fi

    # Download with resume and retry support
    if curl -fL \
        --connect-timeout 20 \
        --retry 5 \
        --retry-delay 5 \
        --continue-at - \
        --output "$target" \
        "https://api.gdc.cancer.gov/data/$id"; then

        if echo "$md5  $target" | md5sum -c --status; then
            echo "Verified OK"
        else
            echo "Checksum mismatch: $filename"
            failed=$((failed + 1))
        fi
    else
        echo "Download failed: $filename"
        failed=$((failed + 1))
    fi

done < "$MANIFEST"

echo "Finished. Failed or unverified files: $failed"
