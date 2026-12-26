#!/usr/bin/env bash
set -euo pipefail

CACHE="checkpoints"
DOWNLOAD="$CACHE/pusht_download"

if [ ! -f "$CACHE/pusht_expert_train/dataset_info.json" ]; then
    mkdir -p "$DOWNLOAD"

    gdown --folder \
        "https://drive.google.com/drive/folders/19ST8nfhZ4rMxrTfh2kgBErCcS5Kk1o-D" \
        -O "$DOWNLOAD"

    find "$DOWNLOAD" -name '*.zip' -exec \
        unzip -n -q '{}' -d "$CACHE" \;

    if [ ! -d "$CACHE/pusht_expert_train" ]; then
        SOURCE=$(find "$DOWNLOAD" -type d \
            -name pusht_expert_train -print -quit)

        if [ -n "$SOURCE" ]; then
            mv "$SOURCE" "$CACHE/pusht_expert_train"
        fi
    fi
fi

test -f "$CACHE/pusht_expert_train/dataset_info.json"
echo "Push-T dataset ready."
