#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_DIR="${ROOT}/checkpoints"

CKPT_FILE="pusht_videosaur_1_epoch_30_object.ckpt"
CKPT_URL="https://huggingface.co/HazelNam/CJEPA/resolve/main/cjepa-ckpts/${CKPT_FILE}"

mkdir -p "${CACHE_DIR}"

if [ ! -s "${CACHE_DIR}/${CKPT_FILE}" ]; then
    echo "Downloading pretrained checkpoint..."

    wget --show-progress \
        -O "${CACHE_DIR}/${CKPT_FILE}.part" \
        "${CKPT_URL}"

    mv "${CACHE_DIR}/${CKPT_FILE}.part" \
       "${CACHE_DIR}/${CKPT_FILE}"
else
    echo "Checkpoint already downloaded."
fi

cd "${CACHE_DIR}"

if [ -f "${ROOT}/configs/checkpoint.sha256" ]; then
    sha256sum -c "${ROOT}/configs/checkpoint.sha256"
else
    sha256sum "${CKPT_FILE}"
fi

ls -lh "${CKPT_FILE}"
