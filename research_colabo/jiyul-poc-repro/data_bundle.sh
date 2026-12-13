#!/usr/bin/env bash
# Move experiment outputs between servers outside git (2026-12-13). Run from this folder (jiyul-poc-repro/).
#   ./data_bundle.sh pack     -> jiyul_data.tar.zst + .sha256: CriSPO/data/experiments/jiyul without compare/
#                                (gpt-oss era, 2.5GB, not used by current code). About 640MB before compression.
#   ./data_bundle.sh unpack   -> checks the sha256 and extracts into CriSPO/data/experiments/jiyul (existing files
#                                with the same name are overwritten).
# Copy the two files with scp/rsync. Pack after runs finish: files written during a run may be cut off.
set -euo pipefail
cd "$(dirname "$0")"
OUT=jiyul_data.tar.zst
case "${1:-}" in
  pack)
    tar --exclude=./compare -C CriSPO/data/experiments/jiyul -cf - . | zstd -T0 -q -o "$OUT" -f
    sha256sum "$OUT" > "$OUT.sha256"
    ls -lh "$OUT"
    ;;
  unpack)
    sha256sum -c "$OUT.sha256"
    mkdir -p CriSPO/data/experiments/jiyul
    zstd -dc "$OUT" | tar -C CriSPO/data/experiments/jiyul -xf -
    echo "unpacked into CriSPO/data/experiments/jiyul"
    ;;
  *) echo "usage: $0 pack|unpack"; exit 1 ;;
esac
