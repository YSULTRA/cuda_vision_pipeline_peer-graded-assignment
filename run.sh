#!/usr/bin/env bash
# run.sh — builds (if needed) and executes the CUDA Vision Pipeline.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/bin/vision_pipeline"
IN="$ROOT/data/input"
OUT="$ROOT/data/output"
LOG="$ROOT/data/logs"

if [ ! -f "$BIN" ]; then
    echo "[run.sh] Binary not found — building..."
    make -C "$ROOT" all
fi

mkdir -p "$OUT" "$LOG"
echo "[run.sh] Starting CUDA Vision Pipeline"
echo "[run.sh] Input : $IN"
echo "[run.sh] Output: $OUT"
echo "[run.sh] Logs  : $LOG"

"$BIN" --in "$IN" --out "$OUT" --log "$LOG"

echo ""
echo "[run.sh] === Results ==="
echo "[run.sh] Output PNGs : $(ls "$OUT"/*.png 2>/dev/null | wc -l)"
echo "[run.sh] Metrics CSV : $LOG/metrics.csv"
echo "[run.sh] Pipeline log: $LOG/pipeline.log"
