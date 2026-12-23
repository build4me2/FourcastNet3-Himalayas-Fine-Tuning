#!/usr/bin/env bash
# FINAL baselines: stage pairs → score → thick2 bridge. EVAL ONLY.
set -euo pipefail
cd ~/work/fcn3-himalayas/workspace
PY=~/work/fcn3-himalayas/venv/bin/python
CFG=configs/final_eval_baselines.yaml
LOGDIR=logs/final_eval
mkdir -p "$LOGDIR" runs/phase0/final_eval data/final_eval_ics

echo "=== $(date -Is) hash verify ==="
$PY code/final_eval/stage_final_protocol_pairs.py --config "$CFG" --verify-hashes-only

SMOKE_IDS="${SMOKE_IDS:-}"
SPLITS="${SPLITS:-val,test}"
MEMBERS="${MEMBERS:-1}"
WORKERS="${WORKERS:-4}"

if [[ -n "$SMOKE_IDS" ]]; then
  IDARG=(--ids "$SMOKE_IDS")
  echo "=== SMOKE ids=$SMOKE_IDS ==="
  echo "=== $(date -Is) stage ICs (serial smoke) ==="
  $PY code/final_eval/stage_final_protocol_pairs.py --config "$CFG" --stage-ics --splits "$SPLITS" "${IDARG[@]}"
else
  IDARG=()
  echo "=== FULL splits=$SPLITS workers=$WORKERS ==="
  echo "=== $(date -Is) stage ICs (parallel) ==="
  $PY code/final_eval/parallel_stage_ics.py --config "$CFG" --splits "$SPLITS" --workers "$WORKERS"
fi

echo "=== $(date -Is) FCN3 crop (GPU) ==="
$PY code/final_eval/stage_final_protocol_pairs.py --config "$CFG" --crop --allow-gpu --splits "$SPLITS" --members "$MEMBERS" "${IDARG[@]}"

echo "=== $(date -Is) CDS targets ==="
$PY code/final_eval/stage_final_protocol_pairs.py --config "$CFG" --targets --splits "$SPLITS" "${IDARG[@]}"

echo "=== $(date -Is) score baselines ==="
DEVICE="${DEVICE:-cuda}"
MAXIC=""
if [[ -n "$SMOKE_IDS" ]]; then
  N=$(echo "$SMOKE_IDS" | awk -F, '{print NF}')
  MAXIC="--max-ics $N"
fi
$PY code/final_eval/score_final_baselines.py --config "$CFG" --device "$DEVICE" $MAXIC

echo "=== $(date -Is) thick2 bridge ==="
$PY code/final_eval/thick2_legacy_bridge.py --score --device cpu

echo "=== $(date -Is) DONE ==="
$PY code/final_eval/score_final_baselines.py --validate-only
