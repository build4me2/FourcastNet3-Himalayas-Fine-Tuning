#!/usr/bin/env bash
set -u
cd ~/work/fcn3-himalayas/workspace
PY=~/work/fcn3-himalayas/venv/bin/python
LOG=logs/final_eval/precrop_watcher.log
STAGE_PID="${1:-30861}"
echo "watcher start $(date -Is) stage_pid=$STAGE_PID" >> "$LOG"
while kill -0 "$STAGE_PID" 2>/dev/null; do
  echo "watcher crop $(date -Is)" >> "$LOG"
  $PY code/final_eval/stage_final_protocol_pairs.py --crop --allow-gpu --splits val,test --members 1 >> "$LOG" 2>&1 || true
  sleep 10
done
echo "watcher stop $(date -Is); stage done" >> "$LOG"
