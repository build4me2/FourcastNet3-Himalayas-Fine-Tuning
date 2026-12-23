#!/usr/bin/env bash
# FINAL residual v0 pipeline: stage train -> crop/targets -> GPU train
set -euo pipefail
cd ~/work/fcn3-himalayas/workspace
LOGDIR=logs/final_eval
mkdir -p "$LOGDIR" runs/phase0/final_eval/final_residual_v0
SUPER_LOG=$LOGDIR/final_residual_v0_supervisor.log
exec >>"$SUPER_LOG" 2>&1
echo "[$(date -Is)] supervisor start pid=$$"

PY=./venv/bin/python
FCN=./fcn3-venv/bin/python
[[ -x $FCN ]] || FCN=$PY

wait_train_ics() {
  local need=320
  while true; do
    n=$($PY - <<'EOF'
import json
from pathlib import Path
proto=json.load(open("docs/research/final_eval_protocol_ics.json"))
d=Path("data/final_eval_ics")
n=0
for ic in proto["train_ids"]:
    _,dstr,h=ic.split("_")
    name=f"ic_{dstr}T{h}00_global.npy"
    if (d/name).is_file():
        n+=1
print(n)
EOF
)
    echo "[$(date -Is)] train globals staged: $n / $need"
    if [[ "$n" -ge "$need" ]]; then
      return 0
    fi
    if ! pgrep -f "[p]arallel_stage_ics.py --splits train" >/dev/null; then
      echo "[$(date -Is)] stager dead; relaunching workers=1 spawn (gcsfs-safe)"
      nohup $FCN -u code/final_eval/parallel_stage_ics.py --splits train --workers 1 --start-method spawn \
        >> $LOGDIR/stage_train_ics.log 2>&1 &
      echo "STAGE_PID=$!"
    fi
    sleep 120
  done
}

echo "[$(date -Is)] phase1: wait train IC staging"
wait_train_ics

echo "[$(date -Is)] phase2: crop train ICs (GPU)"
rm -f runs/phase0/final_eval/.crop.lock
$FCN -u code/final_eval/stage_final_protocol_pairs.py --crop --allow-gpu --splits train \
  > $LOGDIR/crop_train.log 2>&1
echo "[$(date -Is)] crop exit=$?"

echo "[$(date -Is)] phase3: CDS ERA5 targets train"
$FCN -u code/final_eval/stage_final_protocol_pairs.py --targets --splits train \
  > $LOGDIR/targets_train.log 2>&1
echo "[$(date -Is)] targets exit=$?"

n=$($PY - <<'EOF'
import json
from pathlib import Path
proto=json.load(open("docs/research/final_eval_protocol_ics.json"))
fc=Path("runs/phase0/final_eval/pairs/forecast")
tg=Path("runs/phase0/final_eval/pairs/targets")
n=0
for ic in proto["train_ids"]:
    if list(fc.glob(f"{ic}_*_crop.npz")) and list(tg.glob(f"{ic}_*_era5.npz")):
        n+=1
print(n)
EOF
)
echo "[$(date -Is)] train pairs ready: $n"
[[ "$n" -ge 320 ]] || { echo "FATAL: expected 320 train pairs, got $n"; exit 2; }

LMD5=$(md5sum runs/phase0/tier_a/v1_3_joint/best_residual.pt | awk '{print $1}')
[[ "$LMD5" == "c81a5a4c4f07ca0a52bb0bffee0045fa" ]] || {
  echo "FATAL living MD5 changed: $LMD5"; exit 2; }

echo "[$(date -Is)] phase4: GPU residual train"
nvidia-smi || true
nohup $PY -u code/final_eval/final_residual_v0/train.py \
  --config configs/final_residual_v0.yaml --train --allow-gpu --epochs 400 \
  > $LOGDIR/final_residual_v0_train.log 2>&1 &
TRAIN_PID=$!
echo "TRAIN_PID=$TRAIN_PID" | tee runs/phase0/final_eval/final_residual_v0/TRAIN_PID.txt
wait $TRAIN_PID
echo "[$(date -Is)] train exit=$?"

echo "[$(date -Is)] phase5: thick-2 bridge note"
if [[ -f runs/phase0/final_eval/final_residual_v0/best_residual.pt ]]; then
  echo "[$(date -Is)] best ckpt present; thick2 bridge can be run with living scorer pattern"
fi

echo "[$(date -Is)] supervisor done"
