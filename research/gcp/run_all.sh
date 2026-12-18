#!/bin/bash
# Main runs (GCP_PLAN.md): flat4x and Byte1-30M, seeds 7, 17, 27, one at a time; results go to the bucket after each run.
# usage: MICRO=16 COMPILE=0 bash run_all.sh gs://BUCKET
set -u
W=$HOME/work; cd $W; export BOXES_ROOT=$W/boxes
MICRO=${MICRO:-16}; COMPILE=${COMPILE:-0}; BUCKET=$1
SHAPE=$(cat flat/shape.json)
mkdir -p out/byte1
up(){ gcloud storage rsync -r out "$BUCKET/out" >/dev/null 2>&1 || echo "upload failed $(date)"; }
for s in 7 17 27; do
  if ! grep -qs train_bytes_per_s out/flat4x_s$s/result.json; then
    [ -e out/flat4x_s$s ] && mv out/flat4x_s$s out/flat4x_s$s.failed_$(date +%s)
    echo "$(date) flat4x s$s start"
    python3 -B flat/learn_eff.py "{\"shape\": $SHAPE, \"seed\": $s, \"data\": \"$W/flat/code.bin\", \"boxes\": \"$W/boxes\", \"dest\": \"$W/out/flat4x_s$s\"}" > out/flat4x_s$s.log 2>&1
    rc=$?; echo "$(date) flat4x s$s exit $rc"
  fi
  up
  if [ ! -e out/byte1/Byte1_w512x10_s${s}_eff.pt ]; then
    echo "$(date) byte1 s$s start"
    python3 -B boxes/train_byte_eff.py --model Byte1_w512x10 --amp bf16 --train-bytes 300000000 --length 3456 --batch 16 --micro $MICRO --compile $COMPILE --lr 1e-3 --seed $s --device cuda --eval-context 864 --eval-batch 2 --evals 12 --data data_v4 --out out/byte1 --tag eff > out/byte1_s$s.log 2>&1
    rc=$?; echo "$(date) byte1 s$s exit $rc"
  fi
  up
done
date > out/ALL_DONE; up
sudo shutdown -h +3
