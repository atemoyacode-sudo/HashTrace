#!/bin/bash
# Byte1-30M seed 7 again with the fixed train_byte_eff.py (initial weights as in train_byte.py); results to out_s7v2, then shut down.
set -u
W=$HOME/work; cd $W; export BOXES_ROOT=$W/boxes; BUCKET=$1
mkdir -p out_s7v2/byte1
echo "$(date) byte1 s7 v2 start $(sha256sum boxes/train_byte_eff.py | cut -c1-16)" >> out_s7v2/run.log
python3 -B boxes/train_byte_eff.py --model Byte1_w512x10 --amp bf16 --train-bytes 300000000 --length 3456 --batch 16 --micro 8 --compile 1 --lr 1e-3 --seed 7 --device cuda --eval-context 864 --eval-batch 2 --evals 12 --data data_v4 --out out_s7v2/byte1 --tag eff > out_s7v2/byte1_s7.log 2>&1
rc=$?; echo "$(date) byte1 s7 v2 exit $rc" >> out_s7v2/run.log
date > out_s7v2/DONE
gcloud storage rsync -r out_s7v2 "$BUCKET/out_s7v2" >/dev/null 2>&1 || echo "upload failed $(date)" >> out_s7v2/run.log
sudo shutdown -h +3
