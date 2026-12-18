#!/bin/bash
# Byte1 part of the pilot again, after train_byte_eff.py stopped importing byte_memory (pilot.sh stopped at that import).
set -u
W=$HOME/work; cd $W; export BOXES_ROOT=$W/boxes
echo "== check Byte1-30M (A100 seed 7, expect unseen 1.196206)"
python3 -B boxes/train_byte_eff.py --model Byte1_w512x10 --length 3456 --eval-context 864 --eval-batch 2 --data data_v4 --device cuda --check $W/boxes/check/Byte1_w512x10_s7_lr1e-3.pt 2>&1 | tail -1
for cfg in "16 0" "16 1" "8 0"; do
  set -- $cfg
  echo "== Byte1 bench micro $1 compile $2"
  python3 -B boxes/train_byte_eff.py --model Byte1_w512x10 --amp bf16 --length 3456 --batch 16 --micro $1 --compile $2 --lr 1e-3 --seed 7 --device cuda --bench 120 --data data_v4 --out pilot --tag bench_m$1_c$2 2>&1 | tail -4
done
echo PILOT2_DONE
