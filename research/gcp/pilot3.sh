#!/bin/bash
# torch.compile measurement for Byte1 again, after installing the Python headers inductor needs (pilot2: gcc could not find Python.h).
set -u
W=$HOME/work; cd $W; export BOXES_ROOT=$W/boxes
for cfg in "8 1" "16 1"; do
  set -- $cfg
  echo "== Byte1 bench micro $1 compile $2"
  python3 -B boxes/train_byte_eff.py --model Byte1_w512x10 --amp bf16 --length 3456 --batch 16 --micro $1 --compile $2 --lr 1e-3 --seed 7 --device cuda --bench 120 --data data_v4 --out pilot --tag bench_m$1_c$2 2>&1 | grep -v Warning | tail -4
done
echo PILOT3_DONE
