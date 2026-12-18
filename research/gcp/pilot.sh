#!/bin/bash
# Pilot on the VM (GCP_PLAN.md): environment, both evaluation checks, Byte1 speed with and without torch.compile, flat4x 600 steps.
set -u
W=$HOME/work; cd $W; export BOXES_ROOT=$W/boxes
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 -c "import torch,numpy;print('torch',torch.__version__,'cuda',torch.version.cuda,'numpy',numpy.__version__,torch.cuda.get_device_name(0))"
SHAPE=$(cat flat/shape.json)
mkdir -p pilot
echo "== check flat4x (Kaggle seed 7, expect unseen 1.175260)"
python3 -B flat/learn_eff.py "{\"shape\": $SHAPE, \"boxes\": \"$W/boxes\", \"check\": \"$W/flat/check/flat4x_s7.safetensors\"}" 2>&1 | tail -1
echo "== check Byte1-30M (A100 seed 7, expect unseen 1.196206)"
python3 -B boxes/train_byte_eff.py --model Byte1_w512x10 --length 3456 --eval-context 864 --eval-batch 2 --data data_v4 --device cuda --check $W/boxes/check/Byte1_w512x10_s7_lr1e-3.pt 2>&1 | tail -1
for cfg in "16 0" "16 1" "8 0"; do
  set -- $cfg
  echo "== Byte1 bench micro $1 compile $2"
  python3 -B boxes/train_byte_eff.py --model Byte1_w512x10 --amp bf16 --length 3456 --batch 16 --micro $1 --compile $2 --lr 1e-3 --seed 7 --device cuda --bench 120 --data data_v4 --out pilot --tag bench_m$1_c$2 2>&1 | tail -2
done
echo "== flat4x 600 steps"
python3 -B flat/learn_eff.py "{\"shape\": $SHAPE, \"seed\": 7, \"steps\": 600, \"data\": \"$W/flat/code.bin\", \"boxes\": \"$W/boxes\", \"dest\": \"$W/pilot/flat\"}" 2>&1 | tail -3
echo PILOT_DONE
