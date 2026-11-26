#!/usr/bin/env bash
# Experiment 3, training targets: 2 networks x 8 targets x 3 seeds = 48 runs (about 3 minutes each on one GPU).
set -euo pipefail
DATA=${DATA:-data/e3_targets}
for arch in dgcnn pointnet2; do
  for seed in 0 1 2; do
    python -m experiments.e3_train --data "$DATA" --arch $arch --mode full --seed $seed
    for L in 32 16 8 4; do
      python -m experiments.e3_train --data "$DATA" --arch $arch --mode fixed --L $L --seed $seed
    done
    for L in 16 8 4; do
      python -m experiments.e3_train --data "$DATA" --arch $arch --mode resample --L $L --seed $seed
    done
  done
done
