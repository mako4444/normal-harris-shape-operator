#!/usr/bin/env bash
# Pretrained SuperPoint weights released by Magic Leap (see their licence before use).
set -euo pipefail
mkdir -p data
curl -L -o data/superpoint_v1.pth \
  https://github.com/magicleap/SuperPointPretrainedNetwork/raw/master/superpoint_v1.pth
