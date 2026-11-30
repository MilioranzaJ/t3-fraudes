#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT="${1:?uso: scripts/train.sh <pasta da competição> [pasta do SAM]}"
SAM_DIR="${2:-}"
python -m src.final_method.pipeline calibrate \
  --data-root "$DATA_ROOT" \
  --train-csv data/splits/train.csv \
  --output-dir outputs/final \
  ${SAM_DIR:+--sam-model-dir "$SAM_DIR"}
