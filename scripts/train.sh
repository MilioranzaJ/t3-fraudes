#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT="${1:?uso: scripts/train.sh <pasta da competição> <pasta do SAM>}"
SAM_DIR="${2:?informe a pasta do SAM}"
python -m src.final_method.pipeline calibrate \
  --data-root "$DATA_ROOT" --sam-model-dir "$SAM_DIR" \
  --val-csv data/splits/val.csv --output-dir outputs/final --device "${T3_DEVICE:-cpu}"
