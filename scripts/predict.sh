#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT="${1:?uso: scripts/predict.sh <pasta da competição> <pasta do SAM> [split.csv] [saida.csv] [--allow-test]}"
SAM_DIR="${2:?informe a pasta do SAM (Output do notebook kaggle_sam_refine: sam_offline)}"
SPLIT="${3:-data/splits/val.csv}"
OUTPUT="${4:-outputs/final/predicoes_val.csv}"
EXTRA="${5:-}"
python -m src.final_method.pipeline predict \
  --data-root "$DATA_ROOT" --split-csv "$SPLIT" --output "$OUTPUT" \
  --sam-model-dir "$SAM_DIR" $EXTRA
python -m src.final_method.score --predictions "$OUTPUT" --split-csv "$SPLIT" --data-root "$DATA_ROOT" \
  --output "${OUTPUT%.csv}_metricas.json"
