#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT="${1:?uso: scripts/predict.sh <pasta da competição> <pasta do SAM> [split.csv] [saida.csv] [--allow-test]}"
SAM_DIR="${2:?informe a pasta do SAM (Output do notebook kaggle_sam_refine: sam_offline)}"
SPLIT="${3:-data/splits/val.csv}"
OUTPUT="${4:-outputs/final/predicoes_val.csv}"
shift "$(( $# < 4 ? $# : 4 ))"
BASELINE="${OUTPUT%.csv}_baseline.csv"
python -m src.final_method.pipeline predict \
  --data-root "$DATA_ROOT" --split-csv "$SPLIT" --output "$OUTPUT" --baseline-output "$BASELINE" \
  --sam-model-dir "$SAM_DIR" --config "${T3_CONFIG:-outputs/final/calibration.json}" --device "${T3_DEVICE:-cpu}" "$@"
python -m src.final_method.score --predictions "$OUTPUT" --baseline-predictions "$BASELINE" --split-csv "$SPLIT" --data-root "$DATA_ROOT" \
  --output "${OUTPUT%.csv}_metricas.json"
