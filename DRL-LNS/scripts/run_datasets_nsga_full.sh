#!/usr/bin/env bash
# datasets NSGA full: 370 instances, 32 workers, NSGA2 + NSGA3 + unified 7-group report.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PW=32
COMMON=(--parallel_workers "$PW" --skip_lns --no-external-baseline)

echo "=== [1/2] NSGA2 (full 370) ==="
python run_ml_lns.py \
  --config config_lns_datasets_nsga2.json \
  "${COMMON[@]}"

echo "=== [2/2] NSGA3 (full 370) ==="
python run_ml_lns.py \
  --config config_lns_datasets_nsga3.json \
  "${COMMON[@]}"

NSGA2_XLSX=./save/ml_lns_results_datasets_nsga2/ml_lns_datasets_nsga2_full370.xlsx
NSGA3_XLSX=./save/ml_lns_results_datasets_nsga3/ml_lns_datasets_nsga3_full370.xlsx

if [[ ! -f "$NSGA2_XLSX" ]]; then
  echo "WARN: $NSGA2_XLSX not found, using latest nsga2 xlsx"
  NSGA2_XLSX=$(ls -t ./save/ml_lns_results_datasets_nsga2/ml_lns_*.xlsx | head -1)
fi
if [[ ! -f "$NSGA3_XLSX" ]]; then
  echo "WARN: $NSGA3_XLSX not found, using latest nsga3 xlsx"
  NSGA3_XLSX=$(ls -t ./save/ml_lns_results_datasets_nsga3/ml_lns_*.xlsx | head -1)
fi

ONLY=$(ls -t ./save/ml_lns_results_datasets_w111_t300_only/ml_lns_*.xlsx | head -1)
BUDGET=$(ls -t ./save/ml_lns_results_datasets_w111_t300_budget/ml_lns_*.xlsx | head -1)
SAFE=$(ls -t ./save/ml_lns_results_datasets_w111_t300_safe/ml_lns_*.xlsx | head -1)
PARALLEL=$(ls -t ./save/ml_lns_results_datasets_w111_t300_parallel/ml_lns_*.xlsx | head -1)
RANDOM_XLSX=$(ls -t ./save/ml_lns_results_datasets_w111_t300_random_safe/ml_lns_*.xlsx | head -1)

echo "=== Unified MOO report (datasets full + NSGA) ==="
python scripts/report_unified_benchmark.py \
  --tag datasets \
  --only "$ONLY" \
  --budget "$BUDGET" \
  --safe "$SAFE" \
  --parallel "$PARALLEL" \
  --random "$RANDOM_XLSX" \
  --nsga2 "$NSGA2_XLSX" \
  --nsga3 "$NSGA3_XLSX"

echo "=== Plot datasets (with NSGA) ==="
python scripts/plot_datasets_results.py --out save/plots_datasets

echo "DONE: NSGA2=$NSGA2_XLSX NSGA3=$NSGA3_XLSX"
