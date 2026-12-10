#!/usr/bin/env bash
# datasets NSGA smoke: 20 instances, 32 workers, NSGA2 + NSGA3 (paper default params).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

MAX_N=20
PW=32
COMMON=(--max_instances "$MAX_N" --parallel_workers "$PW" --skip_lns --no-external-baseline)

echo "=== [1/2] NSGA2 (${MAX_N} inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_nsga2.json \
  "${COMMON[@]}"

echo "=== [2/2] NSGA3 (${MAX_N} inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_nsga3.json \
  "${COMMON[@]}"

NSGA2_XLSX=$(ls -t ./save/ml_lns_results_datasets_nsga2/ml_lns_*.xlsx | head -1)
NSGA3_XLSX=$(ls -t ./save/ml_lns_results_datasets_nsga3/ml_lns_*.xlsx | head -1)

ONLY=$(ls -t ./save/ml_lns_results_datasets_w111_t300_only/ml_lns_*.xlsx 2>/dev/null | head -1 || true)
BUDGET=$(ls -t ./save/ml_lns_results_datasets_w111_t300_budget/ml_lns_*.xlsx 2>/dev/null | head -1 || true)
SAFE=$(ls -t ./save/ml_lns_results_datasets_w111_t300_safe/ml_lns_*.xlsx 2>/dev/null | head -1 || true)
PARALLEL=$(ls -t ./save/ml_lns_results_datasets_w111_t300_parallel/ml_lns_*.xlsx 2>/dev/null | head -1 || true)
RANDOM_XLSX=$(ls -t ./save/ml_lns_results_datasets_w111_t300_random_safe/ml_lns_*.xlsx 2>/dev/null | head -1 || true)

if [[ -n "${ONLY:-}" && -n "${SAFE:-}" && -n "${PARALLEL:-}" ]]; then
  echo "=== Unified MOO report (datasets smoke + NSGA) ==="
  python scripts/report_unified_benchmark.py \
    --smoke \
    --tag datasets \
    --only "$ONLY" \
    --budget "${BUDGET:-}" \
    --safe "$SAFE" \
    --parallel "$PARALLEL" \
    --random "${RANDOM_XLSX:-}" \
    --nsga2 "$NSGA2_XLSX" \
    --nsga3 "$NSGA3_XLSX"
else
  echo "=== NSGA-only smoke report ==="
  python scripts/report_unified_benchmark.py \
    --smoke \
    --tag datasets \
    --only "$NSGA2_XLSX" \
    --safe "$NSGA2_XLSX" \
    --parallel "$NSGA2_XLSX" \
    --nsga2 "$NSGA2_XLSX" \
    --nsga3 "$NSGA3_XLSX" \
    --skip-baseline
fi

echo "DONE: NSGA2=$NSGA2_XLSX NSGA3=$NSGA3_XLSX"
