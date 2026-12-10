#!/usr/bin/env bash
# datasets smoke: 20 instances, 32 workers, 300s, five-way (cross-scale DRL init).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

MAX_N=20
PW=32
TL=300
COMMON=(--max_instances "$MAX_N" --parallel_workers "$PW" --no-external-baseline)

echo "=== Verify add files (create_ins.py) ==="
python ../create_ins.py --raw ../datasets/raw --add ../datasets/add --seed 42

echo "=== [1/5] DRL_only (${MAX_N} inst, skip LNS) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_smoke_only \
  --skip_lns \
  "${COMMON[@]}"

echo "=== [2/5] DRL_budget_construct (${TL}s, ${MAX_N} inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_smoke_budget \
  --skip_lns --construct_budget_sec "$TL" \
  "${COMMON[@]}"

echo "=== [3/5] DRL+LNS (${TL}s, ${MAX_N} inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_safe.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_smoke_safe \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

echo "=== [4/5] DRL+LNS(DRL) (${TL}s, ${MAX_N} inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_smoke_parallel \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

echo "=== [5/5] Random+LNS (${TL}s, ${MAX_N} inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_random_safe.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_smoke_random \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

LNS_ONLY=$(ls -t ./save/ml_lns_results_datasets_w111_t300_smoke_only/ml_lns_*.xlsx | head -1)
LNS_BUDGET=$(ls -t ./save/ml_lns_results_datasets_w111_t300_smoke_budget/ml_lns_*.xlsx | head -1)
LNS_SAFE=$(ls -t ./save/ml_lns_results_datasets_w111_t300_smoke_safe/ml_lns_*.xlsx | head -1)
LNS_DRL=$(ls -t ./save/ml_lns_results_datasets_w111_t300_smoke_parallel/ml_lns_*.xlsx | head -1)
LNS_RANDOM=$(ls -t ./save/ml_lns_results_datasets_w111_t300_smoke_random/ml_lns_*.xlsx | head -1)

echo "=== Compare smoke (datasets) ==="
python scripts/compare_benchmark_suite.py \
  --drl_only "$LNS_ONLY" \
  --drl_budget_construct "$LNS_BUDGET" \
  --heuristic_safe "$LNS_SAFE" \
  --drl_lns "$LNS_DRL" \
  --random_lns "$LNS_RANDOM" \
  --tag datasets

echo "=== Unified MOO report (datasets smoke) ==="
python scripts/report_unified_benchmark.py \
  --smoke \
  --tag datasets \
  --only "$LNS_ONLY" \
  --budget "$LNS_BUDGET" \
  --safe "$LNS_SAFE" \
  --parallel "$LNS_DRL" \
  --random "$LNS_RANDOM"

echo "DONE"
