#!/usr/bin/env bash
# 100-instance full benchmark: skip retrain, 32 workers, 300s, five-way + Random+LNS.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PW=32
TL=300
COMMON=(--parallel_workers "$PW")

echo "=== [1/5] DRL_only (100 inst, skip LNS) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_only \
  --skip_lns "${COMMON[@]}"

echo "=== [2/5] DRL_budget_construct (${TL}s, 100 inst) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_budget \
  --skip_lns --construct_budget_sec "$TL" "${COMMON[@]}"

echo "=== [3/5] Heuristic_LNS_safe (${TL}s, 100 inst) ==="
python run_ml_lns.py \
  --config config_lns_drl_safe.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_safe \
  --time_limit_sec "$TL" "${COMMON[@]}"

echo "=== [4/5] DRL_LNS_parallel (${TL}s, 100 inst) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_parallel \
  --time_limit_sec "$TL" "${COMMON[@]}"

echo "=== [5/5] Random+LNS (${TL}s, 100 inst) ==="
python run_ml_lns.py \
  --config config_lns_random_safe.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_random_safe \
  --time_limit_sec "$TL" "${COMMON[@]}"

LNS_ONLY=$(ls -t ./save/ml_lns_results_1508_w111_t300_only/ml_lns_*.xlsx | head -1)
LNS_BUDGET=$(ls -t ./save/ml_lns_results_1508_w111_t300_budget/ml_lns_*.xlsx | head -1)
LNS_SAFE=$(ls -t ./save/ml_lns_results_1508_w111_t300_safe/ml_lns_*.xlsx | head -1)
LNS_DRL=$(ls -t ./save/ml_lns_results_1508_w111_t300_parallel/ml_lns_*.xlsx | head -1)
LNS_RANDOM=$(ls -t ./save/ml_lns_results_1508_w111_t300_random_safe/ml_lns_*.xlsx | head -1)

echo "=== Compare full (w=1,1,1) ==="
python compare_results.py \
  --lns_xlsx "$LNS_DRL" \
  --baseline ../results.xlsx \
  --weights 1.0,1.0,1.0

python scripts/compare_benchmark_suite.py \
  --drl_only "$LNS_ONLY" \
  --drl_budget_construct "$LNS_BUDGET" \
  --heuristic_safe "$LNS_SAFE" \
  --drl_lns "$LNS_DRL" \
  --random_lns "$LNS_RANDOM" \
  --baseline ../results.xlsx \
  --weights 1.0,1.0,1.0

python scripts/verify_t300_gates.py || true

echo "=== Unified MOO report (full) ==="
python scripts/report_unified_benchmark.py \
  --only "$LNS_ONLY" \
  --budget "$LNS_BUDGET" \
  --safe "$LNS_SAFE" \
  --parallel "$LNS_DRL" \
  --random "$LNS_RANDOM" \
  --baseline ../results.xlsx

echo "DONE"
