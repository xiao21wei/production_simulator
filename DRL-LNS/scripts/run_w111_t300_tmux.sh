#!/usr/bin/env bash
# LNS retrain + 300s five-way benchmark (32 workers per step).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PW=32
TL=300

echo "=== [1/5] Retrain LNS policy (long-trace BC) ==="
python train_lns.py --config config_lns_train.json

echo "=== [2/5] DRL_only (best-of-100, skip LNS) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_only \
  --skip_lns --parallel_workers "$PW"

echo "=== [3/5] DRL_budget_construct (${TL}s construct only) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_budget \
  --skip_lns --construct_budget_sec "$TL" --parallel_workers "$PW"

echo "=== [4/5] Heuristic_LNS_safe (${TL}s) ==="
python run_ml_lns.py \
  --config config_lns_drl_safe.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_safe \
  --time_limit_sec "$TL" --parallel_workers "$PW"

echo "=== [5/5] DRL_LNS_parallel (${TL}s) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_t300_parallel \
  --time_limit_sec "$TL" --parallel_workers "$PW"

LNS_ONLY=$(ls -t ./save/ml_lns_results_1508_w111_t300_only/ml_lns_*.xlsx | head -1)
LNS_BUDGET=$(ls -t ./save/ml_lns_results_1508_w111_t300_budget/ml_lns_*.xlsx | head -1)
LNS_SAFE=$(ls -t ./save/ml_lns_results_1508_w111_t300_safe/ml_lns_*.xlsx | head -1)
LNS_DRL=$(ls -t ./save/ml_lns_results_1508_w111_t300_parallel/ml_lns_*.xlsx | head -1)

echo "=== Compare (w=1,1,1) ==="
python compare_results.py \
  --lns_xlsx "$LNS_DRL" \
  --baseline ../results.xlsx \
  --weights 1.0,1.0,1.0

python scripts/compare_benchmark_suite.py \
  --drl_only "$LNS_ONLY" \
  --drl_budget_construct "$LNS_BUDGET" \
  --heuristic_safe "$LNS_SAFE" \
  --drl_lns "$LNS_DRL" \
  --baseline ../results.xlsx \
  --weights 1.0,1.0,1.0

python scripts/verify_t300_gates.py

echo "DONE"
