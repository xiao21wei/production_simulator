#!/usr/bin/env bash
# w=(1,1,1): retrain LNS policy + three 100-instance benchmarks (20 workers each).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

echo "=== [1/4] Retrain LNS policy (w=1,1,1) ==="
python train_lns.py --config config_lns_train.json

echo "=== [2/4] DRL_only (skip LNS, 20 workers) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_only \
  --skip_lns

echo "=== [3/4] Heuristic_LNS_safe (20 workers) ==="
python run_ml_lns.py \
  --config config_lns_drl_safe.json \
  --output_dir ./save/ml_lns_results_1508_w111_safe

echo "=== [4/4] DRL_LNS_parallel (20 workers) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_w111_parallel

echo "=== Compare (w=1,1,1) ==="
LNS_ONLY=$(ls -t ./save/ml_lns_results_1508_w111_only/ml_lns_*.xlsx | head -1)
LNS_SAFE=$(ls -t ./save/ml_lns_results_1508_w111_safe/ml_lns_*.xlsx | head -1)
LNS_DRL=$(ls -t ./save/ml_lns_results_1508_w111_parallel/ml_lns_*.xlsx | head -1)

python compare_results.py \
  --lns_xlsx "$LNS_DRL" \
  --baseline ../results.xlsx \
  --weights 1.0,1.0,1.0

python scripts/compare_benchmark_suite.py \
  --drl_only "$LNS_ONLY" \
  --heuristic_safe "$LNS_SAFE" \
  --drl_lns "$LNS_DRL" \
  --baseline ../results.xlsx \
  --weights 1.0,1.0,1.0

echo "DONE"
