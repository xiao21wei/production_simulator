#!/usr/bin/env bash
# Sequential benchmark suite (avoid multi-job CPU contention).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

echo "=== [1/3] DRL_only (skip LNS) ==="
python run_ml_lns.py \
  --config config_lns_drl_parallel.json \
  --output_dir ./save/ml_lns_results_1508_drl_only \
  --skip_lns

echo "=== [2/3] Heuristic_LNS_safe ==="
python run_ml_lns.py --config config_lns_drl_safe.json

echo "=== [3/3] DRL_LNS_parallel (hybrid + DRL accept + guardrails) ==="
python run_ml_lns.py --config config_lns_drl_parallel.json

echo "=== Compare vs results.xlsx ==="
LNS_ONLY=$(ls -t ./save/ml_lns_results_1508_drl_only/ml_lns_*.xlsx | head -1)
LNS_SAFE=$(ls -t ./save/ml_lns_results_1508_drl_safe/ml_lns_*.xlsx | head -1)
LNS_DRL=$(ls -t ./save/ml_lns_results_1508_drl_parallel/ml_lns_*.xlsx | head -1)

python compare_results.py --lns_xlsx "$LNS_DRL" --baseline ../results.xlsx
python scripts/compare_benchmark_suite.py \
  --drl_only "$LNS_ONLY" \
  --heuristic_safe "$LNS_SAFE" \
  --drl_lns "$LNS_DRL" \
  --baseline ../results.xlsx
