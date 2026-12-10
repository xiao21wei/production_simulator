#!/usr/bin/env bash
# datasets full: 370 instances, 32 workers, 300s, five-way ablation (cross-scale DRL init).
# Saves per-instance history/*.json under each output_dir for time-curve plots.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PW=32
TL=300
COMMON=(--parallel_workers "$PW" --no-external-baseline)

echo "=== Verify add files (create_ins.py) ==="
python ../create_ins.py --raw ../datasets/raw --add ../datasets/add --seed 42

echo "=== [1/5] DRL_only (370 inst, skip LNS) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_only \
  --skip_lns \
  "${COMMON[@]}"

echo "=== [2/5] DRL_budget_construct (${TL}s, 370 inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_budget \
  --skip_lns --construct_budget_sec "$TL" \
  "${COMMON[@]}"

echo "=== [3/5] DRL+LNS heuristic ablation (${TL}s, 370 inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_safe.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_safe \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

echo "=== [4/5] DRL+LNS(DRL) main method (${TL}s, 370 inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_parallel \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

echo "=== [5/5] Random+LNS (${TL}s, 370 inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_random_safe.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_random_safe \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

LNS_ONLY=$(ls -t ./save/ml_lns_results_datasets_w111_t300_only/ml_lns_*.xlsx | head -1)
LNS_BUDGET=$(ls -t ./save/ml_lns_results_datasets_w111_t300_budget/ml_lns_*.xlsx | head -1)
LNS_SAFE=$(ls -t ./save/ml_lns_results_datasets_w111_t300_safe/ml_lns_*.xlsx | head -1)
LNS_DRL=$(ls -t ./save/ml_lns_results_datasets_w111_t300_parallel/ml_lns_*.xlsx | head -1)
LNS_RANDOM=$(ls -t ./save/ml_lns_results_datasets_w111_t300_random_safe/ml_lns_*.xlsx | head -1)

echo "=== Compare full (datasets) ==="
python scripts/compare_benchmark_suite.py \
  --drl_only "$LNS_ONLY" \
  --drl_budget_construct "$LNS_BUDGET" \
  --heuristic_safe "$LNS_SAFE" \
  --drl_lns "$LNS_DRL" \
  --random_lns "$LNS_RANDOM" \
  --tag datasets

echo "=== Unified MOO report (datasets full) ==="
python scripts/report_unified_benchmark.py \
  --tag datasets \
  --only "$LNS_ONLY" \
  --budget "$LNS_BUDGET" \
  --safe "$LNS_SAFE" \
  --parallel "$LNS_DRL" \
  --random "$LNS_RANDOM"

echo "=== Plot figures (incl. real history curves 08) ==="
python scripts/plot_datasets_results.py --out save/plots_datasets

echo "DONE"
echo "History dirs:"
echo "  only:    save/ml_lns_results_datasets_w111_t300_only/history/"
echo "  budget:  save/ml_lns_results_datasets_w111_t300_budget/history/"
echo "  safe:    save/ml_lns_results_datasets_w111_t300_safe/history/"
echo "  parallel: save/ml_lns_results_datasets_w111_t300_parallel/history/"
echo "  random:  save/ml_lns_results_datasets_w111_t300_random_safe/history/"
