#!/usr/bin/env bash
# Resume datasets full benchmark after disconnect / orb7 hang.
# 1) Finish step1 DRL_only (2 orb7 instances) and merge xlsx
# 2) Re-run steps 2-5 for all 370 instances
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PW=32
TL=300
COMMON=(--parallel_workers "$PW" --no-external-baseline)
ORB7="Hurink_edata/orb7.fjs,Hurink_vdata/orb7.fjs"
ONLY_DIR=./save/ml_lns_results_datasets_w111_t300_only
ONLY_XLSX=$(ls -t "$ONLY_DIR"/ml_lns_*.xlsx | head -1)

echo "=== [Resume 1/6] Finish DRL_only orb7 (2 inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir "$ONLY_DIR/_orb7_resume" \
  --skip_lns \
  --only_rel_files "$ORB7" \
  "${COMMON[@]}"

ORB7_XLSX=$(ls -t "$ONLY_DIR/_orb7_resume"/ml_lns_*.xlsx | head -1)
python3 - <<PY
import pandas as pd
base = pd.read_excel("$ONLY_XLSX")
add = pd.read_excel("$ORB7_XLSX")
merged = pd.concat([base, add], ignore_index=True).drop_duplicates(subset=["file_name"], keep="last")
merged = merged.sort_values("file_name").reset_index(drop=True)
out = "$ONLY_DIR/" + "ml_lns_" + __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S") + ".xlsx"
merged.to_excel(out, index=False)
print(f"Merged only: {len(base)} + {len(add)} -> {len(merged)} rows -> {out}")
assert len(merged) == 370, f"expected 370 rows, got {len(merged)}"
PY

echo "=== [2/6] DRL_budget_construct (${TL}s, 370 inst) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_budget \
  --skip_lns --construct_budget_sec "$TL" \
  "${COMMON[@]}"

echo "=== [3/6] DRL+LNS heuristic ablation (${TL}s) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_safe.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_safe \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

echo "=== [4/6] DRL+LNS(DRL) main method (${TL}s) ==="
python run_ml_lns.py \
  --config config_lns_datasets_drl_parallel.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_parallel \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

echo "=== [5/6] Random+LNS (${TL}s) ==="
python run_ml_lns.py \
  --config config_lns_datasets_random_safe.json \
  --output_dir ./save/ml_lns_results_datasets_w111_t300_random_safe \
  --time_limit_sec "$TL" \
  "${COMMON[@]}"

LNS_ONLY=$(ls -t "$ONLY_DIR"/ml_lns_*.xlsx | head -1)
LNS_BUDGET=$(ls -t ./save/ml_lns_results_datasets_w111_t300_budget/ml_lns_*.xlsx | head -1)
LNS_SAFE=$(ls -t ./save/ml_lns_results_datasets_w111_t300_safe/ml_lns_*.xlsx | head -1)
LNS_DRL=$(ls -t ./save/ml_lns_results_datasets_w111_t300_parallel/ml_lns_*.xlsx | head -1)
LNS_RANDOM=$(ls -t ./save/ml_lns_results_datasets_w111_t300_random_safe/ml_lns_*.xlsx | head -1)

echo "=== [6/6] Report + plots ==="
python scripts/compare_benchmark_suite.py \
  --drl_only "$LNS_ONLY" \
  --drl_budget_construct "$LNS_BUDGET" \
  --heuristic_safe "$LNS_SAFE" \
  --drl_lns "$LNS_DRL" \
  --random_lns "$LNS_RANDOM" \
  --tag datasets

python scripts/report_unified_benchmark.py \
  --tag datasets \
  --only "$LNS_ONLY" \
  --budget "$LNS_BUDGET" \
  --safe "$LNS_SAFE" \
  --parallel "$LNS_DRL" \
  --random "$LNS_RANDOM"

python scripts/plot_datasets_results.py --out save/plots_datasets

echo "DONE"
