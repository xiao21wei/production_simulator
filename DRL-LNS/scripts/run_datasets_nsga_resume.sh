#!/usr/bin/env bash
# Resume NSGA3 full run, merge partial xlsx, generate unified 9-group report + plots.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PW=32
COMMON=(--parallel_workers "$PW" --skip_lns --no-external-baseline)
ORB7="Hurink_edata/orb7.fjs,Hurink_vdata/orb7.fjs"
NSGA2_DIR=./save/ml_lns_results_datasets_nsga2
NSGA3_DIR=./save/ml_lns_results_datasets_nsga3

merge_xlsx() {
  local dir="$1" out_name="$2"
  python3 - <<PY
import glob, os
import pandas as pd
from datetime import datetime

dir_path = "$dir"
out_name = "$out_name"
files = sorted(glob.glob(os.path.join(dir_path, "ml_lns_*.xlsx")))
files = [f for f in files if "full370" not in f]
if not files:
    raise SystemExit(f"No xlsx under {dir_path}")
frames = [pd.read_excel(f) for f in files]
merged = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["file_name"], keep="last")
merged = merged.sort_values("file_name").reset_index(drop=True)
out = os.path.join(dir_path, out_name)
merged.to_excel(out, index=False)
merged.to_csv(out.replace(".xlsx", ".csv"), index=False)
print(f"Merged {len(files)} files -> {len(merged)} rows -> {out}")
print(merged["init_source"].value_counts().to_dict())
assert len(merged) == 370, f"expected 370 rows, got {len(merged)}"
PY
}

echo "=== NSGA2: ensure full 370 ==="
if [[ -f "$NSGA2_DIR/ml_lns_datasets_nsga2_full370.xlsx" ]]; then
  echo "  using existing $NSGA2_DIR/ml_lns_datasets_nsga2_full370.xlsx"
else
  merge_xlsx "$NSGA2_DIR" "ml_lns_datasets_nsga2_full370.xlsx"
fi

echo "=== NSGA3: resume orb7 if missing ==="
python3 - <<'PY'
import glob, json, os
raw = []
for root, _, names in os.walk("../datasets/raw"):
    for n in names:
        if n.endswith(".fjs"):
            raw.append(os.path.relpath(os.path.join(root, n), "../datasets/raw"))
raw = sorted(set(raw))
done = set()
for fp in glob.glob("save/ml_lns_results_datasets_nsga3/history/*.json"):
    with open(fp) as f:
        done.add(json.load(f).get("file_name", ""))
missing = [f for f in raw if f not in done]
print(f"NSGA3 done={len(done)} missing={len(missing)}")
for m in missing:
    print(" ", m)
open("/tmp/nsga3_missing_count.txt", "w").write(str(len(missing)))
if missing:
    open("/tmp/nsga3_missing.txt", "w").write(",".join(missing))
PY

MISSING=$(cat /tmp/nsga3_missing_count.txt)
if [[ "$MISSING" != "0" ]]; then
  ONLY=$(cat /tmp/nsga3_missing.txt)
  echo "=== NSGA3: run $MISSING missing instances ==="
  python run_ml_lns.py \
    --config config_lns_datasets_nsga3.json \
    --output_dir "$NSGA3_DIR/_resume" \
    --only_rel_files "$ONLY" \
    "${COMMON[@]}"
fi

echo "=== NSGA3: merge full 370 ==="
merge_xlsx "$NSGA3_DIR" "ml_lns_datasets_nsga3_full370.xlsx"

NSGA2_XLSX="$NSGA2_DIR/ml_lns_datasets_nsga2_full370.xlsx"
NSGA3_XLSX="$NSGA3_DIR/ml_lns_datasets_nsga3_full370.xlsx"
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

echo "=== Per-subdataset tables (Barnes, Brandimarete, ...) ==="
python scripts/report_datasets_by_subset.py \
  --tag datasets \
  --only "$ONLY" \
  --budget "$BUDGET" \
  --safe "$SAFE" \
  --parallel "$PARALLEL" \
  --random "$RANDOM_XLSX" \
  --nsga2 "$NSGA2_XLSX" \
  --nsga3 "$NSGA3_XLSX" \
  --csv save/unified_benchmark_report_datasets_by_subset.csv \
  --out save/unified_benchmark_report_datasets_by_subset_full.txt

echo "=== Per-instance table (370 inst × all methods) ==="
python scripts/report_datasets_per_instance.py \
  --only "$ONLY" \
  --budget "$BUDGET" \
  --safe "$SAFE" \
  --parallel "$PARALLEL" \
  --random "$RANDOM_XLSX" \
  --nsga2 "$NSGA2_XLSX" \
  --nsga3 "$NSGA3_XLSX" \
  --out save/datasets_benchmark_per_instance_full370.xlsx \
  --csv save/datasets_benchmark_per_instance_full370.csv

echo "DONE"
