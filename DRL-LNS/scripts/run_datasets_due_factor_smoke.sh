#!/usr/bin/env bash
# due_factor smoke: 2 instances per subdataset (10 subsets -> 20 total), 40 workers, 300s LNS/NSGA.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

PER_SUBSET=2
PW=40
TL=300
SEED=42
COMMON=(--per_subset_instances "$PER_SUBSET" --parallel_workers "$PW" --no-external-baseline)

declare -A DUE_ADD=(
  [12]=../datasets/add_due12
  [15]=../datasets/add_due15
  [20]=../datasets/add_due20
)
declare -A DUE_FACTOR=(
  [12]=1.2
  [15]=1.5
  [20]=2.0
)

latest_xlsx() {
  local dir="$1"
  ls -t "$dir"/ml_lns_*.xlsx 2>/dev/null | head -1
}

run_group() {
  local due_tag="$1"
  local method_key="$2"
  local add_dir="${DUE_ADD[$due_tag]}"
  local due_val="${DUE_FACTOR[$due_tag]}"
  local out_base="./save/datasets_due${due_tag}_smoke"
  local common_meta=(--add_dir "$add_dir" --due_factor "$due_val")

  case "$method_key" in
    drl)
      python run_ml_lns.py \
        --config config_lns_datasets_drl_parallel.json \
        --output_dir "${out_base}/drl" \
        --skip_lns \
        --method_label DRL \
        "${common_meta[@]}" \
        "${COMMON[@]}"
      ;;
    nsga2)
      python run_ml_lns.py \
        --config config_lns_datasets_nsga2.json \
        --output_dir "${out_base}/nsga2" \
        --nsga_time_limit_sec "$TL" \
        --method_label NSGA2 \
        "${common_meta[@]}" \
        "${COMMON[@]}"
      ;;
    nsga3)
      python run_ml_lns.py \
        --config config_lns_datasets_nsga3.json \
        --output_dir "${out_base}/nsga3" \
        --nsga_time_limit_sec "$TL" \
        --method_label NSGA3 \
        "${common_meta[@]}" \
        "${COMMON[@]}"
      ;;
    drl_lns)
      python run_ml_lns.py \
        --config config_lns_datasets_drl_safe.json \
        --output_dir "${out_base}/drl_lns" \
        --time_limit_sec "$TL" \
        --method_label "DRL+LNS" \
        "${common_meta[@]}" \
        "${COMMON[@]}"
      ;;
    drl_lns_drl)
      python run_ml_lns.py \
        --config config_lns_datasets_drl_parallel.json \
        --output_dir "${out_base}/drl_lns_drl" \
        --time_limit_sec "$TL" \
        --method_label "DRL+LNS(DRL)" \
        "${common_meta[@]}" \
        "${COMMON[@]}"
      ;;
    random_lns_drl)
      python run_ml_lns.py \
        --config config_lns_datasets_random_parallel.json \
        --output_dir "${out_base}/random_lns_drl" \
        --time_limit_sec "$TL" \
        --method_label "Random+LNS(DRL)" \
        "${common_meta[@]}" \
        "${COMMON[@]}"
      ;;
    *)
      echo "Unknown method: $method_key" >&2
      exit 1
      ;;
  esac
}

echo "=== Generate add files (skip existing; never touch datasets/add) ==="
for tag in 12 15 20; do
  python ../create_ins.py \
    --raw ../datasets/raw \
    --add "${DUE_ADD[$tag]}" \
    --due-factor "${DUE_FACTOR[$tag]}" \
    --seed "$SEED" \
    --skip-existing
done

METHODS=(drl nsga2 nsga3 drl_lns drl_lns_drl random_lns_drl)
for tag in 12 15 20; do
  for m in "${METHODS[@]}"; do
    echo "=== due${tag} / ${m} (${PER_SUBSET}/subset, PW=${PW}, TL=${TL}s where applicable) ==="
    run_group "$tag" "$m"
  done

  out_base="./save/datasets_due${tag}_smoke"
  echo "=== Report due${tag} smoke by subset ==="
  python scripts/report_due_factor_by_subset.py \
    --due-tag "$tag" \
    --due-factor "${DUE_FACTOR[$tag]}" \
    --add-dir "${DUE_ADD[$tag]}" \
    --only "$(latest_xlsx "${out_base}/drl")" \
    --safe "$(latest_xlsx "${out_base}/drl_lns")" \
    --parallel "$(latest_xlsx "${out_base}/drl_lns_drl")" \
    --random "$(latest_xlsx "${out_base}/random_lns_drl")" \
    --nsga2 "$(latest_xlsx "${out_base}/nsga2")" \
    --nsga3 "$(latest_xlsx "${out_base}/nsga3")"
done

echo "DONE due_factor smoke (18 groups + 3 reports)"
