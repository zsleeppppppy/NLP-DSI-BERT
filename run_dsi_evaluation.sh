#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=artifacts/dsi_full
python=.conda-env/bin/python
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
exec 9>"$root/evaluation.lock"
flock -n 9
runs=(E7_s42 E0_s42 E5_s42 E4_s42 E6_s42 E1_s42 E2_s42 E3_swap_s42 E3_s42 E0_s2024 E0_s2025 E4_s2024 E4_s2025 E6_s2024 E6_s2025)
run_eval() {
  local task=$1 key=$2
  shift 2
  local log=$root/logs/$key.log
  if [[ -f "$root/$key.failed" ]]; then return; fi
  echo "START $key $(date -Is)"
  if "$python" -u evaluate_dsi.py "$task" "$@" > "$log" 2>&1; then
    echo "COMPLETE $key $(date -Is)"
  else
    touch "$root/$key.failed"
    echo "FAILED $key (see $log)"
  fi
}
while :; do
  for key in "${runs[@]}"; do
    [[ -f "$root/$key/diagnostics.json" ]] && continue
    if [[ $key == E7_s42 ]]; then
      [[ -f models/bge-small-zh-v1.5/.verified ]] || continue
    else
      [[ -f "$root/$key/completed.json" ]] || continue
    fi
    if [[ -f artifacts/robustness/challenge_manifest.json ]]; then
      run_eval score "score_$key" "$key"
    fi
  done
  "$python" -u evaluate_dsi.py summary > "$root/logs/summary.log" 2>&1 || echo 'Summary error; see summary.log'
  if [[ -f "$root/E0_s42/completed.json" && -f "$root/E4_s42/completed.json" && ! -f "$root/human_review/reviewer_2.csv" ]]; then
    run_eval review review_packet
  fi
  if [[ -f "$root/E0_s42/completed.json" && -f "$root/E4_s42/completed.json" && -f "$root/E6_s42/completed.json" && ! -f "$root/word_occlusion.csv" ]]; then
    run_eval occlusion occlusion
  fi
  if [[ -f "$root/E0_s42/completed.json" && -f "$root/E7_s42/diagnostics.json" && ! -f "$root/retrieval_latency.csv" ]]; then
    run_eval speed retrieval_latency
  fi
  if ! flock -n "$root/matrix.lock" true || kill -0 "$(cat "$root/baselines.pid")" 2>/dev/null; then
    sleep 45
    continue
  fi
  for key in "${runs[@]}"; do
    if [[ ! -f "$root/$key/diagnostics.json" ]]; then echo "MISSING $key"; fi
  done
  echo "Evaluation queue finished $(date -Is)"
  break
done
