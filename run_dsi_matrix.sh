#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=artifacts/dsi_full
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p "$root/logs"
exec 9>"$root/matrix.lock"
flock -n 9
grep -q 'SMOKE TEST PASSED' "$root/logs/smoke_DSI.log"
python=.conda-env/bin/python
debias=(--debias-alpha 1 --debias-beta 0.5)
sym=(--swap-training --symmetric-kl 0.5)
fgm=(--fgm-eps 0.5)
run() {
  local gpu=$1 key=$2 seed=$3 model=$4
  shift 4
  local output=$root/$key
  if [[ -f "$output/completed.json" ]]; then return; fi
  local checkpoint
  checkpoint=$(find "$output/checkpoints" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -1 || true)
  local retry=()
  if [[ -n "$checkpoint" && -f "$checkpoint/trainer_state.json" && -f "$checkpoint/optimizer.pt" && -f "$checkpoint/scheduler.pt" ]]; then
    retry=(--resume-from-checkpoint "$checkpoint")
  fi
  printf '%(%FT%T%z)T\t%s\t%s\t%s\n' -1 "$key" "$gpu" "started" >> "$root/jobs.tsv"
  if CUDA_VISIBLE_DEVICES=$gpu "$python" -u train_bert.py --output-dir "$output" --model-dir "models/$model" \
    --seed "$seed" --interaction-head "$@" "${retry[@]}" >> "$root/logs/$key.log" 2>&1; then
    printf '%(%FT%T%z)T\t%s\t%s\t%s\n' -1 "$key" "$gpu" "complete" >> "$root/jobs.tsv"
  else
    printf '%(%FT%T%z)T\t%s\t%s\t%s\n' -1 "$key" "$gpu" "failed" >> "$root/jobs.tsv"
  fi
}
wait_baseline() {
  local gpu=$1 key=$2 pid free utilization
  pid=$(cat "$root/baselines.pid")
  until [[ -e "$root/$key/completed.json" ]] || ! kill -0 "$pid" 2>/dev/null; do sleep 20; done
  while :; do
    read -r free utilization < <(nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    if (( free > 30000 && utilization <= 10 )); then return; fi
    sleep 20
  done
}
(
  wait_baseline 1 E0_s42
  run 1 E4_s42 42 bert-base-chinese "${debias[@]}" "${sym[@]}" "${fgm[@]}"
  run 1 E1_s42 42 bert-base-chinese
  run 1 E6_s2024 2024 chinese-roberta-wwm-ext "${debias[@]}" "${sym[@]}" "${fgm[@]}"
  run 1 E2_s42 42 bert-base-chinese "${debias[@]}"
) &
(
  wait_baseline 4 E5_s42
  run 4 E6_s42 42 chinese-roberta-wwm-ext "${debias[@]}" "${sym[@]}" "${fgm[@]}"
  run 4 E3_s42 42 bert-base-chinese "${debias[@]}" "${sym[@]}"
  run 4 E4_s2024 2024 bert-base-chinese "${debias[@]}" "${sym[@]}" "${fgm[@]}"
) &
(
  wait_baseline 0 E0_s2025
  run 0 E4_s2025 2025 bert-base-chinese "${debias[@]}" "${sym[@]}" "${fgm[@]}"
  run 0 E3_swap_s42 42 bert-base-chinese "${debias[@]}" --swap-training
  run 0 E6_s2025 2025 chinese-roberta-wwm-ext "${debias[@]}" "${sym[@]}" "${fgm[@]}"
) &
wait
