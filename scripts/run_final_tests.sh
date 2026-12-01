#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
gpu=${GPU:-0}
final_model=${FINAL_MODEL:-outputs/final_rlvr_scale1.0}
if [[ ! -f "$final_model/model.safetensors.index.json" && ! -f "$final_model/model.safetensors" ]]; then
  echo "최종 모델 병합본을 찾을 수 없습니다. README의 병합 명령을 실행하거나 FINAL_MODEL을 지정하세요." >&2
  exit 1
fi

settings=(standard-4 standard)
case "$#:${1:-}" in
  0:) GPU="$gpu" FINAL_MODEL="$final_model" bash scripts/run_mmmu_test_pair.sh ;;
  1:--pro-only) ;;
  1:--pro-4-only) settings=(standard-4) ;;
  1:--pro-10-only) settings=(standard) ;;
  *) echo "사용법: bash scripts/run_final_tests.sh [--pro-only | --pro-4-only | --pro-10-only]" >&2; exit 2 ;;
esac

output_root=results/reproduced
mkdir -p "$output_root/mmmu_pro"
exec 9<"$output_root/mmmu_pro"
flock -n 9 || { echo "MMMU-Pro 평가가 이미 실행 중입니다." >&2; exit 1; }
for setting in "${settings[@]}"; do
  for run in baseline final_rlvr_scale1.0; do
    model=Qwen/Qwen3-VL-4B-Instruct
    if [[ "$run" == final_rlvr_scale1.0 ]]; then model="$final_model"; fi
    output="$output_root/mmmu_pro/$setting/$run"
    echo "[$setting / $run] MMMU-Pro Test (GPU $gpu, VRAM 설정 0.50)"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 bash scripts/run_mmmu_eval.sh \
      --model-path "$model" --split test --pro-setting "$setting" --prompt-style official \
      --data-root "${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}" \
      --output-dir "$output" --physical-gpu-index "$gpu" --gpu-memory-utilization 0.50 \
      --max-new-tokens 16384 --max-model-len 32768 --chunk-size 128 --seed 42
  done
done

python - "$output_root" "$@" <<'PY'
import json
import sys
from pathlib import Path

runs = ["baseline", "final_rlvr_scale1.0"]
scores = {}
output_root = Path(sys.argv[1])
flags = sys.argv[2:]
benchmarks = [
    ("Standard (4 options)", "mmmu_pro/standard-4", 1730),
    ("Standard (10 options)", "mmmu_pro/standard", 1730),
]
if "--pro-4-only" in flags:
    benchmarks = benchmarks[:1]
elif "--pro-10-only" in flags:
    benchmarks = benchmarks[1:]
elif "--pro-only" not in flags:
    benchmarks.insert(0, ("MMMU Test", "test", 10500))
for label, folder, size in benchmarks:
    scores[label] = []
    for run in runs:
        path = output_root / folder / run / "summary.json"
        summary = json.loads(path.read_text())
        if summary["completed"] != size or summary["expected"] != size:
            raise SystemExit(f"평가가 완료되지 않았습니다. {path}")
        scores[label].append(100 * summary["correct"] / size)
print("평가             Baseline     최종 모델     차이(%p)")
for label, (baseline, final) in scores.items():
    print(f"{label:<14} {baseline:8.2f}     {final:8.2f}     {final - baseline:+.2f}")
PY
