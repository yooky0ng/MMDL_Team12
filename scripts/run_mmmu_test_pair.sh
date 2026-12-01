#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
gpu=${GPU:-1}
final_model=${FINAL_MODEL:-outputs/final_rlvr_scale1.0}
if [[ ! -f "$final_model/config.json" ]]; then
  echo "최종 모델 병합 경로를 확인하세요: $final_model" >&2
  exit 1
fi

output_root=results/reproduced/test
mkdir -p "$output_root"
exec 9<"$output_root"
flock -n 9 || { echo "MMMU Test 순차 평가가 이미 실행 중입니다." >&2; exit 1; }

for run in baseline final_rlvr_scale1.0; do
  model=Qwen/Qwen3-VL-4B-Instruct
  if [[ "$run" == final_rlvr_scale1.0 ]]; then model="$final_model"; fi
  output="$output_root/$run"
  if [[ ! -f "$output/summary.json" || ! -s "$output/predictions.jsonl" ]]; then
    echo "[$run] MMMU Test 평가 시작 (GPU $gpu, VRAM 설정 0.50)"
    CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 bash scripts/run_mmmu_eval.sh \
      --model-path "$model" --split test --prompt-style official \
      --data-root "${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}" \
      --output-dir "$output" --physical-gpu-index "$gpu" --gpu-memory-utilization 0.50 \
      --max-new-tokens 16384 --max-model-len 32768 --chunk-size 128 --seed 42
  fi

  python - "$output" "$model" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
summary = json.loads((output / "summary.json").read_text())
metadata = summary["metadata"]
if (metadata["dataset"], metadata["split"], metadata["model_path"],
    metadata["gpu_memory_utilization"]) != ("MMMU/MMMU", "test", sys.argv[2], 0.50):
    raise SystemExit(f"{output}: 모델 또는 평가 설정이 일치하지 않습니다.")

ids = set()
correct = 0
with (output / "predictions.jsonl").open() as predictions:
    for line in predictions:
        row = json.loads(line)
        ident = row["id"]
        if ident in ids or not ident.startswith("test_"):
            raise SystemExit(f"{output}: 중복 또는 다른 split의 문항 ID {ident}")
        ids.add(ident)
        correct += row["correct"]
if (len(ids), summary["expected"], summary["completed"]) != (10500, 10500, 10500):
    raise SystemExit(f"{output}: Test 10,500문항 평가가 완료되지 않았습니다.")
if correct != summary["correct"]:
    raise SystemExit(f"{output}: 예측 파일과 요약의 정답 수가 다릅니다.")
print(f"[{output.name}] {correct:,}/10,500 정답 ({100 * correct / len(ids):.2f}%)")
PY
done
