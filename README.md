# MMDL Team 12 — Qwen3-VL MMMU 평가 재현

## 최종 평가 결과

원본 Qwen3-VL-4B-Instruct와 최종 M3CoT RLVR 모델(LoRA 병합 스케일 1.0)을 각 평가의 동일한 문항에서 비교했습니다. 정확도는 전체 정답 수를 전체 문항 수로 나눈 값입니다.

| 평가 | 문항 수 | 원본 Qwen | 최종 RLVR | 원본 대비 |
| --- | ---: | ---: | ---: | ---: |
| MMMU Validation | 900 | 63.89% | 63.00% | −0.89%p |
| MMMU Test | 10,500 | 61.94% | 61.19% | −0.75%p |
| MMMU-Pro Standard 4지선다 | 1,730 | 61.50% | 61.73% | +0.23%p |
| MMMU-Pro Standard 10지선다 | 1,730 | 52.60% | 52.37% | −0.23%p |

- [최종 모델 재현](#최종-모델-재현) · 저장소에 포함된 LoRA 어댑터를 병합해 평가합니다.
- [원본 Qwen 베이스라인 재평가](#원본-qwen-베이스라인-재평가) · 같은 MMMU 설정으로 원본 모델을 평가합니다.
- [MMMU Test 평가](#mmmu-test-평가) · 원본 Qwen과 최종 모델을 같은 10,500문항으로 평가합니다.
- [두 벤치마크의 최종 평가](#두-벤치마크의-최종-평가) · MMMU Test와 MMMU-Pro Standard의 두 설정에서 원본과 최종 모델을 비교합니다.
- [실험별 점수와 평가 조건](results/README.md) · 전체 점수와 과목별 점수를 확인할 수 있습니다.

## 제공 범위

| 대상 | 저장소에서 제공하는 내용 |
| --- | --- |
| **최종 모델과 원본 Qwen 베이스라인** | 재평가 스크립트와 실행 명령을 제공합니다. 최종 모델의 LoRA 어댑터는 [`models/final_lora/`](models/final_lora/)에 포함되어 있으며, 베이스라인은 공개된 원본 Qwen 모델을 사용합니다. |
| **비교 실험** | 학습 코드, 학습 데이터와 문항 선별 기록, 전체·과목별 평가 점수를 제공합니다. 비교 실험의 어댑터는 로컬에 보관하며, 해당 모델의 직접 재평가에는 실험별 어댑터가 필요합니다. |

## 평가 설정

- 모델: `Qwen/Qwen3-VL-4B-Instruct`
- 모델 revision: `ebb281ec70b05090aa6165b016eac8ec08e71b17`
- MMMU Validation 및 Test: `MMMU/MMMU`, revision `98e6ac0cb9b7b2cd2c991b85a50762edc4aedc68`
- MMMU-Pro Standard 4지선다 및 10지선다: `MMMU/MMMU_Pro`, revision `0d7426df4ccb3d8704a992fe6850abee7c262127`
- dtype: bf16 (양자화 없음)
- 추론 백엔드: vLLM 0.14.0
- 생성 설정: `temperature=0.7`, `top_p=0.8`, `top_k=20`,
  `repetition_penalty=1.0`, `presence_penalty=1.5`, `seed=42`
- 생성 길이: `max_new_tokens=16384`, `max_model_len=32768`
- 이미지 해상도: `min_pixels=1003520`, `max_pixels=4014080`

프롬프트와 생성 설정은
[Qwen3-VL 공식 MMMU 평가 코드](https://github.com/QwenLM/Qwen3-VL/tree/96588727e44c78b25ba03ea03b8e12f7e64fd0da/evaluation/mmmu)를
참고했습니다. 채점은 외부 LLM judge 없이 규칙 기반 파서로 수행합니다.

## 설치

평가는 Linux, Python 3.12, CUDA를 사용할 수 있는 NVIDIA GPU 환경에서 실행했습니다.
원본 Qwen과 MMMU 데이터는 고정된 revision에서 받아 Hugging Face 캐시에 저장합니다.
최종 모델 재현에는 CPU에서 모델을 병합할 메모리와 병합본을 저장할 디스크 공간도
필요합니다. 기존 병합본은 약 8.3 GiB였습니다. 평가에는 아래 의존성을 설치합니다.

```bash
python -m pip install -r requirements.txt
```

## 원본 Qwen 베이스라인 재평가

저장소 루트에서 실행합니다. 다른 GPU를 쓰려면 첫 줄의 번호를 변경합니다.

```bash
GPU=0
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/run_mmmu_eval.sh \
  --model-path Qwen/Qwen3-VL-4B-Instruct \
  --model-revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --data-root "${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}" \
  --output-dir results/baseline/baseline_qwen3vl_4b_gpu050_mmmu_full900_reproduction \
  --prompt-style official \
  --max-new-tokens 16384 \
  --max-model-len 32768 \
  --chunk-size 128 \
  --seed 42 \
  --physical-gpu-index "$GPU" \
  --gpu-memory-utilization 0.50
```

모델과 데이터셋은 Hugging Face 표준 캐시에 저장하며 저장소에는 포함하지 않습니다.
스크립트는 30개 과목 로드, 프롬프트 생성, vLLM 추론, 답안 파싱과 점수 집계를
한 번에 수행합니다.

## 원본 Qwen의 MMMU Validation 결과

- 최종 정확도: **575/900 (63.89%)**
- 공식 수치 67.4와의 차이: **-3.51%p**
- 실행 시간: 3,458.6초 (약 57분 39초)
- peak GPU memory: 85,723 MiB
- 파서: `parser_version: 2`

세부 결과와 추가 실험은 [`results/README.md`](results/README.md), 이전 0.90 실행 분석은
[`reports/mmmu_baseline.md`](reports/mmmu_baseline.md)에 기록합니다.

## 최종 모델 재현

발표에서는 `results/baseline/baseline_qwen3vl_4b_gpu050_mmmu_full900/`의 원본 Qwen
평가(575/900, 63.89%)를 비교 기준으로 사용합니다. 최종 모델의 결과는
`results/rlvr/base_m3cot_rlvr_hard104_lr5e6_mmmu_full900/`에 있습니다(567/900, 63.00%).
두 실행의 vLLM GPU 메모리 설정은 0.50입니다.

최종 모델은 M3CoT 104문항으로 원본 Qwen에 강화학습을 적용해 얻은 LoRA 어댑터를
스케일 1.0으로 병합한 모델입니다. 어댑터 설정과 가중치는 이 저장소의
[`models/final_lora/`](models/final_lora/)에 있습니다. 평가 의존성을 설치한
환경에서 아래 명령으로 원본 Qwen에 어댑터를 병합하고 MMMU를 평가합니다.
결과는 새 평가 폴더에 저장됩니다.

```bash
python -m pip install peft==0.21.3
python scripts/merge_lora_simple.py \
  --adapter models/final_lora \
  --scale 1.0 \
  --output outputs/final_rlvr_scale1.0

GPU=0
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/run_mmmu_eval.sh \
  --model-path outputs/final_rlvr_scale1.0 \
  --model-revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --data-root "${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}" \
  --output-dir results/rlvr/base_m3cot_rlvr_hard104_lr5e6_mmmu_full900_reproduction \
  --prompt-style official \
  --max-new-tokens 16384 \
  --max-model-len 32768 \
  --chunk-size 128 \
  --seed 42 \
  --physical-gpu-index "$GPU" \
  --gpu-memory-utilization 0.50
```

병합에는 [merge_lora_simple.py](scripts/merge_lora_simple.py)를 사용합니다.
[run_mmmu_eval.sh](scripts/run_mmmu_eval.sh)는
[eval_mmmu.py](scripts/eval_mmmu.py)를 실행해 MMMU 900문제를 평가합니다.

## MMMU Test 평가

위의 **최종 모델 재현** 절에서 어댑터를 스케일 1.0으로 병합한 뒤, 저장소 루트에서 아래 Bash 명령을 실행합니다. 두 모델은 동일한 프롬프트, 생성 설정, 파서 버전 2와 GPU 메모리 설정 0.50을 사용합니다. 재평가 결과는 `results/reproduced/test/` 아래 모델별 폴더에 저장합니다.

```bash
GPU=0 FINAL_MODEL=outputs/final_rlvr_scale1.0 bash scripts/run_mmmu_test_pair.sh
```

고정된 Hugging Face 버전의 Test 정답은 [MMMU 공식 정답표](https://github.com/MMMU-Benchmark/MMMU/blob/b26bdefc7e5e007962fde8f93b2bb53c99c8d13d/mmmu/answer_dict_test.json)와 10,500문항 모두 일치합니다. 두 실행의 `summary.json`에서 `completed`가 각각 10,500인지 확인하고, `correct`와 `overall_micro_accuracy`(전체 정답 수 ÷ 10,500)를 비교합니다. `overall_macro_accuracy`는 과목별 정답률의 단순 평균입니다.

## 두 벤치마크의 최종 평가

MMMU Test 평가를 마친 뒤 아래 명령으로 MMMU-Pro Standard를 평가합니다. 4-options에서 원본 Qwen과 최종 RLVR 모델(배율 1.0)을 순서대로 실행한 뒤, 10-options에서 같은 순서로 실행합니다. 마지막에 설정별 정확도와 원본 대비 차이(%p)를 출력합니다. 한 설정만 실행할 때는 `--pro-4-only` 또는 `--pro-10-only`를 사용합니다. 두 벤치마크를 처음부터 평가할 때는 `--pro-only`를 생략합니다.

```bash
GPU=0 FINAL_MODEL=outputs/final_rlvr_scale1.0 bash scripts/run_final_tests.sh --pro-only
```

| 평가 | 모델당 문항 수 | 입력 | 발표 결과 | 재평가 결과 |
| --- | ---: | --- | --- | --- |
| MMMU Test | 10,500 | 문제·선택지와 원본 이미지 | `results/test/` | `results/reproduced/test/` |
| MMMU-Pro Standard (4 options) | 1,730 | 문제·기존 선택지와 원본 이미지 | `results/mmmu_pro/standard-4/` | `results/reproduced/mmmu_pro/standard-4/` |
| MMMU-Pro Standard (10 options) | 1,730 | 문제·확장된 선택지와 원본 이미지 | `results/mmmu_pro/standard/` | `results/reproduced/mmmu_pro/standard/` |

MMMU-Pro 두 설정은 문항 ID가 같고, 선택지 구성과 정답 기호는 각 설정의 데이터를 따릅니다. 두 모델 모두 MMMU Test와 같은 `official` 프롬프트, 규칙 기반 파서 v2, GPU 메모리 설정 0.50을 사용합니다. 각 설정의 전체 정답률을 별도로 보고합니다. 공식 Pro Full 점수 산출에는 Standard (10 options)와 Vision이 필요합니다. [MMMU-Pro 평가 방식](https://arxiv.org/html/2409.02813v1#S3.SS1) · [고정한 데이터셋 버전](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127)

Qwen이 발표한 67.4는 MMMU **Validation**, 53.2는 MMMU-Pro **Full**의 참고 수치입니다. 최종 모델의 성능 변화는 같은 Test 문항과 팀 평가 코드로 측정한 원본 Qwen 점수를 기준으로 계산합니다. [Qwen 공식 성능표](https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3-VL/qwen3vl_4b_8b_vl_instruct.jpg)

## 재학습 데이터

재학습에는 학습 JSON 외에도 Point-CoT 원본과 `source_images/`, MMVU 이미지,
GQA 선별 이미지, M3CoT 이미지가 필요합니다. Point-CoT와 MMVU의 복원 설명은
`datasets/point_cot/README.md`와 `datasets/mmvu_48k/README.md`에 있습니다.
GQA와 M3CoT의 데이터 준비 코드는 `scripts/data_preparation/`에 있습니다.
다른 환경에서 재학습할 때는 학습 JSON에 저장된 이미지 경로를 해당 환경에 맞게
지정해야 합니다.
