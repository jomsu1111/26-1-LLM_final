# Stop, Verify, or Explore?

LLM이 첫 풀이를 낸 뒤 STOP / VERIFY / SC-3 중 하나를 한 번만 고르게 합니다. 문제마다 추가 연산을 다르게 쓰면 정확도와 비용의 균형이 나아지는지 실험했습니다. 연세대 CAS4133(LLM) 2026-1학기 기말 개인 프로젝트로 진행했습니다.

## 질문

모든 문제에 추가 연산을 쓰는 대신 현재 풀이 상태를 보고 필요한 문제에만 쓰면 어떨까요? 이 프로젝트는 multi-step RL이 아니라 첫 답이 나온 뒤 정확히 한 번만 고르는 one-step 설정입니다.

```
Question → 첫 풀이 + 첫 답 → 컨트롤러가 STOP / VERIFY / SC-3 선택 → 최종 답
```

| 행동 | 설명 | 추가 연산 |
|---|---|---|
| STOP | 첫 답을 그대로 사용 | 없음 |
| VERIFY | 문제를 다시 풀고 기존 풀이와 비교해 답을 유지하거나 수정 | 생성 1회 |
| SC-3 | 풀이 2개를 더 만들어 3개 답을 다수결 (동률이면 첫 답) | 생성 2회 |

## 방법

- 효용은 `utility = 정답 − λ·정규화 비용`이고 λ=0.1로 두었습니다. 비용은 총 토큰 수를 평균 SC-3 토큰 수로 나눈 값입니다.
- **Oracle**은 문제마다 효용이 가장 큰 행동을 사후에 고릅니다. 실제로 쓸 수 있는 성능이 아니라 상한선입니다.
- **학습형 컨트롤러**로는 LogReg, RandomForest(calibrated), value predictor 세 가지를 비교했습니다. 특징으로는 질문 길이, 숫자 토큰 수, 산술 기호 수, 첫 풀이 길이, 답 형식 유효성 등 첫 풀이 시점에 알 수 있는 값을 썼습니다.
- 모델은 Qwen2.5-1.5B-Instruct와 Qwen2.5-3B-Instruct, 데이터는 GSM8K test 분할입니다. shuffle seed 7로 문제를 뽑았고 온도는 0.8입니다.
- 컨트롤러용 데이터는 70/15/15로 나눴습니다. 1.5B 300문제 기준으로 train 211, validation 42, test 47문제입니다.
- 기준선은 Always STOP / VERIFY / SC-3, Random, Length Threshold입니다.

## 결과 (λ=0.1)

### held-out test 분할 (Qwen2.5-1.5B, n=47)

컨트롤러 학습에 쓰지 않은 문제만으로 평가한 결과입니다.

| 방법 | 정확도 | 평균 토큰 | 효용 |
|---|---:|---:|---:|
| Always STOP | 0.191 | 303.9 | 0.160 |
| Always VERIFY | 0.298 | 922.1 | 0.202 |
| Always SC-3 | 0.277 | 974.5 | 0.176 |
| Random | 0.298 | 766.6 | 0.219 |
| Oracle (상한) | 0.404 | 431.5 | 0.360 |
| LogReg (calibrated) | 0.298 | 690.8 | 0.226 |
| RandomForest (calibrated) | 0.213 | 474.0 | 0.164 |
| value predictor | 0.298 | 831.9 | 0.212 |

- Oracle은 Always VERIFY보다 토큰을 약 53% 적게 쓰면서 정확도가 높습니다. 문제에 따라 연산을 다르게 쓸 여지가 있다는 뜻입니다.
- 학습형 컨트롤러의 개선은 분명하지 않습니다. RandomForest는 토큰을 적게 쓰지만 정확도가 0.213으로 STOP(0.191)과 큰 차이가 없습니다. LogReg와 value predictor는 정확도가 Always VERIFY와 같고 효용은 Random(0.219)과 비슷한 수준입니다. 47문제라서 이 차이는 우연일 가능성도 큽니다.

### 300문제 전체 평가 (Qwen2.5-1.5B, 학습 데이터 포함)

아래 표는 300문제 전체로 평가한 결과입니다. 컨트롤러는 이 중 train 분할로 학습했으므로 컨트롤러 행의 수치는 낙관적입니다. Oracle은 사후 선택이므로 학습 데이터 포함 여부와 상관없이 상한선입니다.

| 방법 | 정확도 | 평균 토큰 |
|---|---:|---:|
| Always STOP | 0.253 | 299.7 |
| Always VERIFY | 0.370 | 916.2 |
| Always SC-3 | 0.287 | 966.5 |
| Oracle (상한) | 0.473 | 435.7 |
| LogReg (calibrated) | 0.373 | 624.2 |
| RandomForest (calibrated) | 0.430 | 484.8 |
| value predictor | 0.400 | 778.3 |

### Qwen2.5-3B (100문제 전체, 학습 데이터 포함)

| 방법 | 정확도 | 평균 토큰 |
|---|---:|---:|
| Always STOP | 0.320 | 299.9 |
| Always VERIFY | 0.540 | 912.8 |
| Always SC-3 | 0.340 | 969.6 |
| Oracle (상한) | 0.600 | 472.6 |
| value predictor | 0.540 | 647.0 |

3B의 test 분할은 14문제뿐이라 해석하지 않았습니다. 위 표도 컨트롤러 학습에 쓴 문제를 포함합니다.

세부 표와 해석은 [REPORT_FINAL.md](REPORT_FINAL.md)에 있습니다.

## 한계

- 상한선(Oracle)은 확인했지만 학습형 컨트롤러가 held-out 문제에서 그 이득을 얻는지는 이번 실험으로 확인하지 못했습니다. test 분할이 47문제로 작습니다.
- 단일 데이터셋(GSM8K)으로 실험했고 3B는 100문제만 평가했습니다.
- Oracle 라벨이 STOP에 치우쳐 있어(300문제 중 234개) 컨트롤러 학습이 어렵습니다.
- confidence나 log-prob 특징은 넣지 못했습니다.

## 실행 방법

```bash
pip install -r requirements.txt

# 모델 없이 파이프라인만 확인 (mock)
python3 scripts/run_rollouts.py --dataset gsm8k --max_examples 10 --mock_model \
  --output_path outputs/gsm8k_rollouts_mock.jsonl --overwrite
python3 scripts/build_oracle.py --rollout_path outputs/gsm8k_rollouts_mock.jsonl \
  --lambda_values 0.0 0.05 0.1 0.2 --output_dir outputs/oracle_mock

# 실제 실험 (GPU 필요): rollout → oracle → 컨트롤러 학습 → 평가 → 그림
python3 scripts/run_rollouts.py --dataset gsm8k --model_name Qwen/Qwen2.5-1.5B-Instruct \
  --max_examples 300 --shuffle --seed 7 --temperature 0.8 \
  --max_new_tokens_initial 192 --max_new_tokens_verify 256 --max_new_tokens_sc3 192 \
  --output_path outputs/gsm8k_rollouts_qwen300_shuffle_v2.jsonl --overwrite
python3 scripts/build_oracle.py --rollout_path outputs/gsm8k_rollouts_qwen300_shuffle_v2.jsonl \
  --lambda_values 0.0 0.05 0.1 0.2 --output_dir outputs/oracle_qwen300_shuffle_v2
python3 scripts/train_controller.py --rollout_path outputs/gsm8k_rollouts_qwen300_shuffle_v2.jsonl \
  --lambda_value 0.1 --controller_type state_aware --classifier_type random_forest \
  --controller_variant oracle_classifier --calibrate --seed 7 \
  --output_dir outputs/controllers_qwen300_v2_compare
python3 scripts/evaluate_methods.py --rollout_path outputs/gsm8k_rollouts_qwen300_shuffle_v2.jsonl \
  --controller_path outputs/controllers_qwen300_v2_compare/state_aware_random_forest_calibrated_lambda_0.1.pkl \
  --lambda_value 0.1 --eval_split test --seed 7 --output_dir outputs/eval_qwen300_v2_compare_test
python3 scripts/plot_results.py --eval_dir outputs/eval_qwen300_v2_compare_test \
  --oracle_dir outputs/oracle_qwen300_shuffle_v2 --output_dir outputs/plots_qwen300_v2_compare_test
```

`--seed`는 rollout, 컨트롤러 학습, 평가에서 같은 값(7)을 써야 같은 train/test 분할로 평가됩니다. 3B 비교와 LogReg, value predictor 학습 명령은 [REPORT_FINAL.md](REPORT_FINAL.md)와 `scripts/`의 `--help`를 참고하세요.

## 구조

```
configs/default.yaml
scripts/   run_rollouts, build_oracle, train_controller, evaluate_methods, plot_results, compare_models, demo_pipeline, make_slides
src/       datasets, model_utils, generation, prompts, answer_extraction, features, cost, oracle, controllers, evaluation, splits, utils
outputs/   rollout(jsonl), 컨트롤러(pkl), 평가 결과(csv), 그림, 제출 슬라이드(pdf)
REPORT_FINAL.md / .pdf   최종 보고서
REPORT.md                보고서 초안
CAS4133_final_project.pdf 과제 명세
```
