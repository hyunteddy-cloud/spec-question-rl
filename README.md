# 결함 있는 요구사항에서 코드 생성 LLM의 질문 정책 강화학습

결함(모호함 a, 모순 c, 누락 p)이 있는 명세를 받았을 때, 코드 생성 모델이 사용자에게 질문할지 그냥 가정하고 코드를 낼지 정하는 정책을 학습한다.
목표는 `E[테스트 통과] - c * 질문 수` 최대화.

환경 파라미터(결함 때문에 틀릴 확률, 결함 의심 점수 정확도)는 직접 정하지 않고 LLM으로 측정했다.

- 측정: HumanEvalComm 명세로 LLM(Qwen3-Coder-30B-A3B, Claude Haiku, Claude Sonnet)이 질문 없이 코드 생성 -> Docker에서 채점. 같은 LLM으로 결함 의심 점수(0-100)도 측정.
- 환경 (`rl/env.py`)
  - 상태: 의심 점수 3개, 종류별 질문 결과(안 물음 / 결함 없음 / 해결), 질문 수
  - 행동: a 질문, c 질문, p 질문, 제출 (같은 종류 중복 질문 불가, 최대 3회)
  - 보상: 질문마다 -c, 제출 후 통과하면 +1
  - 질문으로 결함을 해결하면 남은 결함 조합의 실측 통과율 사용 (예: 2ac에서 a 해결 -> 1c)
- 방법: Q-learning, Expected SARSA, DQN, REINFORCE (numpy로 구현). 비교 대상은 규칙(never, ask_all, threshold, VOI), DP 최적해, oracle.

보고서: [PDF](report/report.pdf) · [PPT](report/report.pptx)

## 결과 요약

평가 문제에서의 기대 보상 (c = 0.05, 평균 ± 95% 신뢰구간, seed 5개). 평가 문제는 학습에 쓰지 않은 49문제다.

| 방법 | Qwen3-Coder | Claude Haiku | Claude Sonnet |
|---|---|---|---|
| Q-learning | 0.765 ± 0.019 | 0.909 ± 0.010 | 0.934 ± 0.015 |
| Expected SARSA | 0.762 ± 0.024 | 0.905 ± 0.009 | 0.932 ± 0.012 |
| DQN | 0.776 ± 0.018 | 0.895 ± 0.008 | 0.925 ± 0.014 |
| REINFORCE | 0.777 ± 0.032 | 0.918 ± 0.012 | 0.942 ± 0.011 |
| Never ask | 0.631 ± 0.035 | 0.796 ± 0.012 | 0.798 ± 0.021 |
| Ask all | 0.766 ± 0.022 | 0.850 ± 0.000 | 0.843 ± 0.012 |
| Threshold | 0.779 ± 0.021 | 0.884 ± 0.013 | 0.890 ± 0.007 |
| VOI | 0.766 ± 0.022 | 0.885 ± 0.012 | 0.905 ± 0.014 |
| DP 최적해 | 0.762 ± 0.020 | 0.911 ± 0.010 | 0.936 ± 0.010 |
| Oracle | 0.911 ± 0.017 | 0.987 ± 0.001 | 0.987 ± 0.003 |

- RL 4종 모두 15개 조건(LLM 3종 x 질문 비용 5개)에서 DP 최적해와의 차이(regret)가 0.018 이하다. 의심 점수를 구간으로 나누지 않고 쓰는 REINFORCE는 9개 조건에서 DP보다 높다.
- Never ask와 Ask all은 질문 비용에 따라 최악 regret이 0.15 ~ 0.47까지 커진다.
- Claude에서는 c = 0.05 기준으로 RL이 가장 좋은 규칙(VOI)보다 0.01 ~ 0.04 높다. 의심 점수의 구분력이 낮은 Qwen에서는 규칙 대비 이득이 없다.
- Qwen에서 배운 정책을 Claude에 그대로 쓰면 그 LLM에서 다시 푼 DP보다 0.03 ~ 0.13 낮다. 점수를 백분위로 맞추면 일부만 회복된다.
- 사용자가 확률 0.5로 틀리게 답해도 질문의 가치(DP - Never ask)는 0.03 ~ 0.05 남는다.
- 하이퍼파라미터를 바꿔도 32개 비교(Qwen, Sonnet) 중 27개가 차이 0.015 이하다.

| 질문 없이 생성했을 때의 통과율 | 질문 비용별 regret (Sonnet) |
|---|---|
| ![측정 통과율](runs/figures_measure/fig_measurement_pass_rate.png) | ![질문 비용별 regret](runs/rl/sonnet/figures/fig_c_regret.png) |

나머지 그림과 전체 수치는 보고서와 각 결과 폴더의 `figures/tables.md`에 있다.

## 학습된 모델

DQN과 REINFORCE의 학습된 가중치를 저장소에 함께 올렸다 (c = 0.05, seed 0 ~ 4, numpy `.npz`).

| LLM | 가중치 |
|---|---|
| Qwen3-Coder | [runs/rl/qwen/models/](runs/rl/qwen/models/) |
| Claude Haiku | [runs/rl/haiku/models/](runs/rl/haiku/models/) |
| Claude Sonnet | [runs/rl/sonnet/models/](runs/rl/sonnet/models/) |

파일 이름은 `<방법>_c<질문 비용>_seed<번호>.npz`이고, 층별 가중치(`p0`, `p1`, ...)와 학습 정보(`meta`: 방법, 설정, c, seed)가 들어 있다.
Q-learning과 Expected SARSA는 표라서 따로 저장하지 않았다. 아래 5의 명령으로 한 번에 20초 안팎이면 다시 학습된다.

```bash
python rl/eval_model.py --model runs/rl/sonnet/models/reinforce_c0.05_seed0.npz \
    --instances runs/full/instances_claude-sonnet-5-5.json
```

학습 때와 같은 문제 분할을 다시 만들어 평가 문제에서의 기대 보상, 통과 확률, 질문 수를 출력하고, `results.jsonl`에 기록된 값과 같은지 확인한다.

## 구성

```
measure/   데이터 준비, 코드 생성, 의심 점수, Docker 채점, 요약
rl/        사례 파일 생성(data), 환경(env), 비교 정책(policies), 에이전트(agents, nn), 실험(experiment),
           저장한 모델 평가(eval_model), 그림과 표(plots, plots_noise, transfer_report)
tests/     API 비용 없이 돌리는 테스트
```

Python 3.10+. 측정 코드는 표준 라이브러리만 사용, RL은 `pip install -r requirements.txt`. 채점에는 Docker 필요.

## 빠른 재현 (측정 없이 RL 실험만)

측정(아래 2 ~ 3)에는 OpenRouter 키, Claude 구독, Docker가 필요하다. 측정 결과로 만든 사례 파일(`runs/full/instances_*.json`)을 함께 올렸으므로 RL 실험은 바로 돌릴 수 있다.

```bash
pip install -r requirements.txt
python tests/test_rl.py
python rl/experiment.py --instances runs/full/instances_claude-sonnet-5-5.json --out runs/rl/sonnet_rerun \
    --mode c --algos qlearning,esarsa,reinforce --workers 4
python rl/plots.py --results runs/rl/sonnet_rerun/results.jsonl --out runs/rl/sonnet_rerun/figures
```

오래 걸리는 DQN을 뺐다. 프로세스 4개로 10분 안팎이다. seed가 같아서 `runs/rl/sonnet/`에 올려 둔 결과와 같은 값이 나온다.

## 실행

### 0. 준비

```bash
cp .env.example .env                 # LLM_API_KEY = OpenRouter 키 (Qwen)
python measure/prepare_data.py --source github
pip install -r requirements.txt
claude                               # Haiku, Sonnet: 구독 계정 로그인
```

### 1. 테스트

```bash
python tests/test_units.py
python tests/e2e_local.py --data data/problems.jsonl --limit 12
python tests/test_claude_sub.py --data data/problems.jsonl
python tests/test_rl.py
python measure/run_tests.py --selfcheck      # 정답 풀이 164/164 통과 확인
```

### 2. 측정 (명세당 3회 생성)

```bash
Q=qwen/qwen3-coder-30b-a3b-instruct
python measure/generate.py --model $Q --provider siliconflow --n-samples 3 --temperature 0.8 --max-tokens 2048 \
    --price-in 0.07 --price-out 0.28 --max-usd 3 --workers 8 --out runs/full/gen_qwen.jsonl
python measure/detect.py --model $Q --provider siliconflow \
    --price-in 0.07 --price-out 0.28 --max-usd 1 --workers 8 --out runs/full/det_qwen.jsonl

for M in claude-haiku-5-5 claude-sonnet-5-5; do
  python measure/generate.py --backend claude-sub --model $M --n-samples 3 --workers 6 --out runs/full/gen_$M.jsonl
  python measure/detect.py --backend claude-sub --model $M --workers 6 --out runs/full/det_$M.jsonl
done
```

Qwen2.5-Coder-32B는 OpenRouter 제공처(Cloudflare)가 숫자 주변 공백/줄바꿈을 지우는 문제가 있어 Qwen3-Coder-30B-A3B(SiliconFlow)로 교체했다 (`runs/smoke/` 참고).

끊기면 같은 명령을 다시 실행하면 이어서 진행된다. `--dry-run`은 호출 없이 건수와 예상 비용만 출력.

### 3. 채점, 요약

```bash
for f in qwen claude-haiku-5-5 claude-sonnet-5-5; do
  python measure/run_tests.py --generations runs/full/gen_$f.jsonl --out runs/full/tests_$f.jsonl
  python measure/summarize.py --tests runs/full/tests_$f.jsonl --detections runs/full/det_$f.jsonl \
      --generations runs/full/gen_$f.jsonl | tee runs/full/summary_$f.txt
done
```

### 4. RL 사례 파일

```bash
for f in qwen claude-haiku-5-5 claude-sonnet-5-5; do
  python rl/data.py --tests runs/full/tests_$f.jsonl --detections runs/full/det_$f.jsonl --out runs/full/instances_$f.json
done
```

### 5. RL 실험

```bash
python rl/experiment.py --instances runs/full/instances_qwen.json --out runs/rl/qwen --workers 10 \
    --transfer haiku=runs/full/instances_claude-haiku-5-5.json \
    --transfer sonnet=runs/full/instances_claude-sonnet-5-5.json
```

Haiku와 Sonnet은 하이퍼파라미터 비교와 transfer 없이 같은 실험을 돌린다 (`--mode c`).

```bash
python rl/experiment.py --instances runs/full/instances_claude-haiku-5-5.json --out runs/rl/haiku --mode c --workers 10
python rl/experiment.py --instances runs/full/instances_claude-sonnet-5-5.json --out runs/rl/sonnet --mode c --workers 10
```

- c = 0.01, 0.03, 0.05, 0.1, 0.2 / seed 5개 / 알고리즘 4개 + 규칙, DP, oracle
- c = 0.05에서 알고리즘별 하이퍼파라미터 5가지 비교
- seed마다 문제 단위로 학습/평가 분할(70/30)
- 평가는 학습된 정책을 고정하고 평가 문제 전체에 대한 기대 보상을 계산 (샘플링 없음)
- `--transfer`: Qwen 데이터로 학습한 정책을 다른 LLM 데이터에서 평가
- DQN, REINFORCE 가중치는 `runs/rl/<이름>/models/*.npz` (c = 0.05)
- `--quick`: 짧게 돌려보기

### 5-2. 초반 학습 곡선 (2만 에피소드, 1천 간격 기록)

```bash
for f in qwen claude-haiku-5-5 claude-sonnet-5-5; do
  python rl/experiment.py --instances runs/full/instances_$f.json --out runs/rl/early_$f --mode c \
      --episodes 20000 --eval-every 1000 --workers 4
done
```

0 에피소드(학습 전) 성능부터 기록한다. `tables.md`의 수렴 속도 표가 DP - 0.01에 처음 들어온 에피소드를 보여준다.

### 5-3. 잘못 답하는 사용자 (사용자 오류율 ε)

결함이 있는 종류를 물었을 때 사용자가 확률 ε로 "문제없다"고 잘못 답하고 결함은 남는다(에이전트는 실수인지 모름).
평가는 답의 갈래를 모두 따라가 확률로 평균하므로 여전히 정확하고, DP와 Oracle은 ε를 알고 다시 계산한다.

```bash
for f in qwen claude-haiku-5-5 claude-sonnet-5-5; do for e in 0 0.1 0.2 0.3 0.5; do
  python rl/experiment.py --instances runs/full/instances_$f.json --out runs/rl/noise_${f}_$e --mode c \
      --c-values 0.05 --user-noise $e --episodes 20000 --eval-every 2000 --workers 11
done; done
python rl/plots_noise.py --glob 'runs/rl/noise_*/results.jsonl' --out runs/rl/noise_figures
```

### 5-4. 점수 척도를 맞춘 transfer (백분위 정규화)

LLM마다 의심 점수의 척도가 달라서 Qwen에서 배운 정책이 Claude에서 손해를 본다.
`--score-norm rank`는 각 LLM의 점수를 그 LLM 학습 문제 점수 안에서의 백분위(0~100)로 바꾼다.
결함 정답은 쓰지 않으므로 새 LLM의 점수만 모으면 적용할 수 있다. 백분위는 순위로만 정해지므로 점수의 구분력(AUC)은 바뀌지 않는다.

```bash
python rl/experiment.py --instances runs/full/instances_qwen.json --out runs/rl/transfer_rank --mode c \
    --score-norm rank --workers 11 \
    --transfer haiku=runs/full/instances_claude-haiku-5-5.json \
    --transfer sonnet=runs/full/instances_claude-sonnet-5-5.json
python rl/transfer_report.py --raw runs/rl/qwen/results.jsonl --rank runs/rl/transfer_rank/results.jsonl \
    --instances qwen=runs/full/instances_qwen.json \
    --instances haiku=runs/full/instances_claude-haiku-5-5.json \
    --instances sonnet=runs/full/instances_claude-sonnet-5-5.json \
    --out runs/rl/transfer_figures
```

원 점수 결과(`runs/rl/qwen`)와 seed끼리 짝지어 비교한다. `tables_transfer.md`에 모델별 점수 분포와 AUC,
c별 성능과 regret(기준: 옮겨 간 LLM 데이터로 다시 푼 DP)이 있고, `fig_transfer.png`가 c = 0.05 결과를 보여준다.

### 5-5. 하이퍼파라미터 비교를 다른 LLM에서도 (Sonnet)

5-1의 Qwen 실행은 하이퍼파라미터 비교를 함께 돌린다. 같은 비교를 Sonnet에서 한 번 더 해서 설정에 따른 차이가 LLM이 바뀌어도 비슷한지 본다.
`--mode hparam`은 c = 0.05에서 알고리즘마다 5가지 설정(기본 포함)을 seed 5개로 돌린다. 기본 설정의 결과는 본 실험과 같은 seed라 값이 일치한다.

```bash
python rl/experiment.py --instances runs/full/instances_claude-sonnet-5-5.json --out runs/rl/sonnet_hparam \
    --mode hparam --workers 11
python rl/plots.py --results runs/rl/sonnet/results.jsonl --results runs/rl/sonnet_hparam/results.jsonl \
    --out runs/rl/sonnet_hparam/figures
```

DP 기준선은 본 실험 결과(`runs/rl/sonnet`)에 있으므로 두 결과 파일을 함께 넘긴다. `fig_hparam.png`와 `table_hparam.csv`가 나온다.

### 6. 그림, 표

```bash
python rl/plots.py --results runs/rl/qwen/results.jsonl --out runs/rl/qwen/figures \
    --tests qwen=runs/full/tests_qwen.jsonl --tests haiku=runs/full/tests_claude-haiku-5-5.jsonl \
    --tests sonnet=runs/full/tests_claude-sonnet-5-5.jsonl
```

학습 곡선, c별 regret과 질문 수, 하이퍼파라미터 비교, 첫 행동 히트맵, 측정 통과율 그림과 `tables.md`(평균 ± 95% CI, 수렴 속도 표 포함)가 생성된다.

## 결과 폴더

| 폴더 | 내용 |
|---|---|
| `runs/full/` | 측정 원자료: 생성(`gen_*`), 의심 점수(`det_*`), 채점(`tests_*`), 요약(`summary_*`), RL 사례 파일(`instances_*`) |
| `runs/figures_measure/` | 모델별 명세 종류별 통과율 그림 |
| `runs/rl/qwen/`, `haiku/`, `sonnet/` | 본 실험 (c 5개 x seed 5개, 20만 에피소드). Qwen은 하이퍼파라미터 비교와 transfer 포함 |
| `runs/rl/early_<모델>/` | 초반 학습 곡선 (2만 에피소드, 1천 간격 기록) |
| `runs/rl/noise_<모델>_<ε>/`, `runs/rl/noise_figures/` | 사용자 오류율 ε 실험과 그림 |
| `runs/rl/transfer_rank/`, `runs/rl/transfer_figures/` | 점수를 백분위로 바꾼 transfer 실험과 비교 표, 그림 |
| `runs/rl/sonnet_hparam/` | Sonnet에서의 하이퍼파라미터 비교 (c = 0.05, 20개 설정 x seed 5개)와 그림 |
| `runs/rl/*/models/` | 학습된 DQN, REINFORCE 가중치 (c = 0.05, seed별 `.npz`) |

각 결과 폴더의 `figures/tables.md`에 평균 ± 95% 신뢰구간 표가 있다.

올리지 않은 것: LLM의 원응답(`runs/full/gen_*`, `det_*`). 용량이 커서 뺐고, 채점 결과(`tests_*`)와 사례 파일(`instances_*`)이 있어 RL 실험과 그림은 다시 만들 수 있다.

## 소요 시간

GPU 없이 CPU만 썼다. 20만 에피소드 1회 학습에 Q-learning 17초, Expected SARSA 22초, REINFORCE 43초, DQN 855초가 걸렸다 (Qwen 실행 평균).

## 한계

- 실제 사용자와 대화하지 않은 시뮬레이션이다. 질문하면 그 결함이 빠진 명세로 바뀐다고 가정했고, 사용자 오류율 실험으로 일부만 보완했다.
- 명세마다 코드를 3번만 생성했고, 결함이 여럿인 명세(2cp 34개, 3acp 13개)가 적다. 평가 문제는 49개다.
- 표 기반 방법과 DP는 의심 점수를 3구간으로만 나눈다. Qwen은 학습 사례의 69%가 한 칸에 몰려 있다.
- 가장 좋은 규칙을 평가 결과를 보고 골랐고 다중 비교 보정을 하지 않았다. seed는 5개다.
- REINFORCE가 c = 0.2에서 Never ask로 굳는 원인은 실험으로 확인하지 못했다.
- Claude는 구독 호출이라 temperature를 지정할 수 없어 Qwen과 생성 조건이 다르다.

## AI 도구 사용

코드 구현, 실험 스크립트, 그림, 결과 정리에 Claude와 GPT를 사용했다. 측정과 실험 실행, 결과 확인은 직접 했고, 코드는 단위 테스트와 검토로 확인했다.

## Claude 구독 호출 (`--backend claude-sub`)

API 키 대신 `claude -p`(Claude Code)로 호출한다.

- `ANTHROPIC_API_KEY`가 설정되어 있으면 구독이 아니라 API 요금이 나가므로 호출 시 환경에서 제거한다.
- 임시 폴더에서 `--safe-mode`, `--tools ""`, `--system-prompt`, `--max-turns 1`로 실행 (개인 설정, 도구 사용 없음).
- temperature, max_tokens를 지정할 수 없어 Qwen과 샘플링 조건이 다르다.
- 사용량 한도에 걸리면 중단되고, 같은 명령으로 이어서 실행하면 된다.

## 채점

- HumanEval `check()`로 판정 (모든 테스트 통과 시 pass).
- 변형 명세에서 함수 이름이 `candidate`이면 원래 이름으로 바꿔서 채점 (HumanEvalComm 공식 평가와 동일).
- 변형이 함수 이름 자체를 바꾼 경우(예: HumanEval/21 `rescale_to_unit` -> `rescale`, 11개 명세) 원래 이름이 정의되지 않았으면 `원래이름 = 명세이름` 별칭을 붙인다.
- 명세의 import와 보조 함수를 풀이 앞에 붙인다 (공식 평가에는 없는 처리).
- Docker 컨테이너: 네트워크 차단, 읽기 전용, 메모리 제한.

## 데이터

- HumanEvalComm: Wu & Fard, "HumanEvalComm: Benchmarking the Communication Competence of Code Generation for LLMs and LLM Agent" (https://huggingface.co/datasets/jie-jw-wu/HumanEvalComm)
- HumanEval: Chen et al., "Evaluating Large Language Models Trained on Code" (https://huggingface.co/datasets/openai/openai_humaneval)
