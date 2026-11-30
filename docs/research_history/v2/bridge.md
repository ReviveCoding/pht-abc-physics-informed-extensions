# PHT 예측기와 수동 관측 UQ의 실제 연결

## 목적과 구현 경계

이 연결 실험은 저장된 PHT neural clock의 예측값을 실제 UQ calibration과 관측 선택에 사용한다. 수학식만 연결하거나 별도 임의 예측값을 대신 넣지 않는다. `pht_abc_pinn_v2/bridge.py`는 `pht/models/clock_{seed}_nonlinear_clock_11.npz`를 불러온다. `NeuralClock.net`에 저장된 MLP를 넣고, 실제 관측을 `physical_predict`에 주어 constrained LS 기반 RUL을 계산한다. 추가 NN 학습은 없다. Checkpoint 경로, SHA256, architecture와 초기화 seed를 기록한다. 필요한 checkpoint가 없으면 재학습하거나 oracle clock으로 대체하지 않고 오류를 낸다.

원래 PHT/LSTM 또는 실제 데이터셋의 재현은 아니다. 앞의 PHT v2 합성 nonlinear-clock predictor와 censored-score UQ를 실제 코드 경로에서 연결하는 실험이다. 기존 6개 모듈의 소스는 수정하지 않는다.

## 고정 scale과 관측 가능한 작업 정의

각 데이터 seed에서 기존 학습·검증과 다른 ID 객체 120개를 생성한다. 이 fit 분할의 RUL label과 고정 예측기의 RMSE로 scalar scale s를 정하고 0.1의 양의 하한을 둔다. 이후 calibration 및 test의 label로 scale을 다시 맞추지 않는다. Matched shift에서도 ID에서 정한 scale을 유지한다.

Calibration 개체 i의 완전 관측 점수와 현재 관측 상한은 다음과 같다.

\[
S_i=\max\{(\hat R_i-T_i)/s,0\},\qquad
U_i=\max\{(\hat R_i-Y_i)/s,0\},\quad
Y_i=\min(C_i,T_i).
\]

T_i는 forecast origin 이후의 실제 RUL이다. 요청 초기 follow-up은 관측 예측값만 사용하여 `max(0, prediction - scale * Uniform(0.6,1.2))`로 정한다. 숨은 lifetime과의 minimum 및 event 여부는 `PassiveTaskOracle`만 생성한다. 초기 관측은 제공된 baseline으로 취급하고, 그 뒤 추가한 개별 관측 시간의 합과 setup만 예산에 넣는다.

새 test 객체의 요구 horizon은 test 정답을 보기 전에 다음처럼 고정한다.

\[
h_{req}=\max(0,\hat R_{test}-0.8s),\qquad
q^*=(\hat R_{test}-h_{req})/s.
\]

최종 하한은 `L=max(0,prediction-scale*q_upper)`다. 양의 h_req에서는 q_upper≤q*가 horizon 달성과 같다. h_req=0이면 clipping된 L이 항상 요구를 만족하므로 새로운 관측을 하지 않는다. 이 경우의 quantile-target success와 물리 horizon attainment는 별도로 기록한다.

Score의 예측값, scale, model hash, score version, forecast origin 및 cohort ID를 `FrozenScore`에 고정한다. Origin=0은 각 개체의 현재 예측 시작점 이후 follow-up 시간이라는 뜻이다. 각 개체의 예정 future load는 전체 관측 과정에서 그대로 유지하며, calibration/test의 future-load vector hash를 plan ID로 저장한다. 관측 선택은 작업 조건을 바꾸는 intervention이 아니다.

## 조건, 표본 단위와 예산

| 조건 | Calibration | Test | Exchangeability에 따른 marginal coverage |
| --- | --- | --- | --- |
| matched_id | ID | ID | 선언한 합성 모형에서 적용 가능 |
| matched_future_load_shift | 미래 하중만 shift | 미래 하중만 shift | 같은 고정 모델·scale 조건에서 적용 가능 |
| mismatched_future_load_shift | ID | 미래 하중만 shift | 적용하지 않음, 기술 통계만 보고 |

모델과 scale을 고정하면 잘못 외삽하는 predictor도 calibration과 test가 같은 분포인 경우 score rank의 exchangeability를 만족할 수 있다. 반면 calibration이 ID이고 test만 shift이면 monotone upper-score를 유지하더라도 complete-score conformal 보장 자체가 사라진다. 이 두 문제를 구분한다. 일반적인 censored survival conformal 맥락은 [Candès 외](https://arxiv.org/abs/2103.09763), 예산하 de-censoring 문제는 [Budgeted de-censoring 연구](https://arxiv.org/abs/2510.12144)를 참고한다. 여기의 고정 예측기와 passive upper-score 구성의 직접 논리는 아래 경로별 지배관계다.

독립 모델 데이터 seed는 101, 202, 303이며, 조건별 각 seed에서 50 cohort를 생성한다. Cohort는 calibration 39개체와 test 1개체다. 조건별 150 cohort, 전체 450 cohort이고, 같은 cohort를 두 정책과 세 예산에서 재사용해 2,700개의 policy-budget 행을 얻는다. 2,700개를 독립 coverage trial로 세지 않는다. Cohort는 저장된 model/scale에 조건부로 독립이고, model 추정의 무작위성은 세 데이터 seed의 반복으로 남는다.

정책은 random과 rank_cost만 사용한다. 실제 PHT RUL 오차에 기존 synthetic Beta 분포를 적용하지 않는다. Rank-cost는 관측된 U를 목표까지 낮추는 데 필요한 follow-up을 기준으로 선택한다. 모든 정책의 예산은 0, 3s, 9s이고 query마다 setup 0.02s를 포함한다. 예정 duration와 setup의 합이 잔여 실제 예산을 넘지 않아야 한다. 실제 failure가 먼저 관측되면 그때까지의 follow-up과 setup만 지불한다. 각 정책은 첫 target 달성에서 중단한다.

Random 정책은 같은 cohort에서 예산별로 공통 난수 stream을 사용하지만, 예산에 따라 affordable set이 달라져 선택 index가 같지 않을 수 있다. 이는 paired 평가를 위한 설계이며 새로운 독립 cohort가 아니다.

## 안전성의 논리와 실제 검사

수동 관측에서 Y_i≤T_i이므로 점수의 단조성에 의해 U_i≥S_i다. 같은 rank의 order statistic도 q_upper≥q_full이다. 따라서 추가 관측 정책이 무엇이든

\[
L_{upper}=\max(0,\hat R_{test}-s q_{upper})
\le \max(0,\hat R_{test}-s q_{full})=L_{full}.
\]

Matched calibration/test에서는 39개 calibration, α=0.1의 rank=36 complete-score 하한이 marginal coverage 최소 0.9를 갖는다. 더 보수적인 L_upper도 이 성질을 이어받는다. 정책이 test의 관측 prediction을 써서 목표를 정하더라도 위 경로별 포함관계는 유지된다. Test의 실제 lifetime은 정책 입력에 넣지 않는다.

실험은 최종 상태만 확인하지 않는다. Evaluator가 query trace를 숨은 lifetime으로 독립 replay하여 초기 상태와 모든 관측 뒤에 U≥S, q_upper≥q_full, 누적 실제 비용, 예정 관측의 budget admissibility, 첫 target 이후 중단을 검사한다. Replay는 선택을 끝낸 뒤 실행되며 정책의 판단에는 사용되지 않는다. Complete-information coverage 사건이 passive 하한에서 사라지는지도 검사한다. 이 수치 검사는 선언된 부동소수점 tolerance를 사용하며 formal interval arithmetic 인증은 아니다.

Test lifetime을 바꿔도 관측 index/duration, 목표, final q, 비용이 그대로라는 contract test가 있다. Beta planning 함수들을 호출하면 오류가 나도록 patch한 상태에서도 두 정책이 실행되는지 확인한다. Future-load plan을 바꾸는 observe 호출은 거절되는지 검사한다.

## 출력과 해석

`summary.json`은 condition/policy/budget별 coverage, horizon attainment, 실제 비용, first-hit 비용, stop reasons, seed별 결과와 paired 차이를 담는다. 서로 다른 frozen-model 그룹을 단순 합친 Wilson 구간은 기술용으로만 표시하며, 조건부 확률이 서로 다를 수 있으므로 이를 모델 모집단에 대한 정확한 binomial 구간으로 해석하지 않는다. 독립 model seed가 세 개뿐인 한계를 유지한다.

`cohort_trials.csv`는 같은 cohort에 대한 정책·예산별 행, `query_traces.csv`는 실제 관측 행동, `full_information_reference.csv`는 complete-score 참조, `cohort_index.csv`는 model hash와 plan ID 연결이다. Seed별 `cohort_points` NPZ는 calibration/test 관측, 실제 PHT 예측, scale, 요청 초기 follow-up과 평가 전용 true RUL을 저장한다. 숨은 정답 배열은 이름에 `evaluation_only`를 붙이고 선택 코드와 분리한다. Scale-fit 관측 및 예측도 별도 NPZ로 남긴다.

이 연결은 실제 학습된 예측기의 소비와 보수적 calibration의 경로를 검증한다. 미래 하중이 다른 작업으로 실제 변경되는 경우, 기존 score·plan이 그대로 유효하다고 주장하지 않는다. Follow-up의 합과 wall-clock 대기시간, selector CPU 시간도 구분한다. 기준 q*=0.8이 해당 predictor에서 완전 정보로도 달성하기 어려우면 실패를 그대로 보고하고, 결과를 본 뒤 target이나 scale을 조정하지 않는다.

## 재현 순서

먼저 PHT v2 실험으로 checkpoint를 생성한 뒤 실행한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v2.bridge --output results/v2/bridge --seeds 101 202 303
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest tests_v2.test_bridge_v2 -v
```

공개 함수는 `run_experiment(out: Path, seeds: list[int])`다. 개발용 작은 smoke에는 `--cohorts-per-seed 2 --seeds 101`을 사용할 수 있다. 이 작은 실행은 전체 450-cohort 결과를 대신하지 않는다. 아래 최종 순차 실행은 기본값 50을 사용했다.

## 최종 순차 실행 결과

다음 수치는 `results/v2/bridge/summary.json`, `cohort_trials.csv`, `full_information_reference.csv`의 최종 450-cohort 실행에서 가져왔다. 앞서 시행한 6-cohort smoke 결과를 분석 수치에 섞지 않았다. 총 450개의 고유 cohort에서 정책·예산 조합 2,700행, 시뮬레이션 추가 관측 query 12,500회, 초기 상태를 포함한 경로 상태 15,200개를 기록했다. Bridge 실행 시간은 10.712949초였다. 학습된 PHT checkpoint를 소비하는 시간이며, PHT 학습 시간이 포함된 값은 아니다.

### 소비한 모델과 scale

각 모델의 scale은 별도의 ID fit 120개로 고정했다. 아래 scale 차이는 이후의 절대 예산과 요구 horizon의 차이에도 직접 영향을 준다.

| 모델 data seed | Scale-fit seed | 고정 scale s | 실제 예산 3s | 실제 예산 9s |
| --- | ---: | ---: | ---: | ---: |
| 101 | 8010001 | 2.635247 | 7.905741 | 23.717223 |
| 202 | 9020001 | 6.401406 | 19.204217 | 57.612650 |
| 303 | 10030001 | 2.938495 | 8.815485 | 26.446455 |

모델 202의 ID prediction error가 커 scale도 크게 추정됐다. 따라서 같은 9s라는 표기도 절대 시간 예산은 더 크고, `prediction−0.8s`로 정한 요구 horizon은 더 낮아진다. 모델 202에서 목표 달성률이 높다고 해서 그 예측기가 더 정확하거나 acquisition 알고리즘이 더 우수하다는 뜻은 아니다. 정책 비교는 같은 모델·cohort·scale에서 paired로 수행한다.

사용한 checkpoint의 SHA256은 다음과 같다.

| 모델 data seed | Checkpoint SHA256 |
| --- | --- |
| 101 | `86a28820cd010ccd6cbce3ad68445c2498542d69460e2a367b6248d492333c26` |
| 202 | `634eff7625ccd39ea1e6dc8854e84916a742eef4f711e5ef3240c511810eb0b0` |
| 303 | `98d449781d5855dea0935f10c4148a384760cf67b09dfae1e82ef3b4c2b0ea77` |

### Coverage, horizon 달성, 실제 비용

아래 각 행의 분모는 고유 cohort 150개다. 예산 0에서는 두 정책이 같으므로 한 행으로 표시했다. 평균 실제 비용은 cohort별 비용을 그 모델의 scale로 나눈 뒤 평균한 값이다. 실패하거나 시작 전에 불가능하다고 판단한 cohort의 비용도 포함한다.

| 조건 | 예산/s | 정책 | Coverage | Horizon 달성 | 평균 실제 비용/s | 평균 query 수 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Matched ID | 0 | 두 정책 공통 | 140/150 | 0/150 | 0.000000 | 0.000000 |
| Matched ID | 3 | random | 140/150 | 1/150 | 0.018472 | 0.106667 |
| Matched ID | 3 | rank_cost | 140/150 | 1/150 | 0.016429 | 0.106667 |
| Matched ID | 9 | random | 139/150 | 65/150 | 2.465298 | 11.286667 |
| Matched ID | 9 | rank_cost | 139/150 | 65/150 | 2.292610 | 11.206667 |
| Matched future-load shift | 0 | 두 정책 공통 | 149/150 | 19/150 | 0.000000 | 0.000000 |
| Matched future-load shift | 3 | random | 149/150 | 42/150 | 0.409993 | 2.406667 |
| Matched future-load shift | 3 | rank_cost | 149/150 | 47/150 | 0.374953 | 2.706667 |
| Matched future-load shift | 9 | random | 149/150 | 150/150 | 3.890872 | 18.580000 |
| Matched future-load shift | 9 | rank_cost | 149/150 | 150/150 | 3.486228 | 18.573333 |
| Mismatched future-load shift | 0 | 두 정책 공통 | 150/150 | 15/150 | 0.000000 | 0.000000 |
| Mismatched future-load shift | 3 | random | 150/150 | 15/150 | 0.000000 | 0.000000 |
| Mismatched future-load shift | 3 | rank_cost | 150/150 | 15/150 | 0.000000 | 0.000000 |
| Mismatched future-load shift | 9 | random | 150/150 | 64/150 | 1.941384 | 9.086667 |
| Mismatched future-load shift | 9 | rank_cost | 150/150 | 64/150 | 1.864543 | 9.273333 |

Matched ID의 예산 9s coverage는 92.6667%, matched shift는 99.3333%다. Mismatched 조건의 100%는 선언한 150개 trial의 관측 비율이며, distribution-shift coverage 보장을 회복했다는 뜻이 아니다. 추가 관측으로 quantile이 낮아져 RUL 하한이 높아지면서 ID coverage가 140에서 139로 한 건 줄었다. 그것은 U≥S가 깨진 것과 다르다. 모든 passive 하한은 같은 cohort의 complete-information 하한보다 보수적으로 유지됐다.

요구 horizon 0인 cohort가 matched shift에 19개, mismatch에 15개 있었다. 이 34개는 실제 추가 관측으로 달성한 성공이 아니라 처음부터 `L≥0`를 만족하는 작업이다. 이를 제외하면 예산 9s에서 양의 요구 horizon 달성은 matched shift 131/131, mismatch 49/135이고, ID는 65/150이다. 예산 3s matched shift의 42 대 47건도 실제 quantile-target 달성 23 대 28건과 무관측 19건으로 나뉜다. 소스는 이 둘을 `horizon_attainment`와 `quantile_target_success`로 따로 저장한다.

### 완전 정보 참조와 조건의 차이

| 조건 | Complete-score coverage | 완전 정보로 horizon 달성 가능 | 평균 complete quantile |
| --- | ---: | ---: | ---: |
| Matched ID | 136/150, 90.6667% | 65/150 | 0.957210 |
| Matched future-load shift | 137/150, 91.3333% | 150/150 | 0.174595 |
| Mismatched future-load shift | 147/150, 98.0000% | 64/150 | 0.994814 |

두 matched 조건의 complete-score coverage는 nominal 0.9와 양립하는 유한 표본 결과다. Passive coverage가 더 높은 이유는 target에 도달하면 관측을 중단하여 complete quantile까지 줄이지 않기 때문이다. 예를 들어 matched shift의 평균 complete quantile은 0.174595인데 예산 9s에서 최종 평균 upper quantile은 0.834678이다. 무관측 zero-horizon 사례도 이 평균에 포함된다. 99.3333% coverage를 얻었다고 해서 90%를 목표로 한 confidence bound가 효율적으로 보정됐다고 결론 내리면 안 된다.

이번 PHT future-load shift에서는 positive-part overprediction score가 nominal ID보다 작았다. Matched shift의 complete quantile이 0.174595인 반면, ID calibration을 쓰는 mismatched 조건은 0.994814다. 따라서 mismatched calibration은 이 실험에서 위험할 정도로 좁은 하한보다 과도하게 낮은 하한을 만들었다. 예산 9s rank_cost의 평균 하한은 matched shift 3.039745, mismatch 2.568560이었다. 높은 mismatched coverage와 낮은 목표 달성률이 함께 나온 이유를 설명한다. 단, 조건 간 test cohort는 서로 다른 seed로 생성했으므로 이 두 평균 차이는 동일 test 객체를 고정한 counterfactual 비교가 아니다.

교환가능성이 깨지면 언제나 undercoverage가 발생한다는 주장은 하지 않는다. 이 실험은 mismatch에서 보수성 증가와 목표 효율 손실을 관측했다. 반대 방향의 predictor bias나 다른 shift에서도 안전하다는 결론은 내릴 수 없다. 반대로 matched shift는 calibration과 test가 같은 score 분포를 갖게 하는 것만으로, 모델을 다시 학습하지 않고도 rank 보장을 적용할 수 있는 경로를 실제 checkpoint 위에서 확인했다.

예산 9s에서는 두 정책 모두 완전 정보로 가능한 horizon 목표의 개수에 도달했다. ID의 나머지 85개, mismatch의 나머지 86개는 추가 관측을 더 한다고 정해진 목표를 충족시킬 수 있는 문제가 아니다. 이미 알려졌거나 관측 과정에서 드러난 완전 score가 목표를 넘기 때문에 중단했다. 이를 query cap이나 학습 실패와 혼동하지 않는다.

### First-hit 비용과 paired 정책 비교

다음은 예산 9s에서 실제 quantile target을 달성한 cohort만의 평균 first-hit 비용이다. Zero-horizon 34개는 이 표에서 제외된다. 두 정책은 해당 조건의 같은 성공 가능 cohort 집합에 도달했으므로 동일 cohort를 비교한 값이다.

| 조건 | 양의 target 성공 cohort | random first-hit 비용/s | rank_cost first-hit 비용/s |
| --- | ---: | ---: | ---: |
| Matched ID | 65 | 5.220469 | 4.994929 |
| Matched future-load shift | 131 | 4.455197 | 3.991864 |
| Mismatched future-load shift | 49 | 5.126890 | 4.960637 |

전체 cohort의 평균 실제 비용도 rank_cost가 random보다 작았다. 예산 9s의 정규화 비용 절감은 ID 약 7.0%, matched shift 약 10.4%, mismatch 약 4.0%다. 절대 RUL 시간 단위 평균으로는 각각 12.582043→11.799363, 12.759240→11.303543, 8.835435→8.469221이다. 정규화 평균과 절대 평균은 scale과 비용의 상관 때문에 같은 비율로 변하지 않는다.

작은 예산에서 비용이 거의 0이라고 정책의 효율이 좋다고 판단하면 안 된다. ID 3s에서 149/150이 목표에 도달하지 않았고, mismatch 3s에서는 양의 목표를 달성한 cohort가 없었다. 후자는 비용 하한 또는 irreversible failure 검사로 추가 query를 시작하지 않았기 때문에 비용이 0이다. 이를 확인하기 위해 실패를 예산 한도에서 censor한 restricted cost도 기록했다. ID 3s의 restricted cost는 random 2.998472, rank_cost 2.996429이고, mismatch 3s는 양쪽 모두 2.7이다. Mismatch의 0.3 차이는 horizon 0인 15/150 cohort를 무비용으로 종료한 데서 온다. Restricted cost는 실패한 작업이 실제로 그 비용을 소비했다는 뜻이 아니다.

독립 모델 seed별 차이를 보면 평균 이득이 항상 모든 seed의 이득을 뜻하지 않는다.

| 조건, 예산 9s | Seed 101의 비용/s 차이 | Seed 202의 비용/s 차이 | Seed 303의 비용/s 차이 | 평균 차이 |
| --- | ---: | ---: | ---: | ---: |
| Matched ID | −0.322506 | −0.266685 | +0.071126 | −0.172688 |
| Matched future-load shift | −0.429217 | −0.268592 | −0.516125 | −0.404645 |
| Mismatched future-load shift | −0.060236 | −0.126920 | −0.043369 | −0.076842 |

차이는 rank_cost−random이다. ID seed 303에서는 rank_cost가 실제 비용을 더 썼다. 예산 3s matched shift의 목표 달성 차이는 seed별 0/50, +3/50, +2/50으로 전체 +5/150이었다. 세 모델 seed의 탐색적 반복을 보편적인 효율 우월성의 통계적 증명으로 확대하지 않는다. 같은 cohort의 정책·예산별 행을 별도 독립 실험으로 세지 않은 paired 차이가 근거다.

### 경로 전체의 보존 검사

| 최종 검사 | 위반 수 |
| --- | ---: |
| 모든 초기·중간 상태의 U≥S | 0 |
| 모든 상태의 q_upper≥q_full | 0 |
| 실제 누적 비용의 예산 초과 | 0 |
| 예정 duration+setup의 잔여 예산 초과 | 0 |
| 첫 target 도달 후 불필요한 추가 query | 0 |
| 독립 replay와 기록된 상태·비용의 불일치 | 0 |
| Complete-information coverage 사건의 passive 경로 상실 | 0 |
| 양의 요구 horizon과 quantile 목표의 불일치 | 0 |

15,200개의 상태는 2,700개 초기 상태와 12,500개 관측 후 상태다. 이 검사는 해당 실행 경로의 일관성 근거이며, 샘플 검사만으로 수학적 정리를 새로 증명한 것은 아니다. Coverage의 논리는 고정된 score·future plan과 단조성, matched calibration/test의 rank 교환가능성에 근거한다.

## 연결 실험의 결론

실제 학습된 PHT checkpoint의 예측, 독립 scale, censored calibration, 관측 선택, RUL 하한과 horizon 결정을 같은 경로에서 실행했다. Rank-cost는 이 실험에서 대체로 random보다 적은 비용으로 같은 달성 가능한 목표 집합에 도달했고, matched shift의 작은 예산에서는 추가 5개 목표를 달성했다. 별도의 Beta 오차 모형을 실제 predictor에 억지로 적용하지 않고도 이 비교를 수행했다.

반면 PHT predictor의 scale은 seed 간 크게 달랐고, 34개 요구 horizon이 0이 됐으며, ID의 절반 이상은 선택한 목표를 완전 정보로도 달성하지 못했다. Mismatch에서는 coverage 저하 대신 과보수성과 목표 효율 손실이 나타났다. 다음 확장은 acquisition을 더 복잡하게 만드는 것만으로 해결될 문제가 아니다. 예측기의 scale 안정성과 실제로 의미 있는 양의 horizon 목표, calibration population의 적용 조건을 함께 고정해 검증해야 한다. 현재 결과는 관측 선택의 안전한 포함관계와 제한된 비용 개선을 보여 주며, 원 PHT의 실자료 예측력이나 모든 distribution shift의 보장을 입증하지 않는다.
