# PHT v3 구현과 실험 범위

## 이번에 보존한 부분

원 PHT의 센서에서 건강 timestep을 학습하고 RUL 예측에 사용하는 구조를 해석의 기준으로 유지한다. 기존 v1/v2 소스, 학습 checkpoint 및 결과는 수정하지 않는다. 이번 추가 구현은 합성 누적 노출 모형의 기전 검증이다. 원 논문의 세 LSTM, 배터리 또는 C-MAPSS 자료를 재현하지 않는다. 원 PHT와 누적 부하 노출을 동일한 알고리즘으로 취급하지 않는다.

원 방법 출처: [Learning of physical health timestep using the LSTM network for remaining useful life estimation](https://doi.org/10.1016/j.ress.2022.108717).

## 1. 같은 목표분포를 사용하는 posterior 비교

합성 관측식은 `y_j = d0 + k τ_j + ε_j`이다. 현재의 센서 이력은 조건부 우도에 한 번 사용한다. 공통 nuisance prior는 현재 관측과 독립적인 320개 학습 유닛에서 nominal clock으로 추정한다. 모든 clock 가설에 같은 정규화된 절단 Gaussian prior를 사용한다. 참 생성분포의 좁은 범위를 prior로 넣지 않는다.

모형별 목표는 `L(history, alive | d0, k, m) p_train(d0, k)`이고, evidence는 이를 선언된 지지집합에 적분한 값이다. Gaussian prior의 절단 정규화 상수, 관측 우도의 정규화 상수, 제곱완성 상수 및 quadrature 가중치를 모두 포함한다. Gaussian 조건부 d0 적분은 해석적으로 처리하고 k 적분은 v2의 event-aligned quadrature를 재사용한다.

고정된 세 clock 가설은 nominal, sensor-fitted parametric, sensor-fitted neural이다. neural initialization 11과 29마다 별도 세 모형 library를 구성한다. v2 neural checkpoint는 재학습하지 않고 SHA-256와 원 학습정보를 기록한다. parametric clock은 같은 학습 관측으로 다시 적합한다.

비교 방법은 nominal/parametric/neural 각각의 constrained LS 및 posterior, 고정 동등 가중치 mixture, evidence 가중치 mixture의 여덟 방법이다. evidence mixture는 `weight_m ∝ prior_weight_m × evidence_m`를 사용한다. 단위별 최소 SSE를 뺀 우도만으로 Bayes factor를 계산하지 않는다. likelihood에 현재 이력으로 만든 posterior를 다시 prior처럼 곱하지 않는다.

모형 평균은 유한한 적합 clock library에 대해서만 이루어진다. 모든 신경망 함수, 학습표본, prior 추정오차를 주변화한 결과가 아니다. 과거 적합도가 비슷한 모형의 미래 외삽이 다르면 evidence 가중치도 틀릴 수 있다. 실제 결과에서 고정 mixture나 단일 parametric 방법보다 나빠지는 조건을 숨기지 않는다.

## 2. 실행 전에 고정한 비교 단위

| 항목 | 값 |
| --- | --- |
| 독립 데이터 seed | 101, 202, 303 |
| clock 생성 법칙 | known_correct, nonlinear_clock |
| 조건 | ID, noisy, heldout_load, heldout_noisy, future_load_shift |
| 학습 유닛 | seed·law마다 320 |
| posterior 평가 유닛 | seed·law·condition마다 기존 v2 관측의 첫 80개 |
| 고유 posterior 평가 유닛 | 2,400 |
| neural 초기값 | 11, 29, 같은 데이터 내부 반복 |
| failure horizon | 5, 10, 20 |
| k 지지집합 | [0.01, 0.09] |
| d0 지지집합 | [0, 0.3] |
| capped lifetime 상한 | 100 |
| quadrature nominal order | 실행 128, 정확도 확인 256 |

현재 합성 지지집합은 양수 k 하한을 선언하므로 평균 RUL이 유한하다. 이를 현실의 k≈0 밀도에 일반화하지 않는다. failure probability, 평균 RUL, capped lifetime의 조건부 평균을 저장하며 capped RMSE의 정답도 `min(RUL, 100)`으로 맞춘다.

모든 평가 유닛과 clock에서 두 quadrature order의 평균, failure probability, log evidence 차이를 검증한다. accuracy reference 시간은 online inference 시간에 섞지 않고 별도 기록한다. mixture의 online 비용에는 세 component 계산과 가중 결합을 모두 포함한다. 과거 clock 학습 비용은 checkpoint 재사용으로 온라인 비용에 포함되지 않음을 명시한다. nominal·parametric 결과가 두 initialization 행에 반복되어도 집계는 먼저 데이터 seed 내부 평균을 내며 이를 독립 반복으로 세지 않는다.

## 3. Sensor-only 배포 표현을 맞춘 readout

별도 합성 실험에서 clean cumulative exposure의 마지막 값을 teacher health proxy로 사용한다. 이는 학습 때만 허용한 생성기 기반 reference label이며 실제 PHT reference LSTM에서 얻은 값이 아니다. encoder 입력에는 현재 예측 시점까지의 센서 8개와 timestamp 8개만 넣는다. 미래 센서, 참 rate, d0, 참 clock 또는 참 RUL은 encoder 입력에 없다. 양수 proxy는 log health를 예측한 뒤 지수변환해 얻는다. 전체 생애 prefix에 대한 단조성은 이 실험의 주장에 포함하지 않는다.

| 분할 | 유닛 수 | 사용 |
| --- | --- | --- |
| A | 320 | sensor-only encoder 학습 |
| A validation | 120 | encoder 선택 |
| B | 320 | RUL head 학습 |
| B validation | 120 | 실제 배포 입력으로 head 선택 |
| C | 159 | 완전히 고정된 pipeline의 one-sided calibration |
| E | 조건별 160 | 최종 평가 |

모든 분할은 유닛 단위로 독립 생성하고 seed를 기록한다. 비교하는 두 RUL head는 동일한 architecture, 초기값, minibatch 순서, 학습 step 600을 사용한다. 차이는 B의 health 입력 하나뿐이다. 첫 방법은 teacher health로 학습하고 배포에서는 sensor-only health를 받는다. 둘째 방법은 학습과 배포 모두 고정 encoder가 만든 sensor-only health를 받는다. 두 방법 모두 B validation에서는 실제 배포 health 입력으로 선택한다. 따라서 첫 방법의 validation까지 부당하게 이상적인 teacher 입력을 주는 비교를 피한다.

RUL head는 past sensor, sensor-derived health proxy와 이미 선언된 future load plan을 사용한다. C는 encoder/head 선택에 사용하지 않는다. signed score `prediction - RUL`의 split conformal quantile로 하한을 구성한다. ID E에만 C와의 exchangeability가 성립한다. 조건 이동 E에서 얻은 경험 coverage에는 같은 보장을 붙이지 않는다. 두 초기값을 사후 선택한 경우의 동시 coverage도 이 실험으로 주장하지 않는다.

## 4. 목표별 국소 식별 가능성

`X=[1,τ]`, `J=k dτ/dγ`에서 nuisance d0,k를 profile한 clock 정보는 `Jᵀ(I-P_X)J / σ²`이다. 전체 모수 `(d0,k,γ)`의 정보행렬도 별도로 계산한다. RUL gradient가 정보행렬의 null direction을 따라 변하는지 확인하고, 변하지 않는 경우에만 `gᵀ I⁺ g`를 국소 분산 진단으로 반환한다. prior curvature를 데이터 정보로 세지 않는다.

구성 사례에는 두 관측점, 일정한 과거 부하와 같은 미래 부하, 일정한 과거 부하와 다른 미래 부하, 변화하는 과거 부하를 포함한다. 일정한 과거 부하에서는 k와 clock scale이 혼동되어 clock 자체를 식별할 수 없지만, 동일 부하로 지속하는 RUL은 식별 가능할 수 있다. 미래 부하를 바꾸면 그 목표의 식별 가능성이 달라진다. 이는 국소 Gaussian 모형의 해석이며 전역 비선형 식별성 정리가 아니다.

## 5. 같은 모수에서 미래 계획 비교

두 constant-load stress scenario를 같은 `(clock,d0,k)`에서 평가한다. 공통 모형집합에서 RUL 차이의 범위를 직접 구하고, 각 RUL 범위를 따로 구해 뺀 보수적 범위와 비교한다. 이 비교의 constant-load 시나리오는 동일 서비스량 제약을 만족하는 정책 최적화로 해석하지 않는다. 선언된 모형집합에 조건부인 범위이며 causal/conformal counterfactual interval도 아니다.

추가 구성 사례에서는 네 구간의 부하 multiset와 구간 길이를 같게 두고 순서만 바꾼다. 같은 전체 작업 조건에서도 누적 노출 곡선이 교차하면 남은 노출 budget에 따라 RUL 순서가 반전될 수 있음을 확인한다. 계획 우열의 보편 주장을 막기 위한 논리 검증이다.

probe는 비침습 관측과 다르다. δ 동안 속도 a_q로 운전하고 이후 속도 a_π로 운전할 때, 살아남으면 원 시점 RUL은 `δ + (B-a_q δ)/a_π`이다. probe 중 고장나면 `B/a_q`이다. 두 분기를 구현해 probe가 관측할 목표 자체를 바꾸는 효과를 보존한다.

## 6. 검증과 산출물

`tests_v3/test_pht_v3.py`는 독립 tensor quadrature로 정규화 evidence를 확인하고, 기존 단일 clock posterior와의 수치 일치, 큰 log offset, prior를 나눠 복제한 component의 불변성, capped mean, 목표별 식별성, 같은 모수 계획 범위, probe 고장 분기, sensor-only 입력 및 conformal 무한 quantile 경계를 검증한다.

`posterior_metrics.csv`, `alignment_metrics.csv`, `paired_plan_metrics.csv`에는 비교별 원 행을 저장한다. `predictions.npz`와 `alignment_predictions.npz`에는 평가 예측, 정답, probability, model weights 및 하한을 저장한다. `quadrature_audit.csv`, 학습 JSON, 모델 NPZ 및 summary JSON으로 재현을 지원한다.

실행 함수: `pht_abc_pinn_v3.pht.run_experiment(output_dir, [101, 202, 303])`. 세 데이터 seed의 평균과 seed 간 표준편차는 탐색적 기술통계이며 정밀한 population 효과 추정으로 해석하지 않는다. 원 v2 관측을 재사용한 posterior 비교는 새로운 독립 데이터셋 수를 늘린 실험이 아니다.
