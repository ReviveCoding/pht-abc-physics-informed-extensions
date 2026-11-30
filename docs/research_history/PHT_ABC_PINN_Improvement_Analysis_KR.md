# PHT·ABC physics-informed 확장: 개선 구현·실험·종합 분석

릴리스 0.2.0. 작성일 2026-11-26, America/New_York 기준.

## 1. 완료 범위와 판단

이전 개선 분석의 여섯 방향을 별도 구현하고, 실제 학습과 비교 실험을 완료했다. 기존 기준 구현과 초기 release를 보존했다. 추가로 학습된 PHT 예측기를 UQ 관측 정책이 소비하는 연결, PHT의 실제 refinement 시간 뒤에 생존 정보를 반영해 결정을 재검사하는 연결을 구현했다. 최종 실험은 소스를 고정한 순차 CPU 실행이며 총 513.369초였다. 기존 테스트 47개와 신규 테스트 66개가 통과했다.

이번 연구의 가장 중요한 개선은 손실 항과 복잡도를 늘렸다는 사실이 아니라, 어느 조건에서 이득이 생기고 어떤 주장이 성립하지 않는지를 분리했다는 점이다. Physics loss만으로 새로운 알고리즘이 입증되는 것은 아니다. 기존 단순 해법과 동일한 연산을 다른 이름으로 부른 경우, 빠른 직접 계산이 더 좋은 경우, 분포 이동으로 calibration이 깨지는 경우를 모두 남겼다.

실험은 합성 모형의 기전 검증이다. 원 PHT의 센서 기반 LSTM과 배터리·C-MAPSS 결과, 원 probability-based bounding box의 실제 BDD 영상 실험을 재현한 결과로 읽으면 안 된다. 원 PHT는 센서에서 건강 timestep을 학습하는 방법이고, 이번 열화 모형의 누적 부하 노출 τ는 그 개념의 제한된 대리변수다. 원 ABC의 비대칭 팽창과 후보 박스 활용이라는 구조는 유지했지만, 현재 비전 NN은 이미지 검출기 전체가 아닌 박스 특징의 작은 MLP다. [R1][R2]

근거: results/v2/all_results.json, run_metadata.json, verification_summary.json, protocol_v2.json.

| 방향 | 이번에 추가한 핵심 | 해석상 우선 확인할 조건 |
| --- | --- | --- |
| PHT | 양수·anchor 공유 clock, profile LS, 같은 readout의 손실 ablation, 동일 관측 2D posterior | 물리식 오지정과 관측 부하 범위, 미래만 바뀌는 경우 |
| ABC-PDE | 동등한 pseudo-label/잔차 대조군, 비선형 연속 PDE의 참해 없는 signed correction 인증 | 정확 유리수 다항식 모형 범위와 direct Newton 대비 비용 |
| ABC-UQ | 실행 불가능성 하한, 첫 목표 도달, 짧은 진단 관측, 실제 setup 포함 예산 | 정책 효율과 coverage 계약을 분리 |
| ABC-vision | 완전한 2×2 대조, geometry fusion, 최종 출력 CP, 실제 learned NMS, fresh risk gate | Geometry 편향, calibration 분포 이동, scene 밀도 |
| 순서 추론 | N−cZ 부호 LP, sibling 제약 bundle, event-aware mass refinement | 작은 exact enumeration보다 빠른지와 true-mass 보존 |
| 계산 선택 | 최소 완료시간 admission, 실제 selector 비용, calibrated NN과 vectorized exact 비교 | No-op의 이미 소비한 비용, latency model과 hardware 시간 구분 |
| 실제 연결 | PHT→UQ, PHT refinement→completion check, order/PHT trace→clock replay | 전체 여섯 모듈을 하나의 학습 시스템으로 최적화한 실험은 아님 |

핵심 수치와 판단은 다음과 같다.

- PHT의 비선형 clock·미래-only 이동에서 nominal LS RMSE는 3.879841, neural clock+LS는 1.183141, 더 작은 parametric clock+LS는 1.024873였다. Clock 오지정을 학습하는 효과와 NN이 단순 모형보다 좋은지는 다른 질문이다.
- PDE의 weighted-clean/physics 최대 예측 차이는 9.4369e-16, scaled-residual/adjoint 차이는 0였다. 기존 diagonal 결과의 효과를 독자적인 physics 또는 adjoint 메커니즘으로 과장할 수 없다.
- UQ의 올바른 planning model·예산6에서 rank-cost는 261/300, diagnostic rollout은 261/300 목표를 달성했다. 진단 행동이 유용할 수 있다는 반례와 이 정책의 실제 우위는 구분한다.
- Vision risk gate는 48개의 비교 중 13개만 개별 승인했다. Geometry 편향, 이동 후 coverage, 정책 묶음의 승인 여부까지 포함해야 한다.
- 학습된 NMS endpoint의 고유 query 3,072개에서 full NMS 출력 불일치는 0개였다. 속도 이득은 scene 밀도와 반복 횟수에 따라 달랐다.

아래 비교는 v2 안에서 같은 데이터와 정보로 통제한 결과다. v1과는 데이터 수·조건·손실 대조군이 달라졌으므로 두 release의 절대 수치를 직접 빼서 개선 효과라고 하지 않는다.

## 2. 실험 단위, 정보 접근과 재현 조건

데이터 seed는 101, 202, 303이다. NN 초기화 11, 29는 같은 데이터 안의 반복이다. 일반화에 관한 표에서는 초기화를 먼저 데이터 seed 안에서 평균한다. 세 데이터 반복의 표준편차나 t 구간은 탐색적 변동 요약이며, 정확한 모집단 추론이나 다중비교를 통제한 우월성 검정이 아니다. 반면 UQ의 각 코호트와 fresh-scene gate의 각 장면은 그 실험에서 별도로 생성한 독립 평가 단위다.

같은 개체를 여러 horizon, 임계값, 예산, cell 수, 방법으로 계산한 행을 독립 표본으로 세지 않았다. Clock의 두 시간 척도와 초기화도 동일한 case를 재사용한다. NMS의 K=1,8,64,256은 같은 query sequence의 prefix이므로 독립 scene 반복이 아니다.

PHT의 예측 시험은 4,800개 개체이며 posterior는 그중 조건별 첫 80개, 총 2,400개 history를 사용한다. 14,400개의 적분 검산은 그 history에 세 clock과 두 prior를 적용한 계산 수다. 비선형 PDE는 ID·shift 각각 독립 72문제를 두 초기화로 평가한다. UQ는 300개 코호트에 방법·planner·예산을 반복한다. Vision은 regime당 독립 시험 객체 2,400개를 두 초기화가 공유하고, risk gate는 별도 12,288개 scene을 쓴다. Clock의 고유 시험 case는 480개다. 연결 실험의 표본 단위는 각 절에 별도로 표시했다.

공통 학습 입력과 관측은 가능한 한 맞췄다. 참 clock과 참 generator prior를 쓰는 비교군은 oracle로 표시했다. 시험 개체의 숨은 열화율·참 RUL·실제 box·미관측 lifetime을 추론이나 query 선택에 전달하지 않는다. 물리 PDE의 알려진 forcing은 합법적 입력이며, manufactured truth를 evaluator가 따로 쓰는 것과 구분한다.

Physics나 calibration을 추가한 학습에서 시험 집합으로 checkpoint·가중치·승인 margin을 고르지 않았다. 다만 전체 연구는 개발 중 설계 결함을 수정한 탐색적 follow-up이며 사전등록 confirmatory 연구는 아니다. 최종 결과에 대한 소스 고정과 독립 validation은 그 한계를 없애지는 않는다.

| 실행 단계 | 최종 순차 실행 초 |
| --- | --- |
| pht | 108.174914 |
| pde | 39.793900 |
| uq | 182.226258 |
| vision | 119.844785 |
| integration | 13.178806 |
| bridge | 11.896478 |
| delay | 0.595316 |
| clock | 32.436895 |

환경은 Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0이며 BLAS 관련 thread를 1로 고정했다. 시간은 perf_counter로 잰 호스트 경과시간이며 운영체제 스케줄링과 대기 영향을 포함한다. 위 시간은 학습·평가·저장을 포함한다. 같은 호스트의 다른 작업과 운영체제 스케줄링을 완전히 통제한 하드웨어 성능시험은 아니므로 작은 시간 차이나 단일 속도비를 일반화하지 않는다.

## 3. PHT: 학습할 부분과 직접 추정할 부분의 분리

### 3.1 공유 clock와 개체별 profile 추정

새 clock은 양수이고 기준 부하에서 정확히 1이 된다. 실제 구현은 지수 보정이 폭주하지 않도록 bounded tanh를 사용한다.

\[
a_\phi(\ell)=\exp\{0.7\ell+1.5\tanh[(g_\phi(\ell)-g_\phi(0))/1.5]\},\qquad
\tau_i(t)=\int_0^t a_\phi(\ell_i(s))ds.
\]

각 개체의 d0,k는 box 제약 최소제곱으로 직접 구한다. 자유해와 네 경계의 최적해를 비교하므로 단순 좌표별 clipping으로 결합 최적해를 대체하지 않는다. 공유 NN은 이 inner solution을 반영한 sensor residual로 학습한다. 검증 checkpoint도 sensor residual만 사용하며 참 clock과 validation RUL을 보지 않는다. Profile objective의 gradient에는 제약 active set이 실제로 작동하는 경우의 독립 유한차분 검산도 수행했다.

같은 τ라도 d0와 k가 다르면 손상 d가 다르다. 따라서 누적 노출 τ를 원 PHT의 동일 건강 단계와 그대로 동일시하지 않는다. 원 방법의 건강 정렬 의미까지 확장하려면 별도의 상태 식별과 정렬 검증이 필요하다.

이 방식은 variable projection 또는 profile estimation이라는 기존 원리를 이용한다. 그것만으로 새로운 최적화 원리를 주장하지 않는다. 여기서 검증한 질문은 서로 다른 부하 이력을 가진 개체에서 공통 clock의 오지정을 관측 센서로 보정할 수 있는지다. [R3]

### 3.2 정확한 물리식과 오지정 조건

아래 수치는 데이터 seed별 RMSE를 평균한 값이다. Neural은 각 데이터 안에서 초기화 두 개를 먼저 평균한다. Oracle 열은 생성 clock을 알고 있으므로 실용적인 경쟁자와 동일한 정보 조건은 아니다.

#### known_correct

| 조건 | Nominal LS | Parametric LS | Neural clock+LS | True clock LS oracle |
| --- | --- | --- | --- | --- |
| id | 3.648549 | 3.672178 | 3.685034 | 3.648549 |
| noisy | 12.080587 | 12.130313 | 12.142892 | 12.080587 |
| heldout_load | 0.890998 | 0.888877 | 0.894613 | 0.890998 |
| heldout_noisy | 2.428271 | 2.424815 | 2.424931 | 2.428271 |
| future_load_shift | 1.703613 | 1.674069 | 1.765694 | 1.703613 |

#### nonlinear_clock

| 조건 | Nominal LS | Parametric LS | Neural clock+LS | True clock LS oracle |
| --- | --- | --- | --- | --- |
| id | 5.942037 | 3.218783 | 3.261649 | 3.213863 |
| noisy | 11.812443 | 13.407025 | 12.871947 | 12.749251 |
| heldout_load | 0.308154 | 0.326331 | 0.316755 | 0.269095 |
| heldout_noisy | 0.949324 | 0.952975 | 0.957808 | 0.935390 |
| future_load_shift | 3.879841 | 1.024873 | 1.183141 | 0.836322 |

| 생성 모형 | 조건 | Neural−nominal RMSE | Neural−parametric RMSE |
| --- | --- | --- | --- |
| known_correct | id | 0.036486 | 0.012856 |
| known_correct | future_load_shift | 0.062080 | 0.091625 |
| nonlinear_clock | id | -2.680388 | 0.042866 |
| nonlinear_clock | future_load_shift | -2.696701 | 0.158268 |

과거와 미래의 부하를 함께 이동하면 잘못된 clock의 scale이 개체별 k 재추정에 상쇄될 수 있다. 그래서 heldout_load의 RUL만 보고 clock extrapolation이 성공했다고 결론짓지 않는다. 추가한 future_load_shift는 과거 관측을 ID로 두고 미래 계획만 바꾸므로 이 상쇄를 구분한다. Clock 상대 오차, 열화율 오차, sensor residual도 원시 결과에 함께 있다.

### 3.3 같은 readout에서 reconstruction loss만 바꾼 결과

동일한 구조, 초기화, minibatch, supervised RUL 정보, checkpoint 규칙을 두고 sensor reconstruction 계수만 0과 2로 바꿨다. 따라서 이 비교는 이전 health-coordinate NN과 physics-readout NN의 구조 차이보다 더 명확한 손실 ablation이다.

| 조건 | 계수 0 RMSE | 계수 2 RMSE | 변화 2−0 | 계수 2 sensor MSE |
| --- | --- | --- | --- | --- |
| id | 3.674766 | 3.579628 | -0.095137 | 0.000175 |
| noisy | 6.643976 | 6.583101 | -0.060875 | 0.000835 |
| heldout_load | 3.050764 | 3.242909 | 0.192145 | 0.001950 |
| heldout_noisy | 3.219677 | 3.363154 | 0.143477 | 0.002559 |
| future_load_shift | 1.839064 | 1.835416 | -0.003647 | 0.000236 |

Sensor reconstruction의 개선과 RUL의 개선은 다른 결과다. 특히 학습 범위 밖의 future load에서는 reconstruction이 작아도 RUL extrapolation이 맞는다고 보장할 수 없다. 이미 알려진 정확한 물리식에서 LS가 강하면, NN을 추가해야 한다는 이유로 그 기준법을 제거하지 않는다.

### 3.4 동일 관측의 2D posterior

Posterior는 같은 sensor history의 likelihood를 한 번만 사용한다. 추정 prior는 독립 훈련 개체의 LS 모멘트에서 알려진 측정오차 분산을 보정한 product Gaussian이다. 현재 시험 개체의 history로 만든 posterior를 다시 prior로 넣지 않는다. 참 generator support의 uniform prior는 별도의 oracle이다.

\[
p(d_0,k\mid H,\mathrm{alive},\hat a)\propto
p_{\mathrm{train}}(d_0,k)\,p(H\mid d_0,k,\hat a)\,\mathbf1\{d_0+k\tau_0<1\}.
\]

평균 RUL은 posterior의 RUL 함수를 직접 적분한다. 1/k의 비선형성 때문에 posterior 평균 파라미터를 RUL 식에 대입한 값과 같지 않다. 아래 표는 학습 clock init11을 고정한 조건이다. Oracle prior가 좋더라도 실사용에서 참 분포를 안다는 뜻은 아니다. Clock 자체의 추정 불확실성과 prior fit 불확실성을 적분한 fully Bayesian posterior는 구현하지 않았다.

| 모형 | 조건 | LS RUL RMSE | Train-prior RMSE | Oracle-prior RMSE | Train-prior Brier | LS plug-in Brier |
| --- | --- | --- | --- | --- | --- | --- |
| known_correct | id | 3.420606 | 2.867719 | 2.480104 | 0.022963 | 0.040278 |
| known_correct | noisy | 11.332799 | 5.594575 | 5.278847 | 0.043384 | 0.069444 |
| known_correct | future_load_shift | 1.883377 | 1.674267 | 1.579453 | 0.027417 | 0.047222 |
| nonlinear_clock | id | 2.865655 | 2.588485 | 2.351525 | 0.020409 | 0.029167 |
| nonlinear_clock | noisy | 10.712430 | 5.119887 | 4.851790 | 0.044024 | 0.079167 |
| nonlinear_clock | future_load_shift | 1.142228 | 1.088291 | 1.007891 | 0.045359 | 0.055556 |

중요한 실패 사례도 있다. 비선형 clock을 nominal clock으로 잘못 해석하고 과거·미래 load를 함께 이동한 조건에서 LS RMSE는 0.317144, train-prior posterior는 0.322239, 참 generator prior oracle은 1.289349였다. 참 prior도 잘못된 likelihood를 고치지는 못한다. 이 경우 좁은 참 prior support가 잘못된 clock을 k로 상쇄하던 추정을 막아 더 나빠질 수 있다. Parametric-clock posterior는 이번 조합에 포함하지 않았으므로 neural-clock posterior가 그 기준보다 우월하다는 주장도 하지 않는다.

최종 적분 검산의 최대 RUL 차이는 2.84217e-14, 최대 failure probability 차이는 5.55112e-16이다. 초기 전역 고정 노드 적분은 좁은 event 전이를 놓쳐 failure probability 차이가 약 .068812까지 발생했다. 그 초기 값을 최종 고장확률 결론에 사용하지 않았다. 수정된 적분 방식과 독립 고정밀도 참조 검사는 코드·테스트·PHT 상세 노트에 기록했다. 이는 수치 정밀도 검산이며 물리 모형의 참됨을 보장하지 않는다.

### 3.5 식별성, event-aligned bounds와 남은 병목

유한 load-bin 모형에서 관측 slope는 k_i a_r다. 양의 slope, 연결된 unit-load 이분 그래프, 하나의 anchor 아래에서는 log-factor 선형계의 scale 모호성이 제거된다. 연결이 끊기면 각 미고정 성분의 scale이 남는다. 이 결과는 보지 않은 연속 load의 자유 NN 함수를 식별한다는 정리가 아니다.

| 그래프 | Anchor 후 파라미터 수 | 행렬 rank |
| --- | --- | --- |
| connected | 7 | 7 |
| disconnected | 7 | 6 |

Disconnected 예에서 관측 slope 차이는 2.77556e-17인데, 같은 현재 손상 .4에서 reference load의 미래 RUL은 13.333333와 7.407407로 달라졌다. 관측 적합도만으로 미래 예측을 확정할 수 없는 구체적인 반례다.

| 경계 방법 | 최종 cell 수 | 평균 폭 | 확정 결정/전체 | 잘못 확정 | 평균 최종 초 |
| --- | --- | --- | --- | --- | --- |
| axis_box | 96 | 0.705415 | 0/18 | 0 | 0.703089 |
| joint | 96 | 0.700428 | 1/18 | 0 | 0.603448 |
| event_aligned_box | 96 | 0.637823 | 3/18 | 0 | 0.579786 |

동일 관측 사례의 고정밀도 두-order reference quadrature 평균 시간은 0.003285초였다. 이 작은 2D 문제에서는 reference 직접 적분이 훨씬 빠르며, bounds의 실용적 속도 우위는 입증하지 못했다. 세 bound 방법은 공통 geometry routine을 사용하여 axis-box도 joint/aligned용 extrema를 준비하는 overhead를 내므로 각 수학적 방법의 최적 구현 속도를 비교한 결과도 아니다.

경계 실험은 6개 관측 사례를 세 임계값으로 평가한 것이다. 각 사례는 관측만으로 중앙 위험에 가까운 개체를 골랐으므로 자연 발생 전체 개체의 성공률 표본이 아니다. 동일 관측·고정 학습 clock·uniform prior의 2D polygon에서 plain box, joint support, event-aligned box를 비교한다. Event split이 도움이 되어도 모든 posterior가 96 cells 안에 충분히 날카로워지는 것은 아니다. 참조값 포함을 확인한 numerical enclosure이며, float polygon area와 exp 계산 전체의 formal rounding certificate나 clock misspecification coverage를 주장하지 않는다. 근거: results/v2/pht/clock_metrics.csv, readout_metrics.csv, posterior_metrics.csv, refinement_traces.csv.

## 4. ABC-PDE: 오차 상한이 아니라 실제 오차 변화의 부호

### 4.1 기존 diagonal 예제에서의 동등성 대조

알려진 linear PDE에서 residual 제곱은 동일한 clean solution target에 주파수별 가중치를 준 손실로 다시 쓸 수 있다. 그 정보를 쓰는 weighted-clean supervision과 physics loss를 동일 optimizer 경로에서 비교했다. Data-only의 noisy label 96개에 비해 physics와 weighted-clean은 같은 추가 물리 입력 640개를 이용한다. 그러므로 data-only 대비 효과 전체를 손실 형식 하나의 기여로 해석하지 않는다. 또한 diagonal adjoint coordinate gain은 올바르게 스케일한 residual gain과 같다. 이 대조는 이름이 다른 동일한 계산을 새로운 기여로 세지 않기 위해 필요하다.

| 검산 | 최대 차이 또는 위반 수 |
| --- | --- |
| weighted_clean_max_prediction_difference | 9.4369e-16 |
| scaled_residual_max_difference | 0 |
| accepted_exact_error_increases | 0 |
| envelope_violations | 0 |
| error_ball_violations | 0 |
| certificate_upper_violations | 0 |
| zero_center_nonzero_acceptances | 0 |

| 학습 | 보정 | ID 제곱 L2 오차 | Shift 제곱 L2 오차 |
| --- | --- | --- | --- |
| data | none | 1.98518e-05 | 0.000125 |
| data | adjoint | 1.43889e-06 | 3.73015e-05 |
| data | scaled_residual | 1.43889e-06 | 3.73015e-05 |
| data | direct_solve | 0 | 0 |
| physics | none | 7.09561e-06 | 4.84695e-05 |
| physics | adjoint | 1.72474e-07 | 7.59607e-06 |
| physics | scaled_residual | 1.72474e-07 | 7.59607e-06 |
| physics | direct_solve | 0 | 0 |
| weighted_clean | none | 7.09561e-06 | 4.84695e-05 |
| weighted_clean | adjoint | 1.72474e-07 | 7.59607e-06 |
| weighted_clean | scaled_residual | 1.72474e-07 | 7.59607e-06 |
| weighted_clean | direct_solve | 0 | 0 |

### 4.2 참해를 쓰지 않는 연속 비선형 certificate

확장 모형은 [0,1]의 homogeneous Dirichlet 조건에서 다음 방정식이다.

\[
-[(1+\beta x)u']'+\mu u+\kappa u^3=f,\qquad \beta\ge0,\ \mu>0,\ \kappa\ge0.
\]

NN의 hard-BC 다항식 출력 v에서 한 번의 coarse Newton으로 w를 제안한다. w의 strong residual을 정확 유리수 다항식으로 적분하고, Poincaré의 π²>9와 단조성을 이용해 다음 참해 포함 ball을 만든다.

\[
\|w-u\|_{L^2}\le\epsilon
=\frac{\|F(w)-f\|_{L^2}}{\mu+9}.
\]

잔차 norm의 제곱근은 integer arithmetic으로 상계한 유리수다. 인증 입력에는 참해가 없다. 참해는 완료 후 실제 error change를 검산하는 evaluator만 사용한다. 보정 δ의 상한은 다음과 같다.

\[
\Delta E\le U_\Delta
=\|\delta\|^2+2\langle v-w,\delta\rangle+2\epsilon\|\delta\|.
\]

UΔ≤0일 때만 승인한다. 최초 NN 출력에 정한 coefficient envelope를 유지하고, projection 뒤의 실제 stored endpoints 차이를 정확 유리수 δ로 다시 검사한다. 다음 단계에서도 동일한 true-solution ball을 유지한다. 새 error 상한이 옛 error 상한보다 작다는 이유로 승인하는 규칙은 사용하지 않는다.

원점 중심 norm ball만 주어지면 nonzero δ에 대한 worst-case 변화는 ||δ||²+2ε||δ||>0이다. 방향 정보 없는 norm certificate로 nonzero 개선을 보장할 수 없다는 음성 대조도 포함했다.

### 4.3 실제 오차와 비용

| 방법 | ID 제곱 L2 | Shift 제곱 L2 | ID 초/개체 | Shift 초/개체 |
| --- | --- | --- | --- | --- |
| nn | 0.000708 | 0.012936 | 3.01207e-06 | 6.44073e-06 |
| one_newton | 4.45024e-08 | 0.000128 | 0.000721 | 0.000409 |
| signed_certified | 8.66109e-05 | 0.006048 | 0.027799 | 0.021221 |
| safeguarded_newton | 1.05209e-27 | 1.51669e-27 | 0.002390 | 0.001795 |

안전한 보정이 가장 정확하거나 빠른 해법이라는 뜻은 아니다. 고정 envelope 때문에 coarse Newton이 도달할 수 있는 좋은 해를 최종 출력이 모두 따라갈 수 없고, 정확 유리수 residual·support 계산 비용도 든다. 작은 4-coefficient 문제에서는 직접 safeguarded Newton이 더 적합할 수 있다. 이번 의미 있는 진전은 일반 NN에 대한 막연한 안전 주장 대신, 선언된 비선형 연속 모형에서 참해 없이 실제 error-change 상한을 계산하는 실행 경로를 만든 것이다.

이 인증의 수학적 범위는 저장된 입력을 정확 유리수로 해석한 다항식 forcing과 경계 조건이다. 임의 geometry, 비다항식 계수, 오지정 PDE, 관측 forcing 오차까지 포함하는 일반 PINN certificate로 확대하지 않는다. Neural a posteriori error bounds 자체에는 기존 연구가 있으므로, 인증을 붙였다는 사실만으로 최초성을 주장할 수 없다. [R4] 근거: results/v2/pde/nonlinear_cases.csv, certificate_traces.json, nonlinear_physics_inputs 파일, tests_v2/test_pde_uq_v2.py.

## 5. ABC-UQ: 목표 달성, 불가능 판정, 관측의 정보 가치

n=39, alpha=.1이므로 complete-score conformal 순서는 k=36이다. 현재 U_i≤q_target인 개수가 m이면 앞으로 최소 36−m개가 더 통과해야 한다. 이미 관측된 실패 중 고정 score가 target보다 큰 것이 4개 이상이면 이 목표는 더 관측해도 불가능하다. 가능한 개체 중 필요한 r개를 통과시키는 최소 추가 duration과 setup 비용 합이 남은 예산을 넘으면 예산 안에서 달성할 수 없다. 이 하한은 숨은 lifetime이나 planning posterior의 성공 확률을 사용하지 않는다.

기존 pass-time과 expected-pass-per-cost는 이미 있었으므로 새 기여로 세지 않았다. 새 구현은 첫 목표 도달 직후 멈추고, cap 도달·비용 하한·고정된 실패 때문에 불가능한 경우를 구분한다. 부차적인 quantile sharpening과 1차 성공을 섞지 않는다. 실제로 소비한 individual follow-up duration의 합에 query당 .02 setup을 추가한다. Planning 경과시간은 별도 비용으로 보고한다.

Rollout은 planning posterior에서 독립적으로 뽑은 lifetime 표본으로 후보 행동과 rank-cost continuation을 비교한다. 실제 evaluator lifetime을 보지 않는다. 이미 target을 통과했으나 살아 있는 개체도 공유 잠재상태를 알려줄 수 있어 짧은 진단 후보에 넣는다. 12개의 planning draw와 최대 7개 행동을 쓰는 제한된 Monte Carlo 휴리스틱이며 전역 최적 정책은 아니다.

### 5.1 목표 달성과 실제 비용

#### correct planning model

| 예산 | 정책 | 성공/코호트 | Coverage | 평균 실제 비용 | 목표까지 restricted 비용 | 정책 경과 초 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.000000 | random | 0/300 | 1.000000 | 0 | 1.000000 | 0.000183 |
| 1.000000 | rank_cost | 0/300 | 1.000000 | 0 | 1.000000 | 0.000310 |
| 1.000000 | expected_pass_per_cost | 0/300 | 1.000000 | 0 | 1.000000 | 7.28516e-05 |
| 1.000000 | diagnostic_rollout | 0/300 | 1.000000 | 0 | 1.000000 | 0.000174 |
| 3.000000 | random | 1/300 | 1.000000 | 0.038502 | 2.999819 | 0.000155 |
| 3.000000 | rank_cost | 5/300 | 1.000000 | 0.047545 | 2.997545 | 0.000339 |
| 3.000000 | expected_pass_per_cost | 5/300 | 1.000000 | 0.047545 | 2.997545 | 0.000687 |
| 3.000000 | diagnostic_rollout | 5/300 | 1.000000 | 0.047679 | 2.997679 | 0.002757 |
| 6.000000 | random | 244/300 | 0.993333 | 4.645005 | 5.286659 | 0.010194 |
| 6.000000 | rank_cost | 261/300 | 0.993333 | 4.327222 | 4.972221 | 0.007820 |
| 6.000000 | expected_pass_per_cost | 261/300 | 0.993333 | 4.327211 | 4.971619 | 0.048185 |
| 6.000000 | diagnostic_rollout | 261/300 | 0.993333 | 4.335687 | 4.978790 | 0.209154 |

#### misspecified planning model

| 예산 | 정책 | 성공/코호트 | Coverage | 평균 실제 비용 | 목표까지 restricted 비용 | 정책 경과 초 |
| --- | --- | --- | --- | --- | --- | --- |
| 1.000000 | random | 0/300 | 1.000000 | 0 | 1.000000 | 0.000221 |
| 1.000000 | rank_cost | 0/300 | 1.000000 | 0 | 1.000000 | 9.85127e-05 |
| 1.000000 | expected_pass_per_cost | 0/300 | 1.000000 | 0 | 1.000000 | 3.94984e-05 |
| 1.000000 | diagnostic_rollout | 0/300 | 1.000000 | 0 | 1.000000 | 0.000832 |
| 3.000000 | random | 1/300 | 1.000000 | 0.038502 | 2.999819 | 0.000459 |
| 3.000000 | rank_cost | 5/300 | 1.000000 | 0.047545 | 2.997545 | 0.000280 |
| 3.000000 | expected_pass_per_cost | 5/300 | 1.000000 | 0.047545 | 2.997545 | 0.000735 |
| 3.000000 | diagnostic_rollout | 5/300 | 1.000000 | 0.047812 | 2.997812 | 0.003228 |
| 6.000000 | random | 244/300 | 0.993333 | 4.645005 | 5.286659 | 0.008754 |
| 6.000000 | rank_cost | 261/300 | 0.993333 | 4.327222 | 4.972221 | 0.007802 |
| 6.000000 | expected_pass_per_cost | 261/300 | 0.993333 | 4.328210 | 4.972971 | 0.048783 |
| 6.000000 | diagnostic_rollout | 260/300 | 0.993333 | 4.331344 | 4.978818 | 0.211183 |

성공한 표본만의 평균 비용은 정책별 성공 집합이 달라 직접 비교가 편향될 수 있다. 표의 restricted cost는 실패를 해당 예산으로 처리해 함께 비교한다. Coverage의 Wilson 구간, rank-cost 대비 paired bootstrap 구간, discordant win/loss는 JSON에 있다. 이는 고정한 각 정책·예산의 탐색적 구간이며 여러 비교 전체의 승인 gate로 사용하지 않는다.

| Planner | 예산 | Rank-cost 대비 성공 차이 | Paired 95% 구간 | 비용 차이 | 승/패 코호트 |
| --- | --- | --- | --- | --- | --- |
| correct | 1.000000 | 0 | [0.0, 0.0] | 0 | 0/0 |
| correct | 3.000000 | 0 | [0.0, 0.0] | 0.000133 | 0/0 |
| correct | 6.000000 | 0 | [0.0, 0.0] | 0.006569 | 0/0 |
| misspecified | 1.000000 | 0 | [0.0, 0.0] | 0 | 0/0 |
| misspecified | 3.000000 | 0 | [0.0, 0.0] | 0.000267 | 0/0 |
| misspecified | 6.000000 | -0.003333 | [-0.01, 0.0] | 0.006598 | 0/1 |

Discordant pair가 0개인 표본의 bootstrap 구간 [0,0]은 모집단 차이가 정확히 0이라는 증명이 아니다. 관측되지 않은 드문 이득·손해의 불확실성을 그 재표집이 표현하지 못한다. 현재 표본에서 같은 성공을 내면서 관측비와 CPU 비용이 증가했다면, 이 설정에서 rollout을 기본 정책으로 채택할 근거는 부족하다.

### 5.2 진단 관측이 유용할 수 있다는 사실과 실제 정책 우위

별도의 n=39 반례에서는 이미 통과한 개체를 적절히 짧게 관측하면 성공 확률이 .5에서 1로 바뀐다. 더 오래 관측하면 예산을 소모하여 다시 .5가 된다. 이 예는 information gathering의 존재 가능성을 보이는 것이며, 전체 코호트 실험에서 현재 rollout이 rank-cost를 이긴다는 증거로 대체하지 않는다.

안전성은 planner의 적합성보다 수동 관측의 계약에서 온다. 점수 예측기, scale, origin, cohort, 미래 운용 계획이 고정된 상태에서 U_i≥S_i가 경로별로 유지되면 quantile도 complete-score quantile보다 작아지지 않는다. 교환가능한 calibration/test 조건에서 coverage 하한을 이어받는다. Planning model이 틀리면 관측 효율은 나빠질 수 있지만 이 dominance 계약을 만족하는 한 그 이유만으로 coverage 정리가 사라지지는 않는다. 반대로 관측 행동이 lifetime 자체를 바꾸거나 미래 운용을 바꾸면 기존 고정-score 문제와 다른 실험이다.

생존 데이터의 예산 제약 de-censoring과 능동 획득에는 기존 연구가 있다. 실제 차별성은 제한된 진단 행동, 종료 규칙, 계산비용, frozen-task 계약까지 함께 평가하는 구체적인 설정에서 찾아야 한다. [R5] 근거: results/v2/uq/cohort_trials.csv, query_traces.csv, full_reference.csv, summary.json.

| UQ 계약 검산 | 값 |
| --- | --- |
| dominance_violations | 0 |
| budget_violations | 0 |
| nonmonotone_paths | 0 |
| pathwise_coverage_inclusion_violations | 0 |
| feasibility_false_impossibilities | 0 |
| first_hit_not_stopped | 0 |
| changed_plan_rejected | 예 |

## 6. ABC-vision: 기하학을 믿을 조건, 최종 coverage, 실제 NMS

### 6.1 완전한 2×2 통제와 강한 기준법

Raw/direct와 inflated/ABC 각각에 physics loss 없음·있음을 적용했다. 입력 특징, 모델 크기, train/validation, 초기화, minibatch를 맞췄다. Geometry 단독과 geometry+residual, 고정 .5 fusion, global moment fusion, conditional moment fusion도 포함했다. Ground-truth box는 학습과 별도 fit split에만 쓰며 추론 시에는 관측 raw/inflated box와 측정 camera features만 사용한다.

Physics 제곱 손실은 residual 좌표에서 다음 target shrinkage와 같다.

\[
\|z-y\|^2+\lambda\|z-g\|^2
=(1+\lambda)\left\|z-\frac{y+\lambda g}{1+\lambda}\right\|^2+mathrm{constant}.
\]

이 등가 target으로 별도 NN을 실제 학습해 optimizer 경로까지 일치하는지 검사했다. 따라서 현재 physics loss를 새로운 PDE 제약이나 ABC 고유의 물리 메커니즘으로 부를 근거는 없다.

| 방법 | id | detection_range_shift | geometry_bias | joint_shift |
| --- | --- | --- | --- | --- |
| direct | 0.818216 | 0.657570 | 0.677196 | 0.591472 |
| physics_direct | 0.819234 | 0.676125 | 0.654296 | 0.596188 |
| abc | 0.818491 | 0.666020 | 0.693849 | 0.608280 |
| physics_abc | 0.820923 | 0.684579 | 0.676695 | 0.612013 |
| geometry | 0.790301 | 0.726688 | 0.572122 | 0.554676 |
| geometry_residual | 0.821877 | 0.747339 | 0.650095 | 0.609929 |
| fixed_fusion | 0.821232 | 0.729189 | 0.643827 | 0.606378 |
| global_fusion | 0.827227 | 0.765791 | 0.660077 | 0.650444 |
| conditional_fusion | 0.830330 | 0.770482 | 0.653575 | 0.646934 |

| 조건 | Direct의 physics 효과 | ABC의 physics 효과 | Interaction 차이 |
| --- | --- | --- | --- |
| id | 0.001018 | 0.002432 | 0.001414 |
| detection_range_shift | 0.018555 | 0.018559 | 3.94151e-06 |
| geometry_bias | -0.022900 | -0.017153 | 0.005746 |
| joint_shift | 0.004717 | 0.003732 | -0.000984 |

Positive physics 효과가 direct에도 같은 크기로 나타나면 ABC 고유의 상승작용이라고 해석하지 않는다. 검출·거리 이동에서의 개선과 geometry sensor bias에서의 악화를 동시에 확인해야 한다. 본 실험의 최종 후보 conditional_fusion은 시험 결과를 보고 다시 고르지 않았다.

조건별 결합 가중치는 독립 fusion-fit set에서 a=E[e_A²], b=E[e_G²], c=E[e_A e_G]로 구한다.

\[
\gamma=\operatorname{clip}_{[0,1]}\frac{a-c}{a+b-2c}.
\]

단순 분산만 사용하지 않고 bias와 교차오차를 포함한다. Conditional bin은 관측 class와 측정 depth로 정한다. 이 가중치가 ID fit에서 좋아도 새 sensor bias에 최적이라고 보장되지 않는다. Global fusion보다 조건별 모델이 나빠질 수 있는 결과도 유지했다.

### 6.2 최종 보정 뒤의 split conformal outer box

Signed correction은 inflation 단계의 포함 관계를 깨뜨릴 수 있다. 따라서 최종 point box에 대해 네 방향의 미포함 정도 최대값을 score로 정의하고, 별도의 calibration set에서 순서통계량을 구한다. Scale은 calibration 이전의 독립 fit set에서 양수로 고정했다. Point box는 NMS에 쓰고 outer confidence box는 별도로 보존한다.

| 조건 | Final point 완전 포함 | Final outer coverage | Outer/point 면적비 |
| --- | --- | --- | --- |
| id | 0.034167 | 0.897500 | 1.622098 |
| detection_range_shift | 0.010000 | 0.360625 | 1.392025 |
| geometry_bias | 0 | 0.272083 | 1.632852 |
| joint_shift | 0 | 0.065625 | 1.401537 |

이 보장은 고정 predictor에서 교환가능하게 대응된 개별 객체의 위치 포함에 관한 marginal 보장이다. Missed detection, 잘못된 class/grouping, NMS 뒤 선택된 객체, 한 장면의 모든 객체 동시 포함으로 확대하지 않는다. 별도 방법 네 개를 각각 90%로 보정했다고 네 방법의 동시 90% 보장이 되는 것도 아니다. ID의 유한표본 coverage가 .9와 조금 다르다는 사실은 marginal 정리의 반례가 아니지만, 큰 shift undercoverage를 nominal calibration으로 해결했다고 주장할 수 없다. Bounding-box conformal calibration에는 선행 연구가 존재한다. [R6]

### 6.3 Fresh-scene risk gate

PhysicsABC 대 ABC, ABC 대 direct, final 대 geometry, final 대 geometry+residual을 비교한다. Init11의 고정 모델에 대해 각 data seed·regime의 새로운 1,024 scenes를 평가했다. 한 scene의 객체 3개를 loss 하나로 묶고, 전체 48비교에 총 delta .05를 나눴다. Gate는 paired difference D∈[−1,1]의 empirical Bernstein 상한 한 종류만 사용한다. Hoeffding 수치를 함께 저장했지만 둘 중 더 작은 값으로 선택하지 않았다. ID는 .01 비열등성 margin, 이동 조건은 선언된 우월성 margin을 쓴다. [R7]

독립 fresh scenes는 12,288개다. 개별 비교 48개 중 13개가 승인됐고, 35개는 승인되지 않았다. 개별 승인과 ID 및 모든 shift를 함께 만족하는 정책 승인 묶음은 다르다. 전체 결과와 각 upper bound는 risk_gate.csv에 보존했다.

정책 묶음의 판정:

| Data seed | 후보 | 기준 | ID 비열등성 | 세 이동 우월성 | 결합 목표 |
| --- | --- | --- | --- | --- | --- |
| 101 | physics_abc | abc | 아니오 | 아니오 | 아니오 |
| 101 | abc | direct | 아니오 | 아니오 | 아니오 |
| 101 | conditional_fusion | geometry | 아니오 | 예 | 아니오 |
| 101 | conditional_fusion | geometry_residual | 아니오 | 아니오 | 아니오 |
| 202 | physics_abc | abc | 아니오 | 아니오 | 아니오 |
| 202 | abc | direct | 아니오 | 아니오 | 아니오 |
| 202 | conditional_fusion | geometry | 아니오 | 예 | 아니오 |
| 202 | conditional_fusion | geometry_residual | 아니오 | 아니오 | 아니오 |
| 303 | physics_abc | abc | 아니오 | 아니오 | 아니오 |
| 303 | abc | direct | 아니오 | 아니오 | 아니오 |
| 303 | conditional_fusion | geometry | 아니오 | 예 | 아니오 |
| 303 | conditional_fusion | geometry_residual | 아니오 | 아니오 | 아니오 |

미승인은 악화가 확정됐다는 뜻과 같지 않다. 표본과 margin에서 비열등성·우월성을 확정할 증거가 부족한 경우도 포함된다. 다만 넓은 주장에 필요한 승인을 얻지 못했는데 평균 IoU 한 열만으로 배포 가능성을 주장해서는 안 된다.

### 6.4 실제 learned endpoint의 NMS

각 독립 sparse/dense scene에서 학습된 fusion output을 endpoint로 사용했다. Fixed score/class/tie, 보정 family 확인, component recomputation, family 밖의 다른 실제 NN endpoint에 대한 full-NMS fallback을 구현했다. 실제 NN inference와 query materialization, graph build, check, fallback을 전체 비용에 포함했다.

| 밀도 | K | 독립 scene 수 | 전체 비용 기준 속도비 | Scene 속도비 중앙값 | 출력 불일치 |
| --- | --- | --- | --- | --- | --- |
| sparse | 1 | 6 | 0.623338 | 0.545264 | 0 |
| sparse | 8 | 6 | 1.434975 | 1.529582 | 0 |
| sparse | 64 | 6 | 3.062014 | 3.122028 | 0 |
| sparse | 256 | 6 | 3.342770 | 3.468431 | 0 |
| dense | 1 | 6 | 0.688397 | 0.608760 | 0 |
| dense | 8 | 6 | 0.577337 | 0.578583 | 0 |
| dense | 64 | 6 | 0.753522 | 0.708844 | 0 |
| dense | 256 | 6 | 0.821340 | 0.876446 | 0 |

중복 prefix를 제외한 query는 3,072개이며 full NMS 출력 불일치는 0개다. 실제 family 이탈 fallback은 180개다. Sparse와 dense의 결과를 합쳐 하나의 보편적 speedup으로 요약하지 않는다. 비교 대상은 이 프로젝트의 NumPy full NMS이며 최적화된 C++/GPU 구현 대비 우위가 아니다. Graph-based NMS 자체도 선행 연구가 있다. [R8]

기존 파일럿의 영역 지표 Recall_R=intersection/GT area, Precision_R=intersection/predicted area, 객체별 harmonic F1 평균은 그대로 저장했다. 이를 원 2024 논문에서 같은 이름으로 보고한 지표의 재현이라고 단정하지 않는다. 근거: results/v2/vision/metrics.csv, coverage.csv, risk_gate.csv, nms.csv, gate/NMS 원시 NPZ와 checkpoint.

## 7. 순서 기반 추론: 결정 부호와 선택적 제약

N/Z의 임계값 비교에서 Z>0이면 N−cZ의 부호로 같은 결정을 내릴 수 있다. 새 LP는 공통 unnormalized mass를 유지하고 certain/possible event indicator로 목적함수의 하한과 상한을 만든다. Root prior, node inflow, edge transition·likelihood 제약을 유지하며 추가 normalization variable을 제거한다. 비교군은 독립 mass bounds, normalized full-flow, no-flow/quarter/full sign LP, adaptive bundle이다.

Certificate의 정확성은 저장된 LP 계수에 대한 rational dual correction이다. Physical increment와 Gaussian envelope의 binary64 계산을 포함한 전체 모델 certificate와 구분한다. Weak evidence나 solver failure는 fallback으로 남긴다.

| 방법 | 계산 행/독립 관측 | 확정 행 | 잘못 확정 | 평균 전체 초 | 직접 열거 초 |
| --- | --- | --- | --- | --- | --- |
| event_likelihood_mass | 60/12 | 53 | 0 | 0.018655 | 0.005261 |
| independent_mass | 24/12 | 11 | 0 | 0.013360 | 0.005261 |
| likelihood_mass_only | 60/12 | 43 | 0 | 0.018888 | 0.005261 |
| margin_adaptive_bundles | 24/12 | 11 | 0 | 0.189011 | 0.005261 |
| margin_full_flow | 24/12 | 11 | 0 | 0.078634 | 0.005261 |
| margin_no_flow | 24/12 | 11 | 0 | 0.067564 | 0.005261 |
| margin_priority_quarter | 24/12 | 11 | 0 | 0.061336 | 0.005261 |
| normalized_full_flow | 24/12 | 11 | 0 | 0.157723 | 0.005261 |

Adaptive support 두 방법의 위 평균은 여러 cell budget을 함께 포함하므로 graph 방법과 같은 계산 단위의 순위표가 아니다. 같은 budget의 비교는 cases.csv로 확인한다. 모든 방법에 build/support 열거, priority, matrix assembly, solve, rational verification 비용을 포함했다. 이전 release의 계산 subtotal과 그대로 시간비를 비교하면 안 된다.

| Cell 수 | 방법 | 평균 폭 | 확정/독립 case | 평균 전체 초 |
| --- | --- | --- | --- | --- |
| 8 | likelihood_mass_only | 0.754471 | 2/12 | 0.009972 |
| 8 | event_likelihood_mass | 0.375867 | 8/12 | 0.008779 |
| 16 | likelihood_mass_only | 0.403329 | 6/12 | 0.011800 |
| 16 | event_likelihood_mass | 0.204131 | 10/12 | 0.011396 |
| 32 | likelihood_mass_only | 0.159796 | 11/12 | 0.015960 |
| 32 | event_likelihood_mass | 0.100750 | 11/12 | 0.015118 |
| 64 | likelihood_mass_only | 0.046268 | 12/12 | 0.023825 |
| 64 | event_likelihood_mass | 0.039370 | 12/12 | 0.023343 |
| 96 | likelihood_mass_only | 0.017640 | 12/12 | 0.032882 |
| 96 | event_likelihood_mass | 0.019285 | 12/12 | 0.034642 |

Sibling flow 제약은 상호보완적이다. 공통 evidence mass의 두 branch에서 한쪽 제약씩은 .4 임계값을 해결하지 못하지만 두 제약을 함께 넣으면 posterior .5가 확정되는 반례를 재현했다. 따라서 단일 제약의 즉시 이득만 보는 greedy 방식의 최적성을 주장하지 않는다.

Support refinement는 known prior의 atom indices를 분할한다. 자식 prior mass 합은 부모와 같고, state density를 균일하다고 가정하지 않는다. Event 경계 분할이 실질적인 도움이 되는지는 같은 atom budget에서 확인한다. 같은 subset mask에 도달했더라도 순서에 따라 상태가 다르므로 subset만으로 집계하지 않는다. θ, 모든 evidence coordinate와 terminal state가 정확히 같은 경우만 집계한다.

현재 360개 atom은 이미 열거했으므로 직접 posterior 합산이 가장 빠를 수 있다. Adaptive cell과 LP를 구현했다고 조합 폭발이나 large-scale inference 문제를 해결한 것은 아니다. 근거: results/v2/integration/cases.csv, refinement_traces.json, summary.json 및 tests_v2/test_clock_integration_v2.py.

## 8. 계산 선택: 실제 selector 비용이 결론을 바꾸는가

기존 g(q)=min_m E_m[net gain] 목적함수를 유지한다. Hard filter는 incompatibility와 가능한 최소 완료시간을 사용한다. Gain/runtime의 평균만 보고 실제로 완료될 수 없는 결과를 이득으로 세지 않는다. Completion에서 모든 모형의 continuation gain이 음수가 아니어야 switch한다.

새 표에는 admission, feature construction, NN inference 또는 vectorized exact evaluation, 선택에 걸린 측정 시간이 포함된다. Query의 search·verification·commit은 이 유한 모형에 선언한 시뮬레이션 시간이다. 이를 실제 실행한 계산이라고 바꿔 부르지 않는다. 실제 refinement 연결은 뒤의 별도 실험이다.

Calibrated NN은 독립 calibration case에서 후보·시간척도 전체의 최대 과대예측을 보정한다. 목표값에는 .00025초 지연 예산과 selector cost를 넣는다. 지연에 따른 net value 단조성에는 nonnegative decay/hazard와 selector rate≥query rate 조건이 필요하며 현재 생성기는 만족한다. 예산을 초과하면 query를 시작하지 않지만 이미 쓴 selector 비용은 남는다.

### PHT/model time unit당 실제 1.0초

| 정책 | 평균 robust net | 평균 regret | 실제 query 음수 수 | No-op selector 음수 수 | Selector 중앙값 초 |
| --- | --- | --- | --- | --- | --- |
| no_op | 0 | 0.136866 | 0 | 0 | 0 |
| gain_per_time | 0.126212 | 0.010654 | 49 | 26 | 9.62745e-05 |
| mean_runtime | 0.130836 | 0.006030 | 34 | 26 | 0.000259 |
| unfiltered_nn | 0.129725 | 0.007141 | 93 | 4 | 9.546e-05 |
| filtered_nn | 0.130606 | 0.006259 | 19 | 42 | 8.1122e-05 |
| calibrated_budget_nn | 0.116152 | 0.020714 | 0 | 268 | 8.05735e-05 |
| exact_vectorized | 0.136815 | 5.07451e-05 | 1 | 48 | 9.57825e-05 |

### PHT/model time unit당 실제 0.001초

| 정책 | 평균 robust net | 평균 regret | 실제 query 음수 수 | No-op selector 음수 수 | Selector 중앙값 초 |
| --- | --- | --- | --- | --- | --- |
| no_op | 0 | 0.136866 | 0 | 0 | 0 |
| gain_per_time | 0.087837 | 0.049029 | 234 | 26 | 9.2675e-05 |
| mean_runtime | 0.033707 | 0.103159 | 584 | 26 | 0.000258 |
| unfiltered_nn | 0.088247 | 0.048619 | 300 | 4 | 9.9408e-05 |
| filtered_nn | 0.093523 | 0.043343 | 209 | 42 | 8.09835e-05 |
| calibrated_budget_nn | 0.051686 | 0.085180 | 0 | 697 | 7.35485e-05 |
| exact_vectorized | 0.090824 | 0.046042 | 250 | 48 | 9.53285e-05 |

위험을 줄이기 위해 보수적으로 계산을 거절하면 query 뒤의 손실은 줄어도 평균 이득이 낮아질 수 있다. 이미 NN을 실행한 no-op의 작은 음수 비용은 operationally harmful switch와 다르다. 그래서 전체 음수 횟수, 실제 발행 query의 음수 횟수, 손실 크기, 후회와 CPU 비용을 함께 저장한다. Calibrated marginal guarantee도 매 상태의 nonnegative net guarantee로 확대하지 않는다.

| 데이터 seed | 초기화 | 보정량 | 독립 test case | Joint 과대예측 위반 |
| --- | --- | --- | --- | --- |
| 101 | 11 | 0.066478 | 160 | 16 |
| 101 | 29 | 0.069971 | 160 | 12 |
| 202 | 11 | 0.072563 | 160 | 15 |
| 202 | 29 | 0.074294 | 160 | 11 |
| 303 | 11 | 0.076998 | 160 | 9 |
| 303 | 29 | 0.073584 | 160 | 9 |

Full outcome law가 이미 주어진 작은 문제에서는 exact vectorized 계산이 강한 기준이다. 이 정책은 selector 지연 0의 정확한 값을 계산해 고른 뒤, 측정된 실제 지연을 평가에 차감한다. 이미 소비한 지연으로 다시 최적화하는 oracle는 아니다. 매우 짧은 시간척도에서 더 빠른 NN selector가 이 기준보다 높은 측정 net value를 보이더라도, 지연을 아는 최적 exact policy를 이겼다는 뜻은 아니다. 실제 하드웨어 지연과 선택 정책의 공동 최적화는 추가 비교가 필요하다. NN 학습 경로가 실행된다는 사실과 exact computation보다 일반적으로 효율적이라는 주장도 별개다. 계산 선택이라는 일반 원리에도 오래된 metareasoning 선행 연구가 있다. [R9] 근거: results/v2/clock/cases.csv, summary.json, training.json.

## 9. 실제 모듈 연결과 완료 시점 재검증

### PHT 예측기 → 수동 UQ


#### 목적과 구현 경계

이 연결 실험은 저장된 PHT neural clock의 예측값을 실제 UQ calibration과 관측 선택에 사용한다. 수학식만 연결하거나 별도 임의 예측값을 대신 넣지 않는다. `pht_abc_pinn_v2/bridge.py`는 `pht/models/clock_{seed}_nonlinear_clock_11.npz`를 불러온다. `NeuralClock.net`에 저장된 MLP를 넣고, 실제 관측을 `physical_predict`에 주어 constrained LS 기반 RUL을 계산한다. 추가 NN 학습은 없다. Checkpoint 경로, SHA256, architecture와 초기화 seed를 기록한다. 필요한 checkpoint가 없으면 재학습하거나 oracle clock으로 대체하지 않고 오류를 낸다.

원래 PHT/LSTM 또는 실제 데이터셋의 재현은 아니다. 앞의 PHT v2 합성 nonlinear-clock predictor와 censored-score UQ를 실제 코드 경로에서 연결하는 실험이다. 기존 6개 모듈의 소스는 수정하지 않는다.

#### 고정 scale과 관측 가능한 작업 정의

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

#### 조건, 표본 단위와 예산

| 조건 | Calibration | Test | Exchangeability에 따른 marginal coverage |
| --- | --- | --- | --- |
| matched_id | ID | ID | 선언한 합성 모형에서 적용 가능 |
| matched_future_load_shift | 미래 하중만 shift | 미래 하중만 shift | 같은 고정 모델·scale 조건에서 적용 가능 |
| mismatched_future_load_shift | ID | 미래 하중만 shift | 적용하지 않음, 기술 통계만 보고 |

모델과 scale을 고정하면 잘못 외삽하는 predictor도 calibration과 test가 같은 분포인 경우 score rank의 exchangeability를 만족할 수 있다. 반면 calibration이 ID이고 test만 shift이면 monotone upper-score를 유지하더라도 complete-score conformal 보장 자체가 사라진다. 이 두 문제를 구분한다. 일반적인 censored survival conformal 맥락은 [Candès 외](https://arxiv.org/abs/2103.09763), 예산하 de-censoring 문제는 [Budgeted de-censoring 연구](https://arxiv.org/abs/2510.12144)를 참고한다. 여기의 고정 예측기와 passive upper-score 구성의 직접 논리는 아래 경로별 지배관계다.

독립 모델 데이터 seed는 101, 202, 303이며, 조건별 각 seed에서 50 cohort를 생성한다. Cohort는 calibration 39개체와 test 1개체다. 조건별 150 cohort, 전체 450 cohort이고, 같은 cohort를 두 정책과 세 예산에서 재사용해 2,700개의 policy-budget 행을 얻는다. 2,700개를 독립 coverage trial로 세지 않는다. Cohort는 저장된 model/scale에 조건부로 독립이고, model 추정의 무작위성은 세 데이터 seed의 반복으로 남는다.

정책은 random과 rank_cost만 사용한다. 실제 PHT RUL 오차에 기존 synthetic Beta 분포를 적용하지 않는다. Rank-cost는 관측된 U를 목표까지 낮추는 데 필요한 follow-up을 기준으로 선택한다. 모든 정책의 예산은 0, 3s, 9s이고 query마다 setup 0.02s를 포함한다. 예정 duration와 setup의 합이 잔여 실제 예산을 넘지 않아야 한다. 실제 failure가 먼저 관측되면 그때까지의 follow-up과 setup만 지불한다. 각 정책은 첫 target 달성에서 중단한다.

Random 정책은 같은 cohort에서 예산별로 공통 난수 stream을 사용하지만, 예산에 따라 affordable set이 달라져 선택 index가 같지 않을 수 있다. 이는 paired 평가를 위한 설계이며 새로운 독립 cohort가 아니다.

#### 안전성의 논리와 실제 검사

수동 관측에서 Y_i≤T_i이므로 점수의 단조성에 의해 U_i≥S_i다. 같은 rank의 order statistic도 q_upper≥q_full이다. 따라서 추가 관측 정책이 무엇이든

\[
L_{upper}=\max(0,\hat R_{test}-s q_{upper})
\le \max(0,\hat R_{test}-s q_{full})=L_{full}.
\]

Matched calibration/test에서는 39개 calibration, α=0.1의 rank=36 complete-score 하한이 marginal coverage 최소 0.9를 갖는다. 더 보수적인 L_upper도 이 성질을 이어받는다. 정책이 test의 관측 prediction을 써서 목표를 정하더라도 위 경로별 포함관계는 유지된다. Test의 실제 lifetime은 정책 입력에 넣지 않는다.

실험은 최종 상태만 확인하지 않는다. Evaluator가 query trace를 숨은 lifetime으로 독립 replay하여 초기 상태와 모든 관측 뒤에 U≥S, q_upper≥q_full, 누적 실제 비용, 예정 관측의 budget admissibility, 첫 target 이후 중단을 검사한다. Replay는 선택을 끝낸 뒤 실행되며 정책의 판단에는 사용되지 않는다. Complete-information coverage 사건이 passive 하한에서 사라지는지도 검사한다. 이 수치 검사는 선언된 부동소수점 tolerance를 사용하며 formal interval arithmetic 인증은 아니다.

Test lifetime을 바꿔도 관측 index/duration, 목표, final q, 비용이 그대로라는 contract test가 있다. Beta planning 함수들을 호출하면 오류가 나도록 patch한 상태에서도 두 정책이 실행되는지 확인한다. Future-load plan을 바꾸는 observe 호출은 거절되는지 검사한다.

#### 출력과 해석

`summary.json`은 condition/policy/budget별 coverage, horizon attainment, 실제 비용, first-hit 비용, stop reasons, seed별 결과와 paired 차이를 담는다. 서로 다른 frozen-model 그룹을 단순 합친 Wilson 구간은 기술용으로만 표시하며, 조건부 확률이 서로 다를 수 있으므로 이를 모델 모집단에 대한 정확한 binomial 구간으로 해석하지 않는다. 독립 model seed가 세 개뿐인 한계를 유지한다.

`cohort_trials.csv`는 같은 cohort에 대한 정책·예산별 행, `query_traces.csv`는 실제 관측 행동, `full_information_reference.csv`는 complete-score 참조, `cohort_index.csv`는 model hash와 plan ID 연결이다. Seed별 `cohort_points` NPZ는 calibration/test 관측, 실제 PHT 예측, scale, 요청 초기 follow-up과 평가 전용 true RUL을 저장한다. 숨은 정답 배열은 이름에 `evaluation_only`를 붙이고 선택 코드와 분리한다. Scale-fit 관측 및 예측도 별도 NPZ로 남긴다.

이 연결은 실제 학습된 예측기의 소비와 보수적 calibration의 경로를 검증한다. 미래 하중이 다른 작업으로 실제 변경되는 경우, 기존 score·plan이 그대로 유효하다고 주장하지 않는다. Follow-up의 합과 wall-clock 대기시간, selector CPU 시간도 구분한다. 기준 q*=0.8이 해당 predictor에서 완전 정보로도 달성하기 어려우면 실패를 그대로 보고하고, 결과를 본 뒤 target이나 scale을 조정하지 않는다.

#### 재현 순서

먼저 PHT v2 실험으로 checkpoint를 생성한 뒤 실행한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v2.bridge --output results/v2/bridge --seeds 101 202 303
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest tests_v2.test_bridge_v2 -v
```

공개 함수는 `run_experiment(out: Path, seeds: list[int])`다. 개발용 작은 smoke에는 `--cohorts-per-seed 2 --seeds 101`을 사용할 수 있다. 이 작은 실행은 전체 450-cohort 결과를 대신하지 않는다. 아래 최종 순차 실행은 기본값 50을 사용했다.

#### 최종 순차 실행 결과

다음 수치는 `results/v2/bridge/summary.json`, `cohort_trials.csv`, `full_information_reference.csv`의 최종 450-cohort 실행에서 가져왔다. 앞서 시행한 6-cohort smoke 결과를 분석 수치에 섞지 않았다. 총 450개의 고유 cohort에서 정책·예산 조합 2,700행, 시뮬레이션 추가 관측 query 12,500회, 초기 상태를 포함한 경로 상태 15,200개를 기록했다. Bridge 실행 시간은 10.712949초였다. 학습된 PHT checkpoint를 소비하는 시간이며, PHT 학습 시간이 포함된 값은 아니다.

##### 소비한 모델과 scale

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

##### Coverage, horizon 달성, 실제 비용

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

##### 완전 정보 참조와 조건의 차이

| 조건 | Complete-score coverage | 완전 정보로 horizon 달성 가능 | 평균 complete quantile |
| --- | ---: | ---: | ---: |
| Matched ID | 136/150, 90.6667% | 65/150 | 0.957210 |
| Matched future-load shift | 137/150, 91.3333% | 150/150 | 0.174595 |
| Mismatched future-load shift | 147/150, 98.0000% | 64/150 | 0.994814 |

두 matched 조건의 complete-score coverage는 nominal 0.9와 양립하는 유한 표본 결과다. Passive coverage가 더 높은 이유는 target에 도달하면 관측을 중단하여 complete quantile까지 줄이지 않기 때문이다. 예를 들어 matched shift의 평균 complete quantile은 0.174595인데 예산 9s에서 최종 평균 upper quantile은 0.834678이다. 무관측 zero-horizon 사례도 이 평균에 포함된다. 99.3333% coverage를 얻었다고 해서 90%를 목표로 한 confidence bound가 효율적으로 보정됐다고 결론 내리면 안 된다.

이번 PHT future-load shift에서는 positive-part overprediction score가 nominal ID보다 작았다. Matched shift의 complete quantile이 0.174595인 반면, ID calibration을 쓰는 mismatched 조건은 0.994814다. 따라서 mismatched calibration은 이 실험에서 위험할 정도로 좁은 하한보다 과도하게 낮은 하한을 만들었다. 예산 9s rank_cost의 평균 하한은 matched shift 3.039745, mismatch 2.568560이었다. 높은 mismatched coverage와 낮은 목표 달성률이 함께 나온 이유를 설명한다. 단, 조건 간 test cohort는 서로 다른 seed로 생성했으므로 이 두 평균 차이는 동일 test 객체를 고정한 counterfactual 비교가 아니다.

교환가능성이 깨지면 언제나 undercoverage가 발생한다는 주장은 하지 않는다. 이 실험은 mismatch에서 보수성 증가와 목표 효율 손실을 관측했다. 반대 방향의 predictor bias나 다른 shift에서도 안전하다는 결론은 내릴 수 없다. 반대로 matched shift는 calibration과 test가 같은 score 분포를 갖게 하는 것만으로, 모델을 다시 학습하지 않고도 rank 보장을 적용할 수 있는 경로를 실제 checkpoint 위에서 확인했다.

예산 9s에서는 두 정책 모두 완전 정보로 가능한 horizon 목표의 개수에 도달했다. ID의 나머지 85개, mismatch의 나머지 86개는 추가 관측을 더 한다고 정해진 목표를 충족시킬 수 있는 문제가 아니다. 이미 알려졌거나 관측 과정에서 드러난 완전 score가 목표를 넘기 때문에 중단했다. 이를 query cap이나 학습 실패와 혼동하지 않는다.

##### First-hit 비용과 paired 정책 비교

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

##### 경로 전체의 보존 검사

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

#### 연결 실험의 결론

실제 학습된 PHT checkpoint의 예측, 독립 scale, censored calibration, 관측 선택, RUL 하한과 horizon 결정을 같은 경로에서 실행했다. Rank-cost는 이 실험에서 대체로 random보다 적은 비용으로 같은 달성 가능한 목표 집합에 도달했고, matched shift의 작은 예산에서는 추가 5개 목표를 달성했다. 별도의 Beta 오차 모형을 실제 predictor에 억지로 적용하지 않고도 이 비교를 수행했다.

반면 PHT predictor의 scale은 seed 간 크게 달랐고, 34개 요구 horizon이 0이 됐으며, ID의 절반 이상은 선택한 목표를 완전 정보로도 달성하지 못했다. Mismatch에서는 coverage 저하 대신 과보수성과 목표 효율 손실이 나타났다. 다음 확장은 acquisition을 더 복잡하게 만드는 것만으로 해결될 문제가 아니다. 예측기의 scale 안정성과 실제로 의미 있는 양의 horizon 목표, calibration population의 적용 조건을 함께 고정해 검증해야 한다. 현재 결과는 관측 선택의 안전한 포함관계와 제한된 비용 개선을 보여 주며, 원 PHT의 실자료 예측력이나 모든 distribution shift의 보장을 입증하지 않는다.

### 실제 PHT refinement 시간 → 완료 시점 위험


#### 목적과 실행 경계

`pht_abc_pinn_v2/delay.py`는 PHT의 실제 저장된 refinement runtime을 사용해 완료 시점의 maintenance 결정을 검증한다. 입력은 같은 결과 디렉터리의 `pht/refinement_traces.json`, 여섯 개의 `refinement_case_<seed>_<law>.npz`, init 11의 학습된 clock checkpoint다. PHT 입력과 학습 결과를 다시 생성하거나 변경하지 않는다.

실험은 측정 CPU 시간을 선언된 단조 damage dynamics에 넣는 replay다. 실제 기계를 운전하거나 유지보수를 실행하지 않는다. 원래 forecast origin으로부터 horizon `H=20`을 고정한다. incumbent는 H까지 계속 운전하며, maintenance는 완료 시점에 살아 있는 자산에만 시행한다고 정의한다. Failure cost는 1, maintenance cost는 각 refinement trace의 decision threshold다.

비교 단위는 동일한 posterior case와 threshold에서의 stale 결정과 completion 검증 결정이다. 두 정책은 동일한 실제 완료시각과 이미 실행한 prefix를 공유한다. 이 비교로 selector 자체의 CPU 속도 우위를 주장하지 않는다.

#### 같은 prefix를 계상하는 비용식

고정된 학습 clock과 generator uniform prior 아래의 수치 posterior에서 `F(t)`를 origin 후 t까지의 failure probability라고 둔다. 완료시간 d가 H보다 작고 자산이 살아 있다면 잔여 구간의 조건부 위험은

\[
p_{\mathrm{remaining}}(d)=\frac{F(H)-F(d)}{1-F(d)}.
\]

계산 중 이미 발생한 failure의 비용 `F(d)`를 두 정책에 공통으로 부여한다. 계속 운전하면 전체 비용은 `F(H)`이다. 유지보수로 전환하면 비용은

\[
C_{\mathrm{maintain}}(d)=F(d)+(1-F(d))c
\]

이고, incumbent 대비 이득은

\[
G(d)=\{F(H)-F(d)\}-(1-F(d))c.
\]

따라서 origin에서 `F(H)>c`였다는 사실만으로 완료 시점에도 유지보수가 유리하다고 할 수 없다. prefix 중 실패한 자산에는 뒤늦은 maintenance가 이득을 만들지 못한다. 실제 완료시각이 H 이후이면 양 정책 모두 새 action을 실행하지 않는다. 평가에서도 prefix를 H까지로 잘라 원래 목적 horizon 이후의 failure를 추가하지 않는다.

#### 완료 검사의 알고리즘

각 case/method/threshold에 대해 최초로 interval이 결정을 확정한 row를 선택한다. 끝까지 unresolved이면 마지막 row까지의 실제 비용을 기록하고 전환하지 않는다. interval 상한이 c 미만이어서 operate가 선택되면 incumbent를 계속하므로 정책 전환이 없다.

초기 interval 하한 L이 c보다 큰 replace 후보에 대해 verification budget `.02`초와 commit budget `.0001`초를 사전 할당한다. 물리 시간 단위당 초를 s라 두면 완료 상한은

\[
d_{\mathrm{bound}}
=\frac{t_{\mathrm{refine}}+.02+.0001}{s}.
\]

`d_bound >= H`이면 completion policy는 거부한다. 그렇지 않으면 `F(d_bound)`를 실제로 계산하고

\[
L_{\mathrm{remaining}}
=\max\left(0,\frac{L-F(d_{\mathrm{bound}})}{1-F(d_{\mathrm{bound}})}\right)>c
\]

일 때만 전환을 준비한다. 모든 CDF 호출은 수치 posterior 계산을 새로 수행한다. evaluator가 미리 계산한 `F(H)`나 실제 완료시점의 remaining risk를 정책이 읽지 않는다.

verification 및 commit 기록 작업의 실제 CPU 시간을 측정한다. 어느 단계든 할당 예산을 넘으면 양 비교 정책을 공통 abort하고 sunk 시간을 기록한다. commit은 실제 maintenance actuator가 아니라 결정 기록을 생성하는 CPU 작업이다. 현장 actuation latency가 추가되면 이 실험의 budget과 모델을 다시 정의해야 한다.

정상 종료하면 실제 `d <= d_bound`이고 F는 단조다. 정확한 initial lower bound 및 정확한 CDF를 가정하면 `F(H) >= L`, `F(d) <= F(d_bound)`로부터 실제 conditional remaining risk가 위의 transformed lower보다 크거나 같다. 따라서 승인된 전환은 같은 prefix를 가진 incumbent보다 기대 operational cost를 증가시키지 않는다.

현재 구현의 PHT interval과 CDF는 수치 계산이며 outward-rounded 물리적 진실 보장이 아니다. 이 논리를 기계 장비의 formal safety guarantee로 옮기지 않는다.

#### 지연 스트레스와 비용의 분리

물리 시간 단위당 초는 `[1, .01, .001]`로 사전에 고정한다. refinement의 저장된 실제 `cumulative_seconds`를 이 scale로 변환한다. 임의의 gain decay나 사후 조정된 위험 감소율을 붙이지 않는다. 빠른 scale에서는 동일 CPU 시간이 더 큰 물리 노화를 의미한다.

이 실험은 operational cost만 비교한다. CPU 자원의 금전 비용, 다른 작업의 기회 비용, scheduler의 전체 경제성은 별도 `clock.py` 실험에서 다룬다. 안전한 continuation 승인과 양의 net computation value는 다른 주장이다.

`evaluator_seconds_excluded_from_policy_delay`는 정책 결정이 완료된 뒤 실제 prefix probability와 operational cost를 계산한 시간이다. 이 값은 알고리즘이 이용한 정보나 decision latency에 섞지 않는다.

모델 checkpoint 복원은 replay 준비 단계다. 실제 verification 시간은 메모리에 적재된 모델과 수치적분 코드를 사용하는 호출 시간으로 해석한다. 프로세스의 cold start, 모델 파일 전송, 장비 통신 비용까지 포함한 현장 latency 측정은 아니다.

이 문서에서 CPU 작업시간이라 부른 값은 `perf_counter`로 측정한 호스트 경과시간이다. 순수 프로세스 CPU 사용시간을 뜻하지 않는다. Replay의 물리 지연에는 이 실제 경과시간을 사용한다.

#### 결과 수와 해석

기본 실행은 여섯 posterior case, 세 refinement 방법, 세 threshold, 세 physical scale로 162개 반복 비교 행을 만든다. 고유 데이터 replication은 세 개이고 고유 선택 case는 여섯 개다. 162행을 독립 표본 162개처럼 사용한 유의성 주장은 하지 않는다.

각 scale/method에 unresolved, 완료 상한 deadline, 실제 deadline, verification overrun, commit overrun, stale harmful switch, completion harmful switch를 따로 집계한다. `delay_trials.csv`와 JSON에는 같은 prefix failure, 살아 있는 확률 질량, 조건부 remaining failure, 두 정책의 비용과 이득이 모두 있다. 보수적인 `.02`초 검증 budget 때문에 유익한 switch를 놓칠 수도 있다.

순수 계약 테스트에서는 uniform RUL CDF를 사용해 origin에서는 유리하지만 계산 후에는 해로운 stale maintenance의 반례를 확인한다. 별도 테스트는 scalar CDF 검사, common prefix identity, normal approval, verification overrun, commit overrun, deadline, operate continuation, 최초 resolve 선택과 unresolved의 마지막 비용을 확인한다. 실제 여섯 PHT case에서 harmful switch가 관측되지 않더라도 이 반례의 가능성과 실제 관측된 빈도를 구분한다.

#### 해석 제한

같은 고정 learned clock과 generator-uniform oracle prior를 사용한다. clock 학습 불확실성, prior 오지정, 누락된 물리 법칙 및 새로운 센서 관측으로 인한 posterior 갱신은 포함하지 않는다. 계산 중 추가한 정보는 완료시점 생존 조건이다. 수치 posterior에서 얻은 무해성 결과와 현실의 조건부 안전성을 동일시하지 않는다. 공식 결과는 최종 공통 실행의 `results/v2/delay/summary.json`을 사용한다.

#### 최종 실행 결과

수치적분이 수정된 최종 PHT trace를 사용해 여섯 case의 162개 반복 비교를 완료했다. 모듈 내부 실행시간은 `.578`초였다. 아래 값은 `summary.json`과 `delay_trials.csv`의 최종 결과이며 이전 개발 smoke를 포함하지 않는다.

각 scale에는 여섯 case, 세 refinement 방법, 세 maintenance cost가 포함된 54개 행이 있다. 표의 unresolved는 초기 interval의 상태이고 deadline은 실제 시간의 상태이므로 두 항은 중복될 수 있다. 이 수를 서로 더해 새로운 표본 수로 만들면 안 된다.

| 물리 시간 단위당 초 | 반복 행 | 초기 unresolved | 완료상한 / 실제 deadline | 검증 / commit overrun | Stale / completion 전환 | Stale / completion harmful | 두 정책의 동일한 평균 gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 54 | 50 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 | 0.00600765 |
| .01 | 54 | 50 | 54 / 54 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| .001 | 54 | 50 | 54 / 54 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |

Scale 1에서 방법별 결과는 다음과 같다. 여기의 평균 gain 역시 서로 다른 threshold를 포함한 선언된 scenario 평균이며 모집단 성능 추정이나 독립 반복의 confidence interval로 해석하지 않는다.

| Refinement 방법 | 반복 행 | 초기 unresolved | Operate 결정 | Replace 전환, 양 정책 동일 | 평균 gain, 양 정책 동일 | 평균 측정 완료시간, 초 |
|---|---:|---:|---:|---:|---:|---:|
| Axis box | 18 | 18 | 0 | 0 | 0 | 0.70309 |
| Joint | 18 | 17 | 1 | 0 | 0 | 0.60345 |
| Event-aligned box | 18 | 15 | 2 | 1 | 0.01802294 | 0.57420 |

유일한 실제 replace 전환은 `seed202_nonlinear_clock_unit35`, event-aligned box, cost `.2`였다. 95개 cell에서 최초로 하한 `0.20060497`이 cost를 넘었고 refinement 시간은 `.748463`초였다. 검증은 `.000847`초, commit 기록은 약 `.00000104`초가 걸려 실제 완료시각은 `.749311` PHT 시간이었다. Completion 상한 `.768563`까지의 posterior failure probability가 0이었으므로 transformed lower는 그대로 `0.20060497`이었다. 두 정책 모두 전환했으며 horizon 위험 `.52441299`에서 maintenance 비용 `.2`를 뺀 operational gain은 `.32441299`였다.

Initial interval의 reference 포함 위반, 저장된 reference와 재계산 CDF의 불일치, CDF 단조성 위반, 공통 prefix 비용 identity 위반은 0이었다. Deadline 또는 overrun 이후 completion 전환도 없었다. Verification/commit overrun을 거부하는 분기는 계약 테스트에서 확인했으며, 실제 162행에서는 overrun 자체가 발생하지 않았다.

##### 이 결과가 지지하는 범위

실제 최종 trace에서 stale와 completion 정책의 harmful switch는 모두 0이었고 operational gain도 동일했다. 따라서 이 162행으로 completion verifier가 harmful switch를 줄였거나 비용을 개선했다고 주장할 수 없다. Scale 1에서는 대부분 unresolved였고 유일한 replace 후보의 prefix failure probability가 0이었다. 빠른 두 scale에서는 모든 행이 이미 H를 넘어서 공통 deadline 규칙만으로 전환이 중단됐다. 이번 workload는 두 정책의 차이가 실제로 드러나는 잔여위험 경계를 충분히 포함하지 않았다.

Uniform RUL 계약 반례는 다른 의미를 가진다. 그 반례에서는 `F(H)=.7`, maintenance cost `.4`라서 초기에는 replace가 유리하지만, 긴 공통 prefix 후에는 조건부 remaining risk가 `.4`보다 작아져 stale 전환이 해롭다. Completion 검사는 이를 거부한다. 이는 잘못된 stale 결정이 가능하다는 논리적 반례와 구현 분기 검증이다. 실제 PHT trace에서 그 개선 효과를 관측한 것으로 집계하지 않는다.

그럼에도 static posterior 계산의 해상도와 실제 완료시점 사이의 관계를 측정된 trace로 연결하고, 공통 prefix를 보존한 비용 비교, deadline, unresolved, overrun을 구분하는 경로는 완성됐다. 후속 성능 실험은 이 연결을 그대로 유지하면서 잔여위험의 결정 경계를 포함하는 별도 workload를 사전에 정의해야 한다. 이번 결과를 본 뒤 scale이나 threshold를 바꿔 성공 사례를 만들어 최종 표에 섞지 않았다.

| Static trace 출처 | 반복 행/고유 사례 | 확정 행 | 잘못 확정 | 끝까지 평균 초 | 최초확정/종료 평균 초 |
| --- | --- | --- | --- | --- | --- |
| order_integration | 24/12 | 24 | 0 | 0.033762 | 0.011578 |
| pht | 54/6 | 4 | 0 | 0.628774 | 0.627126 |

Static replay는 끝까지 생성한 trace에서 최초 결정 확정 시점을 평가한 것이다. 실제 online NN이 미래 runtime을 예측하고 계획한 closed-loop 시스템이라고 주장하지 않는다. Delay 실험의 conditional survival도 선언된 고정 posterior 안의 계산이며 실장비 제어가 아니다. 두 연결은 각 모듈의 출력 계약이 실제 소비 가능하다는 점을 검증한다.

## 10. 참신성에 대한 수정된 평가

선행연구가 있는 조각을 결합했다는 이유만으로 새로운 이론이나 알고리즘을 입증할 수 없다. 이번 결과가 뒷받침하는 주장을 다음처럼 좁히는 것이 타당하다.

| 방향 | 그 자체로 새롭다고 할 수 없는 부분 | 이번에 실제 검증한 부분 | 추가로 필요한 증거 |
| --- | --- | --- | --- |
| PHT | 양수 time warp, profile LS, Bayesian averaging | 관측-only 공유 clock, connected/disconnected 식별성, 미래-only shift의 상쇄 진단 | 원 LSTM·실데이터, 새로운 식별 정리와 유효 운용범위 |
| PDE | Residual loss, a posteriori bound, Newton/adjoint | 참해 없는 signed error-change, exact endpoint 산술, frozen envelope의 한계 | 더 큰 PDE, 인증 비용을 포함한 실용적 우위 |
| UQ | Active observation, expected value of information | 첫 도달·불가능성·진단 duration·actual budget과 고정-task 계약 | 복잡한 censoring, learned planner의 rank-cost 대비 반복 우위 |
| Vision | Weighted target shrinkage, geometry fusion, split CP, graph NMS | 완전한 factor 통제, bias 실패, 최종 CP와 point NMS 분리, learned endpoints | 실제 이미지 검출기의 calibration·scene-level 검증 |
| 추론 | Fractional decision을 N−cZ 부호로 변환 | 공통 mass와 evidence, bundle complementarity, event refinement의 실제비용 | 열거 불가능한 규모에서의 정확도·비용 Pareto 개선 |
| Clock | Metareasoning, robust expected value, conformal 보정 | 필터+실제 overhead, expensive no-op, 완료 후 생존 조건부 판정 | 알 수 없는 runtime law, online multistep planning과 field constraints |

논문 기여로 발전시키려면 네 가지를 분리하는 편이 설득력이 높다. 첫째, 학습 모듈이 만드는 후보와 검증기가 보장하는 계약을 명확히 한다. 둘째, 정확한 물리가 주어졌을 때의 직접 해법을 유지한다. 셋째, 오지정·미관측 부하·sensor bias·실제 계산 지연에서 어느 계약이 유지되고 어느 성능 이득이 사라지는지 보여준다. 넷째, 새 정리의 가정과 empirical success 범위를 일치시킨다. 이번 실험만으로 최초성이나 실사용 준비 완료를 선언하지 않는다.

## 11. 우선순위와 적용 결정

PHT는 모든 파라미터를 NN으로 대체하기보다 공유하는 미지의 clock 또는 physics discrepancy를 학습하고, 개체별로 식별 가능한 작은 파라미터는 직접 추정하는 방향을 유지한다. 관측 load graph가 끊기거나 미래 load가 범위 밖이면 오차 상쇄를 성공으로 해석하지 않는다. Posterior는 prior misspecification과 clock uncertainty를 분리해 확장해야 한다.

PDE는 signed certificate를 유지하되 coarse/Newton보다 느린 작은 문제에서는 direct solver를 사용한다. 다음 확장은 더 큰 sparse PDE에서 이미 필요한 auxiliary solve를 재사용해 인증의 추가 비용을 줄이는 것이다. 단순히 error upper bound만 줄이는 규칙으로 되돌아가지 않는다.

UQ는 first-hit와 feasibility gate를 기본값으로 두고 rank-cost를 강한 기준으로 유지한다. Rollout이 유용한 정보 구조를 가진 상태를 관측 특징으로 구분할 수 있을 때만 복잡한 planning을 추가한다. Planner의 계산시간까지 목적함수에 포함한 평가가 다음 단계다.

Vision은 geometry의 신뢰도를 model input에 반영하고 bias stress에서 통과하는 정책만 연구 대상으로 유지한다. Final box calibration은 필수이나 nominal calibration을 shift에 그대로 적용하는 것은 승인하지 않는다. Sparse NMS의 amortization 이득과 dense graph의 손해를 deployment 조건으로 분리한다.

통합과 clock은 작은 exact 계산이 가능하면 그 기준을 우선한다. LP나 NN의 복잡도가 필요해지는 규모, branch coupling, simulator 비용을 먼저 제시해야 한다. 조회당 selector 비용을 지운 no-op이나 오래된 state에서의 검증으로 이득을 만들어내지 않는다.

## 12. 검증 과정에서 수정한 오류와 보존한 음성 결과

최종 결과 전에 발견한 수치·계약 결함은 수정하고 다시 검증했다. PHT global quadrature의 고장확률 전이 누락, extreme-log-evidence 정규화, adaptive API의 duplicate evidence 검사, clock latency 단조성 조건, 최종 box 좌표 산술의 보수적 rounding을 포함한다. 이는 성능이 좋아지는 설정을 test에서 선택한 것과 구분한다. 미래-only shift와 실제 모듈 연결은 탐색적 설계 확장으로 protocol amendment에 기록했다.

수정 전 PHT 고장확률 수치를 안정된 posterior 결과로 유지하지 않았다. Geometry bias에서의 성능 악화, shift coverage 실패, 승인되지 않은 risk gate, direct solver보다 느린 인증, 작은 exact enumeration 대비 비용, 미확정 posterior 경계는 최종 분석에 남겼다. 기존 release의 유효한 구현과 결과는 덮어쓰지 않았다.

테스트는 코드의 특정 계약을 검산하는 증거다. 테스트 수가 모든 가능한 입력의 수학적 증명이나 실세계 안전성을 대신하지 않는다. Exact rational PDE certificate, stored-LP certificate, numerical posterior enclosure, finite-sample marginal coverage, empirical NN accuracy를 구분했다.

## 13. 파일과 재현 방법

코드 묶음에는 기존 source·tests·release, 신규 pht_abc_pinn_v2와 tests_v2, protocol_v2.json, 상세 방법론 docs_v2, 최종 results/v2와 checkpoints, raw CSV/NPZ, 실행 로그, hash manifest가 들어 있다. 모델 파일만 제공한 결과가 아니며 실제 숫자를 다시 계산할 입력·seed·정규화 정보도 보존한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests_v2 -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v2.run --out results/v2_reproduced --seeds 101 202 303
```

Bridge와 delay는 같은 output root의 PHT checkpoint를 소비하므로 전체 runner 순서를 유지한다. 실험의 accuracy 값은 deterministic seeds로 재현되도록 설계했지만 실제 timing을 feature나 deadline에 넣는 clock/delay의 결정 결과는 호스트 속도에 따라 달라질 수 있다. 이를 재현 실패로 숨기지 않고 latency-sensitive protocol의 특성으로 기록한다.

## 14. 외부 참고 근거

아래는 원 방법의 정체성과 관련 기술을 확인하는 주요 1차 자료다. 이 목록은 체계적인 전 세계 novelty search가 아니며 특정 논문의 초록만으로 세부 정리가 같다고 단정하지 않았다.

- [R1] Bae, J. and Xi, Z. Learning of physical health timestep using the LSTM network for remaining useful life estimation. Reliability Engineering and System Safety, 2022. https://doi.org/10.1016/j.ress.2022.108717
- [R2] Bae, J. and Xi, Z. Probability-Based Bounding Box With Confident Object Localization for Autonomous Navigation. ASME IDETC-CIE, 2024. https://doi.org/10.1115/DETC2024-143485
- [R3] Golub, G. H. and Pereyra, V. The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate. SIAM Journal on Numerical Analysis, 1973. https://epubs.siam.org/doi/abs/10.1137/0710036
- [R4] Fanaskov, V., Rudikov, A., and Oseledets, I. Neural functional a posteriori error estimates. 2024. https://arxiv.org/abs/2402.05585
- [R5] Parsaee, A., Jiang, B., Friggstad, Z., and Greiner, R. Budget-constrained Active Learning to Effectively De-censor Survival Data. 2025. https://arxiv.org/abs/2510.12144
- [R6] Timans, A., Straehle, C.-N., Sakmann, K., and Nalisnick, E. Adaptive Bounding Box Uncertainties via Two-Step Conformal Prediction. ECCV, 2024. https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/12292_ECCV_2024_paper.php
- [R7] Maurer, A. and Pontil, M. Empirical Bernstein Bounds and Sample Variance Penalization. COLT, 2009. https://arxiv.org/abs/0907.3740
- [R8] Si, K.-S. 외. Accelerating Non-Maximum Suppression: A Graph Theory Perspective. 2024. https://arxiv.org/abs/2409.20520
- [R9] Hay, N., Russell, S., Tolpin, D., and Shimony, S. E. Selecting Computations: Theory and Applications. UAI, 2012. https://proceedings.mlr.press/r10/hay12a.html
- [R10] Candès, E. J., Lei, L., and Ren, Z. Conformalized Survival Analysis. https://arxiv.org/abs/2103.09763

표의 실험 숫자는 외부 논문의 값이 아니라 본 release의 실제 결과에서 생성했다. 각 절의 결과 파일이 그 숫자의 직접 근거다.

[R1]: https://doi.org/10.1016/j.ress.2022.108717
[R2]: https://doi.org/10.1115/DETC2024-143485
[R3]: https://epubs.siam.org/doi/abs/10.1137/0710036
[R4]: https://arxiv.org/abs/2402.05585
[R5]: https://arxiv.org/abs/2510.12144
[R6]: https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/12292_ECCV_2024_paper.php
[R7]: https://arxiv.org/abs/0907.3740
[R8]: https://arxiv.org/abs/2409.20520
[R9]: https://proceedings.mlr.press/r10/hay12a.html
[R10]: https://arxiv.org/abs/2103.09763
