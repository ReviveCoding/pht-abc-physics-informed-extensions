# PHT·ABC physics-informed 확장: 구현 및 초기 실험

릴리스 0.1.0. 결과 작성일 2026-11-24, America/New_York 기준.

## 1. 완료한 범위와 핵심 판단

검토한 여섯 방향의 실행 가능한 구현, 합성 데이터 초기 실험, 재현 자료를 완료했다. 최종 순차 실행에서 모든 모듈이 완료되었고 47개 검증 테스트가 통과했다. 총 실행 시간은 82.726초였다. 학습 가중치, 정규화 계수, 개별 예측, 정책별 결과, 계산 비용, 재현 seed를 함께 저장했다.

이번 결과는 방향별로 다르다. PDE의 제한된 spectral family에서는 물리 학습과 adjoint 방향 보정의 오차 감소가 확인되었다. 비전에서는 물리 손실이 합성 분포 이동에서 도움이 되었고, 선언한 박스 보정 family의 NMS 갱신은 정확한 전체 계산과 일치했다. PHT의 NN은 단순 물리 최소제곱을 넘지 못했고, 학습 계산 스케줄러도 평균값 근사를 넘지 못했다. UQ의 적응 관측은 단순 rank-cost와 거의 같았으며, 통합 flow LP는 확률 폭을 조금 줄였지만 결정 확정 수를 늘리지 못했다.

| 방향 | 실제 구현 | 초기 실험의 결론 |
|---|---|---|
| PHT | 건강 좌표 MLP, 물리 readout MLP, 결합 posterior 경계 | NN 우위 없음. 별도의 posterior 모형에서는 coarse cell의 결합 경계가 더 유용 |
| PHT-clock | 지연·비용·공통 정책을 반영한 유한 평가와 학습 스케줄러 | 안전한 전환 구현. 학습 스케줄러의 순성능 우위 없음 |
| ABC-PDE | hard BC coefficient NN, 고정 보정 범위, adjoint 선택, 비선형 반례 | 제한된 모형에서 보정 효과 확인. 직접 해법이 더 빠르고 정확 |
| ABC-UQ | 고정 score, 수동 reveal oracle, 관측 기간·예산 정책 | pathwise 계약 확인. 생존모형 정책의 추가 이득은 매우 작음 |
| ABC-vision | ABC NN, 관측 가능한 카메라 물리 손실, NMS 갱신, fresh gate | 분포 이동에서 물리 손실 이득. 단순 기하학은 여전히 강한 기준 |
| 통합 | 순서 prior 정규화, 단일 evidence, 상태 구간, flow LP | 정규화·공통 질량 보존. 작은 실험에서 효율 우위 없음 |

PHT, clock, PDE, vision에는 실제로 학습한 NN이 있다. UQ는 고정된 score와 알려진 생존모형을, 통합은 알려진 물리식과 유한 θ·순서 모형을 사용했다. 여섯 모듈을 하나의 학습된 end-to-end 시스템으로 결합한 실험은 수행하지 않았다. 이는 서로 다른 연구 구성요소의 초기 구현 릴리스다.

근거: `results/release/all_results.json`의 여섯 `experiments`, `run_metadata.json`, `verification.log`.

## 2. 공통 실험 설계와 재현 조건

### 2.1 학습과 평가의 분리

NN 초기화 seed는 11, 29, 47이다. PHT·PDE·vision에서 세 초기화는 동일한 독립 생성 시험 집합을 공유한다. 따라서 표의 seed 표준편차는 초기화·최적화 변동이며, 세 번의 독립 모집단 실험이나 일반화 성능의 신뢰구간이 아니다. 결정론적 기준법의 표준편차 0도 불확실성이 없다는 뜻이 아니다.

| 모듈 | 학습 | 검증 | 시험 및 추가 검증 |
|---|---|---|---|
| PHT | 독립 개체 480 | 160 | ID 500, 하중 이동 500 |
| Clock | 문제 600, 문제당 계산 후보 4 | 문제 150 | 문제 240, 고정 모형 2, 후보별 결과 3 |
| PDE | noisy label 96, 물리 입력 640 | 160 | ID 400, μ 이동 400 |
| Vision | 객체 800 | 256 | ID 1,024, 이동 1,024, 별도 gate scene 4,096 |
| UQ | 새 NN 학습 없음 | 정책 조정용 시험값 사용 없음 | 독립 코호트 1,200, 코호트당 calibration 39 + test 1 |
| 통합 | 새 NN 학습 없음 | 해당 없음 | 독립 관측 생성 3개, 각 grid 3개, 방법 3개 |

PHT·clock·vision은 학습 중 검증 손실로 checkpoint를 선택했다. PDE는 고정된 1,100 step을 사용했고, 시험값으로 checkpoint를 고르지 않았다. 정규화 계수는 학습 자료로만 계산했다. 구현 단계에서 관찰한 결과와 같은 설정을 다시 실행한 탐색적 실험이며, 사전등록 연구나 새로운 독립 재현 연구라고 주장하지 않는다.

### 2.2 실행 환경과 비용

실제 환경은 Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0이다. GPU나 외부 딥러닝 프레임워크 없이 tanh MLP와 Adam을 NumPy로 구현했다. 공통 NN의 역전파는 전 파라미터 유한차분과 비교했고, 실제 loss 감소와 저장·복원 후 예측 일치를 확인했다.

BLAS 관련 thread 설정을 1로 고정한 최종 순차 실행 시간은 다음과 같다.

| 모듈 | 전체 실행 초 |
| --- | --- |
| pht | 3.795 |
| clock | 2.080 |
| pde | 1.659 |
| uq | 70.138 |
| vision | 4.055 |
| integration | 0.642 |

이 시간은 각 모듈의 학습, 평가, 파일 기록 등을 포함한 실행 시간이다. 세밀한 연산별 시간은 원시 결과에 별도로 있다. 호스트 부하를 통제한 반복 성능 시험은 아니므로, 초 단위 차이나 작은 속도비를 일반적인 하드웨어 성능으로 해석하지 않는다.

UQ의 반복 replay가 전체 실행 시간의 대부분을 차지한다. Clock의 시뮬레이션 물리 지연과 실제 CPU 추론 시간은 별도 양이다. 이를 혼합해 실제 제어 deadline을 검증했다고 주장하지 않는다.

## 3. PHT: 건강 좌표 학습과 결합 posterior 경계

### 3.1 구현한 물리 좌표

원 PHT 논문은 LSTM으로 센서 정보에서 physical health timestep을 학습하고 RUL 추정에 사용하는 방법을 제시한다. 이번 구현은 그 원래 LSTM과 실데이터 실험을 재현한 것이 아니라, 물리 좌표와 물리 readout을 분리해 확인하는 작은 MLP 실험이다. [R1](https://doi.org/10.1016/j.ress.2022.108717)

생성 모형은 다음과 같다.

\[
a(\ell)=\exp(0.7\ell),\qquad
\tau(t)=\int_0^t a(\ell(s))\,ds,\qquad
d(t)=d_0+k\tau(t).
\]

`a(0)=1`과 `τ(0)=0`을 고정하고, 알려진 clock 아래에서 초기 손상과 손상률을 추정한다. clock과 동역학을 동시에 임의로 학습해 생기는 비식별성을 이번 모형 안에서는 허용하지 않았다. 미래 하중은 알려진 상수 계획으로 주어지고, failure threshold까지의 잔여 시간을 계산한다.

시간 입력 NN, 건강 좌표 입력 NN, 물리 readout NN, 같은 물리를 이용하는 최소제곱을 비교했다. 물리 readout은 latent parameter를 예측하고 ODE를 구조적으로 만족하며, supervised RUL 손실에 센서 reconstruction 손실을 더한다. 건강 좌표 NN과 물리 readout NN은 함수 구조도 다르므로 그 차이 전체를 손실 가중치 하나의 효과로 해석할 수 없다.

시간변환 잔차의 계약도 검사했다.

\[
r_t=a r_\tau,\qquad
\int r_t^2dt=\int a\,r_\tau^2d\tau.
\]

잘못된 무가중 적분은 clock 배율 1, 10, 100에서 1, 0.1, 0.01로 줄었지만, 올바르게 변환한 물리 잔차는 모두 1이었다. 좌표를 바꾸는 것만으로 물리 오차가 줄었다고 판정하는 실패를 차단했다.

### 3.2 실제 학습 결과

표의 ±는 세 NN 초기화의 표준편차다. 최소제곱은 같은 시험 자료에서 한 번 평가했다.

| 방법 | ID RUL RMSE | 하중 이동 RUL RMSE |
| --- | --- | --- |
| 시간 입력 MLP | 2.491595 ± 0.033339 | 2.212725 ± 0.210963 |
| 건강 좌표 MLP | 2.491194 ± 0.067260 | 2.773873 ± 0.755984 |
| 물리 readout MLP | 2.680839 ± 0.058546 | 2.435550 ± 0.295528 |
| 물리 최소제곱 | 2.356359 ± 0.000000 | 0.756098 ± 0.000000 |

이번 설정에서 NN 우월성은 확인되지 않았다. 건강 좌표만 바꾼 NN은 하중 이동에서 더 나빴다. 물리 readout NN도 물리 최소제곱보다 좋지 않았다. 생성식과 정확히 일치하는 단순 물리 추정량이 매우 강한 조건이라는 점을 함께 기록한다.

물리 readout의 ODE 잔차가 약 10의 −33승 수준인 것은 hard 구조를 구현했다는 검산 결과다. latent parameter와 RUL의 정확성을 보장하지 않는다. ID와 이동 조건은 RUL 자체의 분포도 다르므로, 두 열의 절댓값만으로 어느 조건이 더 쉽거나 어렵다고 결론짓지 않는다.

근거: `pht/pht_metrics_by_seed.csv`, `pht/pht_predictions.csv`, `pht/pht_training.json`. 경로는 모두 `results/release` 아래다.

### 3.3 결합 경계의 별도 검증

이 부분은 학습된 RUL NN과 별개의 참조 모형 실험이다. θ∈[0,1]의 uniform prior, Gaussian 관측, threshold failure의 posterior를 Gaussian CDF 비율로 계산하고, 그 값을 구간 경계와 비교했다.

Gaussian likelihood의 셀 내부 최대·최소를 해석적으로 찾고 Decimal 방향 반올림을 사용했다. 부호가 있는 support 계산에 셀 prior 질량의 양방향 오차를 반영했다. 유한 표본의 convex hull을 외부 경계로 간주하지 않았다.

| 셀 수 | Box 폭 | Joint 폭 | Box 결정 확정 | Joint 결정 확정 |
| --- | --- | --- | --- | --- |
| 2 | 0.845559 | 0.745303 | 7/96 | 27/96 |
| 4 | 0.567370 | 0.453579 | 36/96 | 54/96 |
| 8 | 0.288970 | 0.255207 | 66/96 | 70/96 |
| 16 | 0.146285 | 0.136831 | 82/96 | 82/96 |
| 32 | 0.073285 | 0.070838 | 90/96 | 90/96 |

확률 모형 48개에 교체 비용 두 개를 적용한 96개 결정 상황을 평가했다. 다섯 cell budget과 두 방법을 합한 960행 모두 기준값을 포함했고 잘못 확정한 결정은 없었다. 비용만 다른 중복을 제외하면 서로 다른 경계 계산은 480개다. 이것은 임의의 새 모형에 대한 성공률 추정이 아니다.

셀 4개에서 결합 경계는 결정 확정을 36/96에서 54/96으로 늘렸으나, 셀 32개에서는 두 방법 모두 90/96이었다. 동일한 셀 수가 정확히 동일한 계산량을 뜻하지도 않는다. 셀 4개 기준 likelihood 평가점 평균은 box 6개, joint 7개이며 실제 계산 시간도 기록했다.

구성한 두 셀 반례에서는 같은 prior 질량을 갖는 첫 셀이 (L, loss)=(1,0), 둘째 셀이 (x,1−x), 0≤x≤1이다. 결합 위험은

\[
R(x)=\frac{x(1-x)}{1+x},\quad
\max_xR(x)=3-2\sqrt{2}\simeq0.171573.
\]

독립 상자는 존재하지 않는 (L, loss)=(1,1) 조합을 허용해 상한 0.5를 만든다. 반대로 끝점의 (L, L·loss) 표본 hull은 상한을 잘못 0으로 만든다. 교체 비용 0.2에서는 진짜 외부 결합 경계가 운전 결정을 가능하게 하지만, 표본 hull은 유효한 인증이 아니다.

적응 refinement trace 24개도 저장했지만, `exp_points`는 각 회차의 bound 평가점 수다. 이전 회차와 cell 선택 비용을 누적한 값이 아니므로, 이 trace로 end-to-end 계산 절감을 주장하지 않는다. 이번 posterior 결과는 RUL NN의 uncertainty calibration이나 예측 오차 인증을 의미하지 않는다.

## 4. PHT-clock: 계산 중 경과하는 물리 시간

### 4.1 의사결정과 구현 범위

문제마다 계산 후보 4개 또는 계산하지 않기를 선택한다. 계산 후보마다 세 결과와 고정 모형별 결과 확률이 알려져 있다. 완료시간은

\[
T_{\rm end}=T_{\rm search}+T_{\rm verify}+T_{\rm commit}.
\]

실행 중에는 같은 incumbent prefix를 유지한다. 기한 안에 완료되고, 이미 실행한 prefix와 호환되며, 완료시점의 조건부 개선량이 모든 고정 모형에서 비음수일 때만 continuation을 바꾼다. 계산 비용은 별도로 차감한다. 한 계산만 선택하는 유한 정책군에서 정확히 평가한 순개선량을 NN target으로 사용했다.

계획과 실행의 동시 진행, 계산 중 deadline 소진은 기존 metareasoning 연구와 연결되는 문제다. 이번 구현이 이 개념 자체를 새로 제안한다고 주장하지 않는다. [R3](https://www.cs.unh.edu/~ruml/papers/cope-aaai-23.pdf)

### 4.2 실제 결과

| 방법 | 평균 최악 모형 순개선 | 열거 기준 대비 regret | 순개선 음수 | 유해 전환 |
| --- | --- | --- | --- | --- |
| 추가 계산 없음 | 0.000000 | 0.132975 | 0.00% | 0 |
| 개선량/시간 | 0.116747 | 0.016229 | 21.67% | 0 |
| 평균값 독립 근사 | 0.126222 | 0.006754 | 4.58% | 0 |
| 학습 스케줄러 | 0.125145 | 0.007831 | 15.83% | 0 |
| 완료시간을 반영한 유한 열거 | 0.132975 | 0.000000 | 0.00% | 0 |

학습 정책은 240개 시험 문제를 세 seed로 평가했다. 720개의 seed·문제 행에서 15.83%가 계산 비용을 포함하면 음수 개선이었다. 유해한 continuation 전환이 없다는 성질과 계산을 시작하는 것이 이득이라는 성질은 다르다. 안전한 전환 gate가 잘못 선택한 계산의 비용까지 없애지는 않는다.

공통 무작위 계산 선택을 허용하는 LP oracle의 평균 최악 모형 순개선량은 0.134237이다. 결정론적 정책보다 더 넓은 정책군이므로 별도 기준으로 기록한다. 모형마다 다른 정책을 사후 선택하는 방식으로 이 값을 계산하지 않았다.

### 4.3 반례와 비용

평균 runtime과 평균 gain이 같은 A/B 계산을 구성해, 기한 안에 실제로 사용할 수 있는 개선이 각각 0과 0.4가 됨을 확인했다. runtime과 gain의 상관을 제거하면 둘을 구별하지 못한다.

탐색 0.04, 검증 0.05, commit 0.01, 초기 개선 0.08, 시간당 개선 감소 1인 예에서는 탐색 종료 검증값이 +0.04이지만 실제 반영시점 개선은 −0.02다. 완료시점 검증은 이 전환을 거부했다.

Blocking wait도 별도 함수로 구현했다. 실패 확률 0.3, 실패 손실 1이면 나머지 결과가 아무리 좋아도 기다림 비용 하한은 0.3이다. 즉시 교체 비용 0.2보다 유리하다고 인증할 수 없다. 실패, 살아 있는 timeout, 살아 있는 완료를 서로 겹치지 않는 분기로 계산했다.

현재 NN은 각 결과의 확률·runtime·gain·decay를 모두 입력으로 받는다. 알려진 작은 모형을 빠르게 근사 평가하는 실험이며, 이러한 모형 자체를 값싼 센서 정보로 학습하는 문제는 구현하지 않았다. 측정한 NN CPU 추론 시간은 따로 기록하지만 시뮬레이션 deadline이나 순개선량에 추가 차감하지 않았다. 계산 비용도 incumbent 실패와 무관하게 min(deadline, completion)까지 부과하는 명시적 관례를 썼다.

근거: `clock/clock_summary.json`, `clock/clock_policy_cases.csv`, `clock/clock_test_cases.json`.

## 5. ABC-PDE: 물리 NN과 안전한 방향 보정

### 5.1 연속 오차를 계산할 수 있는 문제

다음 네 개 sine mode의 타원형 PDE를 사용했다.

\[
-u''+\mu u=f,\quad u(0)=u(1)=0,\qquad
u_\theta(x)=\sum_{j=1}^{4}a_j\sin(j\pi x).
\]

5-32-32-4 NN은 μ와 forcing 계수 네 개를 받아 해의 계수를 예측한다. 구조적으로 경계조건을 만족한다. λ_j=(jπ)²+μ, residual 계수 r_j=λ_j a_j−f_j이며,

\[
\|u_\theta-u_{\rm exact}\|_{L^2}^2
=\frac12\sum_j(a_j-f_j/\lambda_j)^2.
\]

물리 학습은 label MSE에 알려진 PDE residual 손실을 더한다. μ는 학습·ID에서 [0,5], 이동 시험에서 [5,12]다. 물리 NN은 label 96개 외에 물리 입력 640개를 사용한다. 데이터 NN보다 제약 정보가 많고, 한 학습 step의 forward·backward 연산량도 같지 않다. 따라서 효과와 함께 실제 학습 비용을 기록했다.

보정 범위는 원래 NN 출력 주위 ±0.12/(jπ)²로 한 번 고정한다. 업데이트 후 범위를 다시 중심 이동하지 않는다. 한 번에 한 좌표, 최대 두 번 보정하며, residual 크기 순서와 실제 방향 이득 순서를 비교한다.

\[
\Delta E
=\frac12\sum_j\delta_j^2
+\sum_j\frac{r_j\delta_j}{\lambda_j}.
\]

이 식은 선언한 선형 spectral family에서 연속 제곱 오차 변화와 같다. 보정 인증 함수에 reference coefficient를 넘기지 않는다. 다만 이 작은 대각 문제에서는 residual/λ가 곧 오차 계수이므로, 이 사실 자체가 일반적인 고차원 adjoint 인증의 난도를 검증하는 것은 아니다.

### 5.2 실제 결과와 계산 비용

| 방법 | ID 평균 제곱 L2 오차 | 이동 평균 제곱 L2 오차 |
| --- | --- | --- |
| 데이터 NN | 1.1044476e-05 | 7.5361386e-05 |
| 데이터 NN + residual 선택 | 1.2210659e-06 | 2.4148845e-05 |
| 데이터 NN + adjoint 선택 | 4.4809936e-07 | 1.549421e-05 |
| 물리 NN | 2.9522263e-06 | 3.3981011e-05 |
| 물리 NN + residual 선택 | 4.0234933e-07 | 8.4293172e-06 |
| 물리 NN + adjoint 선택 | 4.8314217e-08 | 3.9108706e-06 |
| 직접 spectral 해법 | 0 | 0 |

물리 NN에 adjoint 보정을 두 번 적용했을 때 ID 평균 제곱 오차 감소율은 98.36%, 이동 조건은 88.49%였다. 실제 오차 변화와 인증식의 최대 차이는 2.17e-19였고, 승인한 보정의 오차 증가와 고정 범위 위반은 모두 0이었다.

직접 spectral 해법은 이 생성 family의 닫힌 해를 계산하므로 수치상 기준 오차가 0이다. 직접 해법이 NN+보정보다 빠르며, 직접 기준에 NN 학습·추론 비용을 얹지 않았다. 이 결과는 solver 가속의 근거가 아니다. NN과 기존 수치법의 정확도·비용을 함께 비교해야 한다는 점은 기존 비교 연구에서도 다뤄진다. [R5](https://arxiv.org/abs/2302.04107)

연속 오차 식을 사용할 수 있는 이유는 basis와 forcing이 명시된 유한 공간 안에 있기 때문이다. 임의의 PINN에서 collocation 점 몇 개의 residual 최대값을 계산해 연속 영역 인증으로 대체하지 않았다. 일반 PINN의 연속 residual 인증은 별도 검증 방법이 필요한 문제다. [R4](https://proceedings.mlr.press/v235/eiras24a.html)

### 5.3 비선형 실패와 signed tube

`u²−1=0`, 현재 u=0.1에서 Newton 제안은 δ=4.95, 새 값은 5.05다. 실제 제곱 오차는 0.81에서 16.4025로 증가한다. remainder를 버린 선형 식은 변화량 −24.5025를 반환해 잘못 승인한다. remainder를 포함하면 +15.5925로 바로잡혀 거부된다.

두 번째 예는 공간 부피가 1인 periodic 영역에서

\[
u_t-\kappa\Delta u+u+u^3=2,\qquad
u_{\rm exact}=1,\quad v=1-t,\quad \delta=\alpha t
\]

를 사용한다. 초기조건은 두 함수 모두 1이다. 실제 오차 변화는 (α²−2α)/3이다. 전역 norm 정보 E=1, M=12를 이용한 bound는 유용한 모든 양의 step을 거부할 수 있음을 구현했다.

signed error tube [−t,0]와 remainder tube [0,3t²−2t³]를 사용하면 adjoint의 부호를 유지해 이 예의 정확한 변화량을 회복한다. 시험한 유용한 α 여섯 개 0.1, 0.25, 0.5, 1, 1.5, 1.9에서 norm-only는 모두 거부했고 signed tube는 승인했다.

이 tube는 명시적으로 구성한 반례의 가정이다. 임의의 비선형 PDE에서 같은 tube를 자동 계산하는 알고리즘까지 구현한 것은 아니다. 수치 quadrature는 값 확인에 사용했고, 핵심 sign 관계와 오차 변화는 이 예의 해석식으로 확인했다.

근거: `pde_summary.json`, `pde_metrics.csv`, `pde_predictions.csv`, `tests/test_pde_uq.py`.

## 6. ABC-UQ: 고정 score와 예산 내 수동 관측

### 6.1 포함률의 기준을 고정하는 방식

고정된 lower predictor \(\widehat L_i\), 양의 scale s_i, prediction origin과 score version을 사용한다.

\[
S_i=\left[\frac{\widehat L_i-T_i}{s_i}\right]_+,\qquad
U_i(t)=\left[\frac{\widehat L_i-\min(T_i,C_i(t))}{s_i}\right]_+.
\]

수동 관측이 늘어나면 U_i(t)는 줄어들지만 모든 t에서 S_i 이상이다. k=ceil((n+1)(1−α))의 순서통계량 Q_t를 쓰고 k>n이면 +∞를 사용한다. 따라서 고정 test score에 대해 full-score conformal 사건이 모든 관측시점의 사건에 포함된다.

교환가능한 calibration/test score와 고정 origin 아래에서 이 경로별 포함관계는 marginal coverage를 지탱한다. test 생존에 조건부인 동적 RUL coverage나 predictor를 계속 바꾼 뒤의 coverage를 의미하지 않는다. 기존 survival conformal 연구와 비교할 때 관측·censoring·교환가능성 조건을 분리해야 한다. [R6](https://arxiv.org/abs/2103.09763)

`PassiveRevealOracle`만 숨은 수명에 접근한다. 정책에는 관측된 censor/event 시간, feature, 고정 score만 전달했다. predictor·score version·origin·cohort 변경은 거부하고, scale 양수와 예산을 검사한다. 저장한 전체 수명 replay는 평가 재현용이다.

### 6.2 paired 코호트 실험

각 코호트는 calibration 39개와 test 1개로 구성된다. 하나의 코호트 안에서 정책과 예산은 같은 생성 자료를 공유한다. 코호트 간에는 독립이며, 예산 단위는 개별 추가 관측 시간의 합이다. 여러 개체를 동시에 관측하는 실제 wall-clock 일정은 아니다.

| 예산 | 관측 정책 | Q≤0.8 성공 | 포함률 | 포함률 Wilson 95% | 평균 최종 Q |
| --- | --- | --- | --- | --- | --- |
| 6 | random | 1111/1200 | 1168/1200 = 97.33% | [96.26%, 98.10%] | 0.79354 |
| 6 | rank_cost | 1155/1200 | 1160/1200 = 96.67% | [95.49%, 97.54%] | 0.77566 |
| 6 | adaptive_survival | 1156/1200 | 1160/1200 = 96.67% | [95.49%, 97.54%] | 0.77556 |
| 9 | random | 1197/1200 | 1133/1200 = 94.42% | [92.97%, 95.58%] | 0.72919 |
| 9 | rank_cost | 1197/1200 | 1133/1200 = 94.42% | [92.97%, 95.58%] | 0.72539 |
| 9 | adaptive_survival | 1197/1200 | 1132/1200 = 94.33% | [92.88%, 95.51%] | 0.72523 |

예산 6에서 적응 생존 정책의 목표 성공은 1,156/1,200, rank-cost는 1,155/1,200이다. 이번 차이는 사실상 한 코호트다. 복잡한 생존모형 정책의 유의미한 우월성을 주장할 근거가 없다.

완전관측 reference의 포함률은 1065/1200 = 88.75%, Wilson 95% 구간 [86.84%, 90.42%]다. 이 실험의 연속 score 이론값 36/40=90%가 그 구간에 포함된다. 관측된 88.75%만으로 이론을 반박하거나, 반대로 한 번의 실험으로 이론을 입증했다고 해석하지 않는다.

score dominance, 예산 초과, 관측 중 score 증가, full-score 사건 포함관계 위반은 모두 0이었다. 포함률 수치만 확인하는 데 그치지 않고, 이 경로별 계약을 검사했다.

최대 query 수는 128이다. 예산 9에서는 random 781개, rank-cost 1,050개, adaptive 1,047개 코호트가 이 제한에 도달했다. 따라서 사용하지 않은 예산이 있다는 결과를 순수한 정책 효율로 해석하면 안 된다. 현재 정책이 query cap에 자주 걸리는 한계를 그대로 남겼다.

### 6.3 관측 기간 선택 반례

별도의 D/A/B 구성 예에서는 진단 개체 D의 failure time 또는 survival이 잠재 상태를 알려 주고, 이후 A/B 중 하나를 고르는 데 영향을 준다. 같은 예산 1.25에서 D를 0.2까지만 관측하는 정책은 성공확률 1, terminal Q 0, 평균 비용 1.175였다. D가 실패할 때까지 기다리면 성공확률은 0.5다.

기간 후보는 primary 성공확률, secondary terminal Q, 마지막 비용 tie-break 순서로 비교했다. 알려진 작은 정책군 안의 결과이며 일반 연속시간 최적 정책을 주장하지 않는다. 이 D/A/B 예는 교환가능성 기반 coverage 실험과 별개다. 비용과 부분 de-censoring을 다루는 선행 연구와의 관계도 별도로 검토해야 한다. [R7](https://arxiv.org/abs/2510.12144)

UQ에는 새로운 survival NN을 학습하지 않았다. 현재 adaptive 정책은 알려진 두 잠재 상태의 생존모형에서 posterior를 갱신하고, 예상 통과 확률 대비 예상 관측 비용을 이용한다.

근거: `uq_summary.json`, `uq_coverage_trials.csv`, `uq_full_score_reference.csv`, `uq_evaluation_only_replay_seed*.npz`.

## 7. ABC-vision: 관측 물리, NMS 갱신, 독립 위험 gate

### 7.1 합성 자료와 손실의 의미

원 probability-based bounding box 방법은 NMS에서 제외되는 후보들의 위치·신뢰 정보로 박스 범위를 확장하는 접근을 제시한다. 이번 구현은 해당 실데이터 논문의 완전 재현이 아니라, 이 아이디어를 명시적인 관측 기하학과 연결한 controlled experiment다. [R2](https://doi.org/10.1115/DETC2024-143485)

타깃은 물체 전체 투영 영역인 amodal box다. 입력 박스는 일부 잘린 관측이며 객체당 후보 5개가 있다. 카메라 intrinsic, noisy 위치·깊이, class별 nominal 크기로 기하학 박스를 계산한다.

\[
c_x=c_{0x}+fX_{\rm obs}/Z_{\rm obs},\quad
w=fW_{\rm nominal}/Z_{\rm obs}.
\]

실제 크기는 nominal 주위에서 변하고 센서에 잡음이 있으므로 기하학 target도 정답이 아니다. ID와 이동 조건은 거리, truncation, 센서 잡음이 다르다. 관측 feature 객체에는 GT label이 없고, inference API는 그 관측 객체만 받는다.

직접 residual, ABC residual, 물리 ABC는 같은 관측 정보를 사용한다. 물리 loss는 정규화된 보정량에 대해 label target과 관측 기하학 target의 두 제곱 손실을 결합한다. 물리 weight는 0.5다.

\[
\|r-y\|^2+\lambda\|r-g\|^2
=(1+\lambda)\left\|r-\frac{y+\lambda g}{1+\lambda}\right\|^2+\text{상수}.
\]

따라서 현재 물리 손실은 관측 물리 target 쪽으로의 quadratic shrinkage로도 해석된다. 이 동치성을 숨기고 새로운 PDE-PINN 알고리즘이라고 주장하지 않는다. 실질적인 추가 가치는 잘 정의한 관측 기하학과 비교 설계에 있다.

### 7.2 실제 보정 결과

| 방법 | ID 평균 IoU | 이동 평균 IoU |
| --- | --- | --- |
| 원래 박스 | 0.506314 ± 0.000000 | 0.204093 ± 0.000000 |
| 확장만 | 0.676935 ± 0.000000 | 0.309350 ± 0.000000 |
| 관측 기하학 | 0.792332 ± 0.000000 | 0.720470 ± 0.000000 |
| 비전 특징 ABC | 0.758077 ± 0.001467 | 0.508429 ± 0.005476 |
| 직접 residual NN | 0.821926 ± 0.002038 | 0.658249 ± 0.006152 |
| ABC residual NN | 0.824910 ± 0.003271 | 0.675716 ± 0.001425 |
| 물리 손실 ABC NN | 0.825253 ± 0.003673 | 0.694708 ± 0.006118 |

같은 정보와 구조를 쓰는 ABC residual과 비교했을 때 물리 손실의 평균 IoU 차이는 ID +0.000342, 이동 +0.018991이었다. ID 이득은 매우 작다. 이동 조건에서는 세 seed 모두 이득이 있었지만, 물리 ABC의 0.694708은 기하학 기준 0.720470보다 낮다. 원시 결과에는 개별 IoU, 영역 recall·precision, threshold recall도 저장했다.

여기서 객체 단위 IoU는 실제 detector의 AP나 tracking의 HOTA가 아니다. 실영상, detector feature 학습, domain shift 전체를 평가한 결과로 확장하지 않는다.

### 7.3 허용 family 전체를 덮는 NMS 그래프

각 박스는 고정 두 끝점 사이의 affine family 안에서만 움직인다. score, class, 동점 처리 순서는 고정한다. 각 좌표의 interval로 가능한 IoU의 외부 상한을 계산하고, 그 family 전체에서 suppression 가능성이 있는 경우를 그래프 edge로 보존한다.

유한 개 sample에서 edge가 없었다는 이유로 제거하지 않는다. 약연결성분 분해와 변경 박스의 descendant 재계산을 구현했다. 입력이 검증한 family를 벗어나거나 변경 목록 밖의 박스가 변하면 거부한다. NMS의 그래프 해석은 선행 연구가 존재하므로, 그래프 표현 자체를 참신성으로 내세울 수 없다. [R8](https://arxiv.org/abs/2409.20520)

96개 박스, 300개 query, query당 변경 3개의 sparse 합성 장면에서 전체 NMS와 survivor 불일치는 0개였다. 성분별 계산도 별도 20개 query에서 일치했다. 가능한 edge는 140개, 성분은 24개였으며 평균 영향 박스 수는 7.033개였다.

전체 NMS의 IoU pair 계산은 233,320회, incremental query는 2,405회였다. pair 수 비교에는 그래프 구축의 모든 pair 작업이 포함되지 않으므로, 실제 시간에는 구축과 초기 NMS를 더했다. 그 비용을 포함한 측정 속도비는 3.578배다. 이는 sparse NumPy 기준 구현에서의 결과이며, 최적화된 C++/GPU NMS나 일반 dense 장면 대비 속도 보장이 아니다. 이 실험은 학습된 보정기와 분리한 NMS 구성요소 benchmark이며, NN 추론을 포함한 end-to-end 속도비가 아니다.

동점 순서가 성분 순회 때문에 달라지는 회귀 문제와 suppression cascade를 별도 테스트했다. 또 NMS survivor가 한 개로 유지되어도 IoU가 0.5 경계를 통과하면 TP가 1에서 0으로 바뀌는 예를 확인했다. 따라서 NMS 상태가 일정하다는 사실만으로 matching loss의 Lipschitz bound를 주장하지 않는다.

### 7.4 Fresh paired risk gate

학습 seed 11의 후보를 사전에 고정하고, 별도의 두 합성 관측 모형에서 각각 scene 2,048개를 새로 생성했다. scene당 객체는 3개다. 같은 scene에서 후보와 기준의 손실 차이 D∈[−1,1]를 계산했다. scene loss는 class별 hard NMS, Hungarian IoU matching, IoU≥0.5의 FP/FN 비율이다.

후보 세 개와 기준 두 개의 여섯 비교를 동시에 평가했다. 모형 수 M=2, 비교 수 K=6, δ_t=0.025에서

\[
\overline\Delta=
\overline D+\sqrt{\frac{2\log(KM/\delta_t)}{n}}
\]

를 사용하고, 모든 모형의 상한이 −0.005보다 작을 때 승인했다. 같은 자료에서 후보를 반복 조정하지 않았으며 n을 관찰된 효과에 따라 멈추지 않았다. 위험 제한을 별도의 시험 단계로 다루는 접근은 기존 Learn then Test 연구와 연결된다. [R9](https://arxiv.org/abs/2110.01052)

| 후보 | 기준 | 두 모형 중 가장 큰 위험 차이 상한 | gate 결과 |
| --- | --- | --- | --- |
| direct_residual | unchanged | -0.426975 | 통과 |
| abc_residual | unchanged | -0.427138 | 통과 |
| physics_abc | unchanged | -0.427301 | 통과 |
| direct_residual | inflation_only | -0.045790 | 통과 |
| abc_residual | inflation_only | -0.045953 | 통과 |
| physics_abc | inflation_only | -0.046116 | 통과 |

이 gate는 세 후보가 원래 박스와 단순 확장보다 낫다는 큰 차이를 검증했다. 물리 ABC가 ABC residual보다 약간 낫다는 차이를 인증한 gate는 아니다.

실제로 새로 생성한 scene은 4,096개, 객체는 12,288개였다. NN batch 호출 6회에서 처리한 객체 행은 36,864개, policy-scene loss 계산은 20,480회, paired difference는 24,576개다. 이 수들을 서로 같은 비용 단위로 부르지 않는다.

별도의 작은 효과 산술 예에서는 K=20, M=3, δ_t=0.025, Hoeffding 반경 0.01 미만을 위해 모형당 155,665 scene이 필요하다. 이는 반경 조건의 산술이며 검정력 계산이 아니다. 20×3×155,665=9,339,900은 candidate-scene 차이 평가 수이지, feature를 재사용하는 NN forward 호출 횟수가 아니다.

근거: `vision_results.json`, `vision_metrics.csv`, `vision_predictions_seed*.npz`, `vision_gate_losses_*.npz`.

## 8. 통합: 순서 의존 물리 상태와 공통 질량

### 8.1 정규화와 evidence

θ 세 값, A 연산 두 개와 B 연산 세 개를 사용했다. A는 추적 상태 x를 바꾸고 B는 amount·exp(θx)만큼 손상 z를 증가시킨다. 각 θ에서 5!=120개의 순서를 정확히 열거할 수 있으므로, 전체 360개 latent 경로를 reference로 사용했다.

원시 순서 weight를 바로 posterior에 곱하지 않는다. suffix partition Z_θ(S)를 이용해

\[
p_\theta(j\mid S)=
\frac{w_\theta(S,j)Z_\theta(S\cup\{j\})}{Z_\theta(S)}
\]

로 prior를 먼저 정규화한다. 관측이 없을 때 θ posterior가 원래 prior와 같음을 검증했다.

관측은 step 2와 마지막 step의 state measurement이며, 측정 잡음이 조건부 독립인 Gaussian이다. 독립적인 물리 상태 increment를 관측한다는 뜻이 아니다. 각 관측 ID는 한 번만 사용하고 중복 ID를 거부한다. 각 θ 안에서 evidence를 다시 정규화해 θ 간 상대 질량을 지우지 않고, 전체 joint mass를 마지막에 정규화한다.

고정 모델의 imprecise posterior 계산이나 linear-fractional posterior bound 자체는 기존 연구 영역이다. 이번 구현의 새 성과로 이를 독점적으로 주장하지 않는다. [R10](https://proceedings.mlr.press/v62/krak17a.html), [R11](https://www.cs.cmu.edu/~qbayes/QuasiBayesianNetworks/UAI98/HTML/node13.html)

### 8.2 상태 구간과 flow LP

상태는 (θ,S,r)이며, 각 B increment를 h 단위로 내림한 누적 bin r을 쓴다. 보유한 경로의 z는 반올림 오차에 대해 [hr, hr+K_B h] 안에 들어가며 구현에서는 binary64 guard를 추가했다. 이는 수치 binning 범위이고, 현실의 물리 불확실성이나 NN 오차가 자동으로 사라진다는 뜻이 아니다.

관측 전·후 node를 나누고 공통 likelihood-update edge를 보존했다. 독립 mass bound, 일부 transition·likelihood 관계만 추가하는 selected flow, 전체 관계를 추가하는 full flow를 비교했다. posterior ratio는 Charnes-Cooper 변수로 LP에 옮겼다. LP dual은 저장된 binary64 계수를 정확한 유리수로 해석해 residual 보정까지 검증했다.

기본적인 common-prefix 반례에서는 독립 경계가 [1/3,2/3]이지만 공통 likelihood가 두 사건에 같이 곱해지므로 posterior는 정확히 1/2다. full flow는 수치 margin 안에서 1/2를 복구했다. Gaussian 셀 내부 peak를 놓치면 잘못된 상한을 만들 수 있는 반례도 검사했다.

### 8.3 실제 결과

| 방법 | 평균 확률 폭 | 결정 확정 | 잘못 확정 | 평균 계산 초 | scaling 재시도 |
| --- | --- | --- | --- | --- | --- |
| independent_mass | 0.756809 | 2/9 | 0 | 0.004117 | 0 |
| selected_flow | 0.756809 | 2/9 | 0 | 0.029217 | 0 |
| full_flow | 0.739526 | 2/9 | 0 | 0.038171 | 1 |

각 방법의 9행은 세 관측 scenario를 h=0.5, 0.25, 0.125에서 반복한 것이며, 독립 scenario 9개가 아니다. 총 27행 모두 정확한 열거값을 포함했다. full flow의 평균 폭은 독립 경계보다 조금 작지만 결정 확정 수는 두 경우로 같다. selected flow는 이 설정에서 폭 개선이 없었다. 정확한 열거의 scenario당 평균 시간은 0.001938초였다.

따라서 이번 작은 문제에서 LP의 실용적 효율 우위는 확인되지 않았다. 선택한 관계 수만 줄여도 전체 graph와 변수가 남기 때문에 비용이 충분히 줄지 않았다. subset state는 여전히 지수적으로 늘어나며, 이번 구현에 대규모 학습 scheduler나 일반 비삼각 동역학은 없다.

### 8.4 실제 발견한 solver 실패와 수정

첫 전체 실행의 seed 29, h=0.125, full flow에서 HiGHS가 infeasible을 반환했다. 해당 LP의 계수 크기 범위가 매우 넓은 조건을 분리했고, 변수의 유한 상한을 이용한 column scaling과 양의 row normalization으로 재시도했다.

최종 실행에서는 이 한 graph에서 두 목적의 scaling 재시도가 필요했고 성공했다. 최초 solver 상태와 재시도 상태를 결과에 남겼다. scaled LP의 dual을 원래 단위로 되돌린 뒤, 원래 저장 계수와 원래 변수 bounds에 대해 유리수 Lagrangian 하한을 다시 계산했다. 최종 경계는 scaled formulation의 부동소수점 동치성만을 믿지 않는다.

solver 실패가 계속되거나 evidence lower bound가 너무 약하면 독립 mass 경계로 돌아가도록 구현했다. 최종 아홉 graph에서는 solver 실패 fallback이 필요하지 않았다. 약한 evidence fallback은 별도 계약 테스트를 통과했다. 최초 실패 로그도 `initial_execution_failure.log`에 보존했다.

중요한 범위 제한이 있다. rational dual 검증은 저장된 LP 계수에 대한 검증이다. 물리 exp와 Gaussian likelihood를 만드는 전 과정은 binary64 guard와 수치 margin을 사용한다. 원래 연속 실수 모형 전체의 엄밀한 방향 반올림 인증을 끝냈다고 주장하지 않는다. 이번 exact-reference containment와 완전한 형식 보증을 구별한다.

근거: `integration_summary.json`, `integration_cases.csv`, `tests/test_integration.py`.

## 9. 결과에 맞춘 연구 판단

| 방향 | 유지할 부분 | 다음 연구에서 해결할 부분 |
|---|---|---|
| PHT | 고정 물리 clock, physical-time 잔차, 강한 물리 기준법 | NN의 추가 이득이 필요한 misspecification·latent structure와 실자료 조건 |
| 결합 경계 | 해석적 외부 enclosure와 결합 support | 실제 learned RUL uncertainty와 연결, 누적 인증 비용 측정 |
| Clock | 완료시점 공통 정책 검증, 비용 분리 | 관측 가능한 정보에서 runtime·gain law 추정, scheduling overhead까지 포함 |
| PDE | 고정 보정 범위, residual와 adjoint 비교, remainder 반례 | 일반 PDE의 tube 생성, adjoint·error solve 전체 비용, 비대각 문제 |
| UQ | fixed-score contract와 oracle 분리 | rank-cost를 넘는 정책, query cap 병목, 실제 비용 모형 |
| Vision | 같은 정보의 loss ablation, family 전체 NMS graph, fresh gate | 실영상·센서 오차, dense graph 비용, 작은 효과의 통계적 검증 |
| 통합 | prior 정규화, 단일 evidence, 공통 경로 질량 | 더 촘촘한 상태 표현의 비용 대비 효과, scalable refinement, 엄밀한 물리 enclosure |

이번 릴리스는 원래 설계에서 논리적으로 중요한 수정들을 실행 경로로 옮겼다. 그러나 실제 데이터 성능, 큰 규모의 비용 절감, 새로운 일반 정리, 문헌 전체에 대한 참신성은 아직 확립하지 않았다. 현재 결과를 근거로 가장 구체적으로 발전시킬 부분은 제한된 PDE 보정 메커니즘과 비전의 관측 물리·정확한 NMS 갱신 조합이다. 이는 연구 우선순위에 대한 판단이며 새로운 실험 사실은 아니다.

PHT와 clock의 부정적 결과를 근거 없이 loss를 더 얹어 감추지 않았다. UQ의 거의 같은 정책 성능, 통합 LP의 낮은 결정 효용도 그대로 남겼다. 다음 버전은 이 결과를 baseline으로 삼아 변경 이유와 추가 검증 조건을 명시해야 한다.

## 10. 재현과 산출물

압축 파일을 푼 뒤 project root에서 실행한다.

~~~bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn.run --out results/reproduced --seeds 11 29 47
~~~

배포한 `results/release`는 그대로 두고 새 출력 폴더에 재현한다. 상세 report는 원시 결과에서 `python scripts/build_report.py`로 다시 만들 수 있다. NN, PDE, survival, vision의 모든 data generator는 로컬에서 실행된다.

| 경로 | 내용 |
|---|---|
| `pht_abc_pinn/` | 공통 NN, 여섯 모듈, 순차 runner |
| `tests/` | 역전파·수학적 계약·반례·수치 실패 회귀 검사 |
| `protocol.json` | 탐색적 실험 범위와 고정 비교 질문 |
| `results/release/all_results.json` | 전체 기계 판독 결과 |
| `results/release/run_metadata.json` | 환경, seed, 실행 순서, 소스 SHA-256 |
| `results/release/verification.log` | 47개 테스트 결과 |
| `results/release/execution.log` | 성공한 여섯 모듈 실행 로그 |
| `results/release/initial_execution_failure.log` | 수정 전 LP 수치 실패 기록 |
| `results/release/pht/`, `clock/` | 학습 가중치·데이터·예측·정책별 원시 결과 |
| `results/release/pde_*`, `uq_*`, `vision_*`, `integration_*` | 모듈별 원시 결과와 replay 자료 |
| `docs/` | 방향별 상세 방법론 메모 |

모든 JSON은 비유한 숫자를 금지하는 방식으로 저장했다. +∞가 필요한 UQ 경계 규약은 알고리즘 내부와 계약 검사로 확인하고, 이번 유한 실험 출력에는 유한 값과 명시적 검사 결과를 기록했다. 전체 실행 동안 Python source와 테스트 source의 hash가 바뀌지 않았음을 확인했다.

실험 수치는 위 원시 결과에, 방법의 해석과 범위는 본 문서에 둔다. 문헌 인용은 개념과 선행 연구의 관계를 위한 것이며, 본 합성 실험의 성능을 외부 문헌에서 가져온 것은 아니다.

## 참고문헌

1. [R1. Bae and Xi, Learning of physical health timestep using the LSTM network for remaining useful life estimation, 2022](https://doi.org/10.1016/j.ress.2022.108717)
2. [R2. Bae and Xi, Probability-Based Bounding Box with Confident Object Localization for Autonomous Navigation, 2024](https://doi.org/10.1115/DETC2024-143485)
3. [R3. Elboher et al., A Formal Metareasoning Model of Concurrent Planning and Execution, 2023](https://www.cs.unh.edu/~ruml/papers/cope-aaai-23.pdf)
4. [R4. Eiras et al., Efficient Error Certification for Physics-Informed Neural Networks, ICML 2024](https://proceedings.mlr.press/v235/eiras24a.html)
5. [R5. Grossmann et al., Can Physics-Informed Neural Networks beat the Finite Element Method?, 2023](https://arxiv.org/abs/2302.04107)
6. [R6. Candès, Lei, Ren, Conformalized Survival Analysis, revised 2023](https://arxiv.org/abs/2103.09763)
7. [R7. Parsaee et al., Budget-constrained Active Learning to Effectively De-censor Survival Data, 2025](https://arxiv.org/abs/2510.12144)
8. [R8. Si et al., Accelerating Non-Maximum Suppression: A Graph Theory Perspective, 2024](https://arxiv.org/abs/2409.20520)
9. [R9. Angelopoulos et al., Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control, revised 2022](https://arxiv.org/abs/2110.01052)
10. [R10. Krak, De Bock, Siebes, Efficient Computation of Updated Lower Expectations for Imprecise Continuous-Time Hidden Markov Chains, 2017](https://proceedings.mlr.press/v62/krak17a.html)
11. [R11. Cozman, Linear Fractional Programming in Natural Extensions, 1998](https://www.cs.cmu.edu/~qbayes/QuasiBayesianNetworks/UAI98/HTML/node13.html)
