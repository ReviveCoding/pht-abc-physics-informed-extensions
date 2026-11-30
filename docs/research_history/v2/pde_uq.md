# PDE 및 UQ 후속 구현의 설계, 검증 범위, 해석

이 문서는 새 구현의 수학적 계약과 실험 해석을 기록한다. 최종 수치는 `results/v2/pde/summary.json`, `results/v2/uq/summary.json`과 해당 CSV가 기준이다. 기존 `pht_abc_pinn/`, `tests/`, `results/release/`는 수정하지 않았다. 원래 연구의 실측 데이터나 원 논문 전체 시스템을 재현한 실험으로 해석하지 않는다.

## 1. PDE에서 확인하려는 주장

대각 선형 PDE에서는 기존 physics loss와 정확 해로부터 만든 weighted clean supervision이 같은 목적함수인지 확인한다. 좌표별 adjoint 보정과 올바르게 스케일한 residual 보정이 실제로 다른 알고리즘인지도 확인한다. 새 비선형 실험에서는 정답을 인증기에 제공하지 않고도 오차를 증가시키지 않는 보정을 승인할 수 있는지, 그 인증 비용과 정확도가 작은 수치해법보다 유리한지를 따로 측정한다.

### 1.1 대각 문제의 강한 대조군

기존 읽기 방식은 네 개의 sine 계수이고, 물리 출력에 작용하는 대각 배율은 `factor = eigenvalue / BASE`이다. 따라서 다음 두 항은 같은 목적함수다.

\[
\|\operatorname{diag}(f)a-b\|^2
=\sum_j f_j^2(a_j-b_j/f_j)^2.
\]

별도 네트워크를 같은 초기화, 같은 minibatch 순서, 같은 최적화 설정으로 학습한다. 한 출력에서만 등식을 검사하는 대신 학습 후 전체 예측 차이를 기록한다. 추가 physics 입력 640개와 noisy label 96개는 양쪽에 동일하게 제공한다. physics 입력에서 정확 계수 `b/f`를 계산할 수 있다는 사실 자체가 강한 정보다. 이 설정의 성능 향상을 물리 손실만의 독립적 알고리즘 참신성으로 해석하지 않는다.

또한 각 좌표의 오차 proxy는 `residual/eigenvalue`다. 원래의 고정 envelope에서 잘린 보정량을 사용하면 실제 감소량 순위는 다음 식으로 주어진다.

\[
G_j=-e_j\delta_j-\tfrac12\delta_j^2.
\]

이 gain을 사용하는 scaled-residual 대조군과 기존 adjoint 선택은 동일한 좌표를 선택한다. raw residual 크기만 비교하는 약한 대조군보다 이 비교가 중요하다. direct solve도 함께 기록하며 이 작은 문제에서는 정확 계수가 주어진 식으로 계산된다.

### 1.2 새 비선형 문제와 물리 입력

새 실험의 문제는 다음과 같다.

\[
-\{(1+\beta x)u'(x)\}'+\mu u(x)+\kappa u(x)^3=f(x),
\quad x\in(0,1),\qquad u(0)=u(1)=0,
\]

여기서 `beta >= 0`, `mu > 0`, `kappa >= 0`이다. NN 출력은 네 계수이며 기저는 `x^(j+1) - x^(j+2)`, `j=0,...,3`이다. 따라서 출력과 모든 보정은 경계조건을 정확하게 만족한다. 가변 확산계수, 비대각 Gram 행렬, cubic reaction을 포함하므로 기존 대각 분리 문제를 그대로 반복한 실험은 아니다.

훈련 및 평가용 manufactured 해로부터 forcing을 만든다. 이후 인증기는 forcing, 계수, 물리 파라미터만 받는다. reference truth는 오차 평가와 반증 검사에만 사용한다. 평가용 물리 입력은 `nonlinear_physics_inputs_<seed>.json`에 유리수 다항식 계수로 별도 저장한다. 정답 계수 없이 인증을 다시 실행할 수 있다.

새 NN은 계수 supervision으로 학습된다. 비선형 부분에 새로운 PINN 학습 손실을 도입했다는 주장은 하지 않는다. 물리적 구조는 hard boundary readout, 보조 Newton 계산, 전역 잔차 인증 및 보정 승인에 사용된다.

### 1.3 정답을 쓰지 않는 오차 집합

NN 출력 `v`에서 Galerkin Newton 한 단계로 보조 함수 `w`를 만든다. 이 수치해법은 후보를 제안할 뿐이며 그 자체의 정확성을 가정하지 않는다. 연속 strong residual `r_w = F(w) - f`를 정확히 계산한다.

`e = w-u`라 두면 단조성과 Dirichlet Poincare 부등식으로

\[
\langle F(w)-F(u),e\rangle
\ge (\mu+9)\|e\|_{L^2}^2
\]

이다. `1+beta*x >= 1`, `pi^2 > 9`, `(w^3-u^3)(w-u) >= 0`를 사용했다. 따라서

\[
\|w-u\|_{L^2}\le\varepsilon
=\frac{\|r_w\|_{L^2}}{\mu+9}.
\]

현재 오차의 집합은 `v-u ∈ B(v-w, epsilon)`이다. 원점 중심 norm ball보다 방향 정보를 포함하므로 비영 보정을 인증할 수 있다. `w`를 계산하는 비용은 인증 비용에서 숨기지 않는다.

### 1.4 승인하는 것은 오차 상한의 차이가 아닌 실제 오차 변화 상한이다

보정 `delta`에 대해

\[
\|v+\delta-u\|^2-\|v-u\|^2
\le U_\Delta
=\|\delta\|^2+2\langle v-w,\delta\rangle
+2\varepsilon\|\delta\|.
\]

`U_delta < 0`인 후보만 commit한다. 새 전체 오차 상한이 이전 상한보다 작다는 이유만으로 승인하지 않는다. 동일한 `w`와 `epsilon`을 여러 단계에서 유지하므로 누적 보정 `s` 후 중심은 `v_initial+s-w`가 된다. 중심을 임의로 다시 정해 원래 집합의 종속성을 버리지 않는다.

원래 NN 출력 주변의 계수 envelope `±0.18`은 처음 한 번만 고정한다. radial shrink 후보와 네 좌표 후보를 이 envelope에 투영한 후 정확한 bound를 다시 계산한다. 투영 전 bound를 그대로 재사용하지 않는다. 최대 두 번의 commit을 시도한다.

원점 중심 오차 ball에서는 `||delta||^2+2 epsilon ||delta|| > 0`이므로 비영 보정을 승인할 수 없다. 이 대조군도 계약 테스트에 들어 있다.

### 1.5 수치 인증의 범위

저장된 binary64 계수 각각을 그 값과 정확히 같은 유리수로 해석한다. forcing과 residual의 다항식 연산, 곱의 적분, 내적은 `Fraction`으로 정확하게 수행한다. 제곱근은 정수 `isqrt`로 계산한 유리수 상한이다. 제안된 endpoint와 기존 endpoint의 차이도 각각을 유리수로 변환한 후 뺀다. float에서 뺀 delta를 다시 더한 함수와 저장된 endpoint가 달라지는 문제를 피했다.

Newton/Gauss quadrature/NN 연산은 float이다. 이 연산의 오차를 무시하는 것이 아니라, 결과로 저장된 함수를 exact residual verifier가 다시 확인하는 구조다. Gauss 적분이 부정확하거나 Newton 수렴이 나빠도 올바른 residual ball과 acceptance bound를 사용하면 승인 논리는 유지된다.

이 보장은 지정된 물리식, 경계조건, 정확히 주어진 forcing과 계수에 대한 것이다. 미지의 물리계수 오차, 측정 forcing 오차, 다른 경계조건, 실제 장비와 PDE 간 discrepancy를 포함하지 않는다. 유리수 산술이 임의 신경망이나 모든 물리 문제를 자동으로 인증한다는 주장도 하지 않는다.

### 1.6 실험의 통계 단위와 비교 비용

데이터 seed `[101,202,303]` 각각에 init `[11,29]`를 사용한다. 비선형 ID/shift는 각 데이터 seed에 24개씩의 독립 문제이다. 따라서 regime당 고유 시험 문제는 72개이며 두 초기화 결과를 합친 144행을 독립 문제 144개라고 세면 안 된다. 표에는 NN, one-Newton, signed-certified, safeguarded-Newton을 같은 문제에서 비교한다.

인증 경로 시간은 NN 추론, 한 단계 Newton, residual radius, 후보 bound 확인을 포함한다. NN 모델 학습 시간도 별도로 기록한다. 이 작은 네 계수 문제에서 인증 보정이 직접 Newton보다 느리거나 덜 정확하면 그대로 보고해야 한다. 인증 승인 성공은 계산상 이득이나 최상의 근사 정확도를 의미하지 않는다.

개발 seed 991의 시험은 correctness 확인용이며 최종 효과 추정에 합치지 않는다. 다음 결과는 개발 실행을 제외하고 고정된 최종 세 seed를 순차 실행한 값이다.

### 1.7 최종 PDE 결과

최종 데이터 seed는 `[101,202,303]`, 초기화는 `[11,29]`다. 모듈 내부 측정시간은 39.765초였다. 대각 문제에서 weighted-clean과 physics 네트워크의 최대 예측 차이는 `9.44e-16`이었고, scaled-residual과 adjoint 보정 출력 차이는 0이었다. 대각 문제의 평균 연속 L2 제곱오차는 다음과 같다. 이 표의 학습 비교는 데이터 seed별 독립 실험 세 개에 대한 두 초기화 평균이다.

| 학습 및 보정 | ID | Shift |
|---|---:|---:|
| Noisy label 96개로 학습한 NN | 1.9852e-5 | 1.2458e-4 |
| 같은 NN + adjoint 또는 scaled-residual | 1.4389e-6 | 3.7301e-5 |
| Noisy label 96개 + physics 입력 640개 | 7.0956e-6 | 4.8469e-5 |
| 동일 입력의 weighted-clean 대조군 | 7.0956e-6 | 4.8469e-5 |
| Physics/weighted-clean + adjoint 또는 scaled-residual | 1.7247e-7 | 7.5961e-6 |
| 선언된 대각 방정식의 direct solve | 0 | 0 |

Physics 입력이 포함된 모델은 noisy-label 모델보다 개선됐으나, 같은 정보로 만든 weighted-clean 모델과 수치적으로 같았다. 따라서 이 결과는 물리식을 사용해 얻는 추가적인 깨끗한 감독정보의 가치를 보여준다. 이 설정에서 physics loss나 adjoint 좌표 순위 자체의 독립적인 알고리즘 우월성을 보여주지는 않는다. 근거는 `diagonal_controls.csv`와 `summary.json`의 동등성 검사다.

비선형 문제의 결과는 다음과 같다. ID와 shift 각각 72개의 고유 문제를 두 초기화로 평가했다. 시간은 같은 NN 추론을 포함한 문제당 평균이다.

| 방법 | ID 평균 L2 제곱오차 | Shift 평균 L2 제곱오차 | ID 시간, ms | Shift 시간, ms |
|---|---:|---:|---:|---:|
| NN | 7.0763e-4 | 1.2936e-2 | 0.0030 | 0.0064 |
| NN + Newton 한 단계 | 4.4502e-8 | 1.2843e-4 | 0.7209 | 0.4093 |
| NN + exact-rational signed 보정 | 8.6611e-5 | 6.0484e-3 | 27.7990 | 21.2211 |
| NN + safeguarded Newton 수렴 | 1.0521e-27 | 1.5167e-27 | 2.3903 | 1.7945 |

Signed 보정은 원래 NN 대비 평균 제곱오차를 ID 87.76%, shift 53.24% 줄였다. 세 데이터 seed 각각에서 감소했고, 실제 commit한 보정 571회에서 exact reference 기준의 오차 증가는 없었다. 2,880개 후보 중 비영 승인 후보는 2,140개였으며, 같은 단계의 여러 후보를 독립 시험처럼 세지 않는다. 잔차 ball 위반, certificate upper 위반, frozen envelope 이탈도 0이었다. 근거는 `nonlinear_cases.csv`와 `certificate_traces.json`이다.

그러나 수렴한 Newton보다 인증 경로가 약 11.6~11.8배 느렸고, Newton 한 단계만으로도 인증 보정보다 훨씬 작은 오차를 얻었다. 현재 네 계수 문제의 solver 경쟁에서는 인증 보정의 속도나 정확도 우위를 지지하지 않는다. 유용한 결과는 지정된 물리 가정 아래에서 보정의 오차 증가 여부를 정답 없이 검증하는 경로가 실제 구현됐다는 점이다.

또한 원래 계수 envelope 밖에 정답이 있는 모델×문제 행은 ID 141/144, shift 142/144였다. 고정 envelope는 대다수 경우 정확한 계수 복원을 허용하지 않았다. 이 사실은 shift에서 개선 폭이 작고 Newton 대조군보다 큰 오차가 남는 현상을 해석할 때 중요하다. 다만 남은 L2 오차 중 envelope가 차지하는 비율을 별도 최적화로 분해한 실험은 수행하지 않았으므로, 그 비율을 수치로 단정하지 않는다.

## 2. UQ에서 바뀐 부분

기존 구현에 이미 pass까지 필요한 관측시간과 expected-pass-per-cost 선택이 있었다. 이번 작업의 추가점은 도달 가능성 검사, 최초 목표 도달 비용, 이미 통과한 개체의 짧은 진단 행동, 제한된 posterior rollout, 모델 오지정 대조군이다. survival NN 자체를 새로 훈련한 것은 아니다.

### 2.1 점수와 과제의 고정

관측 origin, 예측기 버전, score 정의, cohort, scale, 미래 운전 계획을 고정한다. passive followup에 의해 기존 calibration 대상의 정보만 더 얻는다. 실제 수명 `T`에 대한 점수가

\[
S=\max((\widehat L-T)/s,0)
\]

이면 event 또는 censor time `C_observed <= T`에서 계산한 `U`는 경로별로 `U >= S`다. 따라서 upper-score order statistic을 사용하는 conformal 하한은 complete-score 기준보다 보수적이다. 계획 모델이 틀려도 이 단조성과 dominance가 유지되는 한 acquisition 효율과 coverage 논리를 분리할 수 있다.

미래 operating plan을 바꾸면 target lifetime 자체가 달라질 수 있다. 그 경우 기존 고정 과제의 보장을 그대로 주장하지 않는다. API는 변경된 plan ID로 관측을 추가하려는 호출을 거부한다.

RUL 하한이 요구 horizon을 넘는 목표는

\[
\widehat L-sq\ge h\quad\Longleftrightarrow\quad
q\le(\widehat L-h)/s
\]

로 변환한다. `rul_horizon_quantile_target`가 이 변환을 제공한다. 예측기와 future plan을 고정한 같은 calibration 과제에서만 사용한다.

### 2.2 목표의 불가능성을 관측 정보로 분리

`n=39`, `alpha=.1`이면 필요한 order statistic rank는 36이다. 목표 이하의 upper score가 이미 `m`개이면 `r=36-m`개의 추가 통과가 필요하다.

현재 관측된 event로 고정된 score가 목표보다 큰 개체가 네 개 이상이면 목표는 불가능하다. query cap의 남은 호출 수가 `r`보다 작아도 불가능하다. 살아 있고 미통과한 개체 각각에 필요한 추가 기간 `d_i`와 setup 비용을 계산하고 가장 작은 `r`개 합을 취한다. 이 값이 남은 실제 budget보다 크면 어떤 허용된 관측 순서도 목표를 달성할 수 없다.

이 검사는 숨겨진 수명이나 계획 모델의 성공 확률을 이용하지 않는다. 관측된 실패, 호출 수, 실제 남은 budget만 사용한다. 코드의 `irreversible_failures`, `query_cap_lower_bound`, `cost_lower_bound`, `target_reached`는 서로 다른 종료 원인이다. 나쁜 모델의 예측을 근거로 불가능하다고 선언하지 않는다.

### 2.3 실제 비용과 최초 도달

한 query는 실제로 관측한 추가 개별 기간과 setup `.02`를 비용으로 낸다. 일찍 고장나면 계획 기간보다 관측기간이 짧아질 수 있지만, query를 시작할 때에는 계획 기간 전체와 setup을 감당할 수 있어야 한다. 예상 비용만 budget 안이라는 이유로 실제 초과가 가능한 행동을 허용하지 않는다.

모든 정책은 primary target에 처음 도달하면 즉시 종료한다. 기존의 추가 `q-.04` sharpening은 이번 primary 비교에 섞지 않는다. `first_hit_cost`, `first_hit_query`, 실제 사용 비용, 종료 원인을 저장한다. 성공한 cohort만의 first-hit 평균은 선택 편향이 있으므로 단독 정책 순위로 사용하지 않는다. 실패에는 해당 budget을 대입하는 restricted cost-to-target도 함께 비교한다.

Budget 단위는 병렬 장비의 wall-clock 시간이 아니라 개별 followup의 합과 setup이다. selector CPU 시간을 별도로 기록하며, 이를 물리 관측기간과 임의 비율로 혼합하지 않는다.

### 2.4 짧은 diagnostic rollout

비교 정책은 random, rank-cost, 기존 expected-pass-per-cost, diagnostic-rollout이다. 새 rollout은 현재 관측에서 얻은 shared-latent posterior로 12개의 조건부 수명 경로를 뽑는다. 이미 관측한 실패는 고정하고, 아직 살아 있는 개체는 현재 censor time 이후에만 고장나는 경로를 생성한다. evaluator의 숨겨진 수명은 planner에 들어가지 않는다.

후보는 몇 개의 target-completion 행동, 일부 짧은 부분 관측, 이미 목표를 통과했지만 살아 있는 개체의 `.12` 진단 관측이다. 모든 후보에 같은 posterior draws를 사용한다. 첫 행동 후에는 rank-cost continuation을 적용해 목표 성공 수를 비교하고, 동률일 때 실제 비용을 비교한다. 후보 수와 draw 수는 사전에 고정했다.

Rank continuation에서는 한 개체의 추가 관측이 다른 개체의 필요한 개별 기간을 바꾸지 않는다. 따라서 첫 행동 이후의 순위는 고정이고, 실제 실패 여부에 따른 종료 시점만 달라진다. 이를 prefix 배열로 벡터화했다. 각 prefix의 결정에는 해당 prefix까지 관측된 정보만 사용한다. scalar oracle replay와 벡터화된 결과가 일치하는 계약 테스트가 있다. 이는 다른 정책으로 바꾸거나 planning draw 수를 줄여 속도를 낸 것이 아니다.

12-draw rollout은 근사 계획법이다. 같은 작은 Monte Carlo sample로 여러 후보를 고르므로 일반적인 성능 향상 보장은 없다. rank-cost보다 나빠지거나 CPU 비용이 커지면 그대로 보고한다.

### 2.5 모델 오지정과 진단 반례

실제 cohort는 두 shared-latent beta survival 상태로 생성한다. correct planner는 이 구조를 사용하고, misspecified planner는 두 latent 상태를 동일하게 만들어 실제의 공유 상태 효과를 제거한다. 동일한 실제 cohort에 모든 정책, budget, planner를 적용한다. 이 구조에서는 모델 오지정의 효율 영향과 고정 점수의 coverage를 직접 구분할 수 있다.

별도 작은 계획 반례는 `n=39`, rank 36을 그대로 유지한다. 35개는 이미 통과했고 두 개는 고정된 높은 실패 score이며 두 target 후보가 남는다. 이미 통과한 D에 대한 짧은 관측이 shared latent를 알려 A/B 중 맞는 후보를 고르게 한다. 이 반례에서 직접 선택의 성공확률은 .5이고 적절한 짧은 D 관측은 1이다. 고장까지 D를 계속 관측하면 예산을 낭비할 수 있다.

이 계획 반례는 exchangeability 기반 coverage 실험이 아니다. 원래 rank를 만족하지 않는 calibration 표본 세 개의 예제를 conformal 보장으로 제시하지 않는다. 큰 cohort 실험에서 rollout이 실제로 우월한지는 별도로 검증한다.

### 2.6 통계적 해석

세 데이터 seed 각각 100개 cohort, 총 300개 독립 cohort를 사용한다. 각 cohort에는 calibration 39개와 held-out test 하나가 있다. 같은 cohort에서 정책 4개, planner 2개, budget 3개를 반복하므로 7,200행은 독립 시험 7,200개가 아니다.

각 고정 조건의 coverage와 target success에 Wilson interval을 제시한다. 정책 차이는 같은 cohort끼리 paired comparison하고 cohort를 단위로 bootstrap한다. 여러 조건의 탐색 결과에 대한 multiplicity-adjusted 우월성 주장은 하지 않는다. complete-information coverage는 유한 300회에서 정확히 .9가 될 필요가 없으며, 경로별 inclusion 검사와 이론적 marginal coverage를 구분한다.

### 2.7 최종 UQ 결과

최종 300 cohort, 정책 4개, 계획 모델 2개, budget 3개의 실행을 완료했다. 저장된 7,200행은 반복 정책 비교이며 독립 cohort 수는 300이다. 모듈 내부 실행시간은 181.947초였다. `cohort_trials.csv`, `query_traces.csv`, `summary.json`이 다음 표의 근거다.

Budget 6에서의 주요 결과는 다음과 같다. 실제 비용에는 추가 개별 관측기간과 query당 setup `.02`가 포함된다. Restricted cost는 성공 시 최초 도달 비용, 실패 시 budget 6을 사용한다.

| 계획 모델 | 정책 | 목표 성공 | 평균 실제 비용 | Restricted cost | 정책 실행시간, 초/cohort |
|---|---|---:|---:|---:|---:|
| Correct | Random | 244/300, 81.33% | 4.64500 | 5.28666 | 0.01019 |
| Correct | Rank-cost | 261/300, 87.00% | 4.32722 | 4.97222 | 0.00782 |
| Correct | Expected pass/cost | 261/300, 87.00% | 4.32721 | 4.97162 | 0.04819 |
| Correct | Diagnostic rollout | 261/300, 87.00% | 4.33569 | 4.97879 | 0.20915 |
| Misspecified | Rank-cost | 261/300, 87.00% | 4.32722 | 4.97222 | 0.00780 |
| Misspecified | Expected pass/cost | 261/300, 87.00% | 4.32821 | 4.97297 | 0.04878 |
| Misspecified | Diagnostic rollout | 260/300, 86.67% | 4.33134 | 4.97882 | 0.21118 |

실행시간은 `perf_counter`로 측정한 호스트 경과시간이다. 프로세스가 소비한 순수 CPU 시간과 동일한 측정량은 아니며, 물리 followup budget에도 포함하지 않는다.

이 실험에서는 새 diagnostic rollout이 rank-cost를 개선하지 못했다. Correct planner에서는 성공한 cohort 자체가 동일했고, 평균 restricted cost는 오히려 `.006569` 증가했다. 해당 paired bootstrap 95% 구간은 `[.001742, .010963]`이었다. Misspecified planner에서는 rank-cost가 성공한 cohort 하나를 놓쳤고, cost 차이는 `+.006598`, paired 구간은 `[.003662, .010025]`였다. Misspecified 성공률 차이는 `-0.333` percentage point이며 paired 구간은 `[-1.00, 0.00]` percentage point였다. 여러 비교에 대해 보정하지 않은 탐색적 구간이므로 보편적 열등성 정리로 해석하지 않는다.

Correct planner의 성공률 차이에 저장된 bootstrap 구간 `[0,0]`은 300개 관측 차이가 모두 0이기 때문에 퇴화한 것이다. 이 구간은 관측하지 못한 드문 불일치까지 배제하거나 모집단 동등성을 입증하지 않는다. 기록된 paired wins/losses가 `0/0`이라는 사실과 전체 분포의 동일성을 구별해야 한다.

Expected-pass-per-cost 역시 correct planner에서 성공률 개선이 없었다. Restricted cost 차이는 `-.000602`, paired 구간 `[-.002552, .000443]`으로 작고 0을 포함했다. Misspecified planner에서는 `+.000750`, 구간 `[.000541, .000987]`였다. 모델 기반 우선순위가 이 표본에서 단순한 required-duration 순위보다 의미 있게 좋은 acquisition 성능을 제공했다고 결론 내릴 수 없다.

Rollout은 correct planner에서 이미 통과한 개체의 diagnostic을 실제로 14회, 14개 cohort에서 선택했다. 나머지 부분 diagnostic 4회를 합쳐 budget 6에서 총 18회, 15개 cohort였다. Misspecified planner에서는 이미 통과한 diagnostic 9회, 9개 cohort와 부분 diagnostic 7회로 총 16회, 12개 cohort였다. 따라서 후보만 추가하고 사용하지 않은 실험은 아니다. 선택한 diagnostic이 실제 목표 성공을 늘리지 못했고, CPU 비용은 correct 조건에서 rank-cost의 약 27배였다. CPU 시간은 물리 followup 합과 다른 단위이므로 두 값을 임의로 더하지 않았다.

### 2.8 도달 가능성, 최초 도달, coverage의 구분

Budget 1에서는 모든 정책과 planner의 300개 cohort가 시작할 때부터 cost lower bound로 불가능했다. 관측을 추가하지 않고 비용 0으로 종료했다. Budget 3에서는 295개가 같은 이유로 시작 전에 중단됐다. 나머지 다섯 cohort에서 rank-cost, expected-pass/cost, rollout이 모두 성공했으며 random은 하나만 성공했다. Correct rollout은 budget 3에서 부분 diagnostic 2회를, misspecified rollout은 4회를 사용했으나 성공 수를 늘리지 못했다.

Budget 6에서 rank-cost의 종료 원인은 다음과 같다.

| 종료 원인 | Cohort 수 |
|---|---:|
| 최초 목표 도달 | 261 |
| 시작할 때 cost lower bound 초과 | 26 |
| 관측 후 남은 cost lower bound 초과 | 12 |
| 관측된 고정 실패 score 때문에 불가능 | 1 |
| Query cap 때문의 중단 | 0 |

Correct rollout은 같은 원인별 수를 보였고, misspecified rollout은 목표 도달 260개, 관측 후 cost 불가능 13개였다. Complete-information 기준에서는 299/300이 원리상 목표를 달성할 수 있었다. 따라서 budget 6에서 발생한 39개 실패 전체를 본질적 불가능성으로 설명해서는 안 된다. 한 개는 전체 score를 알아도 불가능했고, 나머지는 해당 비용 제약 및 실행 경로와 관련된다.

Correct budget 6의 성공 cohort만 보면 평균 최초 도달 비용은 rank-cost `4.81864`, rollout `4.82620`이었다. 서로 다른 정책의 성공 집합이 달라질 수 있으므로 이 조건부 평균만으로 정책을 선택하지 않고 앞 절의 paired restricted cost를 함께 본다. 실제 첫 목표 도달 후 관측을 계속한 경로는 0개였으며 query cap에 도달한 경우도 없었다. 이전 파일럿의 목표 후 추가 sharpening과 비교해 관측 낭비가 사라졌다는 운영적 의미가 있지만, objective와 setup 정의가 다른 이전 수치를 같은 조건의 효과처럼 직접 비교하지 않는다.

Budget 6에서 모든 정책과 두 planner의 coverage는 `298/300 = 99.33%`, Wilson 95% 구간은 `[97.60%,99.82%]`였다. Budget 1과 3에서는 `300/300`이었다. Complete-information coverage는 `276/300 = 92.00%`, 구간 `[88.37%,94.57%]`로 nominal 90%와 양립했다. 높은 관측 coverage는 고정 목표 `.8`에 도달하면 멈추는 보수적 점수에서 나온 것이며 더 날카로운 예측을 뜻하지 않는다.

Score dominance 위반, actual budget 초과, 비단조 upper score 경로, complete-score coverage에 대한 pathwise inclusion 위반, 관측 실패에 의한 잘못된 불가능 선언은 모두 0이었다. Planning model의 오지정은 효율에 영향을 줬지만 이번 frozen-score 계약을 깨지 않았다. 이것이 실제 미래 운전 조건 변경이나 arbitrary distribution shift까지 coverage를 보장한다는 뜻은 아니다.

별도의 `n=39` diagnostic 반례에서는 cap `.20`의 짧은 관측이 성공확률 `.5`를 `1`로 높였고 평균 actual cost는 `1.195`, 최대 비용은 `1.22`로 budget `1.25` 안이었다. Cap `.25` 이상에서는 성공확률이 다시 `.5`로 떨어졌다. 이 결과는 이미 통과한 개체의 정보가 유용할 수 있다는 존재 반례다. 주 실험의 300 cohort에서 rollout 개선이 없었다는 결과를 대체하지 않는다.

## 3. 검증과 재현

구현은 `pht_abc_pinn_v2/pde.py`, `pht_abc_pinn_v2/uq.py`이며 각각 `run_experiment(output_dir, seeds)`를 제공한다. `tests_v2/test_pde_uq_v2.py`의 14개 테스트는 유리수 제곱근 상계, residual ball, signed change bound, fixed envelope, zero-center 한계, 대각 대조군 동등성, rank/cost/query cap 하계, actual budget, task 변경 거부, first-hit 종료, planning sample의 관측 적합성, diagnostic 반례, scalar/벡터 rollout 동일성을 검사한다.

테스트 통과 자체가 일반 PDE나 임의 분포에 대한 증명은 아니다. PDE 증명은 명시한 단조성/함수공간/정확입력 조건에서 성립하고, UQ 보장은 교환가능한 점수와 경로별 `U >= S` 및 고정된 과제에 의존한다.

## 4. 관련 선행연구와 참신성의 제한

잔차 기반 오차 추정이나 NN으로 보조 certificate를 생성하는 구조 자체는 선행연구와 겹친다. [Neural functional a posteriori error estimates](https://arxiv.org/abs/2402.05585)와 [Residual-based error bound for physics-informed neural networks](https://proceedings.mlr.press/v216/liu23b.html)는 관련 비교 자료다. 이번 구현의 구체적인 실증은 원래 frozen envelope에 투영한 뒤 exact rational signed change를 다시 확인하고, 작은 직접 수치해법과 비용까지 비교했다는 점이다. 기존 원리를 조합했다는 사실만으로 새로운 정리나 최초 알고리즘이라고 주장하지 않는다.

생존 calibration은 [Conformalized Survival Analysis](https://arxiv.org/abs/2103.09763), budget 하에서 censoring을 추가로 해소하는 연구는 [budgeted de-censoring 연구](https://arxiv.org/abs/2510.12144)와 비교해야 한다. 이번 코드는 conditional planning과 고정 점수의 경로별 보장 분리, first-hit 비용, 불가능성 하계, 이미 통과한 개체에 대한 diagnostic 반례를 실행 가능한 형태로 검증한다. 큰 표본에서의 최적성이나 모든 분포에서의 acquisition 우월성은 주장하지 않는다.

## 5. Vision에 대한 독립 read-only audit

`vision.py`의 empirical Bernstein gate는 Maurer–Pontil [Theorem 4](https://arxiv.org/pdf/0907.3740)를 paired loss difference `D in [-1,1]`로 변환한 식을 사용한다. 반경은 `sqrt(2 s^2 log(2/delta)/n) + 14 log(2/delta)/(3(n-1))`이며 표본분산은 `ddof=1`이다. 비교 family는 데이터 seed 3개, regime 4개, contrast 4개를 곱한 48개다. init 11을 고정하고 각 regime의 독립 fresh scene 1,024개를 사용한다. 각 scene의 세 객체를 하나의 matching loss로 묶으므로 객체를 scene 독립 표본처럼 세지 않는다. 별도로 계산한 Hoeffding bound와 최솟값을 취해 선택하는 문제도 없다.

Conformal scale/fusion fit, calibration, test 분리가 구현되어 있다. 보장은 ID에서 고정된 각 방법의 matched-object marginal containment에 해당한다. 네 방법 동시 coverage, shift coverage, 검출 실패, NMS survivor, 운전 안전을 포괄하지 않는다. outer box는 NMS point box와 분리되어 있다.

기존 프로젝트의 영역 recall/precision/F1은 `legacy.localization_metrics`를 그대로 import하여 보존했다. 정의는 각각 교집합/GT 면적, 교집합/예측 면적, 객체별 harmonic F1의 평균이다. 다만 확인한 [저자 업로드 2024 원문](https://www.researchgate.net/publication/385800771_Probability-Based_Bounding_Box_With_Confident_Object_Localization_for_Autonomous_Navigation)의 실험 절은 IoU로 평가하며 이 세 지표의 원 논문 정의를 제공하지 않는다. 따라서 기존 파일럿 정의의 보존과 2024 논문 지표의 재현을 구별해야 한다.

NMS 비교에는 실제 learned endpoint, query materialization, graph build, membership checks, full-NMS fallback 비용이 포함된다. 모든 K 행은 같은 scene의 query prefix를 재사용한다. Full NumPy NMS와의 비교이며 최적화된 C++/GPU 구현의 속도 향상을 의미하지 않는다. dense/sparse scene 수와 timing scope를 그대로 보고해야 한다. 소스에서 필수 수정이 필요한 gate/CP 오류는 발견하지 못했다.
