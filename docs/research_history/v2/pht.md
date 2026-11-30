# PHT v2: 구현, 통제 실험, 해석 범위

## 1. 이번 구현의 대상

이번 후속 실험은 센서 관측에서 개체의 초기 손상과 손상 속도를 추정하고, 공유 하중 clock을 학습하는 합성 누적 노출 모형이다. 원 논문의 PHT는 LSTM으로 센서 정보와 timestep 사이의 관계를 학습하여 시험 개체의 labeled timestep을 대체하는 접근이다. 원 논문은 lithium-ion battery와 C-MAPSS 실험을 제시한다. 이번 구현은 그 LSTM 파이프라인이나 실자료 실험을 재현하지 않는다. 따라서 여기의 누적 노출 좌표를 원 논문의 학습된 PHT와 동일시하지 않는다. 원 논문 출처: [Bae and Xi, 2022](https://doi.org/10.1016/j.ress.2022.108717), [Rutgers 연구 레코드](https://www.researchwithrutgers.org/en/publications/learning-of-physical-health-timestep-using-the-lstm-network-for-r/).

분석 대상은 다음 식으로 정의한다.

\[
\tau_i(t)=\int_0^t a_\phi(\ell_i(s))\,ds,
\qquad d_i(t)=d_{0i}+k_i\tau_i(t),
\qquad y_{ij}=d_i(t_{ij})+\epsilon_{ij}.
\]

여기서 \(a_\phi>0\), \(a_\phi(0)=1\), \(\tau_i(0)=0\)이며, 고장 임계 손상은 1이다. 미래 하중은 관측된 일정 하중 계획으로 제공한다. 이 계획과 고정 clock 아래의 RUL은

\[
R_i(d_0,k)=\frac{(1-d_0)/k-\tau_i(t_0)}{a_\phi(\ell_{i,\mathrm{future}})}
\]

이다. 이 식의 물리적 일관성은 구조상 성립한다. 그것만으로 손상 파라미터, clock 또는 RUL의 정확성을 보장하지는 않는다.

## 2. 변경한 부분과 유지한 부분

원본 `pht_abc_pinn/`, `tests/`, `results/release/`는 수정하지 않았다. v2는 원본 NumPy MLP 및 동일 physical readout/loss 구현을 import한다. 강한 known-clock LS 기준을 유지하고 다음 통제들을 추가했다.

| 항목 | v2 구현 | 검증하려는 구분 |
|---|---|---|
| 동일 readout 손실 제거 | observation weight 0과 2 | readout 구조와 관측 재구성 손실의 효과 분리 |
| 공유 clock | 기준 하중에 고정한 양의 작은 신경망 | known clock을 가정하는 모델과 실제 clock 추정 구분 |
| 개체 파라미터 | box-constrained LS를 정확하게 계산 | 독립 clipping과 진정한 constrained optimum 구분 |
| 강한 대조군 | nominal, fitted exponential, true-clock oracle LS | 신경망 복잡성이 꼭 필요한지 확인 |
| posterior | 동일 관측의 2D \((d_0,k)\) posterior | LS plug-in과 posterior mean RUL 구분 |
| 사전 | training-only 추정 사전과 true-generator oracle 사전 | 학습된 정보와 특권적 generator 정보 구분 |
| 고장 사건 | 같은 \((d_0,k)\) posterior의 horizon failure event | 별개의 scalar toy posterior에서 실제 RUL 모형으로 연결 |
| 경계 계산 | axis box, within-cell joint, event-aligned box | 단순 event alignment가 제공하는 강한 기준 확인 |
| 계산 자원 | cell refinement 실제 시간 및 누적 계산량 | 가상의 비용 proxy와 실제 실행 비용 구분 |

## 3. 재현 프로토콜과 공정성

독립 데이터 seed는 101, 202, 303이다. 각 데이터 seed 안에서 NN 초기화 seed 11, 29를 따로 반복한다. 표본 반복 수는 데이터 seed 3개이며 초기화 반복을 독립 데이터로 세지 않는다. 요약 표에서는 초기화 두 개의 값을 먼저 같은 데이터 seed 안에서 평균한 다음 세 데이터 seed 사이의 평균과 표준편차를 구한다. 원시 CSV에는 두 초기화의 결과를 모두 유지한다.

각 법칙 및 데이터 seed마다 train 320개체, validation 120개체, 조건별 test 160개체를 독립 생성한다. 각 개체는 8개 센서 관측을 가진다. 관측 시간은 0에서 2.5~3.5까지이며, train의 interval load는 [-0.6, 0.6], 미래 load는 [-0.5, 0.5]에 있다. 초기 손상은 U(0.05, 0.20), 손상 속도는 U(0.02, 0.06)이다. 관측 잡음 표준편차는 0.01이며 noisy 조건에서는 0.03이다. 모든 실제 생성 개체는 예측 시작 시점에 살아 있다.

| 시험 조건 | 과거 하중 | 미래 하중 | 센서 잡음 표준편차 |
|---|---|---|---:|
| id | [-0.6, 0.6] | [-0.5, 0.5] | 0.01 |
| noisy | [-0.6, 0.6] | [-0.5, 0.5] | 0.03 |
| heldout_load | [0.75, 1.05] | [0.8, 1.1] | 0.01 |
| heldout_noisy | [0.75, 1.05] | [0.8, 1.1] | 0.03 |
| future_load_shift | [-0.6, 0.6] | [0.8, 1.1] | 0.01 |

known-correct 법칙은 \(a(\ell)=\exp(0.7\ell)\)이다. clock misspecification 조건의 참 법칙은

\[
a(\ell)=\exp\{0.7\ell+0.5\ell^2+0.25\sin(3\ell)\}
\]

이다. 두 법칙 모두 기준 하중에서 1이다. 같은 법칙, 같은 데이터 seed, 같은 시험 조건 안에서 모든 모델은 정확히 같은 관측을 사용한다. 두 법칙의 데이터 자체를 같은 무작위 개체의 counterfactual pair로 생성한 것은 아니다.

물리 readout ablation은 known-correct 조건에서만 수행한다. 32×32 hidden MLP, batch 64, 학습 1,000 step, 같은 초기 가중치 및 minibatch 순서를 사용하고 observation weight만 0 또는 2로 바꾼다. checkpoint 선택은 두 군 모두 같은 ID validation RUL 규칙이다. 이 지도 학습군은 train RUL label을 받는다. clock 학습군은 train/validation 센서만 사용한다. 정보 예산이 다르므로 두 학습군의 차이를 같은 정보량을 사용한 순수 알고리즘 효과라고 해석하지 않는다.

이 v2 데이터는 원 release의 6개 관측, 3~5의 관측 시간, train 480 등의 설정과 다르다. 따라서 release의 RMSE와 v2의 RMSE를 바로 빼서 개선율을 주장할 수 없다. v2 내의 matched comparison이 주 분석이다.

## 4. Clock와 개체 파라미터의 분리

신경망 clock은 다음과 같다.

\[
a_\phi(\ell)=\exp\left[0.7\ell+
1.5\tanh\left\{\frac{g_\phi(\ell)-g_\phi(0)}{1.5}\right\}\right].
\]

\(g_\phi\)는 hidden width 8의 작은 MLP이다. output layer를 0에서 시작하여 초기 clock은 nominal clock과 같다. positivity 및 reference anchor는 구조적으로 고정된다. bounded correction은 안정화를 위한 모델 가정이며, 관측하지 않은 load의 진실을 알려 주는 정보는 아니다.

각 clock update에서 각 train 개체의 \((d_0,k)\)를 LS로 profile한다. 물리 box는 \(d_0\in[0,0.3]\), \(k\in[0.01,0.09]\)이다. 두 변수를 따로 clip하는 방식 대신 unconstrained 후보와 네 active edge의 최적점을 모두 비교한다. 2차 convex objective의 정확한 box optimum을 얻는다. clock gradient는 최적 LS residual을 통한 envelope derivative로 계산한다. 독립 SciPy bounded LS solver와 비교한 계약 검사, finite-difference gradient 검사를 통과했다.

신경망은 700 step 학습하며, ID validation의 profile sensor residual만으로 checkpoint를 선택한다. 실제 clock, validation RUL, test RUL, hidden \(d_0,k\)는 clock 학습 API에 전달되지 않는다. `Observations`와 `HiddenTruth` 타입을 분리하여 이 경계를 코드에 반영했다. 외부 prior를 학습할 때도 현재 시험 개체의 관측을 입력받지 않는다.

선형 개체 파라미터와 비선형 공통 파라미터를 분리하여 optimize하는 핵심 아이디어 자체는 고전적인 variable projection 계열과 관련된다. 그것 자체를 신규 알고리즘이라고 주장하지 않는다. 관련 원전: [Golub and Pereyra, 1973](https://doi.org/10.1137/0710036). 이 시제품의 검증 대상은 reference anchor, 관측 전용 인터페이스, population prior 및 실제 고장 의사결정 경계를 연결했을 때 어떤 통제에서 유효하고 어떤 조건에서 무너지는가이다.

## 5. 하중 이동에서 꼭 분리해야 할 상쇄 현상

과거와 미래가 동일한 일정 load L인 경우, 실제 clock \(a\) 대신 틀린 clock \(\bar a\)로 history를 fitting하면

\[
\hat k=k\frac{a(L)}{\bar a(L)}
\]

가 될 수 있다. 미래에도 같은 load를 쓰면 \(\hat k\bar a(L)=ka(L)\)이므로 RUL 예측은 정확할 수 있다. clock 자체가 정확하지 않아도 시험 RUL이 좋아지는 경우이다.

이 때문에 history와 future를 함께 높은 하중으로 바꾸는 조건만으로는 clock extrapolation을 충분히 평가할 수 없다. `future_load_shift`는 과거는 train 범위에 두고 미래 계획만 바꿔 이 상쇄를 깨는 통제이다. clock 상대 RMSE, RUL RMSE, 관측 노출 정보량을 함께 저장한다. 특히 높은 하중은 같은 물리 시간 안에 더 큰 손상 변화를 만들어 slope 추정을 쉽게 하고, RUL 자체의 척도도 줄인다. raw RMSE 감소가 외삽 능력 향상을 의미하지 않을 수 있으므로 normalized RMSE와 RUL 분포를 같이 해석한다.

## 6. 유한 load-bin 식별성

정확히 분리 가능한 유한 모형 \(v_{ir}=k_i a_r\)에서

\[
\log v_{ir}=\log k_i+\log a_r
\]

로 쓴다. 개체 노드와 load-bin 노드를 관측 edge로 잇는 이분 그래프가 연결되고 하나의 load clock을 anchor하면, 동일 edge 값을 만드는 두 파라미터 차이는 연결된 모든 노드에 전파된다. anchor 때문에 그 공통 차이가 0이 되어 방문한 bin들의 scale이 고정된다. 이것은 이 유한 log-linear 모형 안의 식별성 주장이다.

실험의 connected graph는 anchor 이후 7개 파라미터에 대해 rank 7이다. disconnected graph는 rank 6이다. 후자의 비연결 성분에서 k를 1.8배, a를 1/1.8배 바꾸면 모든 관측 rate는 동일하지만 그 개체가 reference load로 이동한 뒤의 RUL은 달라진다. 현재 손상 0.4에서 한 설정은 13.3333, 다른 설정은 7.4074가 된다. 이 반례는 fitting residual이 작다는 사실만으로 미래 load 전환 예측이 식별되지 않음을 보여 준다.

잡음 0, 0.02, 0.1의 log-rate noise 조건을 100회씩 반복하여 관측 edge fitting 오차와 방문하지 않았던 unit-load pair의 rate 오차를 기록한다. 이 finite-bin rank 결과를 무한 차원의 신경망 clock 전체 또는 관측하지 않은 연속 load의 식별성 정리로 확대하지 않는다.

## 7. 동일 관측의 2D posterior

posterior는 현재 개체의 센서 likelihood를 한 번만 사용한다.

\[
p(d_0,k\mid\mathcal H,\text{alive},\hat a)
\propto p_{\mathrm{train}}(d_0,k)
\exp\left[-\frac{\sum_j(y_j-d_0-k\tau_j)^2}{2\sigma^2}\right]
\mathbf 1\{d_0+k\tau(t_0)<1\}.
\]

alive-at-origin은 관측 가능한 상태 조건이다. 넓은 physical support를 쓰는 추정 사전에서 이미 고장난 파라미터 상태가 섞여 음의 RUL을 만드는 것을 막는다. 동일한 조건부 정의를 RUL 평균과 고장 확률에 적용한다.

학습 사전은 독립 train 개체의 constrained LS 추정치에서 평균과 분산을 구하고, 알려진 관측 잡음으로 설명되는 LS 분산의 평균을 빼서 population 분산을 추정한다. 그 모멘트를 갖는 product Gaussian을 넓은 physical support 위에서 사용한다. 실제 generator의 uniform 분포를 그대로 복원하는 estimator는 아니다. box 제약의 bias, product approximation, 알려진 잡음 가정, finite train population의 불확실성이 남는다. 사전 hyperparameter의 불확실성까지 적분하지 않는다.

oracle 사전은 실제 generator의 \([0.05,0.20]\times[0.02,0.06]\) uniform 분포다. 이것은 실제 생성 과정을 알려 주는 특권적 기준이며, 추정 사전보다 유리한 정보를 받는다. 두 사전을 섞어서 하나의 성능으로 보고하지 않는다.

예측은 parameter posterior mean을 RUL 식에 넣는 것이 아니라 RUL 함수 자체를 적분한다.

\[
\widehat R_{\mathrm{Bayes}}=E[R(d_0,k)\mid\mathcal H],
\qquad P(R\le h\mid\mathcal H)
=P\{d_0+k[\tau(t_0)+\hat a(\ell_f)h]\ge1\mid\mathcal H\}.
\]

\(1/k\)가 비선형이므로 \(R(E[d_0],E[k])\)와 일반적으로 다르다. 고정 k 아래의 d0 Gaussian 적분은 해석적으로 처리한다. k 방향은 조건부 Gaussian CDF의 전이 중심과 폭, marginal Gaussian의 중심과 폭, prior 및 failure 경계의 교점에서 구간을 나눈다. nominal order 128과 256은 각각 구간당 Gauss-Legendre 16점과 32점을 의미한다. 실제 사용한 총 node 수는 개체마다 다르며 CSV에 평균과 최댓값을 기록한다. 단일 전역 128점 또는 256점 규칙을 의미하지 않는다.

별도의 tensor Gauss-Legendre 적분으로 posterior mean RUL을 검증하고, 원 likelihood에서 독립적으로 계산한 SciPy adaptive quadrature로 고장 확률을 검증했다. 후자의 회귀 검사는 high-noise, held-out load, future-only shift와 horizon 0, 5, 10, 20, 1000을 포함한다. 두 적분 정밀도의 차이는 numerical convergence 지표이며 수학적인 모든 오차 상계는 아니다.

사전에 고정한 첫 80 test 개체와 neural init 11만 posterior 비교에 사용한다. horizon은 5, 10, 20이다. 각 clock 아래 LS plug-in RUL, posterior mean RUL, LS의 0/1 고장 판정, posterior 고장 확률을 같은 test 관측에서 비교한다. RUL RMSE, MAE, 95% 절대 오차, calibration bias, Brier score와 paired MSE 차이를 저장한다. validation 또는 test 결과를 보고 posterior 초기화나 subset을 고르지 않았다.

## 8. 같은 posterior의 event-aligned refinement

경계 실험은 추정된 neural clock을 고정하고 true-generator uniform 사전을 사용한 2D posterior에 한정한다. 이 단계에서는 사전 subcell mass를 정확한 polygon 면적으로 계산할 수 있다. 추정 Gaussian prior 전체에 대한 경계 보장, clock 불확실성, model misspecification 보장으로 확장하지 않는다.

각 rectangle 안의 Gaussian likelihood extrema는 관측 residual의 convex quadratic으로 계산한다. 최소 SSE 후보는 unconstrained optimum, polygon edge의 quadratic optimum 및 vertices이다. 최대 SSE는 vertices에서 얻는다. 고장 경계는 \(d_0+kT=1\)인 직선이므로 rectangle을 정확한 polygon으로 나눌 수 있다.

| 방법 | cell에서 사용하는 정보 |
|---|---|
| axis_box | likelihood interval과 event indicator interval을 독립적으로 결합 |
| joint | 같은 cell 안에서도 failure/safe 영역별 likelihood extrema를 따로 유지 |
| event_aligned_box | failure/safe polygon을 분리하고 각 영역의 알려진 uniform prior mass까지 사용 |

분모와 분자가 독립인 단순 ratio bound를 쓰지 않고, 정규화된 posterior expectation의 fractional support 조건을 bisection한다. event-aligned box는 추가로 알려진 subcell mass를 쓰므로 동일한 원래 partition에서는 joint에 비해 약해질 이유가 없다. 이 통제는 joint라는 이름만으로 우월성을 주장하는 것을 방지한다.

각 데이터 seed 및 법칙에서 첫 80 ID 관측 중 horizon 20의 posterior failure probability가 0.5에 가장 가까운 개체를 고른다. 선택에는 hidden RUL이나 hidden physical parameter를 쓰지 않는다. 이 선택은 경계 계산의 어려운 decision 사례를 구성하기 위한 것이며, 전체 population의 평균 의사결정 비용을 추정하기 위한 표본은 아니다. 총 6개 observed case에 대해 decision threshold 0.2, 0.5, 0.8을 적용한다.

refinement는 1개 rectangle에서 시작하여 96개까지 실제 수행한다. 각 step의 interval, reference posterior probability, decision, 누적 wall time, incremental wall time, 새 polygon extrema 평가 횟수를 저장한다. 고정된 cell의 결과는 case별 cache로 재사용한다. 3개 threshold에 대한 row는 같은 interval 계산을 세 번 수행한 시간이 아니라 같은 계산에 대해 각각의 의사결정을 붙인 것이다. 다른 threshold의 비용을 합쳐 하나의 posterior 계산 비용으로 해석하면 안 된다.

세 방법은 공통 polygon geometry routine을 사용한다. 현재 axis_box도 joint와 event-aligned 계산에 필요한 subpolygon extrema를 준비하는 overhead를 부담한다. 따라서 저장된 시간은 제공된 구현의 실제 실행 비용이며, 각 수학적 방법을 별도로 최적화한 뒤의 속도 우열을 뜻하지 않는다. 같은 partition에서의 interval 폭과 해결률이 주된 통제 비교이다.

수치 계산은 float64 및 작은 outward slack을 사용한다. 실제 reference inclusion 검사를 하지만 directed-rounding interval arithmetic 전체 증명은 아니다. 따라서 문서와 JSON은 numerical enclosure라고 명시한다. reference quadrature가 포함되고 resolved decision이 맞았다는 실험적 결과가 clock이나 실제 고장 확률에 대한 보편적 certificate는 아니다.

## 9. 실행 및 산출물

재현 명령은 프로젝트 루트에서 다음과 같다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v2.pht --output results/v2/pht --seeds 101 202 303
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest tests_v2.test_pht_v2 -v
```

실험 함수는 `run_experiment(output_dir: Path, seeds: list[int])`이다. 반환값은 JSON-safe dict이고, 같은 내용을 `summary.json`에 쓴다. 결과의 근거는 `clock_metrics.csv`, `readout_metrics.csv`, `posterior_metrics.csv`, `data_diagnostics.csv`, `training.json`, `predictions.npz`이다. model과 scaler는 `models/`에 저장한다. likelihood refinement는 `refinement_traces.json`과 CSV에 실제 측정 값을 보존하고, 선택된 observed case도 별도 NPZ로 저장한다.

외부 scheduler는 `refinement_trace(...)`의 trace를 재생하거나, `PolygonBoundEvaluator(obs, clock, horizon)` 객체에 partition과 method를 넣어 실제 cell action을 수행할 수 있다. trace의 고유 키는 `(case_id, method, decision_threshold, step)`이다. timing은 해당 기계와 실행 상태의 측정치이며 다른 시스템의 latency 보장이 아니다.

최종 소스 기준 과학적 회귀 검사는 13개다. 독립 constrained optimizer 비교, profile gradient 수치 검증, anchor 및 positivity, observable-only API, posterior tensor integration 비교, 독립 adaptive failure-probability 적분 비교, clock-prior 충돌의 잘린 Gaussian tail 검증, current-observation prior 재사용 차단, finite-graph gauge 반례, event alignment 강한 기준, alive support, cached refinement consistency, future-only load shift 통제를 검사한다.

### 수치 정확도 수정 기록

첫 개발 실행에서는 d0를 해석적으로 적분한 다음 k 전체 support에 단일 Gauss-Legendre 128점과 256점 규칙을 적용했다. RUL mean의 최대 차이는 1.0858e-7로 작았지만 failure probability의 최대 차이는 0.0688122였다. RUL 평균의 수렴만으로 사건 확률의 수렴을 대신 확인할 수 없다는 실패 사례다. 원인은 고장 사건의 조건부 CDF가 k 방향에서 매우 좁게 변하는데 전역 적분점이 이를 충분히 해상하지 못했기 때문이다.

최종 구현은 위에 기술한 event-aligned integration으로 교체했다. 사건 CDF 전이만 분할한 중간 구현에서는 clock이 틀리고 oracle prior가 좁을 때 잘린 Gaussian tail의 RUL 적분에 최대 0.0016676 차이가 남아, physical boundary의 조건부 Gaussian scale과 tail scale도 분할했다. 이것은 test 성능을 좋게 만들기 위한 정책이나 모델 조정이 아니라 같은 posterior 적분의 numerical accuracy 수정이다. 수정 전 확률 지표는 최종 결론의 근거로 사용하지 않는다. `quadrature_accuracy_audit.json`에 기존 최대 discrepancy와 새 규칙의 전체 검증 결과를 함께 보존한다. 최종 runner는 RUL 정밀도 차이가 1e-7 또는 확률 차이가 1e-8을 넘으면 결과를 조용히 저장하지 않고 오류로 중단한다.

수정 후 저장된 모델 전체를 이용해 180개 설정 그룹, 14,400개 unit-prior-clock 조합을 별도 감사했다. nominal order 128과 256 사이 최대 확률 차이는 5.5511e-16, 최대 RUL 평균 차이는 2.8422e-14였다. 감사 실행 시간은 178.47초였다. 이 검사는 source freeze 이전에 완료했으며, 최종 순차 실행에서도 같은 수치 수렴 조건을 다시 확인한다.

## 10. 결론을 허용하는 범위

이번 구현으로 검토할 수 있는 주장은 동일한 단순 손상 모형 안에서 관측 손실의 추가 효과, profile clock 학습의 조건부 효과, 독립 train prior를 사용한 RUL risk 추정, 사건 경계를 이용한 계산 자원 절감이다. 표본 3개 seed의 결과는 탐색적 반복이다. seed 수가 적으므로 정밀한 모집단 효과 추정이나 보편적인 통계적 우월성을 주장하지 않는다.

새 알고리즘의 참신성은 기존 variable projection, positivity anchor, Bayesian posterior mean, event-aligned integration 각각의 존재만으로 입증되지 않는다. 연구 기여를 강화하려면 원 PHT의 sensor-learned representation에 대한 명확한 연결, 식별 가능성과 model error를 분리한 정리, 다양한 실제 데이터 및 강한 단순 기준을 포함한 실험이 추가되어야 한다. 현재 결과는 그 작업을 설계할 때 실패 조건과 유지할 구성요소를 분리하는 시제품 근거다.

## 11. 최종 실행 결과와 해석

다음 수치는 독립 데이터 seed 101, 202, 303의 최종 순차 실행에서 저장한 결과다. 근거 파일은 `results/v2/pht/summary.json`, `readout_metrics.csv`, `clock_metrics.csv`, `posterior_metrics.csv`, `data_diagnostics.csv`, `refinement_traces.json`이다. NN 초기화가 두 개인 비교는 같은 데이터 seed 안에서 먼저 평균했다. 표의 RMSE는 세 데이터 seed의 RMSE 평균이며, 전체 test 개체를 한꺼번에 pooling한 RMSE와는 다른 집계다.

PHT branch의 전체 runner 시간은 108.175초였다. `summary.json`의 실험 내부 측정은 107.133초이며 마지막 결과 파일 저장과 호출 구간이 제외되어 있다. 시간은 한 번의 최종 실행 측정치다. 다른 구현이나 시스템에 대한 고정 latency 약속으로 사용하지 않는다.

### 11.1. 같은 physical readout에 관측 손실을 추가한 효과

| 시험 조건 | 관측 가중치 0의 RUL RMSE | 관측 가중치 2의 RUL RMSE | 차이: 2 minus 0 |
|---|---:|---:|---:|
| ID | 3.6748 | 3.5796 | -0.0951 |
| noisy | 6.6440 | 6.5831 | -0.0609 |
| heldout_load | 3.0508 | 3.2429 | +0.1921 |
| heldout_noisy | 3.2197 | 3.3632 | +0.1435 |
| future_load_shift | 1.8391 | 1.8354 | -0.0036 |

ID에서 관측 손실 추가의 paired RMSE 차이는 seed별 -0.1143, -0.1370, -0.0341이었다. noisy에서도 세 seed 모두 소폭 개선했다. 반대로 heldout_load의 paired 차이는 +0.0789, +0.4492, +0.0483이었고 heldout_noisy에서도 세 seed 모두 악화했다. future-only shift는 -0.0604, +0.0729, -0.0234로 효과 방향이 일관되지 않았다.

ID sensor reconstruction MSE는 0.00288074에서 0.00017482로 크게 감소했다. 그러나 RUL RMSE 변화는 3.6748에서 3.5796으로 작았고, 하중 분포가 바뀌면 오히려 악화했다. 관측 재구성이 좋아진다는 사실과 최종 예측이 좋아진다는 사실을 구분해야 한다. hard physical readout과 관측 penalty를 함께 넣는 것만으로 외삽 성능을 확보했다는 주장은 이 결과가 지지하지 않는다.

### 11.2. 공유 clock 학습은 오지정을 줄이지만 신경망이 단순 기준을 넘지 못했다

| 실제 clock | 조건 | nominal LS | fitted exponential LS | neural clock LS | true-clock LS oracle |
|---|---|---:|---:|---:|---:|
| known-correct | ID | 3.6485 | 3.6722 | 3.6850 | 3.6485 |
| known-correct | noisy | 12.0806 | 12.1303 | 12.1429 | 12.0806 |
| known-correct | heldout_load | 0.8910 | 0.8889 | 0.8946 | 0.8910 |
| known-correct | heldout_noisy | 2.4283 | 2.4248 | 2.4249 | 2.4283 |
| known-correct | future_load_shift | 1.7036 | 1.6741 | 1.7657 | 1.7036 |
| nonlinear | ID | 5.9420 | 3.2188 | 3.2616 | 3.2139 |
| nonlinear | noisy | 11.8124 | 13.4070 | 12.8719 | 12.7493 |
| nonlinear | heldout_load | 0.3082 | 0.3263 | 0.3168 | 0.2691 |
| nonlinear | heldout_noisy | 0.9493 | 0.9530 | 0.9578 | 0.9354 |
| nonlinear | future_load_shift | 3.8798 | 1.0249 | 1.1831 | 0.8363 |

실제 clock이 nonlinear일 때 ID와 future-only shift에서는 관측으로 clock을 학습하는 효과가 크다. 미래 하중만 바꾼 조건의 nominal RMSE 3.8798은 neural clock에서 1.1831로 줄었다. 그러나 fitted exponential의 1.0249가 더 작았다. seed별로도 neural과 parametric의 RMSE 차이는 모두 양수였다. 이 조건에서 신경망의 추가 복잡성이 필요하다는 증거는 얻지 못했다.

actual clock이 이미 nominal과 맞는 통제에서는 neural clock의 ID RMSE 3.6850이 nominal 3.6485보다 조금 컸고 future-only shift도 1.7657 대 1.7036으로 악화했다. known-correct 조건을 유지한 것이 중요하다. 추가 자유도는 잘못된 clock을 고칠 수 있지만, 이미 맞는 법칙을 추정 오차로 흐트러뜨릴 수도 있다.

nonlinear/noisy에서 nominal의 RMSE 11.8124가 true-clock LS의 12.7493보다 작았다는 점도 해석에 주의가 필요하다. true clock을 안다고 개체별 LS plug-in RUL이 모든 유한 표본, 모든 noise 조건에서 최저 MSE가 되는 것은 아니다. 관측 noise, box constraints, reciprocal-rate readout의 bias-variance 효과가 함께 작동한다. 뒤의 posterior 비교는 같은 관측에 population 정보를 추가했을 때 이 문제를 얼마나 줄일 수 있는지 확인한다.

### 11.3. history와 future를 함께 이동한 성공은 clock 정확도의 증거가 아니었다

nonlinear/heldout_load에서 nominal clock의 상대 clock RMSE는 약 0.4047인데 RUL RMSE는 0.3082였다. neural clock의 상대 clock RMSE는 0.1226으로 더 작았지만 RUL RMSE 0.3168은 nominal보다 작지 않았다. 미래만 바꾸면 nominal RUL RMSE가 3.8798로 커진다. 앞에서 설명한 clock 배율과 개체별 k의 상쇄를 실제 비교가 뒷받침한다.

동시에 nonlinear ID에서 평균 RUL은 21.2503, heldout_load에서는 4.4776이었다. 실제 노출의 centered sum of squares 평균은 10.9904에서 74.9143으로 증가했다. known-correct에서도 평균 RUL은 21.7328에서 9.5160으로, 노출 정보량은 8.1574에서 27.8146으로 바뀌었다. 높은 하중 시험은 RUL 척도를 줄이고 rate 추정 정보를 늘린다. 낮아진 raw RMSE를 곧바로 어려운 외삽 문제의 해결로 읽으면 안 된다.

### 11.4. 훈련에서 얻은 population prior의 효과

아래 표는 known-correct nominal clock, 같은 첫 80 test 개체의 비교다. 앞의 clock 표는 160개체, neural clock은 두 초기화 평균이므로 두 표의 LS 수치가 다른 것은 데이터 budget 차이 때문이다.

| 조건 | LS plug-in RUL RMSE | 훈련 추정 사전의 posterior mean | generator oracle 사전의 posterior mean |
|---|---:|---:|---:|
| ID | 3.3968 | 2.8501 | 2.4471 |
| noisy | 11.3494 | 5.5359 | 5.1750 |
| heldout_load | 0.7797 | 0.7438 | 0.6410 |
| heldout_noisy | 2.3363 | 1.5341 | 1.4533 |
| future_load_shift | 1.8778 | 1.5744 | 1.3946 |

| 조건 | LS 0/1 failure 판정 Brier | 훈련 추정 사전의 posterior Brier | generator oracle 사전의 posterior Brier |
|---|---:|---:|---:|
| ID | 0.041667 | 0.022841 | 0.021741 |
| noisy | 0.065278 | 0.043307 | 0.042187 |
| heldout_load | 0.020833 | 0.014105 | 0.013011 |
| heldout_noisy | 0.081944 | 0.042295 | 0.036765 |
| future_load_shift | 0.043056 | 0.019688 | 0.018509 |

Brier 값은 horizon 5, 10, 20의 mean score다. LS의 기준은 같은 plug-in RUL에서 만든 0/1 판정이며 별도로 calibrated probability predictor를 fitting한 것은 아니다. posterior가 soft probability를 제공하는 효과와 population prior의 효과를 함께 포함한 비교다.

noise가 큰 조건에서 population shrinkage의 이득이 특히 크다. 현재 설계에서는 독립 train 개체의 센서로 사전을 추정하고, 현재 test 센서는 likelihood에 한 번만 사용했다. 이 결과는 복잡한 신경망 readout을 더하는 것보다 population 정보와 비선형 RUL 함수의 posterior 적분이 중요한 개선 방향임을 지지한다. 다만 Gaussian 사전의 모양과 알려진 noise 가정이 잘 맞는 합성 범위의 결과다.

### 11.5. 참 generator 사전만으로 잘못된 clock을 고칠 수는 없었다

다음은 nonlinear 실제 clock, 동일한 80개체, neural init 11의 비교다.

| 조건 | 적용 clock | LS plug-in RMSE | 훈련 추정 사전 RMSE | generator oracle 사전 RMSE |
|---|---|---:|---:|---:|
| ID | nominal | 5.8419 | 5.6609 | 5.3361 |
| ID | neural | 2.8657 | 2.5885 | 2.3515 |
| noisy | nominal | 10.4003 | 6.7863 | 6.3119 |
| noisy | neural | 10.7124 | 5.1199 | 4.8518 |
| heldout_load | nominal | 0.3171 | 0.3222 | 1.2893 |
| heldout_load | neural | 0.2898 | 0.2848 | 0.3023 |
| future_load_shift | nominal | 3.7891 | 3.6464 | 3.6877 |
| future_load_shift | neural | 1.1422 | 1.0883 | 1.0079 |

nominal clock을 유지한 nonlinear/heldout_load에서는 generator oracle prior가 LS보다 크게 나빴다. 이 oracle은 실제 d0와 k의 population 분포를 알려 주는 사전 정보만을 뜻한다. 잘못된 clock을 사용한 likelihood까지 올바르게 만들어 주는 oracle posterior가 아니다. 좁은 generator rate support는 clock 오차를 rate로 보상하던 LS의 움직임도 제한한다. 따라서 올바른 사전과 잘못된 likelihood의 조합이 전체적으로 올바른 모형이 되지 않는다.

future-only shift에서도 nominal clock 아래 추정 사전의 Brier는 0.167384, generator oracle 사전은 0.191475였다. neural clock으로 바꾸면 각각 0.045359와 0.046424였다. 이 조건에서는 clock 오지정을 줄이는 효과가 사전 선택 차이보다 컸다.

설정별 seed row를 단순 집계하면 훈련 사전의 paired RUL MSE가 LS보다 커진 경우는 90개 row 중 4개, oracle 사전은 90개 중 10개였다. 이 row들은 clock, 조건, 공통 개체를 공유하므로 90개의 독립 데이터 반복으로 해석하지 않는다. 모든 조건의 우월성을 주장하는 대신 위의 실제 실패 조건을 남긴다.

posterior 실험에는 nominal, neural init 11, true-clock oracle만 포함했다. fitted exponential clock의 posterior까지 같은 예산에서 평가한 것은 아니다. 따라서 neural posterior가 단순 parametric posterior보다 낫다는 결론은 현재 결과로 낼 수 없다.

### 11.6. 식별성은 연결성 조건에 의존한다

| finite-bin graph | log-rate noise SD | 관측 edge log-rate RMSE | 미관측 unit2/reference-load rate 상대 RMSE |
|---|---:|---:|---:|
| connected | 0 | 약 1.57e-15 | 약 6.66e-16 |
| connected | 0.02 | 0.01849 | 0.02734 |
| connected | 0.10 | 0.09021 | 0.13891 |
| disconnected | 0 | 약 6.46e-15 | 6.18608 |
| disconnected | 0.02 | 0.01636 | 6.19404 |
| disconnected | 0.10 | 0.08269 | 6.16263 |

disconnected 표의 큰 외삽 오류는 `lstsq`가 선택한 minimum-norm gauge의 결과이며, 모든 추정기의 필연적인 수치 하한을 뜻하지 않는다. 더 근본적인 근거는 관측 rate 차이가 2.78e-17 이하인 두 파라미터 설정이 미래 RUL 13.3333과 7.4074를 모두 허용한다는 명시적 반례다. connected 모형에서는 noise 증가에 따라 예측 오차가 증가하지만, disconnected 모형은 noise가 0이어도 방문하지 않은 연결의 scale을 관측만으로 정하지 못한다.

### 11.7. Event alignment는 개선했지만 96 cells로도 대부분의 결정을 해결하지 못했다

6개 observed case와 3개 decision threshold를 조합한 18개 decision scenario의 최종 결과다. 같은 observed case에 붙은 세 threshold는 서로 독립인 새 posterior가 아니다.

| 방법 | 96-cell 평균 interval 폭 | 해결/18 | 미해결/18 | 잘못 해결 | 평균 누적 실행 시간 |
|---|---:|---:|---:|---:|---:|
| axis box | 0.705415 | 0 | 18 | 0 | 0.7031초 |
| joint | 0.700428 | 1 | 17 | 0 | 0.6034초 |
| event-aligned box | 0.637823 | 3 | 15 | 0 | 0.5798초 |

모든 refinement 단계에서 reference inclusion 실패는 0이었다. 그러나 interval이 넓어서 decision threshold 0.5의 여섯 사례는 모든 방법에서 미해결이었다. event alignment는 box 및 unsplit joint보다 강한 통제였지만, 대부분의 결정을 해결할 만큼 충분하지 않았다. 잘못 해결한 결정이 없다는 결과는 많은 사례를 unresolved로 남겼다는 사실과 함께 보고해야 한다.

같은 6개 case에서 nominal order 128과 256의 event-aligned reference quadrature를 모두 수행한 시간 평균은 0.003285초였고, 두 정밀도의 최대 probability 차이는 1.11e-16이었다. point probability를 구하는 reference 계산은 현재 bounds 구현보다 훨씬 저렴했다. 두 방식의 보장 성격은 같지 않지만, 현재 bounds 자체도 formal directed-rounding certificate가 아니므로 이 단순 2D Gaussian 모형에서 더 비싼 bounds 계산의 실용적 우위를 입증했다고 할 수 없다.

세 bounds 방법의 시간은 공통 geometry routine과 cache를 쓰는 현재 구현의 측정치다. axis box에도 추가 geometry overhead가 포함되며, 개발 실행과 최종 실행 사이에는 case 선택의 수치 정확도와 실행 상태도 달라졌다. 따라서 이 수치에서 수학적 방법의 일반적인 속도 순위나 cache만의 통제된 speedup을 계산하지 않는다.

### 11.8. 이번 결과로 유지할 요소와 보류할 주장

유지할 요소는 observable-only clock fitting, 정확한 constrained LS, known-correct 강한 기준, 과거와 미래의 하중 이동을 분리하는 통제, 독립 train population prior, RUL 함수 자체의 posterior 적분, event-aligned 강한 경계 기준과 실제 unresolved 기록이다. 이 요소들은 어떤 개선이 실제 예측에 기여했고 어떤 개선은 구조적 일관성이나 재구성 지표에만 기여했는지 구분해 주었다.

보류할 주장은 신경망 clock의 단순 parametric clock 대비 우월성, observation penalty의 보편적인 일반화 이득, generator prior만으로 model misspecification을 해결한다는 주장, 96-cell numerical bounds의 충분한 tightness, 원 PHT/LSTM 실자료 재현 및 최종 알고리즘의 학술적 참신성 확정이다. 현재 저장 결과는 이러한 주장들을 지지하지 않는다.
