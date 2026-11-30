# 계산 선택과 순서 기반 추론: 개선 설계와 해석 범위

## 1. 계산 선택의 유지한 목적함수

고정 모형 m마다 결과를 먼저 평균하고, 그 뒤 가장 작은 값을 취한다.

\[
g(q)=\min_m E_m[\text{운영상 이득}-\text{계산비용}].
\]

이는 결과마다 가장 나쁜 모형을 다시 고르는 값이나, 모형마다 서로 다른 계산을 선택한 값이 아니다. 또한 두 정책의 robust value 차이와 모든 모형에 대한 정책 개선의 최소값은 서로 다르므로 이번 실험에서는 후자를 입증했다고 해석하지 않는다.

기존 outcome law의 search, verification, commit은 선언된 시뮬레이션 지연이다. 새 selector는 admission, feature construction, prediction 또는 vectorized exact enumeration, argmax에 실제로 쓴 시간을 측정한다. 그 시간이 deadline과 열화, hazard에 들어가고 별도의 selector 비용도 낸다. 계산하지 않기로 결정하더라도 NN을 이미 실행했다면 비용은 0으로 되돌아가지 않는다.

새 hard admission은 prefix compatibility와 가능한 최소 완료시간을 쓴다. 평균 runtime이 deadline을 넘는다는 사실만으로 후보를 제거하지 않는다. 드물게 빨리 끝날 수 있는 유효 후보를 잘못 버리지 않기 위해서다.

## 2. NN 하한의 보장과 한계

학습과 독립인 calibration case마다, 모든 후보와 두 시간 척도의 예측 과대평가 최대값을 score로 사용한다. n개 score의 ceil((n+1)(1-alpha))번째 값이 한쪽 보정량이다. 모델과 정책은 calibration 이전에 고정된다. 이 과정은 새로운 교환가능 case에 대한 marginal simultaneous-over-action 보정이며, 모든 상태와 모든 outcome에 대한 결정론적 보장이 아니다.

학습 target은 최대 허용 selector 지연 0.00025초 이후의 net value를 포함한다. gain decay와 hazard가 음수가 아니고 selector rate가 각 query rate 이상이면, 지연이 늘어날수록 각 모형의 net value가 좋아지지 않는다. 현재 생성기는 selector rate .02, query rate .002~.015이므로 이 조건을 만족한다. 이를 벗어나는 사용자 정의 모형에 같은 지연 하한을 적용할 수 없다. Calibration API도 조건을 검사한다.

실제 selector가 시간 예산을 넘으면 query를 시작하지 않는다. 이미 소비한 비용은 남는다. 따라서 calibrated NN의 no-op 비율, 전체 음수 net 비율, 실제 query를 시작한 뒤 음수인 경우, selector-only 손실 크기를 따로 기록한다. 단순 음수 횟수만으로 안전성이나 경제성을 비교하지 않는다.

현재 작은 문제에서는 full outcome law가 이미 주어진다. 이를 그대로 벡터화하여 계산하는 방법이 반드시 포함된다. NN이 정확한 작은 계산을 근사하는 데 비용을 더 쓰고도 우월하지 못하면 그 결과를 유지한다. 일반적인 비싼 simulator에서의 계산 선택 우월성으로 확대하지 않는다.

## 3. 확률보다 결정 부호를 직접 계산

공통 질량으로 만든 numerator N과 evidence Z에 대해 Z>0이면 다음 동치가 성립한다.

\[
N/Z>c\quad\Longleftrightarrow\quad N-cZ>0.
\]

각 terminal의 확실한 failure indicator와 가능한 failure indicator로 두 선형 목적함수를 만든다. 기존 unnormalized node/edge mass, root prior, inflow equality와 선택한 edge likelihood/transition 제약을 유지한다. Probability ratio를 정규화하는 추가 변수를 쓰지 않는다. Exact rational dual correction은 저장된 binary64 LP 계수에 대해 적용된다. 상태와 likelihood를 만드는 exp 계산까지 정식 방향 반올림으로 인증했다는 의미는 아니다.

선택하지 않은 제약은 true-mass feasible set을 넓힌다. 따라서 허위로 더 좁은 경계를 만들지 않으며, 의사결정이 미확정으로 남는 것은 허용된다. Evidence lower가 양수이지 않거나 solver가 실패하면 unresolved fallback을 반환한다.

## 4. 제약의 상호보완성

하나의 공통 evidence mass x가 두 branch에 각각 x/2를 보내는 예에서, 두 branch를 독립적으로 다루면 확률 구간은 [1/3,2/3]이다. 한쪽 equality만 추가해도 .4 임계값의 부호는 확정되지 않지만, 두 sibling equality를 함께 추가하면 확률 .5가 되어 maintenance를 확정한다.

따라서 각 제약의 즉시 폭 감소만 보는 greedy 방법이 모든 유효 제약을 발견한다고 주장할 수 없다. 이번 개선은 sibling transitions와 upstream observation을 묶고, LP 극점의 위반량과 가용 mass를 기준으로 bundle을 추가한다. 모든 bundle이 유효한 제약이라는 것과, 선택 순서가 비용 대비 최적이라는 것은 별개의 주장이다. 후자는 입증하지 않았다.

## 5. 사건·likelihood·질량 기반 refinement

유한 θ와 operation order의 360개 prior atom을 먼저 열거한다. 이 비용은 반드시 전체 runtime에 넣는다. Cell은 실제 atom indices의 집합이고 prior mass는 해당 atom의 비균등 확률 합이다. 자식 둘은 부모 atom을 겹침 없이 나누므로 prior mass가 보존된다. 균일한 state density를 임의로 가정하지 않는다.

새 refinement는 먼저 failure event 경계를 따라 cell을 나누고, likelihood range와 mass 불확실성이 큰 cell을 세분한다. 비교군은 같은 mass priority에 event split만 제외한다. 여러 단계에서 얻은 유효 경계의 교집합을 취하므로 기록한 경계는 nested다. 8,16,32,64,96 cells는 같은 관측 문제의 반복 계산이며 독립 실험 5개가 아니다.

이 예제는 이미 finite support를 열거할 수 있으므로 직접 posterior 합산이 더 빠를 수 있다. 현재 구현은 adaptive mass bookkeeping과 결정 효율을 검증하는 통제 실험이다. 대규모 순서 공간의 조합 폭발을 해결했다는 증거가 아니다.

서로 같은 subset mask에 도달해도 순서에 따라 손상이 달라진다. 안전한 집계는 θ, 모든 필요한 evidence coordinate, terminal state가 저장된 값으로 정확히 같을 때만 한다. 근사적으로 가까운 상태나 같은 subset이라는 이유만으로 합치지 않는다.

## 6. 공통 likelihood scale과 수치 수정

각 observation에 대해 모든 θ와 path에 같은 양의 scale을 적용하면 posterior ratio는 그대로다. 모형별로 다른 scale을 적용하면 θ prior가 왜곡되므로 허용하지 않는다. 극도로 먼 Gaussian observation에서는 log weight의 공통 최대값을 뺀 상대 가중치를 먼저 정규화한다. 큰 음의 log evidence를 다시 더한 값을 빼서 exp하는 방식은 cancellation에 의해 합계가 1에서 벗어날 수 있어 수정했다.

이 수정은 수치 안정성 개선이다. 작은 evidence로 인한 실제 모델 부적합이나 불확실성이 사라진다는 뜻은 아니다. 모든 numerical enclosure의 해석 범위는 별도로 유지한다.

## 7. 실제 모듈 연결

Clock replay는 PHT와 순서 추론이 저장한 실제 구간, 임계값, 누적 refinement 시간을 읽어 최초 결정 확정 시점을 찾는다. Trace를 끝까지 계산한 뒤 평가하는 replay이므로 학습된 online scheduler라고 부르지 않는다. 이후 별도 delay 모듈은 PHT의 고정 posterior와 실제 refinement 시간을 이용해 살아남았다는 새 정보와 완료 시점의 남은 위험을 계산한다. 이는 실제 장비 제어나 실데이터 검증과 구분된다.

## 참고 근거

- 기존 계산 선택 및 metareasoning: Hay 외, Selecting Computations: Theory and Applications, https://proceedings.mlr.press/r10/hay12a.html
- 분산 기반 유한표본 위험 상한: Maurer와 Pontil, https://arxiv.org/abs/0907.3740
- 기존 코드의 정의와 보존된 baseline: pht_abc_pinn/clock.py, pht_abc_pinn/integration.py, results/release/
- 실행 및 새 검산: pht_abc_pinn_v2/clock.py, pht_abc_pinn_v2/integration.py, tests_v2/test_clock_integration_v2.py
