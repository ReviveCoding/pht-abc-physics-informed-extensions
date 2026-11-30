# PHT·ABC 물리 기반 확장: 구현, 비교 실험과 연구 판단

릴리스 0.3.0. 작성일 2026-11-27, America/New_York 기준.

## 1. 완료 결과와 우선 판단

PHT, ABC 비전 보정, PDE 인증 보정, UQ와 수동 관측, 고정 마감 의사결정을 구현하고 최종 순차 실험을 완료했다. 새 encoder·RUL head·박스 보정 신경망을 실제 학습했으며, 이미 학습된 v2 모델은 출처와 해시를 고정해 재사용했다. 실험용 소스는 최종 실행 동안 바뀌지 않았다. 기존 418개 파일은 바이트 단위로 보존했다. 기존 테스트 113개와 신규 68개를 포함한 총 181개 테스트가 통과했다. 최종 다섯 모듈 실행 시간은 61.986초였다. 환경은 Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0이며 BLAS 관련 스레드는 모두 1로 고정했다.

이번 결과는 새로운 구성요소를 모두 채택해야 한다는 근거가 아니다. 어떤 부분이 수학적으로 타당하고, 어떤 부분이 실제 성능에 기여하며, 어디서 제약과 비용이 이득을 없애는지 구분할 수 있게 됐다. 기존 우수한 구성은 유지하고, 아래의 제한된 개선만 근거에 따라 평가하는 것이 적절하다.

근거: results/v3/run_metadata.json, verification_summary.json, all_results.json, protocol_v3.json.

| 방향 | 이번에 확인한 성과 | 채택을 제한하는 결과 |
| --- | --- | --- |
| PHT | 동일 prior와 관측으로 posterior를 비교하고 배포 표현 불일치·식별 가능성을 검증 | 강한 parametric posterior 대비 NN의 이득이 작고, evidence mixture와 표현 일치가 일부 조건에서 악화 |
| ABC | 원 GT 손실의 타당성, 출력 envelope와 독립 scene 위험 검사를 구현 | BI 자체가 너무 좁아 envelope oracle도 큰 오차를 가짐. Robust QP는 0/3 승인 |
| PDE | 저장된 최종 출력의 정확한 유리수 인증과 변경 PDE의 재인증 | 작은 문제에서 직접 Newton이 훨씬 빠르고 정확함. 두 번째 캐시 포함구의 추가 효용은 작음 |
| UQ | 고정 모델 집합의 동시·전 시점 하한과 실제 관측 예산의 연결 | 모델을 늘려도 목표 달성이 개선되지 않음. 높은 coverage가 유용한 하한을 뜻하지 않음 |
| 마감 의사결정 | 공통 증거 질량, 생존 조건부 갱신, 유효기간과 상태 변경 무효화 | 정확한 유한 모형 안의 검증이며 실제 유지보수 효과나 하드웨어 마감 보장은 아님 |

## 2. 실험 범위와 원래 방법론의 관계

원 PHT 논문은 센서에서 physical health timestep을 학습해 RUL을 추정하며, 배터리와 C-MAPSS 실험을 제시한다. 이번 코드의 누적 노출 clock은 그 방법을 검토하기 위한 합성 대리모형이다. 원 PHT의 LSTM 학습 절차와 실제 데이터를 재현한 결과가 아니다. 원 probability-based bounding box 연구는 NMS로 제거된 후보의 공간·신뢰도 정보를 사용해 비대칭 팽창을 구성한다. 이번 비전 실험은 해당 발상의 박스 특징 수준 대리모형이며, 전체 영상 검출기 또는 원 BDD 실험을 재현하지 않았다. [R1][R2]

이번 결과와 이전 v2 숫자를 직접 이어 붙여 하나의 성능 곡선으로 읽으면 안 된다. PHT posterior는 같은 평가 유닛에서 대조군을 보완했지만 공통 prior를 새로 적용했다. 비전은 알려진 모멘트 지지범위를 확보하기 위해 유효한 기하와 선언된 지지범위에 조건부인 모집단을 정의했다. PDE는 새로운 경로를 사용한다. UQ는 목표 수명과 예산을 오차 scale에서 분리했다. 비교의 기준이 달라진 곳을 명시해야 실제 개선과 문제 설정 변경을 구분할 수 있다.

프로토콜은 탐색적 구현 실험이다. 생성기 오류의 수정과 PDE의 정확한 조기 no-op 검사는 출시 전 기록에 남겼다. 독립적인 사전등록 확증 연구로 표현하지 않는다. 최종 성능을 보고 임계값, support, horizon 또는 예산을 유리하게 바꾸지는 않았다.

근거: protocol_v3.json, docs_v3/review_and_amendments.json, 각 모듈 checkpoint provenance.

| 모듈 | 독립 단위와 크기 | 반복·재사용의 처리 |
| --- | --- | --- |
| PHT posterior | 3 seeds × 2 laws × 5 conditions × 80유닛 = 2,400유닛 | v2 평가 관측 재사용. 초기화 11·29는 같은 데이터의 반복. 480 metric rows |
| PHT 표현 일치 | 별도 2,400 평가 유닛. A320, A검증120, B320, B검증120, C159, 조건별 E160 | encoder 6개, head 12개 학습. calibration은 최종 pipeline 동결 후 사용 |
| ABC | seed별 학습200, 검증86, 위험2048, calibration399, 평가600 scenes × 4 regimes | scene당 matched objects 3개. scene 단위 통계. 신경망 초기화 11 |
| PDE | 24 경로, 96 서로 다른 질의, 두 초기화로 192 모델별 질의 | 경로 내 네 질의와 초기화를 독립 표본으로 세지 않음 |
| UQ | 360 코호트, 각 calibration39 + test1 | 12,960행은 방법·예산·정책의 짝지은 반복 |
| 마감 | 300 유한 확률모형, 각 48 atoms | 14,400행은 threshold·deadline·completion의 반복 |

## 3. PHT: 공정한 posterior, 미래 외삽과 배포 표현

### 3.1 구현한 추론 목표

모든 clock 가설 m에 동일한 학습 유닛 prior p0(d0,k)를 사용한다. 과거 이력 H의 likelihood는 한 번만 들어간다.

\[
p_m(d_0,k\mid H)\propto L_m(H\mid d_0,k)p_0(d_0,k),\qquad
Z_m=\int L_m(H\mid d_0,k)p_0(d_0,k)\,d(d_0,k).
\]

가설별 posterior를 섞을 때는 정규화 evidence를 사용한다.

\[
\widetilde w_m=\frac{w_mZ_m}{\sum_jw_jZ_j}.
\]

현재 이력에서 학습한 분포를 prior로 다시 넣는 방식은 사용하지 않았다. 예를 들어 prior N(0,1), 관측 1, 관측 잡음 분산 1이면 정확한 posterior 평균·분산은 0.5·0.5이다. 같은 likelihood를 다시 곱하면 2/3·1/3으로 바뀐다. 더 좁은 분산이 정보 증가의 증거가 되지 않는 반례다.

이번 nuisance prior는 nominal clock으로 학습 모집단에서 추정한 절단 정규분포이다. 이는 비교의 prior 차이를 제거하지만 실제 열화율 분포가 올바르게 복원됐다는 보장은 아니다. 모든 가설이 공유하는 prior도 오지정될 수 있다. 유한 fitted-clock 집합은 함수 공간의 완전한 불확실성도 아니다.

평균 RUL은 선언된 k≥0.01 지지범위 아래에서 유한하다. 이 하한 없이 k가 0에 접근하면 평균의 존재를 별도로 확인해야 한다. 구현은 고장확률과 capped mean도 제공하며, 아래 RMSE 표는 유한한 posterior 평균을 평가한다. 수치 quadrature의 정확도 감사와 물리적 확률 인증은 구분한다.

근거: pht_abc_pinn_v3/pht.py, prior_parametric_training.json, tests_v3/test_pht_v3.py.

### 3.2 비선형 clock 법칙의 RMSE

| 조건 | Nominal LS | Parametric LS | Neural LS | Parametric posterior | Neural posterior | 고정 혼합 | Evidence 혼합 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ID | 5.84191 | 2.94996 | 2.91297 | 2.72643 | 2.66375 | 3.13718 | 3.32434 |
| 잡음 증가 | 10.4003 | 11.1806 | 10.7338 | 5.29479 | 5.28237 | 5.43919 | 5.44983 |
| 과거·미래 부하 이동 | 0.317144 | 0.327308 | 0.319001 | 0.327369 | 0.317174 | 0.278807 | 0.283565 |
| 과거·미래 이동 + 잡음 | 0.90441 | 0.933361 | 0.942323 | 0.84871 | 0.853557 | 0.823137 | 0.806894 |
| 미래 부하만 이동 | 3.78907 | 1.11596 | 1.27532 | 1.11626 | 1.26533 | 1.12098 | 1.25804 |

### 3.3 nominal 법칙이 맞는 경우의 RMSE

| 조건 | Nominal LS | Parametric LS | Neural LS | Parametric posterior | Neural posterior | 고정 혼합 | Evidence 혼합 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ID | 3.39682 | 3.42716 | 3.42018 | 2.86619 | 2.86749 | 2.85717 | 2.85731 |
| 잡음 증가 | 11.3494 | 11.4016 | 11.3332 | 5.54374 | 5.59618 | 5.55551 | 5.55494 |
| 과거·미래 부하 이동 | 0.779722 | 0.779515 | 0.790581 | 0.744362 | 0.755027 | 0.746027 | 0.745569 |
| 과거·미래 이동 + 잡음 | 2.33625 | 2.3332 | 2.32828 | 1.538 | 1.55432 | 1.53956 | 1.53753 |
| 미래 부하만 이동 | 1.87783 | 1.8462 | 1.86496 | 1.56281 | 1.64738 | 1.55271 | 1.5527 |

각 셀은 초기화 반복을 seed 내부에서 평균한 다음 세 데이터 seed를 평균한 값이다. 같은 nominal·parametric 출력을 두 번 기록한 행은 새로운 독립 증거가 아니다. 표의 근거는 results/v3/pht/posterior_metrics.csv 및 summary.json이다.

### 3.4 결과의 의미

비선형 ID에서 neural posterior RMSE는 2.66375, parametric posterior는 2.72643이다. 신경망의 상대 개선은 2.30%이며, seed 101에서는 순서가 역전됐다. 잡음 증가 조건의 추가 개선은 0.23%에 불과하다. Neural LS의 RMSE 10.7338가 neural posterior에서 5.28237로 줄어든 큰 효과를 신경망 clock 자체의 성과로 돌리면 안 된다. Parametric posterior에서도 비슷한 축소가 나타난다.

미래 부하만 이동하면 parametric posterior가 neural posterior보다 낫다. Neural posterior의 RMSE는 13.35% 더 높다. 과거 센서 적합도가 미래 부하 외삽의 정확도를 보장하지 않았다.

Evidence 혼합은 고정 혼합보다 비선형 ID에서 5.97%, 미래 부하 이동에서 12.23% 악화됐다. 두 조건 모두 세 데이터 seed에서 같은 방향이었다. 과거·미래 이동과 잡음이 함께 있는 경우에는 1.97% 개선됐다. Evidence 정규화를 올바르게 구현한 것과 미래 목표에서 더 우수한 혼합을 얻는 것은 별개의 문제다.

Brier는 평균 수명 오차와 다른 결론을 줄 수 있다. 미래 부하 이동에서 parametric posterior는 LS와 RMSE가 거의 같지만 고장확률의 Brier는 개선된다. 고정 혼합의 Brier 0.0480093는 evidence 혼합 0.0521118보다 낮았다. 세 horizon 5·10·20을 평균한 값이며, 실제 유지보수 비용 최적화 결과는 아니다.

Quadrature 감사는 120묶음 × 80유닛 × 두 order를 검사했다. 최대 평균 RUL 차이는 2.842e-14, 고장확률 차이는 8.882e-16, log evidence 차이는 3.553e-15였다. 높은 두 order의 일치는 현재 계산의 안정성 근거이며, 모든 가능한 입력에 대한 방향 반올림 증명은 아니다.

근거: posterior_metrics.csv, predictions.npz, quadrature_audit.csv.

### 3.5 센서 기반 배포 표현으로 head를 학습한 효과

Encoder는 A에서 합성 reference 노출을 학습하고, head는 별도의 B에서 RUL을 학습한다. Teacher 학습 head에는 깨끗한 reference 건강값을, sensor 학습 head에는 고정 encoder의 실제 출력값을 준다. 두 head 모두 실제 sensor-only 배포 입력을 사용하는 B검증에서 선택한다. 완성된 pipeline을 고정한 뒤 C에서 하한을 calibration한다. 따라서 유리한 teacher 입력으로만 모델을 고르는 효과를 통제했다.

| 조건 | Teacher 학습 RMSE | Sensor 학습 RMSE | Sensor 상대 개선 | Teacher 하한 coverage | Sensor 하한 coverage |
| --- | --- | --- | --- | --- | --- |
| ID | 4.32988 | 4.63288 | -7.00% | 90.42% | 90.31% |
| 잡음 증가 | 6.33126 | 6.09301 | 3.76% | 80.00% | 82.40% |
| 과거·미래 부하 이동 | 3.58207 | 3.52795 | 1.51% | 100.00% | 100.00% |
| 과거·미래 이동 + 잡음 | 3.41079 | 3.41837 | -0.22% | 100.00% | 100.00% |
| 미래 부하만 이동 | 2.49003 | 1.98672 | 20.21% | 99.90% | 99.69% |

상대 개선이 음수인 행은 악화다. Sensor 학습은 미래 부하 이동에서 약 20.2% 개선됐지만 ID에서는 약 7.0% 악화됐다. 표현 일치는 타당한 배포 설계 원칙이지만 성능 증가 정리는 아니다. 이 비교는 원 PHT의 reference LSTM을 복원한 실험도 아니다.

ID coverage는 약 90%였지만 ID calibration을 그대로 적용한 잡음 이동에서는 teacher 80.00%, sensor 82.40%였다. 과거·미래 부하 이동의 coverage 100%도 유용성으로 읽으면 안 된다. 평균 하한은 teacher 약 0.0111, sensor 약 0.00760으로 거의 0이었다. 같은 조건의 건강 대리변수 RMSE는 ID 약 0.524에서 약 5.164로 커졌다. 하한의 coverage와 크기를 함께 보고해야 한다.

근거: alignment_metrics.csv, alignment_predictions.npz, alignment_training.json.

### 3.6 목표별 식별 가능성과 같은 모수에서의 계획 비교

정보가 부족한 방향 v가 있을 때 확인할 조건은, 그 방향이 목표 RUL도 바꾸는지이다. 국소 정보행렬 I와 목표 기울기 g에 대해 Iv=0이면서 gᵀv≠0인 방향이 있으면 해당 목표는 국소적으로 식별되지 않는다. Prior의 곡률을 센서에서 얻은 정보로 더하지 않았다. 수치 구현에서는 rank, range 판정과 분산 계산에 같은 design-SVD 기준을 사용했다.

두 관측점과 자유로운 초기 상태·열화율만으로 clock 모수를 분리할 수 없는 사례를 확인했다. 일정한 과거 부하에서는 clock이 식별되지 않아도 같은 미래 부하의 RUL은 식별될 수 있었다. 미래 부하를 바꾸면 그 RUL 목표도 식별되지 않았다. 변화하는 과거 부하는 구성 예의 전체 rank를 3으로 회복시켰다. 이는 임계값 하나로 모든 과제를 구분하는 대신 실제 목표를 기준으로 정보를 평가해야 함을 보여준다.

계획 비교는 같은 θ에서 Δ(θ)=R_a(θ)-R_b(θ)를 계산한 뒤 공통 모형 집합에서 범위를 취한다. 두 RUL 구간을 별도로 만든 후 빼는 방식보다 공유되는 불확실성을 보존한다.

| 모형·조건 | 독립 구간 차이의 평균 폭 | 공통 모수 차이의 평균 폭 | 폭 감소 |
| --- | --- | --- | --- |
| known_correct / id | 190.899 | 46.8447 | 75.46% |
| nonlinear_clock / id | 220.27 | 89.6762 | 59.29% |
| nonlinear_clock / heldout_load | 216.94 | 86.0787 | 60.32% |

4,800개 계획 출력에서 공통 모수 범위가 더 넓어진 사례는 0이었다. 이는 2,400개 관측 유닛에 두 초기화를 적용한 결과다. 범위가 여전히 넓고, 선언된 clock 집합과 nuisance 지지범위가 올바르다는 조건에 의존한다. 실제 개입 효과나 counterfactual coverage의 인증이 아니다.

동일한 부하 multiset와 시간을 갖는 두 순서 계획도 남은 노출 budget에 따라 우열이 바뀌었다. 300개 구성 budget에서 차이가 양수인 경우 105개, 음수인 경우 106개였다. Probe를 수행하면 관측 정보뿐 아니라 남은 수명도 바뀐다. 구성 예의 RUL 0.1·1·3은 probe 후 0.05·0.5·2.5가 됐으며 앞의 두 경우는 probe 도중 또는 종료 순간 고장이다. 이 부분은 수동 관측 UQ와 같은 행동으로 취급할 수 없다.

근거: paired_plan_metrics.csv, summary.json의 identifiability_and_intervention.

## 4. ABC: 올바른 학습 목표와 envelope의 실제 비용

### 4.1 원 GT 손실과 고정된 보정 집합

새 보정은 원 박스 B0와 팽창 박스 BI 사이의 집합 E={b:B0⊆b⊆BI}를 사용한다. 직접 corner clipping으로 후보를 E에 투영하므로 팽창 폭이 0인 edge도 처리한다. 같은 matching에서 B0를 포함하면 GT와 겹치는 영역의 recall이 B0보다 줄지 않는다. 이것은 기존 ABC보다 IoU·precision·recall이 좋아진다는 보장이 아니다.

Constrained squared loss의 목표는 원 GT Y를 유지해야 한다. 조건부 평균을 E에 투영하는 P_E E[Y|X]와, 미리 GT를 잘라 평균한 E[P_EY|X]는 일반적으로 다르다. E=[0,1], Y가 확률 0.4로 −1, 0.6으로 +1인 반례에서 올바른 해는 0.2이고 clipped-GT 해는 0.6이다. 원 GT risk는 0.96에서 1.12로 커진다. 이번 학습은 동일 초기화·동일 600 gradient steps에서 원 GT와 clipped GT만 바꿔 비교했다.

고정 후보 및 observable soft group으로 D(X)를 만들고, 비음수·simplex 계수 θ에 대해 bθ=bA+D(X)θ를 사용한다. 위험 차이는 θᵀQθ+2hᵀθ이다. 독립 scene에서 모멘트를 추정하고 Q≼Q_U, h≤h_U를 동시에 확보하면 비음수 θ의 위험 차이를 θᵀQ_Uθ+2h_Uᵀθ로 제한할 수 있다. 대칭 성분 오차의 행별 합을 대각선에 더해 Loewner 상계를 구성했다. 원소별 상계만으로 행렬 상계를 주장하지 않는다. Empirical Bernstein의 일반적 근거는 [R3]이며, 여기서는 알려진 support와 고정된 basis에 조건부로 적용한다.

근거: vision.py, tests_v3/test_vision_v3.py, risk_data*.npz.

### 4.2 Normalized corner MSE와 단순 기준선

| 조건 | 기존 v2 ABC | Bounded ABC | Clipped-GT NN | Raw-GT NN | 단순 BI | Robust QP |
| --- | --- | --- | --- | --- | --- | --- |
| ID | 0.00952303 | 0.0449102 | 0.0452872 | 0.0446217 | 0.0446079 | 0.0449102 |
| Range 이동 | 0.0335519 | 0.19172 | 0.193286 | 0.191324 | 0.191281 | 0.19172 |
| 기하 편향 | 0.0407698 | 0.0465638 | 0.0449493 | 0.0438932 | 0.0438721 | 0.0465638 |
| 동시 이동 | 0.0707358 | 0.196165 | 0.196969 | 0.193901 | 0.193827 | 0.196165 |

Normalized MSE는 관측 가능한 원 박스의 width·height로 각 corner 오차를 나눈 뒤 제곱해 scene 안에서 평균한 값이다. 이 metric을 최소화하는 것과 IoU를 최대화하는 것은 다른 목적이다.

| 조건 | 기존 v2 ABC IoU | Bounded ABC IoU | Raw-GT NN IoU | 단순 BI IoU | Raw GT의 clipped 대비 MSE 감소 |
| --- | --- | --- | --- | --- | --- |
| ID | 0.822878 | 0.675096 | 0.680651 | 0.680745 | 1.470% |
| Range 이동 | 0.751229 | 0.414763 | 0.416622 | 0.416718 | 1.015% |
| 기하 편향 | 0.669069 | 0.658853 | 0.682786 | 0.682936 | 2.350% |
| 동시 이동 | 0.654247 | 0.407729 | 0.415295 | 0.415466 | 1.558% |

원 GT 학습은 네 조건에서 clipped-GT보다 MSE가 1.0~2.4% 낮았고, 각 조건의 세 seed 모두 같은 방향이었다. 그러나 단순 BI가 네 조건 모두 새 NN보다 약간 더 좋았다. Empirical QP는 모든 edge/group에서 raw-GT NN 계수 1을 선택해 NN 단독과 수치상 같은 결과를 냈다. 이 실험에서 multiexpert 최적화의 추가 성능 이득은 확인되지 않았다.

Robust QP의 비영 업데이트는 0/3이었다. 단일 geometry의 per-edge closed form도 모든 가중치가 0이었다. Robust QP와 이 단순 보정의 결과는 bounded ABC와 동일하다. Robust의 h_U가 세 seed에서 모두 양수이고 Q_U도 양의 정부호이므로 원점이 최적이다. Solver가 개선을 놓친 실패가 아니다. Empirical 목적함수 감소 약 0.000251~0.000313에 비해, 같은 후보의 robust upper bound는 약 +0.10284~+0.10287이었다. 승인 0을 정확도 향상으로 표현할 수 없다.

근거: metrics.csv, risk_gates, risk_data*.npz.

### 4.3 가장 큰 제약은 보정기가 아니라 허용된 박스 범위

| 조건 | Envelope oracle MSE | 기존 v2 ABC 대비 배수 | BI가 전체 GT를 포함 | 놓친 empirical 개선 | 제거한 empirical 악화 |
| --- | --- | --- | --- | --- | --- |
| ID | 0.0444978 | 4.673 | 0.185% | 0.000309218 | 2.07487e-05 |
| Range 이동 | 0.191246 | 5.7 | 0.000% | 0.000427511 | 3.17724e-05 |
| 기하 편향 | 0.043764 | 1.073 | 0.130% | 0.00267489 | 4.28633e-06 |
| 동시 이동 | 0.193792 | 2.74 | 0.000% | 0.00228407 | 1.98228e-05 |

GT를 직접 넣어 얻은 envelope oracle조차 ID에서 기존 v2 ABC보다 약 4.67배, range 이동에서 약 5.70배 큰 MSE를 갖는다. 현재 BI 안에서 최적화만 더 정교하게 해서는 이 격차를 없앨 수 없다. 전체 GT 포함은 ID 10/5,400, 기하 편향 7/5,400, range·동시 이동 각각 0/5,400이었다. 이번 합성 BI 구성의 한계이며 원 ABC 논문 전체의 실패로 일반화할 수 없다.

출력 envelope 위반과 B0 대비 영역 recall 감소는 각각 0, 0이었다. 구조적 조건이 지켜졌다는 결과와 강한 기준선보다 좋은 예측을 얻었다는 결과는 다르다. Robust no-op은 일부 scene의 악화를 피했지만 더 큰 평균 개선도 놓쳤다. 두 양을 합쳐 하나의 긍정적인 gate 효과로 제시하지 않았다.

Hindsight QP는 test GT를 사용하는 진단이며 배포 방법이 아니다. 수치 허용오차 수준에서 empirical risk가 hindsight 수치해보다 약 4.53e−9 낮은 경우가 있으므로 정확한 candidate-family oracle로 부르지 않는다.

근거: gap_diagnostics.csv, evaluation_data*.npz.

### 4.4 Scene calibration과 조건부 모집단

| 조건 | 기존 v2 ABC scene coverage | Bounded ABC / robust | Raw-GT NN / empirical |
| --- | --- | --- | --- |
| ID | 88.22% | 90.11% | 90.06% |
| Range 이동 | 23.06% | 25.50% | 25.94% |
| 기하 편향 | 35.33% | 90.89% | 91.22% |
| 동시 이동 | 2.67% | 23.00% | 23.44% |

Calibration은 각 scene의 세 matched object와 네 edge를 함께 포함하도록 scene-max score를 사용했다. 각 사전 지정 방법을 별도로 평가하며 사후 방법 선택의 동시 보장이나 누락 검출의 보장이 아니다. ID에서 bounded 방법은 약 90% coverage를 얻었지만 range·동시 이동에서는 약 23~26%로 낮아졌다. 기하 편향에서 coverage가 유지된 것은 이 조건에서의 관측 결과이며 일반 shift 보장이 아니다.

집합 크기의 비용도 크다. ID의 bounded outer box 평균 면적은 GT 면적의 약 3.55~3.58배로, 기존 v2 ABC의 약 1.93배보다 컸다. 기존 v2 ABC의 ID coverage 88.22%만으로 conformal 정리 위반이라고 결론 내릴 수는 없다. 독립 calibration 반복은 세 번이고 각 반복의 600 test scenes가 같은 quantile을 공유한다. Seed별 변동을 숨긴 1,800개의 독립 Bernoulli 반복으로 취급하면 불확실성을 과소평가한다.

통계적 모멘트의 bounded support는 관측 extrema가 아니라 사전에 정한 모집단 조건에서 온다. 유효하지 않은 geometry와 support를 벗어난 scene을 구분해 기록했다.

| 조건 | 수락 scene | 생성 scene | 수락률 | 기하 오류 제외 |
| --- | --- | --- | --- | --- |
| ID | 1,800 | 2,019 | 89.15% | 0 |
| Range 이동 | 1,800 | 27,134 | 6.63% | 0 |
| 기하 편향 | 1,800 | 1,975 | 91.14% | 0 |
| 동시 이동 | 1,800 | 27,939 | 6.44% | 1 |

Range·동시 이동에서 약 93%의 scene을 support 조건으로 제외했다. 따라서 이 결과의 외적 타당성은 강하게 제한된다. 원래의 unbounded v2 benchmark 수치와 직접 비교하는 대신, 같은 새 장면에서 다시 평가한 기존 v2 ABC를 대조군으로 제시했다. 이후 개선에서 우선할 것은 gate의 복잡도를 높이는 것보다 출력 envelope가 실제 물체를 포함할 수 있는지 확인하는 일이다.

근거: coverage.csv, sampling audit, calibration_data*.npz.

## 5. PDE: 출력 보정의 정확한 인증과 계산 생략

### 5.1 무엇을 인증하는가

대상은 x∈(0,1)의 Dirichlet 문제이며,

\[
F_\theta(w)=-[(1+\beta x)w']'+\mu w+\kappa w^3,
\qquad \beta\ge0,\ \mu>0,\ \kappa\ge0.
\]

강한 단조성과 Poincare 하한 9<π²를 이용해

\[
\|w-u\|_2^2\le \frac{\|F_\theta(w)-f_\theta\|_2^2}{(\mu+9)^2}
\]

를 계산한다. 출력과 forcing은 선언된 다항식이고, 적분은 연속 L2 내적의 정확한 유리수 연산이다. Collocation 지점의 잔차를 전체 영역의 오차 상계로 간주하지 않는다.

참해 포함집합 C는 현재 PDE에서 재인증한 여러 포함구의 교집합이다. 허용 출력 집합 E는 현재 NN 계수에서 ±0.18 범위의 상자다. 참해가 E에 있다고 가정하지 않는다. 서로 다른 PDE의 참해를 포함하는 옛 구들을 그대로 교차하지도 않는다.

고정 방향 D, 보정 δ=Dc, 중심 차이 a_j=w_j-v, b_j=ε_j²−∥a_j∥², 비음수 증명 승수 λ_j와 s=Σλ_j>0를 쓰면 다음 상계를 얻는다.

\[
J(c,\lambda)=\|Dc\|_2^2+2\sum_j\lambda_jb_j+
\frac{\|-Dc+2\sum_j\lambda_ja_j\|_2^2}{2s}.
\]

고정된 D와 포함구에 대해서는 quadratic-over-linear 항의 perspective 성질로 볼록하다. 전체 NN 학습이 볼록하다는 의미는 아니다. 일반적인 perspective·duality의 근거는 [R4]이고, 신경망과 사후 오차 majorant를 결합하는 선행연구도 있으므로 이 결합 자체를 최초 기여라고 주장하지 않는다. [R5]

최종 승인은 solver 상태가 아니라 저장된 끝점에 대해 이루어진다. δ_stored는 저장된 새 값과 옛 값의 정확한 차이며 다음 유리수 식을 다시 검사한다.

\[
Q_{\mathrm{cert}}=2s\left(\|\delta_{\mathrm{stored}}\|_2^2+
2\sum_j\lambda_jb_j\right)
+\|-\delta_{\mathrm{stored}}+2\sum_j\lambda_ja_j\|_2^2.
\]

λ≥0, s>0, Qcert≤0이면 선언된 모든 참해에 대해 squared L2 오차가 증가하지 않는다. 유효한 후보가 없으면 출력을 유지한다. SLSQP는 제안 계산이며 전역최적성을 인증하지 않는다. 숫자 변환 전의 이상적인 끝점이나 반올림된 차이에 대해 증명하고 다른 값을 저장하는 문제가 없도록 했다.

근거: joint_certificate_traces.json, physics_inputs_and_evaluator_truth.json, tests_v3/test_pde_v3.py.

### 5.2 같은 질의의 정확도와 전체 온라인 비용

| 방법 | ID L2 제곱오차 | Shift L2 제곱오차 | ID 온라인 ms | Shift 온라인 ms |
| --- | --- | --- | --- | --- |
| NN | 0.000434701 | 0.0127408 | 0.060514 | 0.078062 |
| Newton 한 단계 | 1.46588e-08 | 0.000185458 | 0.15607 | 0.17359 |
| Full Newton | 2.9577e-27 | 2.54278e-28 | 0.29266 | 0.34295 |
| 새 중심 v2 단일구 | 3.09226e-05 | 0.00624628 | 4.2027 | 4.1582 |
| 새 중심 두 구 공동 보정 | 1.36855e-05 | 0.00556095 | 10.549 | 10.613 |
| 캐시 재인증만 | 0.000434701 | 0.0127408 | 3.0553 | 3.3517 |
| 캐시 v2 단일구 | 0.000257044 | 0.00779858 | 4.5263 | 5.1875 |
| 최소 반경 캐시 한 구 공동 보정 | 0.000251409 | 0.00723505 | 6.1415 | 7.9871 |
| 캐시 두 구 공동 보정 | 0.000251462 | 0.00722636 | 7.1032 | 9.028 |
| 동일 캐시 두 구, 조기 종료 없음 | 0.000251462 | 0.00722636 | 16.267 | 14.867 |

새 중심 두 개의 공동 보정은 새 중심 v2 단일구 보정보다 오차를 ID에서 55.74%, shift에서 10.97% 줄였다. 이 비교는 두 번째 Newton 중심의 품질과 보정 방식의 변화를 함께 포함하므로, 공동 최적화만의 효과로 해석하지 않는다.

같은 캐시를 사용하는 비교에서 공동 보정은 기존 단일구 보정보다 ID 오차를 2.17%, shift 오차를 7.34% 줄였다. 추가 포함구 자체의 효과는 작았다. 같은 공동 최적화에서 한 구를 두 구로 늘렸을 때 ID 상대 개선은 -0.0209%, shift는 0.1202%였다. ID의 음수는 작은 악화이며, 실제 오차 대신 상계를 최적화하는 수치해에서 나타날 수 있다.

Full Newton은 이 작은 문제에서 정확도와 계산시간 모두 강했다. Full Newton이 출력 상자 제약을 받지 않는다는 차이도 함께 고려해야 한다. 참해는 ID 93/96, shift 91/96 모델별 질의에서 허용 상자 밖에 있었다. 제약 보정과 직접 해법의 오차를 동일한 허용 집합에서 얻은 결과처럼 비교하지 않는다.

근거: pde_cases.csv, paired_path_comparisons.

### 5.3 정확한 조기 no-op을 실제로 적용

첫 완료 실행에서 optimizer가 반복 제한에 도달한 148건을 분석했더니 모두 v∈C인 경우였다. C만으로 참해를 제한하면 u=v도 가능한 상태다. 이때 어떤 비영 보정 δ도 그 가능한 참해에 대해 오차를 ∥δ∥²만큼 늘린다. 따라서 보편적인 비증가를 요구하는 문제의 최적 동작은 no-op이다.

이 사실을 정확한 포함 검사로 구현해 solver 앞에 추가했다. 비영 보정의 최적화 경로는 바꾸지 않았다. 개선량을 추정만 하지 않고, 같은 질의에서 조기 종료를 끈 대조군도 실행했다. 실행 순서는 seed·초기화·경로·질의의 홀짝으로 교대했다. 아래 숫자는 이 수정 후 전체 모듈을 다시 고정 실행한 결과다.

| 비교 집합 | 질의 쌍 | 조기 검사 포함 보정 ms | 검사 없는 보정 ms | 보정 계산 속도비 |
| --- | --- | --- | --- | --- |
| 전체 | 192 | 4.8621 | 12.363 | 2.5428 |
| v가 포함집합 안 | 74 | 0.56241 | 19.769 | 35.15 |
| v가 포함집합 밖 | 118 | 7.5585 | 7.719 | 1.0212 |

캐시 두 구의 조기 no-op은 74/192쌍에서 작동했다. 끝점은 192/192쌍이 정확히 같았고, 최대 절대 차이는 0.0였다. 출력 정확도를 바꾸지 않으면서 이미 불가능한 개선을 찾는 계산을 생략했다. 전체 온라인 비용에는 별도로 필요한 NN 추론과 캐시 재인증도 포함된다. 전체 쌍의 평균 온라인 시간은 조기 종료 사용 8.066ms, 대조군 15.567ms였다. 이 비교가 이번 PDE에서 직접 측정한 계산 효율 개선이다.

포함집합 밖에서는 추가 포함 검사 비용이 생기므로 모든 개별 질의가 빨라진다고 주장하지 않는다. 실제 시간 마감이 보장되는 것도 아니다. 반복 횟수 제한과 정확한 조기 분기는 구현했지만 hard real-time scheduler를 구현하지 않았다.

근거: early_noop_comparison.csv, summary.json의 early_noop_comparison. 변경 전 진단은 docs_v3/pde_before_early_exit_summary.json에 남겼다.

### 5.4 캐시의 수학적 정당성과 손익은 다름

| 조건 | 캐시 경로 준비 ms | 공동 보정 온라인 ms | 4질의에 준비비 배분한 ms | 새 중심 공동 보정 ms |
| --- | --- | --- | --- | --- |
| ID | 39.474 | 7.1032 | 16.972 | 10.549 |
| Shift | 38.079 | 9.028 | 18.548 | 10.613 |

고정 중심별 잔차 Gram만 재사용하고 새 θ와 forcing에서 반경을 다시 계산했다. 캐시와 직접 적분이 정확히 다른 경우는 0, 재인증한 구가 참해를 놓친 경우는 0였다. 변경된 질의의 288개 중심별 검사 중 285개에서는 옛 반경을 그대로 썼다면 참해를 놓쳤다. 중심을 저장할 수 있다는 사실이 옛 인증 반경까지 유효하게 유지한다는 뜻은 아니다.

캐시 두 구 공동 보정의 승인 수는 118/192, 가장 작은 캐시 한 구는 118/192, 새 중심 두 구는 192/192였다. 승인된 출력의 실제 오차 증가·증명 상계 위반·출력 상자 위반은 모두 0이다. 이 사실은 각 질의의 정확한 증명으로 지지된다. 관측된 0건만으로 일반 PDE 안전성을 주장하지 않는다.

캐시 공동 보정의 평균 오차는 새 중심 방식보다 ID에서 18.37배, shift에서 1.30배 컸다. 매개변수와 forcing이 경로 원점에서 멀어지며 포함구가 느슨해지는 비용이다. 조기 no-op이 계산 낭비를 줄여도 정보가 약해진 포함구를 강하게 만들지는 않는다. 네 질의에 준비비까지 배분한 비용과 직접 Newton 비용을 함께 비교해야 한다.

근거: exact_residual_gram_caches.json, cache_preparation.csv, joint_certificate_traces.json.

## 6. UQ: 모델 선택을 허용하되 과제는 고정

### 6.1 보장과 관측 정책의 연결

모든 예측기 f_m, 양의 scale s_m, 수명 원점과 미래 운용 계획을 calibration 이전에 고정한다. 같은 수명 목표에 대한 signed maximum score는

\[
S_i=\max_m\frac{f_m(X_i)-R_i}{s_m(X_i)}.
\]

확인된 수명 하한 a_i(t)≤R_i로부터 U_i(t)=max_m(f_m(X_i)−a_i(t))/s_m(X_i)≥S_i를 얻는다. k=ceil((n+1)(1−α))번째 순서통계량 q_t는 완전관측 q_full보다 작지 않다. 완전 score의 교환가능성이 성립하면 같은 결합 사건 위에서 모든 고정 모델과 모든 수동 관측 시점의 하한 L_m(t)=max(0,f_m(test)−s_m(test)q_t)가 유효하다. 이 구성에서는 관측 선택과 중단이 적응적이어도 score dominance를 보존하면 된다. 생존 calibration의 일반적 배경과 데이터 의존 모델 선택의 위험은 [R6][R7]에서 확인할 수 있다. 이번 수동 dominance 구성과 해당 논문의 특정 추정기를 동일시하지 않는다.

이 보장은 모델 조건부 coverage, test가 일정 시간 살아남았다는 조건부 coverage, 모델 재학습 후 coverage 또는 다른 미래 운용 계획의 coverage가 아니다. 가족 안에서 하한이 가장 큰 모델을 고를 수 있는 것은 가족 전체를 동시에 보호했기 때문이다. 사후에 더 유리한 가족으로 다시 calibration하면 같은 논리를 쓸 수 없다.

양의 물리 목표 H=10을 고정하고, r=max_m(f_m(test)−H)/s_m(test)를 계산한다. 목표 달성은 q_t≤r와 동치다. Calibration unit i가 통과하려면 a_i(t)가 max_m[f_m(X_i)−s_m(X_i)r] 이상이어야 한다. 필요한 유닛 중 가장 싼 추가 관측 시간과 setup을 합치면 낙관적인 비용 하한을 얻는다. 실제로 일찍 고장 나면 해당 경로가 불가능해질 수 있다. 정책은 숨겨진 수명을 읽지 않고 관측된 상태만으로 행동한다.

Budget은 0·10·40의 고정 RUL 시간 단위이며 예측 오차 scale에 비례하지 않는다. Query setup은 0.02이다. 최초에 공급된 관측 비용은 모든 방법에서 제외하고, 추가 관측의 실제 시간과 setup을 합산한다. 각 query는 최악의 실행 비용도 남은 budget 안에 들어갈 때만 시작한다. 목표를 처음 만족하면 즉시 멈춘다.

근거: uq.py, protocol_v3.json, cohort_trials.csv, query_traces.csv.

### 6.2 같은 H=10, B=40에서 모델 가족을 늘린 효과

#### ID calibration과 ID test

| 가족 | 목표 달성 / 120 | 현재 모든 모델 coverage | 완전관측 목표 달성률 | 평균 관측 비용 | 제한 비용 |
| --- | --- | --- | --- | --- | --- |
| Neural 하나 | 60 | 99.17% | 66.67% | 3.7606 | 23.761 |
| 동일 Neural 세 복사 | 60 | 99.17% | 66.67% | 3.7606 | 23.761 |
| 독립 개발셋 선택 하나 | 59 | 99.17% | 66.67% | 3.7563 | 24.09 |
| Max family 3 | 58 | 99.17% | 65.00% | 3.592 | 24.204 |
| Bonferroni 3 | 53 | 100.00% | 55.00% | 3.9942 | 25.736 |
| 약한 모형을 추가한 Max 4 | 57 | 99.17% | 60.83% | 3.2853 | 24.231 |

#### 이동 calibration과 이동 test

| 가족 | 목표 달성 / 120 | 현재 모든 모델 coverage | 완전관측 목표 달성률 | 평균 관측 비용 | 제한 비용 |
| --- | --- | --- | --- | --- | --- |
| Neural 하나 | 9 | 98.33% | 7.50% | 0.4784 | 37.478 |
| 동일 Neural 세 복사 | 9 | 98.33% | 7.50% | 0.4784 | 37.478 |
| 독립 개발셋 선택 하나 | 9 | 98.33% | 8.33% | 0.4124 | 37.412 |
| Max family 3 | 8 | 95.83% | 6.67% | 1.3234 | 37.339 |
| Bonferroni 3 | 7 | 98.33% | 5.83% | 0.35362 | 37.861 |
| 약한 모형을 추가한 Max 4 | 9 | 95.83% | 7.50% | 0.36371 | 37.096 |

#### ID calibration과 이동 test

| 가족 | 목표 달성 / 120 | 현재 모든 모델 coverage | 완전관측 목표 달성률 | 평균 관측 비용 | 제한 비용 |
| --- | --- | --- | --- | --- | --- |
| Neural 하나 | 1 | 99.17% | 2.50% | 0.12791 | 39.795 |
| 동일 Neural 세 복사 | 1 | 99.17% | 2.50% | 0.12791 | 39.795 |
| 독립 개발셋 선택 하나 | 1 | 99.17% | 2.50% | 0.12791 | 39.795 |
| Max family 3 | 2 | 99.17% | 7.50% | 0.15156 | 39.485 |
| Bonferroni 3 | 6 | 99.17% | 7.50% | 1.1125 | 38.741 |
| 약한 모형을 추가한 Max 4 | 3 | 99.17% | 5.00% | 0.36575 | 39.366 |

제한 비용은 목표에 도달한 경우 실제 비용, 실패한 경우 전체 budget 40을 부과한다. 목표가 불가능하다고 빨리 중단한 정책은 실제 지출이 작아 보일 수 있으므로 지출 평균만으로 효율을 판단하지 않는다. 완전관측 목표 달성률은 평가용 상한이며 정책에 제공하지 않았다.

ID에서 neural 하나는 60/120, Max family 3은 58/120, 약한 모형을 추가한 Max 4는 57/120으로 목표를 달성했다. 가족을 늘려 선택권을 얻는 동시에 보수적인 calibration 비용을 치렀다. Bonferroni 3은 53/120이었다. 이 파일럿에서는 큰 가족이 단일 신경망보다 목표 달성에서 우월하다는 근거가 없다.

ID의 완전관측 coverage는 neural 하나와 Max 3 모두 88.33%, Max 4는 85.83%였다. 최종 수동 관측 하한의 높은 coverage는 더 보수적인 q_t에도 영향을 받는다. 독립 calibration 반복이 조건별 120개인 탐색적 빈도는 정확히 90%가 될 필요가 없으며, 이 관측값 자체를 유한표본 정리의 증명으로 제시하지 않는다. Source 모델 추정의 반복은 세 개뿐이다. 보고된 Wilson·bootstrap 구간은 조건부 기술통계이며 선택된 여러 비교의 동시 유의성 주장이 아니다.

이동 calibration과 이동 test는 같은 법칙에서 생성되므로 고정 모델이 잘못됐더라도 해당 조건의 교환가능성을 유지한다. 반면 ID calibration과 이동 test 조합은 보장이 없다. 관측 coverage가 높다는 사실이 그 조합에 대한 보장으로 바뀌지는 않는다. 고정 H=10은 이동 조건의 실제 수명보다 큰 경우가 많으므로 목표 자체가 불가능한 경우도 많았다. 이전 scale 기반 목표와 다르게 이런 어려움을 결과에 그대로 반영했다.

근거: uq/summary.json, cohort_trials.csv, evaluation_only_replay_seed〈seed〉.npz.

### 6.3 예산과 관측 정책의 효과

| 조건 | B=0 목표 달성 | B=10 목표 달성 | B=40 목표 달성 | B=40 완전관측 목표 한계 |
| --- | --- | --- | --- | --- |
| ID/ID | 32 | 44 | 58 | 78 |
| 이동/이동 | 7 | 8 | 8 | 8 |
| ID/이동 | 0 | 1 | 2 | 9 |

Max family 3의 ID 조건에서 rank-cost 정책은 random보다 120코호트 중 5개를 더 성공시켰다. 성공률 차이는 4.17%p, 짝지은 코호트 bootstrap 95% 기술 구간은 [0.83, 8.33]%p였다. 제한 비용 차이는 -1.796, 구간은 [-2.666, -1.038]이었다. 다른 이동 조건에서는 성공률 차이가 0이었다. 이미 임계값을 계산할 수 있는 이 문제에서는 복잡한 rollout보다 간단한 rank-cost를 강한 기준으로 유지할 이유가 있다.

실제 관측 query는 3,409회, 검사한 상태는 16,369개였다. Score 및 quantile dominance, 관측 budget, 첫 목표 달성 후 중단, replay 일치, coverage 포함관계, 하한 단조성, horizon 동치의 위반은 모두 0이었다. 같은 neural 모델을 세 번 복제한 경우와 한 번 사용한 경우의 결과 차이도 0이었다. 더 큰 가족의 max-score quantile이 작아지는 위반도 0이었다.

Interval-censored 고장이 (a,b]로 보고되면 수명 하한은 a이다. b 또는 보고 도착 시각을 하한으로 사용하지 않는다. 현재 행동 집합에는 과거 실패 기록을 더 정밀하게 좁히는 행동이 없으므로 실패 이후의 불가능성 판단은 이 행동 집합에 한정된다. 새로운 관측 행동을 추가하면 비용 하한과 상태 전이를 다시 정의해야 한다.

근거: paired_policy_comparisons, query_traces.csv, tests_v3/test_uq_v3.py.

## 7. 고정 마감과 공통 증거 질량

과거를 공유하는 생존 정보만 갱신하고 절대 horizon H는 고정하면, 시각 d에서의 남은 고장위험은

\[
p(d)=\frac{F(H)-F(d)}{1-F(d)}.
\]

Threshold c와 비교할 때는 공통 evidence Z를 유지한 margin N_H−cZ−(1−c)N_d를 사용할 수 있다. 독립적으로 계산한 numerator와 denominator를 섞어 의존성을 없애면 안 된다.

실행 전에 D<H를 고정하고 horizon 위험의 하한 L_H 및 D까지 고장확률의 상한 U_D가 L_H−c−(1−c)U_D>0을 만족하면, 살아남은 상태에서 D 이내에 완료되는 해당 결정을 승인할 수 있다. Posterior·history·plan·H·c 중 하나라도 바뀌면 인증을 무효화한다. 완료가 늦어졌다는 이유로 같은 인증의 유효기간을 반복 연장하지 않는다.

| 검사 | 최종 결과 |
| --- | --- |
| 독립 유한 확률모형 | 300 |
| 반복 비교 행 | 14,400 |
| 과거 판단을 그대로 사용해 불리한 switch | 1,846 |
| 고정 마감 인증으로 승인 | 4,917 |
| 승인 후 불리한 switch | 0 |
| 완료 시점의 정확한 비교는 양수이나 보수적으로 거절 | 2,994 |
| 만료·상태 변경 후 승인 또는 공통 질량 부호 불일치 | 모두 0 |

14,400행을 독립 시험으로 세지 않는다. 300개의 모형에서 threshold, deadline, 완료 시각을 반복한 구성 실험이다. 완전한 finite-law CDF는 evaluator 비교에 사용하며 온라인에서 비용 없는 oracle처럼 취급하지 않는다. 이벤트 소속도 저장된 유리수 시각과 정수 atom 좌표를 정확히 비교한다.

유리한 가능한 switch를 거절한 건수도 남겼다. 안전한 유지가 항상 비용 최적이라는 결과는 아니다. 실제 장비의 posterior CDF 상·하한, 시간 불확실성과 비용 모델은 별도 검증이 필요하다. 실제 유지보수 명령은 수행하지 않았다.

근거: operational/deadline_cases.csv, summary.json, tests_v3/test_operational_v3.py.

## 8. 알고리즘의 참신성과 현재 증거의 수준

구현이 새롭다는 사실과 연구 분야에서 최초라는 주장은 다르다. 아래 판단은 이번에 읽은 주요 선행연구와 실제 비교 실험에 기초한다. 포괄적인 우선권·특허 신규성 조사를 수행한 것은 아니다. 독창성을 주장할 때는 구성요소 이름보다 어떤 실패를 해결하고 어떤 강한 기준을 넘어섰는지를 중심으로 써야 한다.

| 방향 | 기존에 알려진 구성 | 이번에 구체화한 기여 후보 | 현재 주장 가능한 범위 |
| --- | --- | --- | --- |
| PHT | 물리적 clock, Bayesian 추론, 모델 혼합, 학습·배포 표현 일치 | 공유된 관측 목표·정규화 evidence·미래 계획 의존 식별 진단을 연결하고 parametric 대조군으로 검증 | 비교의 정당성과 조건부 효과. 원 LSTM 성능 우월성은 미확인 |
| ABC | 박스 회귀, projection, convex mixture, concentration 기반 위험 통제 | 원 GT를 유지하는 bounded correction과 fixed-basis 모멘트 상계, scene calibration의 분리 | 학습 목표 수정의 이득과 envelope 병목 확인. Robust QP 정확도 개선은 미확인 |
| PDE | 잔차 사후 오차 추정, convex perspective·duality, reduced 계산의 재사용 | 출력과 증명 승수의 공동 계산, 저장 끝점 재검증, θ별 Gram 재인증, 정확한 no-op 판정 | 선언한 다항식 문제의 비증가 인증과 동일 출력에서의 측정된 계산 절감 |
| UQ | Split conformal, finite-family 동시 보호, Bonferroni, 수동 censoring 상계 | 고정 가족의 signed max score를 실제 목표 H와 관측 cost·first hit에 연결 | 교환가능성과 passive 조건에서의 유효성, 비용 정책의 제한된 실험 이득 |
| 마감 | 조건부 생존 확률, 공통 evidence margin | 완료 시각·상태 version을 포함한 재사용 가능한 고정 expiry 규칙 | 유한 모형의 정확한 검증. 실제 운영 이득은 미확인 |

논문의 핵심 주장을 “physics loss를 추가한 신경망”으로 두면 이번 강한 대조군이 설명하는 효과와 겹친다. 더 설득력 있는 기여는 출력이 언제 유효한지 판정하는 구조, 목표에 따라 달라지는 식별 가능성, 실제 저장값의 증명, 그리고 불가능한 개선을 찾는 계산을 생략하는 원리다. 성능 논문으로 전개하려면 이 구조가 실제 데이터·고차원 문제에서 어느 비용을 줄이는지 별도로 보여줘야 한다.

NN의 새로운 architecture 자체, 모든 shift에서의 정확도 상승, 원 PHT 또는 원 ABC 전체에 대한 우월성, 새로운 일반 conformal 정리의 최초성은 이번 증거로 주장하지 않는다. [R1]~[R7]의 기존 범위와 새로운 결합의 실제 결과를 구분해야 한다.

## 9. 보존할 부분과 다음 개발의 우선순위

| 우선순위 | 유지할 결정 | 다음에 의미가 있는 변경 | 판정 기준 |
| --- | --- | --- | --- |
| 1. ABC 표현 범위 | 원 GT 손실, 기존 v2 기준선, scene 단위 감사 | 보고용 outer region과 정확도용 point estimate를 분리하거나 물리적 근거가 있는 BI를 재설계 | 먼저 envelope oracle floor와 GT 포함률이 충분한지 확인. 이후에만 복잡한 gate 검토 |
| 2. PHT 미래 계획 | Parametric posterior, 공통 likelihood 목표, 독립 최종 calibration | 실제 PHT encoder에 배포 표현 일치 연결. 목표 RUL의 식별 가능성에 맞춘 추가 측정 설계 | NN 효과가 posterior shrinkage와 구분되고, 미래 부하 이동에서도 강한 parametric 기준을 넘는지 확인 |
| 3. PDE 계산 | 정확한 끝점 검증, 현재 θ에서의 재인증, 검증된 조기 no-op | 독립적인 정보를 주는 중심과 저비용 잔차 표현을 확보. 재사용 범위 밖이면 중심 갱신 | 추가 구의 정보 이득과 캐시 준비·재인증 비용을 함께 비교. 같은 출력 제약의 직접 해법 포함 |
| 4. UQ 효율 | 고정 양의 H, 절대 B, rank-cost, 첫 달성 중단 | 독립 개발셋에서 가족 크기를 줄이고 중복·약한 모형 제거. 실제 수동 관측 비용을 반영 | 동시 coverage뿐 아니라 달성률·제한 비용·하한 크기와 모든 모델 추론 비용 비교 |
| 5. 원 방법 검증 | 기존 논문과 합성 실험의 경계 | 원 LSTM/검출기, 실제 데이터 split과 학습 설정을 확인한 뒤 adapter 연결 | 실제 PHT·BDD 평가로 이어지는 코드·데이터 provenance와 unit/scene split 감사 |

이 우선순위는 아직 실행하지 않은 추가 실험을 완료했다고 표현한 것이 아니다. 이번 릴리스는 위에서 명시한 구현과 합성 실험까지 완료했다. 실제 원 방법을 연결하려면 해당 원 코드·데이터·고정 평가 분할이 필요하다. 현재 자료에 없는 원 LSTM 구조나 데이터 결과를 임의로 채워 넣지 않았다.

실무 기본값을 고를 때는 단순한 강한 기준이 중요하다. PHT에서는 parametric posterior를 제거할 근거가 부족하다. ABC에서는 current BI 범위 안의 NN·QP를 기존 v2 정확도 모형의 대체로 채택하기 어렵다. PDE에서는 허용된다면 직접 Newton이 우선 비교 대상이다. UQ에서는 모델 가족을 키우기 전에 독립 개발셋의 단일 선택을 유지할 이유가 있다. 조기 no-op처럼 출력은 같고 불필요한 계산만 줄이는 변경은 이번 측정이 직접 지지한다.

## 10. 수치·통계·증명의 구분과 검증 결과

| 유형 | 이번 확인 | 의미와 경계 |
| --- | --- | --- |
| 대수적 반례 | GT clipping, 이력 중복 사용, 식별 불가능, probe로 목표 변경 | 구성 사례의 계산이다. 학습 성능 데이터로 세지 않음 |
| 정확한 개별 인증 | PDE의 연속 다항식 적분·저장 끝점 Qcert, finite-law expiry | 해당 모형·계수·경계조건과 상태가 참일 때의 증명 |
| 통계적 보장 | Bounded fixed-basis 위험 상계, 교환가능한 complete max score | 모집단·독립성·고정 모델 조건이 필요. ABC·UQ의 부동소수점 판정은 방향 반올림 인증이 아님 |
| 수치 감사 | PHT order128/256, SLSQP 목적함수·feasibility | 표본 입력에서의 계산 안정성. 전체 함수 공간의 오차 증명과 다름 |
| 학습·성능 실험 | RMSE, Brier, IoU, scene MSE, coverage, 목표 달성, 실제 비용 | 합성 탐색적 결과. 독립 seed·scene·path·cohort 단위를 유지 |

| 검증 항목 | 결과 |
| --- | --- |
| 기존 tests | 47 |
| 기존 tests_v2 | 66 |
| 신규 tests_v3 | 68 |
| 전체 테스트 | 181 |
| 테스트 실패 | 0 |
| 기존 archive 파일 해시 변경 | 0 / 418 |
| 최종 실행 중 실험 소스 변경 | False |
| PHT 계획 범위 계약 위반 | 0 |
| ABC envelope·B0 recall 계약 위반 | 0 |
| PDE 승인 후 오차 증가·상계·envelope 위반 | 0 |
| PDE 조기 검사 사용 여부의 끝점 차이 | 0 |
| UQ 관측 계약 위반 | 0 |
| 마감 인증 계약 위반 | 0 |

출시 전 다음 수정들을 기록했다. 잘못된 초안을 최종 결과처럼 보존하지 않고, 초기 구현과 수정 내용 및 회귀 검증을 함께 남겼다.

1. PHT의 rank 판정과 목표 분산 계산에서 서로 다른 SVD truncation 기준을 쓰던 부분을 같은 기준으로 통일했다.
2. PDE standalone verifier의 잘못된 길이·NaN·Inf 입력을 no-op 분기 전에 거부하도록 했다. 캐시 구 선택 시간도 비용에 넣었다.
3. ABC 큰 batch 안의 음수 폭·높이 candidate가 전체 생성기를 중단시키던 실패를 재현하고, 명시적인 scene 단위 geometry rejection으로 수정했다. Support 조건이나 표본 수를 완화하지 않았다.
4. 유한 확률모형의 atom 소속을 부동소수점 t×100 비교 대신 저장된 시각의 정확한 유리수 비교로 바꿨다.
5. 완료된 첫 파일럿에서 발견한 PDE의 불필요한 반복을 정확한 v∈C 조기 검사로 제거하고, 검사 없는 동일 질의 대조군을 추가해 전체를 재실행했다.

각 수정의 초기 동작·수정 동작·근거는 docs_v3/review_and_amendments.json에 있다. 중단된 실행 기록은 first_run_failure.log, 조기 검사 전의 진단은 pde_before_early_exit_summary.json에 남겼다. 최종 성능 표는 results/v3만 사용한다. 이전 실패·개발 smoke의 표본을 최종 표본에 합치지 않았다.

## 11. 계산 비용과 재현

| 모듈 | 최종 순차 wall time, 초 |
| --- | --- |
| pht | 21.28271 |
| vision | 20.57772 |
| pde | 11.06357 |
| uq | 6.630394 |
| operational | 1.749178 |

전체 61.986초에는 학습, 수치 reference 계산, evaluator 검사와 결과 기록이 포함된다. 모듈 내부의 online latency 표는 그 방법에 필요한 단계만 따로 측정한다. PHT의 256-order reference 비용, PDE의 evaluator용 참해 오차, 캐시 구축비 등을 무료 온라인 계산으로 숨기지 않았다. 이미 존재한 v2 NN 학습비는 이번 재학습비로 세지 않는다.

동일한 서버에서 실행했지만 CPU를 독점 예약하지 않았으므로 host scheduling과 clock 변동은 남는다. 서로 다른 개발 실행의 wall time을 알고리즘 가속으로 해석하지 않는다. PDE 조기 no-op의 효과는 최종 실행 안에서 같은 질의의 두 경로를 교대로 측정한 값이다. 작은 microsecond 차이는 특정 환경의 관측값이며 다른 하드웨어로 일반화할 수 없다.

재현 환경: Linux-6.18.57-x86_64-with-glibc2.41. Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0. GPU나 외부 학습 서비스를 사용하지 않았다. 입력 난수와 모델 초기화 seed, 보존된 체크포인트 해시는 프로토콜 및 각 branch의 provenance에 포함했다.

압축 파일을 풀고 pht_abc_pinn_pilot 디렉터리에서 실행한다. 기존 결과를 덮어쓰지 않도록 새 output 경로를 사용한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v3.run --out results/v3_reproduced --seeds 101 202 303
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests_v2 -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests_v3 -v
```

원 v2 checkpoints의 상대 경로를 유지해야 한다. 전체 runner를 순차로 실행하고 시간 비교 중에는 다른 실험을 동시에 실행하지 않는다. requirements.txt와 README_v3.md를 함께 제공한다. 실험과 보고서 생성 스크립트는 파일 미리보기나 GUI viewer를 실행하지 않는다.

## 12. 산출물과 근거 경로

| 산출물 | 내용 |
| --- | --- |
| PHT_ABC_PINN_v3_Implementation_Analysis_KR.md | 본 분석. 설계·수식·최종 결과·한계·연구 판단 |
| PHT_ABC_PINN_v3_Results.json | 다섯 모듈의 최종 기계 판독 결과 |
| PHT_ABC_PINN_v3_Code_and_Results.zip | 보존한 v1/v2, 추가 v3 코드·테스트·프로토콜·새 체크포인트·CSV/NPZ·정확한 증명과 전체 로그 |
| results/v3/run_metadata.json | 소스 해시, 의존성, 시간, 원 baseline 보존 검사 |
| results/v3/verification_summary.json | 전체 테스트와 결과 계약 검사 |
| MANIFEST_v3.sha256 | 배포 패키지 파일별 SHA-256 |

모든 표의 계산은 scripts_v3/build_report.py에서 최종 JSON을 읽어 수행한다. 절대 성능, 상대 변화율과 runtime은 새 결과를 과거 실행의 수치로 덮어쓰지 않는다. User-facing 보고서와 기계 판독 결과, 원시 결과가 같은 최종 실행을 가리키는지 확인한 뒤 배포한다.

## 참고문헌

외부 문헌은 방법의 출처와 기존 연구 범위를 설명한다. 본 보고서의 실험 수치는 함께 제공하는 원시 결과에 근거한다. 아래 자료는 2026-11-27에 확인했다. 외부 문헌의 성능 수치를 이번 새 실험 결과처럼 재사용하지 않았다.

[R1] Jinwoo Bae, Zhimin Xi. Learning of physical health timestep using the LSTM network for remaining useful life estimation. Reliability Engineering and System Safety 226, 108717, 2022. DOI: https://doi.org/10.1016/j.ress.2022.108717. 저자 소속기관 기록: https://www.researchwithrutgers.org/en/publications/learning-of-physical-health-timestep-using-the-lstm-network-for-r/

[R2] Jinwoo Bae, Zhimin Xi. Probability-based bounding box with confident object localization for autonomous navigation. ASME IDETC-CIE, 2024. DOI: https://doi.org/10.1115/DETC2024-143485. 저자 소속기관 기록: https://www.researchwithrutgers.org/en/publications/probability-based-bounding-box-with-confident-object-localization/

[R3] Andreas Maurer, Massimiliano Pontil. Empirical Bernstein Bounds and Sample Variance Penalization. COLT 2009. https://arxiv.org/abs/0907.3740

[R4] Stephen Boyd, Lieven Vandenberghe. Convex Optimization. Cambridge University Press, 2004. 공식 저자 공개본, perspective 및 duality 부분: https://www.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf. 공식 페이지: https://web.stanford.edu/~boyd/cvxbook/

[R5] Vladimir Fanaskov, Alexander Rudikov, Ivan Oseledets. Neural functional a posteriori error estimates. 2024 preprint. https://arxiv.org/abs/2402.05585

[R6] Emmanuel Candès, Lihua Lei, Zhimei Ren. Conformalized Survival Analysis. https://arxiv.org/abs/2103.09763

[R7] Ruiting Liang, Wanrong Zhu, Rina Foygel Barber. Conformal prediction after data-dependent model selection. arXiv:2408.07066v4, 2026-04-16 revision. https://arxiv.org/abs/2408.07066
