# PHT·ABC 물리 기반 확장 v5: 개선 구현, 실험 결과와 연구 판단

릴리스 0.5.0. 작성일 2026-11-27. 본 결과는 합성 기전 검증이며 원 PHT 3단계 LSTM·C-MAPSS 또는 원 ABC RGB detector·BDD100K 전체 실험을 재현한 결과가 아니다.

## 1. 실행 범위와 전체 판단

v5는 v4에서 남은 병목을 직접 겨냥했다.

1. PHT clock에 과거 부하 OOD와 미래 계획 OOD를 구분하는 hard router, 관측 가능한 불확실성 특징을 사용하는 soft router를 구현했다.
2. PHT RUL 표현에는 sensor-only, health-only, sensor+health 전문가와 uncertainty-aware representation router를 구현했다.
3. ABC에는 장면 공통 geometry-bias classifier, bias-aware point fusion, 후보 분산·geometry drift·range drift를 결합한 dynamic outer scale을 구현했다.
4. PDE에는 여러 trust radius의 certified Newton 후보와 development-selected solver router를 구현했다.
5. UQ에는 guarded PHT를 포함한 모델 family와 residual correlation·추론비용을 반영한 family selection을 구현했다.
6. 마감 판단에는 평균 latency 대신 calibration된 latency upper quantile을 사용하는 compute router를 구현했다.

최종 순차 실험은 독립 data seed 101, 202, 303으로 수행했다. 기존 v1~v4 코드와 결과는 그대로 보존했다.

| 검증 항목 | 결과 |
|---|---:|
| 독립 data seeds | 3 |
| 전체 테스트 | 190개 |
| 테스트 실패 | 0개 |
| 기준 archive 검산 | 610개 파일 |
| 변경된 기존 파일 | 0개 |
| 누락된 기존 파일 | 0개 |
| 최종 실행 중 source 변경 | 없음 |
| 전체 v5 순차 실행시간 | 23.974초 |

이번 결과의 핵심은 다음과 같다.

- PHT clock에서는 단순한 OOD-type hard router가 다섯 조건 평균 RMSE를 가장 낮췄다. Soft uncertainty router는 future-only shift에서 가장 좋았지만 ID·past-load OOD에서 일부 손실이 있었다.
- PHT representation router는 다섯 조건 평균 RMSE를 sensor-only보다 약 16.4% 줄였지만, ID에서는 mixed expert보다 나빴고 selective uncertainty score가 모든 OOD에서 신뢰도 순위를 올바르게 만들지는 못했다.
- Vision의 scene-level bias gate는 global fusion 대비 geometry-bias와 joint-shift를 개선했다. 그러나 geometry-bias에서 기존 ABC를 완전히 회복하지 못했다.
- Dynamic outer scale은 stress calibration의 box 면적을 약 24~38% 줄이면서 joint-shift coverage를 높였지만, range·joint shift에서 90% coverage를 달성하지 못했다.
- PDE router는 NN보다 오차를 92~96% 줄였으나 직접 Newton보다 훨씬 느리고 부정확했다. 안전 위반은 0건이었다.
- UQ diversity penalty는 family 선택을 개선하지 못했다. Shift에서 상호보완적인 model family를 과도하게 제거하는 음성 결과가 나왔다.
- Latency quantile router는 mean-latency router보다 deadline miss를 약 78.8% 줄였지만 평균 순이익은 약 2.6% 낮았다.

## 2. PHT clock router

### 2.1 모델과 특징

비교한 clock posterior expert는 다음 세 개다.

- Parametric posterior
- Neural posterior
- v4 guarded posterior

Hard router는 관측 가능한 OOD 유형을 직접 사용한다.

- 과거 부하 history가 training support 밖이면 neural posterior
- 과거 history는 ID이고 미래 계획만 support 밖이면 guarded posterior
- ID 또는 noise-only이면 neural posterior

Soft router는 독립 development unit에서 다음 특징을 사용해 세 expert의 convex weights를 학습했다.

- 과거 부하 support 거리
- 미래 부하 support 거리
- sensor fit residual과 noise indicator
- neural residual과 parametric residual의 비율
- neural·parametric clock 또는 RUL disagreement

최종 posterior mean과 horizon별 failure probability는 expert posterior의 convex mixture로 계산했다.

### 2.2 조건별 RMSE

| 조건 | Parametric | Neural | Guarded | Hard router | Soft router |
|---|---:|---:|---:|---:|---:|
| ID | 3.3312 | 2.9458 | 2.9458 | 2.9458 | 3.0242 |
| Noise 증가 | 5.2937 | 5.1823 | 5.1823 | 5.1823 | 5.2063 |
| Past-load OOD | 0.2956 | 0.2517 | 0.2952 | 0.2517 | 0.2624 |
| Past-load OOD + noise | 0.8919 | 0.8666 | 0.8912 | 0.8666 | 0.8738 |
| Future-only load shift | 1.0045 | 1.0113 | 0.8932 | 0.8932 | 0.8764 |

다섯 조건의 단순 평균 RMSE는 다음과 같다.

| 방법 | 평균 RMSE |
|---|---:|
| Hard OOD-type router | 2.0279 |
| Guarded posterior | 2.0415 |
| Soft uncertainty router | 2.0486 |
| Neural posterior | 2.0515 |
| Parametric posterior | 2.1634 |

### 2.3 해석

Hard router가 평균적으로 가장 좋았다. 이는 v4의 실패 원인을 직접 반영한 단순 규칙이다.

- Past-load OOD에서는 neural clock이 sensor history를 이용해 parametric model의 오지정을 일부 보정했다.
- Future-only OOD에서는 neural tail을 계속 외삽하지 않고 parametric tail로 복귀하는 guarded model이 안정적이었다.
- ID와 noise-only에서는 neural이 parametric보다 좋았다.

Hard router는 future-only shift에서 neural posterior보다 RMSE를 약 11.7% 줄였고, past-load OOD에서는 guarded posterior보다 약 14.7% 줄였다.

Soft router는 future-only shift에서 0.8764로 가장 좋았다. Guarded posterior보다 약 1.9%, neural posterior보다 약 13.3% 좋았다. 그러나 ID에서 hard router보다 약 2.7%, past-load OOD에서 약 4.2% 나빴다. 평균적으로 hard router를 넘지 못했다.

현재 soft router는 모든 조건을 자동으로 해결하는 모델이 아니다. Future-only 외삽에서는 추가 이득이 있지만, 쉬운 ID와 past-load OOD에서는 전문가를 섞으면서 불필요한 편향을 만들었다.

### 2.4 Clock router의 채택 판단

| 구성 | 판단 |
|---|---|
| Hard OOD-type router | 현재 기본 경로로 채택할 가치가 있음 |
| v4 guarded posterior | Future-only OOD 전용 강한 기준으로 유지 |
| Soft uncertainty router | Future-only shift challenger로 유지. 기본 경로 채택은 보류 |
| Parametric posterior | 외삽 안정성과 해석을 위한 기준으로 유지 |
| Neural posterior | ID·past-load OOD expert로 유지 |

다음 개선은 soft router를 더 크게 만드는 것이 아니라, hard rule을 유지하면서 경계 사례에서만 soft routing을 허용하는 것이다.

## 3. PHT representation router

### 3.1 전문가와 router 특징

비교한 RUL expert는 다음과 같다.

- Sensor-only head
- Health-only head
- Sensor+health mixed head

두 encoder 초기화의 health proxy disagreement를 이용해 encoder uncertainty를 만들었다. Router 입력은 다음이다.

- 과거 부하 support 거리
- 미래 부하 support 거리
- encoder disagreement
- parametric exposure와 learned health proxy의 discrepancy
- sensor history에 대한 물리 fit residual

Router는 독립 development data에서 expert predictions를 convex mixture하도록 학습했다.

### 3.2 결과

| 조건 | Sensor only | Health only | Sensor+health | v4 support gate | v5 uncertainty router |
|---|---:|---:|---:|---:|---:|
| ID | 4.7534 | 7.5427 | 4.4762 | 4.6480 | 4.6739 |
| Noise 증가 | 6.7084 | 8.1711 | 6.7548 | 6.7538 | 6.4277 |
| Past-load OOD | 2.9237 | 3.7641 | 4.4852 | 3.7641 | 1.9917 |
| Past-load OOD + noise | 3.0297 | 3.8228 | 4.1861 | 3.8228 | 2.0885 |
| Future-only load shift | 2.7073 | 3.7357 | 2.4308 | 2.7197 | 1.6507 |

다섯 조건 평균 RMSE는 다음과 같다.

| 방법 | 평균 RMSE |
|---|---:|
| v5 uncertainty router | 3.3665 |
| Sensor-only | 4.0245 |
| v4 support gate | 4.3417 |
| Sensor+health | 4.4666 |
| Health-only | 5.4073 |

v5 router는 sensor-only보다 평균 RMSE를 약 16.35% 줄였다.

### 3.3 Router가 학습한 구조

평균 expert weight는 다음과 같았다.

| 조건 | Health | Mixed | Sensor |
|---|---:|---:|---:|
| ID | 0.160 | 0.626 | 0.214 |
| Noise 증가 | 0.208 | 0.603 | 0.190 |
| Past-load OOD | 0.532 | 0.318 | 0.150 |
| Past-load OOD + noise | 0.597 | 0.289 | 0.114 |
| Future-only shift | 0.211 | 0.543 | 0.246 |

Past-load OOD에서는 health expert 비중을 높였고, ID에서는 mixed expert를 중심으로 사용했다. Future-only shift에서는 단순 support gate처럼 sensor-only를 완전히 선택하지 않고 mixed expert를 중심으로 조합해 성능을 더 높였다.

### 3.4 제한

ID에서는 router RMSE 4.6739가 조건별 최강 mixed expert보다 약 4.4% 나빴다. 즉 평균 성능을 크게 개선했지만 ID 최적화에는 실패했다.

또한 router의 uncertainty score로 예측을 보류했을 때 ID·noise에서는 낮은 coverage에서 RMSE가 좋아졌지만, future·heldout 조건에서는 보류가 오히려 나쁜 사례를 남겼다. 현재 uncertainty score는 모든 OOD에서 오류를 일관되게 순위화하지 못한다.

이 router는 선언된 다섯 합성 regime의 labeled development data를 사용했다. 따라서 보이지 않은 새로운 shift에 대한 일반 OOD 보장은 아니다.

### 3.5 다음 개선

- ID expert를 보호하는 non-inferiority constraint를 router loss에 추가
- Hard support rule과 soft router의 계층 구조 사용
- Uncertainty score를 router entropy가 아니라 out-of-fold absolute error predictor로 별도 학습
- 실제 PHT encoder에서 out-of-fold health feature를 생성해 leakage 없는 router 검증

## 4. ABC vision

### 4.1 Scene-level bias-aware fusion

기존 global fusion은 legacy ABC와 geometry-residual을 고정 비율로 섞었다. v5에서는 한 scene의 세 객체에서 geometry feature 평균과 분산을 계산하고, 장면 공통 geometry bias를 분류하는 작은 logistic classifier를 추가했다.

Bias classifier는 독립 development split에서 다음을 사용했다.

- ID와 detection-range shift를 non-bias
- geometry-bias condition을 bias
- joint-shift는 학습에 넣지 않고 일반화 평가에 사용

Gate는 good-geometry weight, suspected-bias weight, classifier threshold를 개발자료에서 선택했다.

### 4.2 Point IoU

| 조건 | Legacy ABC | Geometry residual | Global fusion | Scene bias gate |
|---|---:|---:|---:|---:|
| ID | 0.8203 | 0.8211 | 0.8248 | 0.8249 |
| Detection-range shift | 0.6687 | 0.7453 | 0.7364 | 0.7363 |
| Geometry bias | 0.6690 | 0.6465 | 0.6564 | 0.6667 |
| Joint shift | 0.5916 | 0.6011 | 0.6089 | 0.6113 |

Scene bias gate는 global fusion 대비:

- ID +0.0001
- Detection-range shift -0.0000 수준
- Geometry bias +0.0103
- Joint shift +0.0024

기존 ABC 대비:

- ID +0.0046
- Detection-range shift +0.0673
- Geometry bias -0.0023
- Joint shift +0.0197

### 4.3 해석

장면 공통 bias cue는 단순 box disagreement보다 효과적이었다. Geometry-bias 조건에서 global fusion 손실의 대부분을 회복했고, joint-shift에도 일반화됐다.

그러나 geometry-bias에서 기존 ABC를 완전히 넘지는 못했다. 따라서 현재 gate는 완전한 안전 fallback이 아니라 평균 bias 완화기다.

Seed별로 선택된 bad-geometry weight가 0.25 또는 0.5였다. Bias로 판단돼도 geometry를 완전히 끄지 않았다. 이는 classifier가 완전히 확신할 수 없고 geometry가 여전히 일부 유용했기 때문이다.

### 4.4 Dynamic outer scale

Dynamic scale은 다음 중 최댓값을 사용했다.

- Candidate spread
- Geometry와 point box의 edge 차이
- Scene bias probability에 비례한 scale
- Range-support distance에 비례한 scale

개발자료에서 scale 계수를 정하고, 독립 calibration에서 final quantile을 계산했다.

Stress-mix calibration에서 dynamic scale과 candidate-only scale을 비교하면 다음과 같다.

| 조건 | Dynamic coverage | Candidate coverage | Dynamic area | Candidate area | 면적 변화 |
|---|---:|---:|---:|---:|---:|
| ID | 98.8% | 99.8% | 4.321 | 6.163 | -29.9% |
| Range shift | 84.9% | 89.1% | 3.230 | 5.182 | -37.7% |
| Geometry bias | 96.2% | 98.3% | 4.570 | 6.294 | -27.4% |
| Joint shift | 64.0% | 60.4% | 3.866 | 5.090 | -24.0% |

Dynamic scale은 outer box 면적을 크게 줄였다. Joint shift에서는 coverage도 3.6%p 높였다. 그러나 range shift coverage는 84.9%, joint shift는 64.0%로 목표 90%에 미달했다.

ID calibration을 shift에 적용한 경우에도 dynamic scale이 candidate-only보다 coverage를 높인 조건이 있었지만, joint shift coverage는 9.7%에 불과했다.

### 4.5 채택 판단

| 구성 | 판단 |
|---|---|
| Point box와 outer box 분리 | 유지 |
| Scene-level bias gate | Global fusion의 개선판으로 유지 |
| 단순 disagreement gate | 폐기 또는 보조 feature로만 사용 |
| Dynamic scale | 면적 효율 개선용 challenger로 유지 |
| Nominal calibration의 shift 보장 | 주장 불가 |
| Stress-mix calibration | 알려진 stress population용 fallback. Joint shift 해결은 미완료 |

다음 핵심은 classifier 복잡도를 높이는 것이 아니라 실제 독립 cue를 추가하는 것이다. Temporal reprojection, camera calibration residual, stereo/LiDAR depth, shared ground-plane error가 필요하다.

## 5. PDE solver routing

### 5.1 구현

- Newton 후보를 trust radius 0.18, 0.30, 0.45에 projection
- 각 endpoint를 exact certificate로 검사
- 승인된 후보 중 observable PDE residual이 가장 작은 것을 선택
- Joint certified correction은 radius 0.45에서 계산
- Development path에서 candidate residual ratio threshold를 선택해 candidate 또는 joint를 라우팅

v4보다 큰 trust radius를 사용하므로 admissible set이 달라졌다. v4 정확도와 직접 이어 붙이지 않는다.

### 5.2 결과

| 조건 | 방법 | L2 제곱오차 | 온라인 시간 |
|---|---|---:|---:|
| ID | NN | 0.000614 | 0.030 ms |
| ID | Newton 1단계 | 5.29e-8 | 0.090 ms |
| ID | Full Newton | 거의 0 | 0.214 ms |
| ID | Multi-radius certified candidate | 0.000144 | 5.190 ms |
| ID | Joint certified | 0.0000106 | 9.547 ms |
| ID | Solver router | 0.0000239 | 7.669 ms |
| Shift | NN | 0.007449 | 0.030 ms |
| Shift | Newton 1단계 | 0.0000219 | 0.087 ms |
| Shift | Full Newton | 거의 0 | 0.245 ms |
| Shift | Multi-radius certified candidate | 0.002271 | 5.247 ms |
| Shift | Joint certified | 0.000537 | 9.994 ms |
| Shift | Solver router | 0.000557 | 8.664 ms |

Router는 NN 대비 오차를 ID에서 96.1%, shift에서 92.5% 줄였다.

Joint correction 대비 router는:

- ID에서 약 19.7% 빠르지만 오차가 2.26배
- Shift에서 약 13.3% 빠르고 오차가 1.04배

Candidate 사용률은 ID 46.9%, shift 32.3%였다.

### 5.3 안전성과 해석

| 검사 | 위반 |
|---|---:|
| 인증 후 실제 오차 증가 | 0 |
| 인증 없이 commit | 0 |
| 출력 envelope 위반 | 0 |

Router는 shift에서 joint와 거의 같은 정확도를 더 낮은 비용으로 얻었다. ID에서는 latency 절감의 대가가 더 컸다.

그러나 직접 Newton은 여전히 훨씬 빠르고 정확하다. 현재 작은 PDE에서 certificate 경로는 solver 경쟁력이 아니라 출력 제약과 안전한 commit이 필요한 경우에만 의미가 있다.

### 5.4 다음 개선

- Development objective에 조건별 accuracy budget을 명시해 ID 오차 증가 제한
- Small PDE에서는 direct Newton을 사전 rule로 선택
- Certificate path는 큰 sparse 문제, hard output constraints, 반복 query에 한정
- Router가 예상 residual뿐 아니라 certificate tightness와 trust-region saturation을 사용하도록 확장

## 6. UQ family selection

### 6.1 구현

후보 모델은 nominal, parametric, neural, guarded이다. 모든 비어 있지 않은 subset에 대해 독립 development data에서 다음을 평가했다.

- Target attainment
- Mean lower bound
- Max-score quantile
- 후보 간 residual correlation
- 추론비용

Fresh calibration을 수행한 뒤 rank-cost 관측 정책으로 평가했다.

### 6.2 결과

Budget 40의 주요 결과는 다음과 같다.

| 조건 | Family | 성공률 | Coverage | 제한 비용 |
|---|---|---:|---:|---:|
| Matched ID | Neural single | 56.7% | 97.8% | 20.241 |
| Matched ID | All 4 | 55.6% | 96.7% | 20.734 |
| Matched ID | Diversity-selected | 55.6% | 96.7% | 20.628 |
| Matched shift | Neural single | 7.8% | 97.8% | 37.732 |
| Matched shift | All 4 | 10.0% | 93.3% | 37.182 |
| Matched shift | Diversity-selected | 7.8% | 96.7% | 37.736 |
| Matched shift | Guarded single | 5.6% | 100% | 38.247 |

Diversity-aware family selection은 성공률을 개선하지 못했다. Shift에서 상호보완적일 수 있는 multi-model family를 residual correlation과 inference cost가 과도하게 벌점화했다.

이것은 명확한 음성 결과다. 현재 diversity penalty를 채택하면 안 된다.

### 6.3 해석

- ID에서는 강한 single neural model이 가장 단순하고 동등하거나 더 좋았다.
- Shift에서는 all-family가 10.0%로 가장 좋았지만 coverage는 낮아졌다.
- Guarded single은 PHT point prediction에서는 유효했지만 UQ 목표 H=10의 lower-bound attainment에서는 가장 보수적이었다.
- Family의 가치는 단순 residual correlation보다 lower-tail complementarity로 측정해야 한다.

다음 family selection 목적은 다음을 직접 사용해야 한다.

- 각 후보가 다른 후보의 lower-bound failure를 복구하는 빈도
- Fresh-calibration quantile 증가량
- 실제 목표 attainment 증가량
- 전체 inference cost

현재의 단순 correlation penalty는 폐기한다.

## 7. 확률적 latency와 마감 판단

### 7.1 구현

두 compute route를 사용했다.

- Fast, 낮은 계산비용과 작은 gain
- Slow, 더 큰 기대 gain과 더 긴 latency

독립 latency calibration 39개로 각 route의 mean latency와 90% upper quantile을 구했다. 비교 정책은 다음과 같다.

- Fast-only
- Mean-latency routing
- Quantile-latency routing

최종 commit 전에는 실제 완료시각이 사전에 발급된 safe expiry 이내인지 다시 검사한다.

### 7.2 결과

| 방법 | Started | Deadline miss | Accepted | Mean net value | Mean cost |
|---|---:|---:|---:|---:|---:|
| Fast-only | 723 | 17 | 706 | 0.3981 | 0.0268 |
| Mean latency | 708 | 33 | 675 | 0.5306 | 0.0594 |
| Quantile latency | 676 | 7 | 669 | 0.5166 | 0.0543 |

Quantile routing은 mean-latency routing 대비:

- Deadline miss 33건에서 7건으로 78.8% 감소
- 평균 순이익 2.64% 감소
- 평균 비용 약 8.7% 감소

모든 정책에서 harmful approval은 0건이었다. 이는 actual completion time에 대한 최종 certificate 검사가 유지됐기 때문이다.

### 7.3 해석

Quantile routing은 expected-value 최적화가 아니라 tail-risk guardrail이다. Mean-latency routing은 평균 순이익이 가장 높지만 deadline miss가 많다. Quantile routing은 약간의 평균 성능을 포기하고 deadline reliability를 높였다.

실제 배포에서는 서비스 요구에 따라 두 정책 중 하나를 선택해야 한다.

| 요구 | 권장 |
|---|---|
| 평균 순효용 우선 | Mean-latency routing |
| Deadline reliability 우선 | Quantile-latency routing |
| 가장 싼 안전 경로 | Fast-only |

## 8. 모듈별 채택 판단

| 모듈 | 채택할 부분 | 보류 또는 폐기할 부분 |
|---|---|---|
| PHT clock | Hard OOD-type router, guarded future-tail, parametric baseline | Soft router의 전면 기본화 |
| PHT representation | Uncertainty router challenger, out-of-fold expert training | 현재 selective uncertainty score의 일반 사용 |
| ABC point | Scene-level bias gate, point/outer 분리 | 단순 disagreement bias detector |
| ABC outer | Dynamic scale로 면적 효율 개선 | Shift-wide 90% coverage 주장 |
| PDE | Exact certificate, multi-radius candidate, development router | Direct Newton 대체 주장 |
| UQ | Single strong model 또는 all-family control | 현재 diversity/cost penalty |
| Operational | Latency quantile guardrail, actual completion recheck | Mean latency를 deadline guarantee처럼 사용 |

## 9. 연구적으로 현재 주장 가능한 것

1. Future-only load extrapolation과 past-history OOD는 서로 다른 clock expert가 필요하며, OOD 유형을 구분하는 hard router가 평균 성능을 개선했다.
2. Observable uncertainty features를 이용한 representation mixture는 sensor-only보다 평균 RMSE를 크게 줄일 수 있지만, ID 비열등성과 uncertainty ranking은 별도 제약이 필요하다.
3. Scene-level geometry feature drift는 단순 ABC-geometry disagreement보다 geometry bias를 더 잘 완화했다.
4. Dynamic confidence scale은 stress-calibrated outer box의 면적을 크게 줄일 수 있지만, 알려지지 않은 joint shift의 nominal coverage를 보장하지 못한다.
5. Certified PDE solver router는 안전한 latency-accuracy trade-off를 제공하지만 작은 문제의 direct Newton보다 우월하지 않다.
6. Residual correlation 기반 UQ family penalty는 이번 설정에서 성능을 개선하지 못했다.
7. Latency quantile routing은 평균 순이익의 작은 손실로 deadline miss를 크게 줄였다.

## 10. 다음 우선순위

1. PHT hard router를 기본으로 두고, 경계 사례에만 soft mixture를 적용하는 hierarchical router를 개발한다.
2. PHT representation router에 ID non-inferiority constraint와 별도 error-ranking model을 추가한다.
3. Vision bias classifier를 temporal reprojection·camera residual·metric depth cue로 교체 또는 보강한다.
4. Dynamic scale은 shift-specific calibration과 abstention을 포함해 coverage-area Pareto curve로 평가한다.
5. PDE router는 큰 sparse 문제와 hard constraint 문제에서만 확장한다.
6. UQ family selection은 residual correlation 대신 lower-tail rescue frequency와 fresh-calibration attainment를 사용한다.
7. Operational routing은 latency quantile의 target level을 expected utility와 deadline miss 비용으로 공동 선택한다.

## 11. 재현

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v5.run --out results/v5_reproduced --seeds 101 202 303

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest discover -s tests_v5 -v
```

기존 tests, tests_v2, tests_v3, tests_v4도 함께 실행했으며 총 190개 테스트가 통과했다. 결과의 직접 근거는 `results/v5/all_results.json`, 각 모듈 CSV, selection JSON, `run_metadata.json`, `verification_summary.json`이다.
