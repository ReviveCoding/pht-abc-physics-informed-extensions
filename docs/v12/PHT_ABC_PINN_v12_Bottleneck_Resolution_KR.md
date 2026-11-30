# PHT·ABC 물리 기반 확장 v12: 병목 해결 우선순위 실험 결과

## 1. 실행 범위

v12는 v1-v11 결과를 동결한 뒤, 현재 가장 큰 병목으로 진단된 failure-mode gate, unknown-shift ABC applicability, outer calibration, PDE pre-solve routing, UQ action-space를 우선순위대로 구현·확인했다. 합성 confirmation은 기존과 분리된 10개 seed를 사용했다. C-MAPSS multi-seed와 BDD100K는 승인된 원본 데이터가 현재 런타임에 탑재되지 않아 결과를 만들지 않고 gate로 보존했다.

## 2. 전체 판정

| 작업 | 판정 | 핵심 결과 |
|---|---|---|
| PHT 다축 gate | Go | Macro RMSE 7.6204 → 3.3337, 56.3% 감소 |
| C-MAPSS multi-seed·faithful PHT | Scaffold go, training gate | 3-stage architecture·재색인 계약 구현, v11 one-fit 결과 보존 |
| ABC unknown-shift selector | Partial go | Leave-range NMS loss 0.0332 → 0.0272; joint 일반화 실패 |
| Outer conditional calibration | Partial go | Joint coverage 88.5%, area 3.09 |
| PDE pre-solve router | Go with scope | Mean certified time 8.41 → 6.41 ms |
| UQ richer actions | Go as mechanism | Shift budget 10 success 58.1% → 92.2% |
| BDD100K | Not executed | 승인된 sequence/annotation/prediction bundle 없음 |
| Regression | Go | 누적 229 tests 통과 |

## 3. PHT multi-axis gate

| 조건 | Tri-regime | Calibrated gate | 변화 | Switch | Unsafe switch |
|---|---:|---:|---:|---:|---:|
| id | 3.2536 | 2.9226 | -10.2% | 8.8% | 4.6% |
| noisy | 13.2695 | 5.7599 | -56.6% | 43.9% | 15.9% |
| missing | 6.2071 | 3.6367 | -41.4% | 22.4% | 8.3% |
| short_history | 16.6277 | 5.3798 | -67.6% | 52.2% | 18.1% |
| missing_noisy | 19.1135 | 6.4789 | -66.1% | 55.9% | 16.4% |
| heldout_load | 0.2997 | 0.2997 | +0.0% | 0.0% | 0.0% |
| heldout_noisy | 0.9388 | 0.9388 | +0.0% | 0.0% | 0.0% |
| future_load_shift | 1.2533 | 1.2533 | +0.0% | 0.0% | 0.0% |

Calibrated gate는 다섯 quality-failure 조건에서 큰 개선을 냈고, declared load-OOD 세 조건에서는 hard shield가 switch를 0으로 만들어 기존 물리 branch를 정확히 보존했다. Macro RMSE는 7.6204에서 3.3337로 56.3% 감소했고, expert oracle gap의 79.3%를 회수했다. 다만 ID 차이는 통계적으로 확정적이지 않고, noisy·missing·short 조건에서 unsafe switch가 남아 있어 배포 gate로 바로 해석하면 안 된다.

## 4. ABC NMS applicability

| Regime | Residual | Cross-family selector | Declared selector | Oracle |
|---|---:|---:|---:|---:|
| id | 0.00475 | 0.00475 | 0.00475 | 0.00375 |
| detection_range_shift | 0.03317 | 0.02717 | 0.02633 | 0.01025 |
| geometry_bias | 0.00275 | 0.00275 | 0.00275 | 0.00275 |
| joint_shift | 0.05100 | 0.05100 | 0.03050 | 0.01483 |

Leave-one-shift-family-out selector는 detection-range shift에서만 개선됐고 oracle gap의 26.2%를 회수했다. Geometry-bias와 joint-shift에서는 incumbent로 붕괴했다. 따라서 unknown-shift applicability는 여전히 핵심 병목이다.

## 5. Outer calibration

| Regime | Global metric coverage/area | Observable-group coverage/area |
|---|---:|---:|
| id | 100.0% / 3.68 | 92.8% / 1.85 |
| detection_range_shift | 84.5% / 2.65 | 89.5% / 2.88 |
| geometry_bias | 99.9% / 3.77 | 93.3% / 2.49 |
| joint_shift | 82.1% / 2.81 | 88.5% / 3.09 |

Observable depth·bias group calibration은 ID와 geometry-bias의 area를 크게 줄이고, range·joint의 coverage를 target에 가깝게 이동시켰다. 그러나 joint는 area 3.09, coverage 88.5%로 90%/3.0 목표를 동시에 충족하지 못했다.

## 6. PDE pre-solve router

| Policy | Mean time | Certified | Fallback |
|---|---:|---:|---:|
| cold | 8.412 ms | 100.0% | 0.00% |
| learned_router | 6.412 ms | 100.0% | 1.25% |
| descriptive_rule | 7.112 ms | 100.0% | 0.00% |
| oracle | 5.895 ms | 100.0% | 0.00% |

Learned router는 cold보다 23.8% 빠르고 oracle 시간 gap의 79.5%를 회수했다. 모든 endpoint가 최종적으로 인증됐고 bound violation과 linear fallback은 0이었다. 다만 4,096-DOF manufactured family이며 1.25% cold fallback이 존재한다.

## 7. UQ richer action space

| Condition/Budget | Cheapest success/cost | Myopic success/cost | Adaptive success/cost |
|---|---:|---:|---:|
| id/10 | 84.3% / 2.05 | 97.3% / 1.33 | 97.4% / 1.35 |
| id/20 | 84.8% / 3.52 | 99.0% / 1.43 | 98.9% / 1.46 |
| shift/10 | 58.1% / 5.01 | 92.2% / 3.22 | 90.8% / 3.27 |
| shift/20 | 59.2% / 9.08 | 98.0% / 3.68 | 97.7% / 3.78 |

기존 passive follow-up에서는 정책들이 같은 행동을 했지만, 서로 다른 비용과 정보 품질을 갖는 action을 추가하자 myopic VOI가 shift에서 성공률과 비용을 모두 크게 개선했다. 이는 정책 모델보다 action space가 이전 병목이었다는 직접적인 증거다. 단, full-information ceiling이 100%인 선언적 simulation이므로 proof-of-mechanism으로 해석해야 한다.

## 8. 실데이터와 검증 gate

- C-MAPSS: v11 official-data one-fit benchmark는 보존했다. 논문 명세에 따른 3단계 LSTM, reference-unit 선택, 마지막 PHT 기반 temporal re-indexing, LSTM 35·FNN 50·dropout 0.5 구조는 구현·단위 검증했지만 multi-seed 성능 재현은 raw data와 반복 학습 protocol 부재로 미실행이다.
- BDD100K: 승인된 sequence·annotation·prediction bundle 부재로 미실행.
- 누적 회귀: v1-v12 229 tests 통과.
- 실험 결과는 synthetic specialist benchmark, manufactured PDE, synthetic UQ action benchmark 범위로 제한한다.

## 9. 최종 채택 구조

```text
PHT: multi-axis quality diagnostics → hard load-OOD shield → calibrated specialist gate → risk ranking
ABC: generic residual incumbent → range-specific cross-family challenger → observable-group outer calibration
PDE: pre-solve time/certification router → cold fallback → exact QoI certificate
UQ: heterogeneous observation actions → myopic/adaptive value policy
```
