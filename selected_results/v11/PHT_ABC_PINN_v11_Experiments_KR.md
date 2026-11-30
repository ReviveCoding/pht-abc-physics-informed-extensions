# PHT·ABC 물리 기반 확장 v11: 10개 후속 실험 실행 결과

## 1. 실행 범위

v11은 v1부터 v10까지의 frozen 결과를 보존한 상태에서 10개 후속 실험을 실행했다. 합성 확인 실험은 새로운 10개 confirmation seed를 사용했고, PDE는 tolerance와 query continuity에 따른 operating map을 작성했다. NASA C-MAPSS는 공식 데이터에서 별도 real-data benchmark로 실행했으며, BDD100K는 승인된 로컬 bundle 부재로 gate를 통과하지 못해 성능 결과를 만들지 않았다.

## 2. 전체 판정

| 실험 | 판정 | 핵심 결과 |
|---|---|---|
| 1 C-MAPSS | 완료 | 실제 데이터 결과는 합성 결과와 분리 |
| 2 Noise specialist | Go with caveat | GBDT gate가 noise RMSE를 크게 줄이고 load OOD를 완전 shield |
| 3 NMS-aware tuning | Partial go | Bias·joint에서 physics NMS 개선, range에서는 악화 |
| 4 Scene selector | Primary stop, diagnostic go | ID-only selector는 residual로 붕괴, declared selector만 shift 개선 |
| 5 Outer region | Partial go | Metric-depth scale이 range·joint에서 가장 실용적이나 joint 면적비 3을 소폭 초과 |
| 6 PDE map | Go | Loose tolerance는 cold, strict known-mode는 learned/POD, random-field는 previous-query |
| 7 UQ scaling | Keep simple | Cheapest, shortest, rank, myopic가 같은 행동과 결과 |
| 8 BDD100K | Not executed | 승인된 local sequence/annotation/prediction bundle 없음 |
| 9 Reproducibility | Go | 누적 223 tests 통과, manifest·secret scan 수행 |
| 10 Private GitHub | Partial go | Private review branch와 full-source archive 준비 완료; extracted source CI는 원격 전송 제약으로 미실행 |

## 3. 실험 2: PHT noise specialist

| Condition | Tri RMSE | GBDT gate | Simple threshold | Oracle | GBDT specialist use |
|---|---|---|---|---|---|
| id | 3.3223 | 3.1890 | 3.5991 | 2.1147 | 0.3% |
| noisy | 12.7871 | 8.0482 | 5.7985 | 4.3875 | 7.1% |
| heldout_load | 0.3316 | 0.3316 | 0.3316 | 0.3222 | 0.0% |
| heldout_noisy | 0.9046 | 0.9046 | 0.9046 | 0.8268 | 0.0% |
| future_load_shift | 1.2795 | 1.2795 | 1.2795 | 1.2657 | 0.0% |

GBDT gate는 noisy RMSE를 12.7871에서 8.0482로 37.1% 낮췄고 10개 seed 모두 개선했다. ID 평균도 3.3223에서 3.1890으로 소폭 개선했지만 confidence interval은 0을 포함했다. Load OOD와 future-only OOD에서는 hard shield가 specialist 사용을 0으로 만들어 tri-regime 성능을 정확히 보존했다. Simple threshold gate는 noisy RMSE 5.7985로 더 강했지만 ID를 3.5991로 악화시켜 primary gate로 채택할 수 없다.

## 4. 실험 3·4: NMS-aware point correction과 selector

| Regime | Method | NMS scene loss |
|---|---|---|
| id | nms_residual | 0.00400 |
| id | nms_physics | 0.00300 |
| id | selector_idonly | 0.00400 |
| id | selector_declared | 0.00400 |
| id | nms_oracle | 0.00275 |
| detection_range_shift | nms_residual | 0.04242 |
| detection_range_shift | nms_physics | 0.04742 |
| detection_range_shift | selector_idonly | 0.04242 |
| detection_range_shift | selector_declared | 0.03325 |
| detection_range_shift | nms_oracle | 0.01225 |
| geometry_bias | nms_residual | 0.00433 |
| geometry_bias | nms_physics | 0.00592 |
| geometry_bias | selector_idonly | 0.00433 |
| geometry_bias | selector_declared | 0.00433 |
| geometry_bias | nms_oracle | 0.00275 |
| joint_shift | nms_residual | 0.05850 |
| joint_shift | nms_physics | 0.09850 |
| joint_shift | selector_idonly | 0.05850 |
| joint_shift | selector_declared | 0.03550 |
| joint_shift | nms_oracle | 0.02017 |

Primary ID-only selector는 모든 regime에서 residual incumbent를 유지해 추가 이득이 없었다. Declared-regime selector는 detection-range NMS loss를 0.04242에서 0.03325로, joint shift를 0.05850에서 0.03550으로 줄였지만 shift-specific development label을 사용했으므로 diagnostic reference이다. Physics candidate shrinkage는 geometry bias와 joint shift에서는 개선했지만 detection range에서는 0.03492에서 0.04742로 악화했다.

## 5. 실험 5: Metric-depth outer region

| Regime | Scale | Coverage | Outer/GT area |
|---|---|---|---|
| id | fixed | 90.88% | 1.934 |
| id | metric | 93.12% | 1.860 |
| id | hetero_id | 89.38% | 1.868 |
| id | hetero_declared | 93.62% | 1.840 |
| detection_range_shift | fixed | 91.25% | 6.556 |
| detection_range_shift | metric | 89.75% | 2.853 |
| detection_range_shift | hetero_id | 92.25% | 4.609 |
| detection_range_shift | hetero_declared | 87.13% | 2.178 |
| geometry_bias | fixed | 86.50% | 2.813 |
| geometry_bias | metric | 87.75% | 2.299 |
| geometry_bias | hetero_id | 89.88% | 3.567 |
| geometry_bias | hetero_declared | 87.87% | 2.075 |
| joint_shift | fixed | 98.75% | 9.404 |
| joint_shift | metric | 91.62% | 3.113 |
| joint_shift | hetero_id | 96.38% | 5.539 |
| joint_shift | hetero_declared | 83.00% | 2.961 |

Metric-depth scale은 range에서 89.75% coverage와 면적비 2.85, joint에서 91.63%와 3.11을 달성했다. 기존 fixed scale의 range 면적비 6.56, joint 9.40보다 크게 효율적이다. 그러나 joint 면적비 3 이하 목표에는 근소하게 미달했다. Declared heteroscedastic scale은 더 작지만 range·joint coverage가 각각 87.1%, 83.0%로 낮아 primary로 사용할 수 없다.

## 6. 실험 6: PDE tolerance operating map

| Condition | Tolerance | Selected | Time ms | Cold speedup | Certified |
|---|---|---|---|---|---|
| id | 1e-06 | cold_qoi | 32.30 | 1.00 | 100% |
| id | 1e-08 | learned_qoi | 36.05 | 2.64 | 100% |
| id | 1e-10 | learned_qoi | 36.05 | 2.64 | 100% |
| id | 1e-12 | previous_qoi | 94.78 | 1.00 | 100% |
| shift | 1e-06 | cold_qoi | 32.45 | 1.00 | 100% |
| shift | 1e-08 | learned_qoi | 39.60 | 2.32 | 100% |
| shift | 1e-10 | cold_qoi | 91.86 | 1.00 | 100% |
| shift | 1e-12 | cold_qoi | 91.86 | 1.00 | 100% |
| random_field | 1e-06 | previous_qoi | 72.66 | 1.36 | 100% |
| random_field | 1e-08 | previous_qoi | 94.76 | 1.04 | 100% |
| random_field | 1e-10 | cold_qoi | 98.46 | 1.00 | 100% |
| random_field | 1e-12 | cold_qoi | 98.46 | 1.00 | 100% |
| sequential_path | 1e-06 | cold_qoi | 34.16 | 1.00 | 100% |
| sequential_path | 1e-08 | pod_qoi | 36.96 | 2.66 | 100% |
| sequential_path | 1e-10 | pod_qoi | 36.96 | 2.66 | 100% |
| sequential_path | 1e-12 | cold_qoi | 98.22 | 1.00 | 100% |

Tolerance가 느슨한 1e-6 이상에서는 cold-QoI가 가장 빠르다. ID의 1e-8부터 1e-10에서는 learned warm start가 약 2.64배, sequential path에서는 POD가 약 2.66배 빨랐다. Random-field 1e-6에서는 previous-query가 1.36배 빨랐다. QoI bound violation과 linear fallback은 0건이다. 다만 1e-12에서 일부 trajectory가 종료 시점까지 certificate를 얻지 못해 uncertified stop 105건이 기록됐고, 이를 숨기지 않고 policy selection에서 제외했다.

## 7. 실험 7: UQ cohort scaling

| Condition | Policy | Success | Total cost | Full-info ceiling |
|---|---|---|---|---|
| matched_id | cheapest_first | 55.83% | 21.47 | 70.83% |
| matched_id | random | 53.33% | 23.47 | 70.83% |
| matched_id | largest_deficit | 49.17% | 24.63 | 70.83% |
| matched_id | rank_cost | 55.83% | 21.47 | 70.83% |
| matched_id | myopic_voi | 55.83% | 21.47 | 70.83% |
| matched_shift | cheapest_first | 1.67% | 40.42 | 4.17% |
| matched_shift | random | 1.67% | 40.53 | 4.17% |
| matched_shift | largest_deficit | 1.67% | 40.59 | 4.17% |
| matched_shift | rank_cost | 1.67% | 40.42 | 4.17% |
| matched_shift | myopic_voi | 1.67% | 40.42 | 4.17% |

Matched ID budget 40에서 cheapest-first, shortest-effort, rank-cost, myopic VOI가 모두 성공률 55.83%, 총비용 21.47로 완전히 동일했다. Random은 53.33%, largest-deficit은 49.17%였다. 복잡한 정책의 고유 이득이 없으므로 cheapest-first를 기본 정책으로 고정하는 것이 타당하다. Shift에서는 모든 주요 정책이 1.67%로 같고 full-information ceiling도 4.17%로 낮아 predictor가 병목이다.

## 8. 실험 1: C-MAPSS actual-data benchmark

| Dataset | Condition | Best method | Best RMSE | Noise-gate RMSE |
|---|---|---|---|---|
| FD001 | clean | lstm | 14.058 | 14.815 |
| FD001 | noisy | lstm | 13.943 | 14.947 |
| FD001 | missing | lstm | 18.618 | 18.854 |
| FD001 | short | lstm | 16.894 | 17.478 |
| FD002 | clean | gru | 16.629 | 17.054 |
| FD002 | noisy | lstm | 23.964 | 30.595 |
| FD002 | missing | xgboost | 28.055 | 52.084 |
| FD002 | short | noise_gate | 18.197 | 18.197 |
| FD003 | clean | noise_gate | 15.293 | 15.293 |
| FD003 | noisy | pht_proxy | 15.663 | 16.549 |
| FD003 | missing | xgboost | 23.167 | 23.984 |
| FD003 | short | noise_gate | 16.001 | 16.001 |
| FD004 | clean | noise_gate | 19.630 | 19.630 |
| FD004 | noisy | lstm | 29.163 | 30.521 |
| FD004 | missing | xgboost | 33.321 | 45.629 |
| FD004 | short | gru | 21.034 | 21.215 |

이 benchmark는 one-fit smoke/benchmark이며 unit bootstrap interval을 제공한다. `pht_proxy`는 published PHT의 faithful reproduction이 아니므로 원 논문 재현으로 해석하지 않는다.

## 9. 실험 8: BDD100K gate

상태: not_executed. No approved local BDD100K annotation, image, or detector-prediction bundle was found on the connected Windows device under the searched user and E: drive roots. The sequence-split protocol and code path remain gated rather than fabricating a result.

따라서 BDD100K 성능 주장은 하지 않는다. Synthetic ABC 결과만 보존하고, sequence/annotation/prediction bundle이 확보된 뒤 별도 gated branch에서 실행해야 한다.

## 10. 최종 채택 구조

```text
PHT: load-OOD shielded GBDT noise gate → tri-regime or XGBoost specialist
ABC: generic residual incumbent → declared-use-only physics/NMS selector → metric-depth outer scale
PDE: tolerance/query continuity router → cold, learned, POD, or previous-query → QoI certificate
UQ: cheapest-first
Release: source manifest + 223 tests + private review branch; full-source archive provided separately
```

## 11. Claim boundaries

1. Synthetic specialist and selector results do not establish arbitrary-shift guarantees.
2. Declared-regime ABC selector and heteroscedastic scale are diagnostic, not unknown-shift primary results.
3. C-MAPSS proxy results do not reproduce the published PHT architecture.
4. BDD100K was not executed.
5. PDE operating map applies to the declared manufactured 16,384-DOF family.
