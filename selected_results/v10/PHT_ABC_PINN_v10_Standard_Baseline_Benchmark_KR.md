# PHT·ABC 물리 기반 확장 v10: 표준 Baseline Benchmark와 공정 비교
## 1. 실행 범위
v1부터 v9까지의 결과와 음성 결과를 동결한 뒤, 새로운 v10 seed pool에서 표준 baseline, 강한 내부 baseline, 제안 방법, oracle을 같은 합성 조건으로 비교했다. 총 10개의 confirmation seed를 사용했다. C-MAPSS와 BDD100K 실제 데이터 smoke는 데이터가 실행 환경에 없어 수행하지 않았으며, 본 결과는 합성 benchmark로만 해석한다.

## 2. 전체 판정
| 모듈 | 판정 | 핵심 결과 |
|---|---|---|
| PHT 표준 비교 | Go with caveat | 최강 표준 GRU macro RMSE 4.1077; tri-regime 2.7730 |
| PHT end-to-end correction | Stop as primary | ID-only residual 2.8056로 tri-regime보다 약간 나쁨 |
| PHT shift-assisted reference | Diagnostic only | Declared-shift correction 2.4248; 공정 OOD primary가 아님 |
| ABC point | Conditional go | Range+bias switch macro IoU 0.7726; ID-only residual GBR 0.7483 |
| ABC detector objective | Pivot | ID-only residual GBR NMS loss 0.0222가 physics switch 0.0453보다 낮음 |
| PDE fair comparison | Stop warm-start speed claim | ID cold-QoI 54.17ms, warm-QoI 61.14ms |
| UQ | Keep simple | ID budget 40 rank-cost success 41.2% |
| Operational | Go | q80 net 0.5003, miss 0.75% |

## 3. PHT baseline hierarchy
| 방법 | Macro RMSE | Seed SD |
|---|---|---|
| xgboost | 5.0149 | 0.1517 |
| lstm | 4.4535 | 0.2028 |
| gru | 4.1077 | 0.2111 |
| cnn1d | 4.5453 | 0.3012 |
| transformer | 4.4117 | 0.2230 |
| pht_proxy_lstm | 5.3844 | 0.1457 |
| parametric_posterior | 2.9287 | 0.5648 |
| hard_router | 3.0893 | 0.5663 |
| tri_regime | 2.7730 | 0.5457 |
| tri_residual_idonly | 2.8056 | 0.5365 |
| tri_residual_declared | 2.4248 | 0.3323 |
| oracle_expert | 1.2446 | 0.1269 |

표준 모델 중 GRU가 가장 강했지만 macro RMSE는 4.1077였다. Tri-regime은 2.7730로 표준 baseline보다 강했다. 그러나 ID-only residual correction은 2.8056로 tri-regime을 넘지 못했다. Declared-shift-assisted correction은 더 낮았지만 알려진 shift label을 학습에 사용하므로 primary OOD 비교에서 제외해야 한다.

### 조건별 핵심 RMSE
| 조건 | GRU | Tri-regime | Residual ID-only | Residual declared |
|---|---|---|---|---|
| future_load_shift | 3.8550 | 0.8686 | 0.9481 | 0.7607 |
| heldout_load | 2.9879 | 0.2919 | 0.5325 | 0.4370 |
| heldout_noisy | 3.0227 | 0.8941 | 0.9817 | 0.8836 |
| id | 3.4701 | 2.3739 | 2.3649 | 2.8438 |
| noisy | 7.2026 | 9.4366 | 9.2007 | 7.1987 |

Noise 조건에서는 표준 GRU·XGBoost가 physics clock 계열보다 강했다. 반대로 load OOD에서는 physics posterior가 표준 sequence 모델을 크게 앞섰다. 이 결과는 물리 구조가 모든 조건에서 우월한 것이 아니라, operating-condition shift에서 특히 강하고 높은 observation noise에는 취약하다는 것을 보여준다.

### Selective prediction, 80% coverage
| 조건 | 선택 RMSE | Error-bound violation |
|---|---|---|
| future_load_shift | 0.7610 | 0.1537 |
| heldout_load | 0.4509 | 0.0475 |
| heldout_noisy | 0.6938 | 0.2475 |
| id | 1.6774 | 0.0338 |
| noisy | 4.9200 | 0.2712 |

Error ranking은 모든 조건에서 선택 RMSE를 낮췄지만 noisy와 heldout-noisy의 bound violation은 높았다. Ranking과 formal interval guarantee는 계속 분리해야 한다.

## 4. ABC baseline hierarchy
| 방법 | Macro IoU | Seed SD | NMS scene loss |
|---|---|---|---|
| raw_box | 0.3538 | 0.0041 | 0.7411 |
| fixed_symmetric_margin | 0.4666 | 0.0040 | 0.5377 |
| weighted_box_fusion | 0.5538 | 0.0029 | 0.4085 |
| residual_gbr_idonly | 0.7483 | 0.0025 | 0.0222 |
| abc | 0.6979 | 0.0030 | 0.0791 |
| geometry_residual | 0.7126 | 0.0012 | 0.0383 |
| global_fusion | 0.7147 | 0.0016 | 0.0317 |
| bias_switch | 0.7715 | 0.0024 | 0.0438 |
| range_bias_switch | 0.7726 | 0.0021 | 0.0453 |
| residual_gbr_declared | 0.8303 | 0.0005 | 0.0033 |
| scene_oracle | 0.8352 | 0.0007 | 0.0034 |

제안한 range+bias switch는 WBF, ABC, global fusion, ID-only residual GBR보다 macro IoU와 worst-regime IoU가 높았다. 그러나 ID-only residual GBR는 NMS scene loss가 더 낮아 detector pipeline 관점에서는 더 강한 baseline이었다. Declared-shift residual GBR은 oracle에 근접했지만 shift labels를 사용한 diagnostic reference이다.

### 조건별 point IoU
| 조건 | Residual ID-only | Global fusion | Range+bias switch | Residual declared |
|---|---|---|---|---|
| detection_range_shift | 0.7300 | 0.7471 | 0.7521 | 0.8185 |
| geometry_bias | 0.7355 | 0.6613 | 0.7908 | 0.8399 |
| id | 0.8451 | 0.8355 | 0.8349 | 0.8421 |
| joint_shift | 0.6828 | 0.6151 | 0.7124 | 0.8205 |

### 90% outer calibration
| 조건 | Scale | Coverage | Outer/GT area |
|---|---|---|---|
| detection_range_shift | adaptive | 0.8722 | 3.5378 |
| detection_range_shift | fixed_width | 0.9183 | 3.6431 |
| geometry_bias | adaptive | 0.8894 | 2.3488 |
| geometry_bias | fixed_width | 0.8861 | 2.0258 |
| id | adaptive | 0.9211 | 2.2121 |
| id | fixed_width | 0.9100 | 1.9896 |
| joint_shift | adaptive | 0.9150 | 4.7167 |
| joint_shift | fixed_width | 0.9161 | 3.2903 |

Fixed-width scale이 adaptive scale보다 여러 조건에서 더 효율적이었다. Joint shift는 fixed-width에서도 면적비 약 3.29가 필요해 목표 3 이하를 넘었다.

## 5. PDE fair 2×2 comparison
| 조건 | 방법 | 시간 ms | QoI error | Newton step |
|---|---|---|---|---|
| id | cold_qoi_1e-06 | 54.17 | 0.0000000157 | 1.00 |
| id | warm_qoi_1e-06 | 61.14 | 0.0000000000 | 1.00 |
| id | previous_query_qoi_1e-06 | 53.69 | 0.0000000087 | 1.00 |
| shift | cold_qoi_1e-06 | 54.91 | 0.0000000687 | 1.00 |
| shift | warm_qoi_1e-06 | 73.11 | 0.0000000001 | 1.00 |
| shift | previous_query_qoi_1e-06 | 57.07 | 0.0000000363 | 1.00 |
| random_field | cold_qoi_1e-06 | 153.11 | 0.0000000000 | 2.00 |
| random_field | warm_qoi_1e-06 | 158.34 | 0.0000000000 | 2.00 |
| random_field | previous_query_qoi_1e-06 | 123.25 | 0.0000000057 | 1.60 |

동일한 QoI stopping을 적용하면 cold-QoI가 ID와 ordinary shift에서 learned warm-QoI보다 더 빨랐다. 따라서 v9의 약 58% 속도 향상은 주로 QoI stopping 효과였고, learned warm start의 순수 속도 이득은 확인되지 않았다. Previous-query warm start는 random-field에서만 유리했다.

## 6. UQ와 operational
| 조건 | 정책 | 성공률 | 총비용 |
|---|---|---|---|
| matched_id | cheapest_first | 0.4125 | 26.56 |
| matched_id | largest_deficit | 0.3750 | 28.68 |
| matched_id | random | 0.4000 | 27.61 |
| matched_id | rank_cost | 0.4125 | 26.56 |
| matched_id | shortest_effort | 0.4125 | 26.56 |
| matched_shift | cheapest_first | 0.0500 | 39.30 |
| matched_shift | largest_deficit | 0.0500 | 39.42 |
| matched_shift | random | 0.0500 | 39.38 |
| matched_shift | rank_cost | 0.0500 | 39.30 |
| matched_shift | shortest_effort | 0.0500 | 39.30 |

Rank-cost, cheapest-first, shortest-effort가 동일한 결과를 냈고 복잡한 정책의 추가 이득은 없었다.

| Latency 정책 | 순이익 | Miss | 비용 |
|---|---|---|---|
| fast_only | 0.3836 | 0.0026 | 0.0252 |
| mean | 0.4929 | 0.0655 | 0.0560 |
| q80 | 0.5003 | 0.0075 | 0.0506 |
| q90 | 0.4958 | 0.0011 | 0.0492 |
| q95 | 0.4892 | 0.0011 | 0.0482 |
| ucb_sla | 0.4983 | 0.0043 | 0.0499 |

q80이 평균 utility가 가장 높고 q90은 더 낮은 miss를 제공했다. Harmful approval은 모든 정책에서 0이었다.

## 7. Go / Stop / Pivot
### Go
- Tri-regime을 강한 PHT 내부 baseline으로 유지
- PHT risk ranking과 selective prediction 유지
- ABC range+bias conditional correction을 point-localization challenger로 유지
- Cold-QoI를 PDE의 새 강한 baseline으로 승격
- Rank-cost 또는 동률인 단순 effort policy 유지
- q80/q90 latency routing과 final expiry recheck 유지

### Stop
- ID-only residual correction이 tri-regime보다 우수하다는 주장
- Learned warm start가 동일 QoI stopping의 cold start보다 빠르다는 주장
- WBF만을 주요 표준 baseline으로 사용하는 비교
- Error ranker score를 사례별 rigorous upper bound로 해석

### Pivot
- PHT는 noise-specialist correction과 OOD physics routing을 분리
- ABC는 NMS-aware generic residual baseline을 반드시 포함
- PDE는 previous-query/POD/reduced-basis warm start로 이동
- Real-data smoke는 데이터 확보 후 별도 gated branch에서 수행

## 8. Claim boundaries
본 v10 결과는 합성 benchmark이다. `pht_proxy_lstm`은 published PHT reproduction이 아니며, declared-shift-assisted 모델은 공정한 unknown-OOD primary baseline이 아니다. BDD100K와 C-MAPSS smoke는 실행 환경에서 데이터가 확보되지 않아 수행하지 않았다.
