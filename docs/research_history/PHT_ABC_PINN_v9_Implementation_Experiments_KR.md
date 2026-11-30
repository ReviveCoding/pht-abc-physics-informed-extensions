# PHT·ABC 물리 기반 확장 v9: 전체 구현, 독립 확인 실험과 최종 진단

릴리스 0.9.0. 본 결과는 합성 확인 실험이며, 원 PHT 3단계 LSTM·C-MAPSS, 원 ABC RGB detector·BDD100K 또는 범용 PDE solver benchmark를 재현한 결과가 아니다.

## 1. 실행 범위와 무결성

- v9 통합 실행시간은 171.537초였고 source hash는 실행 전후 동일했다.
- v1부터 v9까지 총 215개 테스트가 통과했다.
- v8 manifest의 828개 파일은 변경·누락 없이 검산됐다.
- PDE QoI bound violation, uncertified stop, UQ 계약 위반, operational harmful approval과 expired commit은 모두 0건이었다.

## 2. 전체 판정

| 모듈 | 판정 | 핵심 결과 |
|---|---|---|
| PHT clock | Conditional go | tri-regime 평균 RMSE 2.0310, v8 hard 2.1760; ID·noise 개선, future shift는 기존 guarded와 동일 |
| PHT representation | Go | residual correction 평균 RMSE 2.0755, physical 2.1760; 다섯 조건 모두 RMSE 감소 |
| PHT selective risk | Partial go | error ranking은 모든 조건에서 선택 RMSE 감소, noisy OOD의 상한 violation은 높음 |
| ABC point | Conditional go | bias switch 평균 IoU 0.7703; ID·bias·joint 개선, range에서는 geometry residual이 최강 |
| ABC outer | Partial go | ID·bias 면적 효율 양호, joint shift 면적비가 5 이상 |
| Sparse PDE | Go | CG fallback 0, one-step/anytime solve가 cold Newton보다 빠름; random-field tight tolerance에서는 2 step 필요 |
| UQ | Stop lookahead | rank-cost가 ID 성공률·비용 모두 우세; shift는 ceiling gap이 작음 |
| Operational | Go with SLA caveat | q80 평균 순이익 최고, q90/q95가 더 신뢰성 높음; UCB-SLA는 개발 group 표본 부족으로 보수적 |

## 3. PHT clock

| 조건 | v8 hard | tri-regime | oracle | tri 변화 |
|---|---:|---:|---:|---:|
| id | 3.1406 | 2.6505 | 2.1515 | -15.6% |
| noisy | 5.8036 | 5.5689 | 4.9185 | -4.0% |
| heldout_load | 0.2830 | 0.2830 | 0.2722 | +0.0% |
| heldout_noisy | 0.7804 | 0.7804 | 0.7658 | +0.0% |
| future_load_shift | 0.8722 | 0.8722 | 0.8133 | +0.0% |

다섯 조건 평균 RMSE는 v8 hard 2.1760, tri-regime 2.0310로 약 6.7% 감소했다. 개선은 compact clock을 ID·noise에만 사용하고 future-only OOD에서는 guarded tail을 유지한 데서 나왔다. Past-load OOD에서는 기존 neural rule과 동일하다.

Clock은 새 학습 selector 없이 관측 가능한 OOD 유형에 따른 deterministic routing으로 제한하는 것이 현재 가장 방어 가능하다.

## 4. PHT representation과 selective prediction

| 조건 | Physical | Residual corrected | Oracle | 변화 |
|---|---:|---:|---:|---:|
| id | 3.1406 | 3.0817 | 1.8079 | -1.9% |
| noisy | 5.8036 | 5.5104 | 3.6588 | -5.1% |
| heldout_load | 0.2830 | 0.2756 | 0.2624 | -2.6% |
| heldout_noisy | 0.7804 | 0.7608 | 0.6029 | -2.5% |
| future_load_shift | 0.8722 | 0.7487 | 0.4916 | -14.2% |

평균 RMSE는 physical 2.1760에서 residual-corrected 2.0755로 약 4.6% 감소했다. 선택된 모델은 gbr_3, correction clipping은 posterior-proxy width의 0.5배였다. ID shield는 직접 ID group correction을 비활성화했지만 일부 ID 사례가 observable noise group으로 분류되어 전체 ID 평균에는 작은 correction이 남았다.

| 조건 | Full RMSE | 80% 선택 RMSE | 감소 | Full violation |
|---|---:|---:|---:|---:|
| id | 3.0817 | 1.9727 | 36.0% | 12.6% |
| noisy | 5.5104 | 4.4252 | 19.7% | 25.8% |
| heldout_load | 0.2756 | 0.1982 | 28.1% | 9.0% |
| heldout_noisy | 0.7608 | 0.5678 | 25.4% | 30.7% |
| future_load_shift | 0.7487 | 0.5958 | 20.4% | 21.9% |

Error score는 모든 조건에서 고위험 사례 순위화에 유효했다. 그러나 future shift, noisy, heldout-noisy의 상한 violation이 nominal 20%를 넘거나 근접하므로 현재 모델은 selective ranking에는 사용할 수 있지만 엄격한 사례별 error guarantee로 사용해서는 안 된다.

## 5. ABC point prediction

| 조건 | ABC | Geometry | Global | Corrected | Bias switch | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| id | 0.8309 | 0.8331 | 0.8346 | 0.7938 | 0.8346 | 0.8421 |
| detection_range_shift | 0.6760 | 0.7545 | 0.7434 | 0.7146 | 0.7434 | 0.7655 |
| geometry_bias | 0.6752 | 0.6513 | 0.6606 | 0.7926 | 0.7926 | 0.7932 |
| joint_shift | 0.6037 | 0.6056 | 0.6147 | 0.7137 | 0.7105 | 0.7189 |

Bias switch는 ID에서 global fusion과 동일하고 geometry-bias에서는 corrected geometry 수준으로 회복했다. Joint shift에서도 global fusion을 크게 개선했다. Detection-range shift에는 bias 신호가 거의 없어 global fusion을 유지했지만, 순수 geometry residual이 더 강했다. 따라서 다음 병목은 bias 탐지가 아니라 range-shift에서 어떤 point candidate를 선택할지이다.

NMS scene loss는 point IoU와 순위가 다르다. Geometry-bias에서는 ABC의 NMS loss가 corrected geometry보다 낮고, joint shift에서는 global fusion이 bias switch보다 낮았다. 최종 detector 목적에는 point IoU와 NMS scene loss를 함께 사용해야 한다.

## 6. ABC outer coverage

| 조건 | 90% coverage | 면적비 | scale |
|---|---:|---:|---|
| id | 91.3% | 2.13 | v8 |
| detection_range_shift | 88.3% | 3.63 | v8 |
| geometry_bias | 88.2% | 2.47 | efficient |
| joint_shift | 91.8% | 5.34 | v8 |

ID와 geometry-bias는 면적비 약 2.1∼2.5에서 coverage 약 88∼91%를 얻었다. Range shift는 면적비 3.63, joint shift는 5.34가 필요했다. 특히 joint shift는 coverage를 달성했지만 효율 목표를 크게 넘었다. Outer scale은 point correction보다 metric-depth uncertainty와 range-shift 구조를 더 직접 반영해야 한다.

## 7. Sparse PDE

| 조건 | 방법 | QoI error | QoI bound | 시간 ms | Newton | Linear iter |
|---|---|---:|---:|---:|---:|---:|
| id | cold_newton | 9.324e-18 | 8.501e-15 | 57.00 | 2.00 | 566.5 |
| id | warm_newton | 1.346e-12 | 7.545e-12 | 26.96 | 1.05 | 248.7 |
| id | anytime_0.0001 | 2.353e-07 | 1.516e-06 | 23.54 | 0.95 | 216.8 |
| id | anytime_1e-06 | 1.675e-12 | 8.883e-12 | 23.30 | 1.00 | 229.1 |
| id | anytime_1e-10 | 1.675e-12 | 8.883e-12 | 23.29 | 1.00 | 229.1 |
| shift | cold_newton | 1.742e-17 | 9.120e-15 | 56.19 | 2.00 | 570.6 |
| shift | warm_newton | 1.557e-12 | 5.848e-12 | 52.93 | 1.75 | 541.5 |
| shift | anytime_0.0001 | 6.280e-11 | 2.350e-10 | 24.42 | 1.00 | 237.9 |
| shift | anytime_1e-06 | 6.280e-11 | 2.350e-10 | 23.71 | 1.00 | 237.9 |
| shift | anytime_1e-10 | 3.449e-12 | 1.359e-11 | 49.16 | 1.65 | 501.2 |
| random_field | cold_newton | 3.992e-16 | 3.376e-14 | 61.00 | 2.00 | 598.6 |
| random_field | warm_newton | 2.681e-16 | 2.916e-14 | 61.41 | 2.00 | 611.1 |
| random_field | anytime_0.0001 | 3.132e-07 | 2.397e-06 | 23.16 | 1.00 | 214.9 |
| random_field | anytime_1e-06 | 5.681e-09 | 3.718e-08 | 60.89 | 1.95 | 591.2 |
| random_field | anytime_1e-10 | 2.681e-16 | 2.916e-14 | 63.11 | 2.00 | 611.1 |

Jacobi-preconditioned CG의 최대 iteration을 500으로 늘린 뒤 direct fallback은 0건으로 줄었다. ID와 ordinary shift에서는 한 Newton step만으로 대부분의 tolerance를 만족했고, random-field stress는 tolerance가 엄격해질수록 두 step이 필요했다. Certificate violation과 uncertified stop은 모두 0건이었다.

Cold Newton 대비 one-step anytime은 ID·shift에서 약 55∼60% 빠르다. Random-field의 1e-6 이하 tolerance에서는 two-step 비용이 cold Newton과 비슷하거나 조금 커질 수 있어, learned warm start의 이득은 forcing이 훈련 모드에서 얼마나 벗어나는지에 의존한다.

## 8. UQ

| 조건 | 정책 | 성공률 | Ceiling | Gap | 총비용 | Coverage |
|---|---|---:|---:|---:|---:|---:|
| matched_id | rank_cost | 55.0% | 67.1% | 12.1 pp | 22.20 | 99.2% |
| matched_id | random | 52.9% | 67.1% | 14.2 pp | 23.67 | 99.2% |
| matched_id | lookahead | 49.6% | 67.1% | 17.5 pp | 23.81 | 99.2% |
| matched_shift | rank_cost | 3.3% | 4.6% | 1.2 pp | 40.48 | 100.0% |
| matched_shift | random | 2.9% | 4.6% | 1.7 pp | 40.60 | 100.0% |
| matched_shift | lookahead | 2.9% | 4.6% | 1.7 pp | 40.64 | 100.0% |
| mismatched_shift | rank_cost | 0.0% | 0.8% | 0.8 pp | 41.25 | 100.0% |
| mismatched_shift | random | 0.0% | 0.8% | 0.8 pp | 41.25 | 100.0% |
| mismatched_shift | lookahead | 0.0% | 0.8% | 0.8 pp | 41.25 | 100.0% |

Matched ID에서는 rank-cost가 성공률 55.0%로 random 52.9%와 제한적 lookahead 49.6%보다 좋았고 총비용도 가장 낮았다. Full-information ceiling은 67.1%로 약 12.1%p gap이 남는다. 별도 finite latent-state diagnostic에서는 exact·distilled policy가 rank-cost보다 크게 좋았지만, 실제 cohort heuristic에는 그 이득이 이전되지 않았다.

Matched shift는 rank-cost 성공률 3.3%, ceiling 4.6%로 남은 gap이 작다. Mismatched shift의 coverage 100%는 보편적 coverage 근거가 아니며 lower bound가 거의 0인 결과다.

## 9. Operational SLA

| 방법 | 순이익 | Miss | UCB95 | 비용 | Harmful |
|---|---:|---:|---:|---:|---:|
| fast_only | 0.3829 | 0.53% | 0.89% | 0.0253 | 0 |
| mean | 0.4883 | 6.65% | 7.67% | 0.0551 | 0 |
| q80 | 0.4892 | 1.12% | 1.60% | 0.0485 | 0 |
| q90 | 0.4836 | 0.38% | 0.70% | 0.0469 | 0 |
| q95 | 0.4784 | 0.16% | 0.42% | 0.0461 | 0 |
| ucb_sla | 0.4831 | 0.43% | 0.77% | 0.0470 | 0 |

q80은 평균 순이익이 가장 높았고 miss UCB도 2% 이하였다. q90·q95는 효용을 조금 희생해 더 낮은 tail risk를 제공했다. UCB-SLA는 작은 개발 group에서 어떤 beta도 2% UCB를 만족하지 못해 보수적인 q95 수준으로 수렴했으며, 전체 평균에서는 q90보다 약간 낮은 순이익을 보였다. 모든 방법의 harmful approval과 expired commit은 0건으로, 안전성은 final expiry recheck가 담당했다.

## 10. Go / Stop / Pivot

### Go
- Tri-regime PHT clock의 fresh 확인 결과
- Physical-posterior residual correction
- Group error ranking과 selective prediction
- Bias-conditional ABC point switch
- Preconditioned CG와 QoI certificate
- Best-single UQ + rank-cost
- q80 또는 q90 operational routing + final expiry recheck

### Stop
- 제한적 UQ lookahead heuristic
- 모든 condition에 corrected geometry 일괄 적용
- Multi-model UQ family 확대
- 현재 UCB-SLA를 평균 효용 최적 정책으로 사용

### Pivot
- PHT error score는 ranking과 interval calibration을 분리
- Vision range shift에는 geometry residual candidate를 별도 선택
- Joint-shift outer scale은 metric-depth uncertainty와 condition-specific scale로 재설계
- UQ ID 정책은 별도 exact teacher 구조를 실제 cohort state로 옮겨야 함

## 11. 주장 범위

현재 근거가 있는 주장은 다음과 같다.
1. 관측 가능한 OOD 유형을 이용한 tri-regime clock은 v8 hard router보다 평균 RUL RMSE를 낮췄다.
2. Physical posterior 위의 제한된 residual correction은 선언된 다섯 합성 조건 모두에서 평균 RMSE를 낮췄다.
3. 독립 temporal bias cue를 이용한 조건부 geometry correction은 ID를 유지하면서 geometry-bias와 joint shift point accuracy를 크게 높였다.
4. 16,384 DOF 문제에서 CG fallback 없이 learned warm start와 QoI stopping이 ordinary ID·shift의 Newton solve를 한 step으로 줄였다.
5. Rank-cost는 실제 cohort에서 random과 제한적 lookahead보다 유리했고, q80 latency routing은 평균 효용과 miss reliability의 좋은 절충을 제공했다.

현재 주장할 수 없는 것은 다음과 같다.
1. Error upper model이 모든 OOD group에서 nominal 사례별 error coverage를 보장한다.
2. Bias switch가 NMS 이후 모든 regime에서 최적이다.
3. Outer box가 arbitrary shift에서 nominal coverage와 면적비 3 이하를 동시에 보장한다.
4. PDE 결과가 범용 neural operator나 production Newton-Krylov benchmark에서 우월하다.
5. 제한적 UQ lookahead가 rank-cost보다 일반적으로 우월하다.

## 12. 최종 채택 구조

```text
PHT: tri-regime clock → physical posterior → bounded residual correction → error ranking/abstention
ABC: global fusion → independent bias estimate → conditional correction → matched outer calibration
PDE: learned modal warm start → preconditioned Newton → absolute QoI certificate
UQ: best single → ceiling audit → rank-cost
Operational: q80/q90 route → pre-issued expiry → actual completion recheck
```

## 13. 재현

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v9.run --out results/v9_final

for d in tests tests_v2 tests_v3 tests_v4 tests_v5 tests_v6 tests_v7 tests_v8 tests_v9; do
  python -m unittest discover -s "$d" -v
done

sha256sum -c MANIFEST_v8.sha256
```
