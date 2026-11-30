# PHT·ABC 물리 기반 확장 v8: 전면 구현, 독립 확인 실험과 진단

릴리스 0.8.0. 작성일 2026-11-27.

본 릴리스는 v7 진단에서 정한 gap-directed 비대칭 설계를 모두 구현한 합성 확인 실험이다. 원 PHT 3단계 LSTM과 C-MAPSS, 원 ABC RGB detector와 BDD100K, 범용 PDE solver benchmark를 재현한 결과는 아니다.

## 1. 실행 범위와 무결성

- Base training seed 5개, selector development seed 5개, calibration seed 5개, final confirmation seed 10개를 분리했다.
- 최종 통합 실행은 174.374초였고 source hash는 실행 전후 동일했다.
- v1부터 v8까지 총 211개 테스트가 통과했다.
- v7 manifest의 855개 파일은 변경·누락 없이 검산됐다.
- PDE QoI bound violation, uncertified stop, UQ 계약 위반, operational harmful approval은 모두 0건이었다.

## 2. 전체 판정

| 모듈 | 판정 | 핵심 결과 |
|---|---|---|
| PHT clock | Stop / 기존 hard router 유지 | Compact-support clock은 ID·noise를 개선했지만 future-only shift를 악화했다. |
| PHT representation | Pivot | Physical posterior가 강했고, selector는 noise 외에는 이를 넘지 못했다. Error ranker는 모든 조건에서 유효했다. |
| ABC point | Conditional go | Bias correction은 geometry-bias·joint shift를 크게 개선했지만 ID·range를 과보정했다. |
| ABC outer | Partial go | Matched-group coverage는 대체로 목표에 근접했지만 range·joint의 면적비가 4 이상이었다. |
| Sparse PDE | Go with caveat | QoI-certified one-step solve는 cold Newton 시간을 약 절반으로 줄였으나 대부분 Krylov fallback을 사용했다. |
| UQ family | Stop / best single | Rescue selector는 multi-model 이득을 재현하지 못했다. |
| UQ observation | Continue for ID | Rank-cost는 random보다 낫지만 ID ceiling gap 18%p가 남았다. Shift gap은 1%p 수준이다. |
| Operational | Go | Group-shrunk SLA가 평균 효용·miss·비용에서 가장 좋은 절충을 냈다. 단 한 작은 group은 2% miss 목표를 초과했다. |

## 3. PHT clock

| 조건 | Hard router RMSE | Compact rule RMSE | Oracle RMSE | Compact vs hard |
|---|---|---|---|---|
| id | 3.6309 | 2.8271 | 2.3409 | -22.1% |
| noisy | 5.7481 | 5.5413 | 4.9262 | -3.6% |
| heldout_load | 0.2816 | 0.2816 | 0.2720 | 0.0% |
| heldout_noisy | 0.7578 | 0.7578 | 0.7441 | 0.0% |
| future_load_shift | 0.8688 | 0.9640 | 0.7974 | 11.0% |

다섯 조건 단순 평균은 hard router 2.2574, compact rule 2.0744이다. Compact clock은 ID와 noise에서 개선됐지만 future-only shift에서 hard router보다 11.0% 나빴다. Future-only 외삽에서는 기존 guarded tail이 여전히 가장 강하다.

전체 expert oracle은 모든 조건에서 더 좋았지만 selector를 추가할 실용적 근거는 아직 약하다. Clock은 기존 hard OOD rule을 기본으로 고정하고, compact clock은 ID 전용 challenger로만 유지하는 것이 타당하다.

## 4. PHT representation

| 조건 | Physical RMSE | v8 selector RMSE | Oracle RMSE | Selector vs physical |
|---|---|---|---|---|
| id | 3.0998 | 3.1342 | 1.8698 | 1.1% |
| noisy | 5.9000 | 5.6375 | 3.6620 | -4.4% |
| heldout_load | 0.2806 | 0.2823 | 0.2636 | 0.6% |
| heldout_noisy | 0.7700 | 0.7705 | 0.6331 | 0.1% |
| future_load_shift | 0.8949 | 0.8998 | 0.4811 | 0.6% |

Selector는 noise에서 physical posterior를 약 4.4% 개선했지만, ID·past-load OOD·future-only shift에서는 physical baseline을 넘지 못했다. 선택률도 physical이 98.3∼99.8%로, 직접 expert selection이 사실상 거의 작동하지 않았다.

그럼에도 oracle gap은 크다. ID oracle RMSE는 1.8698, noise는 3.6620로 selector보다 훨씬 낮다. 문제는 후보 부족보다 선택기의 power 부족이다.

### Selective error ranking

| 조건 | Coverage | 선택 RMSE | 전체 RMSE | 상대 감소 |
|---|---|---|---|---|
| future_load_shift | 90% | 0.8119 | 0.8998 | 9.8% |
| future_load_shift | 80% | 0.7001 | 0.8998 | 22.2% |
| heldout_load | 90% | 0.2468 | 0.2823 | 12.6% |
| heldout_load | 80% | 0.2229 | 0.2823 | 21.0% |
| heldout_noisy | 90% | 0.6723 | 0.7705 | 12.7% |
| heldout_noisy | 80% | 0.6024 | 0.7705 | 21.8% |
| id | 90% | 2.5595 | 3.1342 | 18.3% |
| id | 80% | 2.0698 | 3.1342 | 34.0% |
| noisy | 90% | 5.1604 | 5.6375 | 8.5% |
| noisy | 80% | 4.5073 | 5.6375 | 20.0% |

Absolute-error ranker는 모든 조건에서 coverage를 줄일수록 RMSE를 낮췄다. 따라서 v8 PHT에서 채택할 구성은 selector가 아니라 physical posterior + group-calibrated error ranker이다. Direct selector는 더 많은 OOF data와 덜 보수적인 pairwise scale model이 확보될 때 재시도한다.

## 5. ABC vision point prediction

| 조건 | ABC | Geometry residual | Corrected geometry | Global fusion | v8 edge fusion | Oracle |
|---|---|---|---|---|---|---|
| id | 0.8331 | 0.8342 | 0.7916 | 0.8360 | 0.8270 | 0.8453 |
| detection_range_shift | 0.6762 | 0.7580 | 0.7163 | 0.7459 | 0.7283 | 0.7693 |
| geometry_bias | 0.6763 | 0.6523 | 0.7918 | 0.6616 | 0.7676 | 0.7991 |
| joint_shift | 0.6030 | 0.6105 | 0.7185 | 0.6178 | 0.6959 | 0.7310 |

연속 scene bias correction은 geometry-bias에서 corrected geometry IoU를 0.6523에서 0.7918로, joint shift에서는 0.6105에서 0.7185로 크게 개선했다.

반면 같은 correction은 ID와 range shift에서 geometry residual보다 각각 5.1%, 5.5% 낮았다. v8 edge fusion도 global fusion보다 ID·range에서 나쁘고 bias·joint에서 좋았다. 따라서 correction의 품질이 아니라 applicability gate가 다음 병목이다.

NMS scene loss에서도 v8은 geometry-bias와 joint shift에서 가장 강한 비-oracle 수준이지만 ID와 range에서는 global fusion보다 약했다. 최종 구조는 global fusion을 기본으로 두고, 독립 temporal cue가 bias correction의 이득을 보수적으로 확인할 때만 corrected geometry로 전환해야 한다.

## 6. ABC outer coverage와 효율

| 조건 | Matched 90% coverage | Outer/GT area | 목표 대비 |
|---|---|---|---|
| id | 0.884 | 2.12 | -1.6 pp |
| detection_range_shift | 0.907 | 4.33 | 0.7 pp |
| geometry_bias | 0.890 | 2.33 | -1.0 pp |
| joint_shift | 0.903 | 4.20 | 0.3 pp |

Matched-group calibration은 range와 joint에서 90% coverage를 달성했지만 outer/GT 면적비가 각각 4.33, 4.20였다. 설계 목표였던 면적비 3 이하는 충족하지 못했다. ID와 geometry-bias에서는 coverage가 목표보다 각각 약 1.6%p, 1.0%p 낮았다.

따라서 outer calibration은 group별 적합성은 보였으나 효율 목표는 미달이다. Point correction과 uncertainty scale을 더 분리하고, range·joint에서 candidate spread보다 더 정보성 있는 metric-depth uncertainty가 필요하다.

## 7. Sparse PDE와 QoI certificate

| 조건 | 방법 | QoI error | QoI bound | 시간 ms | Newton iter |
|---|---|---|---|---|---|
| id | surrogate_only | 7.980e-06 | 5.067e-04 | 0.00 | 0.00 |
| id | anytime_qoi | 1.640e-12 | 6.952e-12 | 74.68 | 1.00 |
| id | warm_newton | 1.283e-12 | 5.521e-12 | 75.51 | 1.05 |
| id | cold_newton | 1.050e-17 | 8.494e-15 | 145.04 | 2.00 |
| shift | surrogate_only | 7.202e-05 | 2.740e-03 | 0.00 | 0.00 |
| shift | anytime_qoi | 7.569e-11 | 3.119e-10 | 74.91 | 1.00 |
| shift | warm_newton | 1.071e-13 | 4.492e-13 | 144.18 | 1.97 |
| shift | cold_newton | 1.955e-17 | 8.591e-15 | 144.11 | 2.00 |

Anytime QoI method는 ID에서 cold Newton 대비 시간을 48.5%, shift에서 48.0% 줄였고, 모든 QoI error가 tolerance 2e-5 안에 있었다. Newton iteration도 2회에서 1회로 줄었다.

그러나 linear solver fallback이 총 661회 발생했다. 현재 성과는 순수한 Krylov 가속이라기보다 learned warm start + 한 단계 Newton + sparse direct fallback + QoI stopping의 결합 결과다. 범용 neural operator 우위로 확대해서는 안 된다.

## 8. UQ family와 관측 정책

| 조건 | Family | 성공률 | Coverage | 총비용 | Full-info ceiling | Acquisition gap |
|---|---|---|---|---|---|---|
| matched_id | all3 | 48.0% | 100.0% | 26.93 | 60.0% | 12.0 pp |
| matched_id | best_single | 47.5% | 100.0% | 25.11 | 65.5% | 18.0 pp |
| matched_id | selected_family | 47.5% | 100.0% | 25.11 | 65.5% | 18.0 pp |
| matched_shift | all3 | 5.0% | 100.0% | 41.43 | 5.0% | 0.0 pp |
| matched_shift | best_single | 5.5% | 100.0% | 39.78 | 6.5% | 1.0 pp |
| matched_shift | selected_family | 5.5% | 100.0% | 39.78 | 6.5% | 1.0 pp |

Fresh development-selected family는 모든 조건에서 best single로 수렴했다. Multi-model rescue의 신뢰 가능한 이득은 확인되지 않았다.

Matched ID에서는 best single 성공률 47.5%, ceiling 65.5%로 18.0%p의 acquisition gap이 남았다. Rank-cost는 random보다 성공률을 2.5%p 높이고 총비용을 약 2.05 줄였다. 별도 exact-policy diagnostic에서는 rank-cost 54.7%, exact 78.6%로 큰 정책 gap이 확인돼 ID 관측 정책은 계속 연구할 가치가 있다.

Matched shift에서는 성공률 5.5%, ceiling 6.5%로 gap이 1.0%p뿐이다. 여기는 관측 정책보다 predictor 또는 horizon이 병목이다. Mismatched calibration/test의 관측 coverage 100%는 보편적 coverage 근거가 아니다.

## 9. Operational SLA routing

| 방법 | 평균 순이익 | Miss/started | 평균 비용 | Harmful |
|---|---|---|---|---|
| fast_only | 0.3813 | 0.18% | 0.0251 | 0 |
| group_shrunk_sla | 0.4970 | 0.65% | 0.0499 | 0 |
| mean | 0.4899 | 6.45% | 0.0556 | 0 |
| q80 | 0.4953 | 1.49% | 0.0507 | 0 |
| q90 | 0.4917 | 0.48% | 0.0489 | 0 |
| q95 | 0.4861 | 0.30% | 0.0482 | 0 |

Group-shrunk SLA는 평균 순이익 0.4970, miss 0.65%, 비용 0.0499로 전체 평균에서 가장 강한 절충을 보였다. Mean routing과 q80을 평균 효용·miss·비용 모두에서 지배했다.

단 group별 SLA에서는 15개 group 중 1개가 2% miss 목표를 넘었고, 그 group의 시작 건수는 39개였다. Group-shrinkage가 대체로 작동했지만 작은 group의 one-sided miss upper bound를 직접 제약해야 한다. Group 전체에서 2%를 확실히 지키려면 현재는 q90이 더 안전하다.

모든 방법의 harmful approval은 0이었다. 안전성은 latency model이 아니라 final expiry recheck가 담당한다.

## 10. Gap 진단과 최종 채택

| 모듈 | Candidate gap | Selection 또는 비용 gap | 최종 판단 |
|---|---|---|---|
| PHT clock | Oracle 개선은 존재하나 compact candidate가 future shift에서 약함 | Selector 추가 비용 대비 이득 없음 | Hard router 유지 |
| PHT representation | ID·noise에서 큰 oracle gap | Selector가 거의 항상 physical을 선택 | Physical + error ranker 채택, selector 재설계 |
| Vision | Bias·joint에서 corrected geometry가 강함 | ID·range applicability 실패 | Global 기본 + bias-conditional correction |
| PDE | Warm start가 Newton 1회 절감 | Krylov fallback이 많음 | 조건부 go, solver audit 필요 |
| UQ | ID acquisition gap 18%p | Rescue family 이득 없음 | Best single + improved ID policy |
| Operational | Slow route utility가 큼 | Group miss uncertainty | Group-shrunk SLA + one-sided guard |

## 11. Go / Stop / Pivot

### Go
- PHT group-calibrated absolute-error ranker와 selective prediction
- Vision 연속 geometry-bias correction 자체
- Sparse PDE learned warm start + absolute QoI stopping
- UQ ID exact-policy 또는 distilled policy
- Operational group-shrunk SLA와 final expiry recheck

### Stop
- PHT compact clock을 universal replacement로 사용
- 현 PHT direct selector를 기본값으로 채택
- Vision corrected geometry를 모든 regime에 일괄 적용
- UQ multi-model rescue family를 근거 없이 확대

### Pivot
- PHT selector는 physical baseline 위의 residual correction 또는 error-aware switching으로 변경
- Vision은 correction applicability를 독립 cue로 검증한 뒤 conditional 적용
- PDE는 Krylov fallback 비율을 낮추고 일반 forcing·coefficient field로 확대
- UQ는 shift가 아니라 ID acquisition gap에 집중

## 12. 주장 범위

현재 근거가 있는 주장은 다음과 같다.

1. 독립 temporal geometry cue로 합성 scene bias를 추정하면 geometry-bias와 joint shift의 box 정확도를 크게 높일 수 있다.
2. 16,384 자유도의 반복 sparse PDE에서 learned warm start와 QoI certificate는 cold Newton의 iteration을 한 회 줄이고 시간을 약 절반으로 낮췄다.
3. PHT physical posterior는 합성 OOD 조건에서 discriminative sensor·health head보다 강한 baseline이며, 별도 error ranker는 위험 사례를 유효하게 순위화했다.
4. Group-shrunk latency routing은 전체 평균에서 mean·q80보다 좋은 utility–miss–cost 절충을 만들었다.

현재 주장할 수 없는 것은 다음과 같다.

1. v8 PHT direct selector가 physical posterior보다 일반적으로 우수하다.
2. Vision bias correction이 ID와 모든 shift에서 동시에 우수하다.
3. Outer box가 arbitrary shift에서 nominal coverage를 보장한다.
4. Sparse PDE 결과가 범용 neural operator 또는 Newton-Krylov 가속을 입증한다.
5. UQ multi-model family가 single model보다 일반적으로 우수하다.

## 13. 재현

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v8.run --out results/v8_final

for d in tests tests_v2 tests_v3 tests_v4 tests_v5 tests_v6 tests_v7 tests_v8; do
  python -m unittest discover -s "$d" -v
done

sha256sum -c MANIFEST_v7.sha256
```
