# PHT·ABC 물리 기반 확장 v7: 전체 구현·실험·진단 보고서

릴리스 0.7.0. 작성일 2026-11-27. 본 결과는 합성 기전 검증이며 원 PHT 3단계 LSTM·C-MAPSS 및 원 ABC RGB detector·BDD100K 전체 재현이 아니다.

## 1. 전체 판정

v7은 모듈별 병목에 맞춰 구조를 비대칭적으로 바꿨다. PHT clock에는 compact-support clock과 local adaptation, PHT representation에는 physical posterior를 포함한 직접 expert selector, vision에는 독립적인 합성 물리 cue, PDE에는 4,096 자유도의 sparse benchmark와 QoI certificate, UQ에는 rescue 신뢰하한과 ceiling audit, operational에는 group별 SLA latency calibration을 적용했다.

| 모듈 | 핵심 결과 | 판정 |
|---|---|---|
| PHT clock | v7 selector 평균 RMSE 2.2764, hard router 1.9972 | 선택기 실패. hard router 유지 |
| PHT representation | 평균 RMSE 3.9269→2.1037 | 명확한 개선. 다만 physical posterior 추가가 주효 |
| ABC vision | 독립 cue가 geometry bias를 식별하고 ABC 수준으로 복귀 | 부분 성공. joint shift와 area 효율은 미완료 |
| Sparse PDE | warm start + QoI certificate가 cold Newton 계산을 약 절반으로 감소 | 성공. 기존 4계수 결과보다 더 실질적 |
| UQ | rescue LCB가 best single로 수렴; ID acquisition gap은 유지 | 안전한 단순화. family rescue 추가 이득 없음 |
| Operational | q80/q90이 mean latency의 miss를 크게 줄이며 비슷한 효용 유지 | 실용적 Pareto 개선. 일부 group SLA 위반 남음 |


가장 강한 양성 결과는 PHT representation, sparse PDE warm start/certificate, independent-cue vision fallback이다. 가장 강한 음성 결과는 PHT clock의 직접 selector와 compact/local clock 추가가 hard router를 넘지 못한 점이다.

## 2. 검증 범위

| 검증 항목 | 결과 |
|---|---|
| 독립 data seed | 3개, 101·202·303 |
| 전체 회귀 테스트 | 203개 통과 |
| 테스트 실패 | 0 |
| v6 archive hash | 736개 모두 일치 |
| PDE QoI bound 위반 | 0 |
| UQ 계약 위반 | 0 |
| Operational harmful approval | 0 |


PHT seed별 학습은 동일 프로세스에서 반복 최적화가 비정상적으로 지연되는 실행환경 문제를 피하기 위해 독립 worker로 실행했다. 알고리즘, seed, 데이터 offset은 동일하며 최종 source hash와 결과를 함께 기록했다.

## 3. Gap-directed audit

| 모듈 | Baseline | 선택 결과 | Oracle/ceiling | 해석 |
|---|---|---|---|---|
| PHT clock | 1.9972 | 2.2764 | 1.6845 | 후보 가능성은 있으나 선택기가 오히려 악화 |
| PHT representation | 3.9269 | 2.1037 | 1.3269 | 평균 RMSE 46.4% 감소, oracle gap 일부 회수 |
| Vision normalized MSE | ABC | Cue-veto | 4-candidate oracle | range·joint에서 선택 gap이 큼 |
| UQ matched ID, budget 40 | Best single 64.2% | Rescue LCB 64.2% | Full-info 75.0% | 관측 정책 개선 여지 10.8%p |
| UQ matched shift | Best single 7.5% | Rescue LCB 7.5% | Full-info 7.5% | ceiling 도달. predictor/목표가 병목 |


## 4. PHT clock

### 4.1 조건별 RMSE

| 조건 | Hard router | Compact | Local adaptation | v7 selector | 전체 expert oracle |
|---|---|---|---|---|---|
| id | 2.9925 | 2.9395 | 3.4033 | 3.1425 | 2.6096 |
| noisy | 5.2072 | 5.1992 | 10.8366 | 6.3615 | 4.3463 |
| heldout_load | 0.2569 | 0.2878 | 0.2956 | 0.2602 | 0.2044 |
| heldout_noisy | 0.7032 | 0.7273 | 0.8300 | 0.7517 | 0.6210 |
| future_load_shift | 0.8262 | 1.0619 | 1.1298 | 0.8660 | 0.6414 |


다섯 조건 평균에서 hard router는 1.9972, v7 selector는 2.2764였다. Selector는 약 14.0% 악화됐다. Compact-support residual도 평균 2.0431로 hard router보다 약 2.3% 나빴다. Local adaptation은 평균 3.2990로 가장 불안정했다.

전체 expert oracle은 평균 1.6845로 hard router보다 약 15.7% 낮다. 즉 후보 간 per-case 상호보완성은 존재하지만 현재 error-upper selector가 이를 식별하지 못했다. 선택률이 seed마다 크게 달라졌고 noisy ID에서 local 또는 잘못된 expert를 선택한 사례가 큰 오차를 만들었다.

### 4.2 판정

- Compact-support residual은 안전한 parametric tail을 만들었지만 ID·noise·future shift에서 neural/guarded 기준을 넘지 못했다.
- Past-load local adaptation은 짧은 8-point history에서 correction을 과적합했다. 현재 형태는 폐기한다.
- v7 selector는 posterior·local adaptation 계산 때문에 200-unit 평가에서 hard rule보다 약 0.9초 더 비쌌고 성능도 낮았다.
- Clock은 v6 hard OOD-type rule을 유지하고, 후보 선택 연구보다 더 긴 history 또는 계층 prior를 사용하는 local adaptation을 별도 연구하는 편이 타당하다.

## 5. PHT representation

### 5.1 조건별 RMSE

| 조건 | Rule-only | Physical posterior | v7 selector | 전체 expert oracle | Rule 대비 selector 개선 |
|---|---|---|---|---|---|
| id | 4.4464 | 2.9535 | 3.0695 | 1.8262 | 31.0% |
| noisy | 6.2388 | 5.9609 | 5.4062 | 3.3035 | 13.3% |
| heldout_load | 3.1448 | 0.3365 | 0.3365 | 0.3237 | 89.3% |
| heldout_noisy | 3.0931 | 0.7372 | 0.7211 | 0.5615 | 76.7% |
| future_load_shift | 2.7111 | 1.0028 | 0.9853 | 0.6197 | 63.7% |


다섯 조건 평균 RMSE는 rule-only 3.9269, v7 selector 2.1037로 46.4% 감소했다. Physical posterior 단독은 2.1982였고 selector는 이를 추가로 약 4.3% 개선했다.

다만 개선의 주원인은 selector sophistication보다 후보 집합에 physical posterior를 추가한 것이다. Heldout-load에서는 selector가 거의 항상 physical posterior를 선택했고, ID에서도 seed에 따라 79.5∼96.5%를 physical로 보냈다. ID에서 physical posterior 2.9535가 selector 3.0695보다 더 좋았으므로 expert selection은 아직 완전하지 않다.

Gap audit의 평균 gap 회수율은 약 76.3%였다. Future-only, heldout-load, heldout-noisy에서는 각각 약 90.9%, 99.9%, 96.2%를 회수했지만 noise와 ID에서는 약 32.0%, 62.5%에 그쳤다.

### 5.2 Selective error ranking

| 조건 | 100% coverage | 90% | 80% | 80%에서 감소 |
|---|---|---|---|---|
| id | 3.0695 | 2.7863 | 2.6915 | 12.3% |
| noisy | 5.4062 | 4.9617 | 4.4743 | 17.2% |
| heldout_load | 0.3365 | 0.2597 | 0.2209 | 34.3% |
| heldout_noisy | 0.7211 | 0.5762 | 0.4998 | 30.7% |
| future_load_shift | 0.9853 | 0.9371 | 0.8463 | 14.1% |


별도 absolute-error ranker는 모든 다섯 조건에서 80% coverage RMSE를 낮췄다. 이는 v6 router entropy보다 안정적인 결과다. 다음 단계에서는 physical posterior를 강한 baseline으로 두고 ID non-inferiority와 group별 selective-risk calibration을 적용하는 것이 가장 유망하다.

## 6. ABC vision

### 6.1 Point localization

| 조건 | ABC | Geometry | Global fusion | Cue-veto | Oracle |
|---|---|---|---|---|---|
| id | 0.8222 | 0.8227 | 0.8270 | 0.8274 | 0.8334 |
| detection_range_shift | 0.6632 | 0.7428 | 0.7287 | 0.7225 | 0.7483 |
| geometry_bias | 0.6681 | 0.6460 | 0.6601 | 0.6683 | 0.6718 |
| joint_shift | 0.5938 | 0.6022 | 0.6132 | 0.6024 | 0.6264 |


독립 temporal·metric·ground-plane cue는 bias mechanism을 매우 잘 구분했다. 평균 bias score는 ID 0.021, range shift 0.010, geometry bias 0.969, joint shift 0.943이었고, veto rate는 geometry bias 91.2%, joint shift 83.6%, ID·range 0%였다.

그 결과 geometry-bias에서는 global fusion 0.6601에서 cue-veto 0.6683으로 회복해 ABC 0.6681과 같은 수준을 얻었다. 독립 cue를 이용한 fallback이라는 목표는 달성됐다.

반면 range shift에서는 geometry 단독 0.7428이 가장 좋고 cue-veto는 0.7225였다. Joint shift에서도 global fusion 0.6132가 cue-veto 0.6024보다 좋았다. Bias cue가 높은 joint scene에서 geometry weight를 과도하게 줄여 유용한 range correction까지 제거한 결과다.

### 6.2 Outer coverage

| 조건 | Scene coverage | Outer/GT area |
|---|---|---|
| id | 0.911 | 2.51 |
| detection_range_shift | 0.891 | 4.46 |
| geometry_bias | 0.873 | 2.86 |
| joint_shift | 0.911 | 5.27 |


이 coverage는 각 선언 regime에 별도 fresh calibration을 적용한 진단 결과다. ID와 joint는 약 91.1%, range는 89.1%, geometry bias는 87.3%였다. 그러나 joint shift의 면적비는 5.27, range는 4.46으로 매우 크다. 따라서 독립 cue는 point fallback에는 성공했지만 효율적인 uncertainty region까지 해결하지는 못했다.

### 6.3 판정

- Independent physical cue를 추가하면 geometry-bias fallback은 가능하다.
- Scene 전체를 이진 veto하는 대신 cue로 camera bias를 교정한 후 geometry residual을 계속 쓰는 구조가 필요하다.
- Range correction과 bias correction을 분리한 latent state, edge-wise weight, visible/amodal target 분리가 다음 우선순위다.
- Group별 fresh calibration은 pooled shift보다 낫지만 unknown shift 보장은 아니다.

## 7. Sparse PDE

v7은 이전 4계수 문제가 아니라 64×64 interior grid, 4,096 자유도의 sparse reaction-diffusion 문제를 사용했다.

### 7.1 ID

| 방법 | Field RMSE | QoI error | QoI bound | 시간 | Newton iter |
|---|---|---|---|---|---|
| surrogate_only | 1.439e-05 | 1.238e-05 | 1.489e-04 | 0.00 ms | 0.00 |
| anytime_certified | 4.931e-08 | 7.009e-08 | 2.178e-07 | 7.61 ms | 0.99 |
| learned_warm_newton | 4.074e-13 | 6.627e-13 | 1.951e-12 | 7.74 ms | 1.00 |
| certified_one_step | 4.074e-13 | 6.627e-13 | 1.951e-12 | 7.82 ms | 1.00 |
| cold_newton | 5.960e-17 | 1.044e-16 | 3.005e-15 | 15.28 ms | 2.00 |


### 7.2 SHIFT

| 방법 | Field RMSE | QoI error | QoI bound | 시간 | Newton iter |
|---|---|---|---|---|---|
| surrogate_only | 1.251e-04 | 1.442e-04 | 9.648e-04 | 0.00 ms | 0.00 |
| anytime_certified | 8.432e-11 | 1.476e-10 | 3.672e-10 | 7.63 ms | 1.00 |
| certified_one_step | 8.432e-11 | 1.476e-10 | 3.672e-10 | 7.73 ms | 1.00 |
| learned_warm_newton | 9.478e-14 | 1.554e-13 | 4.437e-13 | 14.71 ms | 1.93 |
| cold_newton | 6.930e-16 | 1.214e-15 | 4.485e-15 | 15.27 ms | 2.00 |


Cold Newton은 평균 2회 iteration과 약 15.4∼15.8 ms가 필요했다. Learned warm start는 ID에서 1회, shift에서 약 1.93회였고, anytime QoI certificate는 ID에서 평균 0.99회, shift에서 정확히 1회 후 종료했다.

Shift에서 anytime certified는 cold Newton보다 약 50% 빠르면서 QoI 절대오차가 약 1.5e-10이었다. 모든 certified endpoint에서 실제 QoI error가 certificate bound 이하였고 위반은 0건이었다. 이것은 이전 작은 PDE에서 Newton이 압도적이었던 음성 결과를 넘어, 반복 sparse 문제에서 warm start와 목표지향 stopping이 실제 계산을 줄일 수 있음을 보여준다.

다만 surrogate는 알려진 6개 모드의 저차원 coefficient regressor이며 neural operator가 아니다. 더 일반적인 forcing·geometry·coefficient field에서 동일한 이득이 유지되는지는 남아 있다.

## 8. UQ

### 8.1 Budget 40, rank-cost

| 조건 | Family | 성공률 | Coverage | 관측+추론 비용 | Full-info ceiling | Gap |
|---|---|---|---|---|---|---|
| matched_id | best_single | 0.642 | 0.992 | 18.35 | 0.750 | 0.108 |
| matched_id | rescue_lcb | 0.642 | 0.992 | 18.35 | 0.750 | 0.108 |
| matched_id | all4 | 0.592 | 0.992 | 20.29 | 0.700 | 0.108 |
| matched_id | neural_single | 0.608 | 0.992 | 19.22 | 0.775 | 0.167 |
| matched_shift | best_single | 0.075 | 0.958 | 37.91 | 0.075 | 0.000 |
| matched_shift | rescue_lcb | 0.075 | 0.958 | 37.91 | 0.075 | 0.000 |
| matched_shift | all4 | 0.075 | 0.958 | 38.28 | 0.075 | 0.000 |
| matched_shift | neural_single | 0.033 | 1.000 | 39.00 | 0.058 | 0.025 |


Rescue LCB selector는 모든 seed에서 best single로 수렴했다. 즉 finite development cohort에서 multi-model family의 rescue에 대해 양의 신뢰하한을 얻지 못했다. 이는 불필요한 family 비용을 피하는 안전한 음성 결과다.

Matched ID에서는 best single+rank-cost 성공률 64.2%, full-information ceiling 75.0%로 10.8%p acquisition gap이 남았다. Matched shift에서는 7.5% 성공률이 ceiling 7.5%에 이미 도달해 관측정책을 더 복잡하게 만들어도 개선할 수 없다.

별도 두-state mechanism diagnostic에서는 exact diagnostic policy가 약 77.1%, rank-cost가 약 54.0% 성공했다. 정보 가치가 존재하는 구조에서는 lookahead가 유효하지만, 현재 main cohort generator에는 그 구조가 충분하지 않다는 뜻이다.

## 9. Operational SLA routing

| 정책 | Mean net | Miss/started | Mean cost |
|---|---|---|---|
| fast_only | 0.3746 | 0.30% | 0.0246 |
| mean | 0.4946 | 5.11% | 0.0556 |
| q80 | 0.4944 | 1.31% | 0.0511 |
| q90 | 0.4906 | 0.40% | 0.0494 |
| q95 | 0.4847 | 0.10% | 0.0485 |
| sla_selected | 0.4918 | 0.81% | 0.0503 |


Mean latency는 평균 효용이 0.4946으로 가장 높지만 miss 5.11%였다. q80은 효용 0.4944로 사실상 동일하면서 miss를 1.31%로 낮추고 비용도 줄였다. q90·q95는 miss를 더 줄이지만 평균 효용이 감소했다.

Group별 SLA selector는 전체 miss 0.81%였지만 fresh test에서 세 group이 2% 목표를 초과했다. 가장 작은 group의 표본 수가 적고 development quantile 추정이 불안정했기 때문이다. 다음에는 small group에서 parent quantile로 shrink하거나 one-sided binomial confidence constraint를 적용해야 한다.

모든 정책의 harmful approval이 0인 이유는 latency model이 완벽해서가 아니라 실제 완료 후 pre-issued expiry를 다시 확인했기 때문이다. Routing은 효율을, final certificate는 안전성을 담당한다.

## 10. 채택·중단·전환 판단

| 모듈 | 채택 | 중단 또는 재설계 |
|---|---|---|
| PHT clock | v6 hard OOD-type router | v7 error-upper selector, 현재 local adaptation |
| PHT representation | physical posterior를 포함한 direct selector, error ranker | ID shield 없는 현재 selector의 기본화 |
| Vision | independent cue 기반 geometry-bias fallback | scene 전체 veto를 joint shift에 그대로 적용 |
| PDE | learned warm start + QoI certificate | 작은 4계수 router 연구 |
| UQ | best single + rank-cost + ceiling audit | 증거 없는 multi-model rescue |
| Operational | q80/q90 Pareto와 actual completion recheck | small-group quantile을 그대로 SLA guarantee로 사용 |


## 11. 다음 우선순위

1. PHT representation: physical posterior를 default로 두고 ID에서 mixed expert가 유리한 사례만 pairwise midpoint-margin으로 선택한다.
2. PHT clock: local adaptation을 짧은 history에 적용하지 않고, 여러 부하 구간 또는 population hierarchy가 있는 경우만 재시험한다.
3. Vision: bias cue로 veto하지 말고 latent camera bias를 추정해 geometry box 자체를 교정한다.
4. Vision outer: range와 joint shift별 scale model을 분리하고 90% coverage-area Pareto를 사전등록한다.
5. PDE: forcing mode와 coefficient field를 확대하고 learned warm start가 Newton iteration을 줄이는지 유지되는지 평가한다.
6. UQ: ID cohort에서 exact lookahead teacher를 main generator에 연결하되 ceiling gap이 큰 경우에만 호출한다.
7. Operational: group sample이 작으면 q95 parent group으로 fallback하고 fresh group-level miss upper confidence bound를 SLA 판정에 사용한다.

## 12. 최종 연구 판단

v7에서 가장 중요한 성과는 하나의 통합 hierarchy가 아니라 gap-directed asymmetric design의 타당성이다.

- Clock은 candidate selector를 더 복잡하게 만들수록 악화됐다.
- Representation은 강한 physical candidate를 추가하고 직접 선택하면서 큰 폭으로 좋아졌다.
- Vision은 독립적인 물리 cue가 있어야 bias fallback이 가능했다.
- PDE는 작은 surrogate routing이 아니라 sparse solve의 warm start와 QoI stopping으로 문제를 바꾸자 실질적인 계산 이득이 나타났다.
- UQ는 ceiling이 남은 ID에서만 acquisition 연구 가치가 있었다.
- Operational은 정확한 final check를 유지한 채 latency quantile로 효율을 조절하는 Pareto 문제였다.

따라서 다음 연구의 중심은 “물리 규칙을 어디에나 hard gate로 적용”하는 것이 아니라, 후보 생성·선택·calibration·certificate 중 실제 gap이 있는 단계만 강화하는 것이다.

## 13. 재현

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v7.run --out results/v7_reproduced --seeds 101 202 303

python -m unittest discover -s tests_v7 -v
```

PHT worker는 seed별 독립 프로세스로 병렬 실행되며, 모든 source hash와 이전 release archive 검산 결과는 `run_metadata.json`과 `verification_summary.json`에 저장된다.