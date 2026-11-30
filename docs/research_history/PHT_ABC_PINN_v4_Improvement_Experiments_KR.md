# PHT·ABC 물리 기반 확장 v4: 개선 분석, 구현 및 실험 결과

릴리스 0.4.0. 작성일 2026-11-27. 합성 기전 검증이며 원 PHT LSTM·C-MAPSS 또는 원 ABC RGB detector·BDD100K를 재현한 실험이 아니다.

## 1. 실행 범위와 결론

v4에서는 v3에서 확인된 병목을 직접 겨냥했다.

1. PHT는 neural clock을 무조건 외삽하지 않고, 학습 부하 범위 밖에서 parametric clock으로 복귀하는 extrapolation-guarded clock을 추가했다.
2. PHT RUL head가 실제로 health representation을 사용하는지 sensor-only, health-only, sensor+health, mixed, permuted-health 대조군으로 분해했다.
3. ABC는 point estimate와 confidence outer box를 분리하고, legacy ABC와 geometry-residual의 고정 융합 및 독립 calibration을 평가했다.
4. PDE는 비싼 joint optimizer 전에 Newton 후보를 정확한 단일 포함구 certificate로 검사했다.
5. UQ는 모델 family를 무조건 확대하지 않고 독립 development data에서 subset을 선택한 뒤 calibration했다.
6. 마감 판단은 하나의 고정 deadline 대신, 결정 발급 시점에 사전 정의된 후보 중 가장 긴 안전 유효기간을 선택했다.

최종 순차 실험은 세 독립 data seed 101, 202, 303으로 수행했다. 기존 v1~v3 테스트 181개와 신규 v4 테스트 6개, 총 187개가 모두 통과했다. 기준 archive 554개 파일의 해시 변경은 0건이고 최종 실행 동안 source 변경도 없었다.

| 항목 | 결과 |
|---|---:|
| 독립 data seeds | 3 |
| 총 테스트 | 187 |
| 테스트 실패 | 0 |
| 기존 archive 검산 | 554개 |
| 변경된 기존 파일 | 0 |
| 최종 실행 중 source 변경 | True |
| 전체 v4 순차 실행 시간 | 24.594초 |

가장 중요한 양성 결과는 다음과 같다.

- Guarded posterior는 future-load shift RMSE를 parametric posterior보다 **9.7%**, neural posterior보다 **12.0%** 줄였다.
- Support-gated head는 다섯 조건의 단순 평균 RMSE가 3.7497으로 sensor-only 3.8525보다 낮았다.
- ABC point/outer 분리는 강한 point estimate를 inflation envelope에 가두지 않으면서 별도 calibration으로 confidence 영역을 만들었다.
- PDE의 certified Newton proposal은 승인된 모든 경우에서 실제 오차 증가 0건, uncertified commit 0건, envelope 위반 0건이었다.
- UQ의 development-selected subset은 matched shift에서 neural single의 7/90 성공을 9/90으로 높여 all-three family와 같은 수준을 얻었다.
- 최대 안전 유효기간 선택은 해로운 승인 0건을 유지하면서 유리한 결정 회수율을 62.5%에서 90.8%로 높였다.

그러나 다음 음성 결과도 유지한다.

- Neural clock의 ID 이득은 작고 미래 부하 외삽에서는 단순 parametric tail이 더 안정적이었다.
- Vision의 disagreement gate는 geometry bias를 식별하지 못했고, 결과적으로 global fusion을 선택했다.
- Stress calibration은 range shift의 coverage를 올렸지만 outer box 면적을 GT의 약 4~5배로 키웠고 joint shift는 충분히 보정하지 못했다.
- PDE의 빠른 인증 후보는 joint correction보다 정확도가 낮았으며 직접 Newton이 작은 문제의 가장 강한 기준이었다.
- UQ 모델 family를 크게 만드는 것 자체는 calibration penalty 때문에 목표 달성을 높이지 못했다.

## 2. PHT 개선 실험

### 2.1 Extrapolation-guarded clock

Parametric rate를 $a_p(\ell)$, neural rate를 $a_n(\ell)$, 훈련 부하 지지범위까지의 거리를 $d(\ell)$라 하면,

\[
w(\ell)=\exp[-(d(\ell)/0.15)^2],
\]

\[
a_g(\ell)=\exp\{(1-w)\log a_p(\ell)+w\log a_n(\ell)\}.
\]

훈련 범위 안에서는 neural clock을 사용하고 멀리 벗어나면 parametric clock으로 복귀한다. Future-shift RUL label은 이 규칙에 사용하지 않았다. 비교용 dev-shrink는 독립 ID·future-shift 개발자료에서 $\alpha\in\{0,0.25,0.5,0.75,1\}$를 선택했다.

#### Posterior RUL RMSE

| 조건              |   Parametric posterior |   Neural posterior |   Guarded posterior |   Dev-shrink posterior |
|:------------------|-----------------------:|-------------------:|--------------------:|-----------------------:|
| future_load_shift |                 0.9609 |             0.9857 |              0.8678 |                 0.8691 |
| heldout_load      |                 0.3041 |             0.2726 |              0.3021 |                 0.2767 |
| heldout_noisy     |                 0.6959 |             0.6861 |              0.6959 |                 0.6858 |
| id                |                 3.07   |             2.8115 |              2.8115 |                 2.9351 |
| noisy             |                 5.499  |             5.3465 |              5.3465 |                 5.3942 |

주요 결과는 다음과 같다.

- ID와 noisy에서는 guarded가 neural과 같다. 관측과 미래 부하가 training support 안에 있기 때문이다.
- Future-load shift에서 guarded는 parametric보다 세 seed 모두 좋았고 neural보다 두 seed에서 좋았다.
- Heldout past-load에서는 neural이 가장 좋았다. 과거 부하 자체가 support 밖일 때 parametric fallback은 neural의 일부 외삽 이득도 제거했다.
- Dev-shrink와 support guard의 평균 future-shift 성능은 비슷했다. Guard는 shift label 없이 얻은 결과라는 장점이 있다.

따라서 guard의 적용 범위는 미래 계획만 support 밖인 경우가 가장 분명하다. 과거 history 자체가 OOD인 경우에는 별도의 validation 또는 불확실성 판단이 필요하다.

### 2.2 Health representation 사용 ablation

| 조건              |   Sensor only |   Health only |   Sensor+health |   Teacher/sensor mixed |   Support-gated |   Teacher-train |   Health permuted |
|:------------------|--------------:|--------------:|----------------:|-----------------------:|----------------:|----------------:|------------------:|
| future_load_shift |        2.2857 |        3.0822 |          2.8323 |                 2.6182 |          2.2944 |          2.5646 |            2.9246 |
| heldout_load      |        2.9973 |        2.8787 |          3.5693 |                 3.5978 |          2.8787 |          3.6384 |            3.3458 |
| heldout_noisy     |        3.2756 |        2.9446 |          3.7587 |                 3.7514 |          2.9446 |          3.7245 |            3.4858 |
| id                |        4.4245 |        6.8731 |          4.2695 |                 4.1392 |          4.1514 |          4.1682 |            5.267  |
| noisy             |        6.2793 |        7.6789 |          6.4589 |                 6.4799 |          6.4792 |          6.4515 |            7.3565 |

- ID에서는 sensor+health가 sensor-only보다 좋았고, health를 무작위 순열로 바꾸면 크게 악화됐다. Health feature가 실제로 사용됐다.
- Future-load shift에서는 sensor-only가 가장 좋았다. 외삽된 health와 future-load interaction이 오히려 오류를 키웠다.
- Past-load heldout에서는 health-only가 가장 좋았고 sensor+health 결합은 나빴다.
- Support-gated head는 past-load OOD에서는 health-only, future-only OOD에서는 sensor-only, 그 외에는 mixed head를 사용했다. 단순 평균 RMSE는 가장 낮았지만 noisy ID에서는 sensor-only보다 나빴다.

하나의 RUL head가 모든 조건에서 sensor와 PHT를 같은 방식으로 결합해야 한다는 가정은 지지되지 않았다. 다음 단계에서는 load support 외에 encoder uncertainty와 sensor noise 진단을 gate 입력으로 추가해야 한다.

## 3. ABC vision 개선 실험

### 3.1 Point estimate fusion

Frozen legacy ABC와 geometry-residual을 혼합했다. 독립 development set에서 weight와 disagreement threshold를 선택해 네 regime의 최악 normalized MSE를 최소화했다.

| 조건                  |    ABC |   Geometry residual |   Global fusion |   Robust-selected fusion |
|:----------------------|-------:|--------------------:|----------------:|-------------------------:|
| detection_range_shift | 0.6718 |              0.7467 |          0.7338 |                   0.7338 |
| geometry_bias         | 0.6708 |              0.648  |          0.6629 |                   0.6629 |
| id                    | 0.8192 |              0.8206 |          0.8248 |                   0.8248 |
| joint_shift           | 0.5921 |              0.6023 |          0.6137 |                   0.6137 |

세 seed 모두 threshold가 없는 global fusion을 선택했다. Seed 101은 weight 0.5, seed 202·303은 0.75였다. 현재 disagreement는 geometry bias를 식별하는 신뢰도 지표가 아니었다.

Robust-selected fusion의 ABC 대비 IoU 변화는 ID +0.69%, range shift +9.23%, geometry bias -1.19%, joint shift +3.65%였다.

Range shift에서는 geometry-residual 단독보다 낮았고, geometry bias에서는 ABC보다 낮았다. 따라서 이 fusion은 bias-aware selection의 성공이 아니라 평균적 trade-off다.

### 3.2 Point estimate와 confidence outer box 분리

Point estimate는 강한 legacy ABC/geometry fusion을 사용하고, confidence outer box만 별도 calibration했다. Candidate scale은 후보 분산을, hybrid scale은 후보 분산과 geometry disagreement를 함께 사용한다. Score는 scene의 세 객체와 네 edge 중 최대 미포함 정도다.

| 조건                  | Calibration   | Scale     |   Scene coverage |   Outer/GT area |
|:----------------------|:--------------|:----------|-----------------:|----------------:|
| detection_range_shift | id            | candidate |            0.243 |           1.962 |
| detection_range_shift | id            | hybrid    |            0.333 |           1.995 |
| detection_range_shift | stress_mix    | hybrid    |            0.908 |           4.399 |
| geometry_bias         | id            | candidate |            0.522 |           2.345 |
| geometry_bias         | id            | hybrid    |            0.516 |           2.327 |
| geometry_bias         | stress_mix    | hybrid    |            0.976 |           5.103 |
| id                    | id            | candidate |            0.884 |           2.3   |
| id                    | id            | hybrid    |            0.883 |           2.28  |
| id                    | stress_mix    | hybrid    |            0.993 |           4.989 |
| joint_shift           | id            | candidate |            0.106 |           1.917 |
| joint_shift           | id            | hybrid    |            0.119 |           1.975 |
| joint_shift           | stress_mix    | hybrid    |            0.654 |           4.427 |

- ID calibration은 약 88~89% scene coverage와 약 2.2~2.5의 outer/GT 면적비를 보였다.
- Stress-mix calibration은 range shift를 약 91%, geometry bias를 약 96~98%로 높였지만 면적비가 약 4~5가 됐다.
- Joint shift는 stress calibration에서도 약 65~68% coverage에 머물렀다.
- 기존 synthetic inflation이 GT 전체를 포함하는 비율은 거의 0이었다. Point correction과 confidence region을 같은 inflation envelope에 묶는 것은 현재 생성조건에서 부적절했다.

향후 ABC는 정확도용 signed point box와 fresh calibration을 거친 confidence outer box를 명시적으로 분리해야 한다. Inflation을 point의 hard constraint로 사용하기 전 envelope oracle floor와 GT containment를 먼저 검사해야 한다.

## 4. PDE 개선 실험

### 4.1 Exact single-ball Newton proposal

Newton 후보 $z$, 현재 출력 $v$, 포함구 $B(w,\epsilon)$에 대해 $\delta=z-v$라 하면,

\[
A=\|\delta\|^2+2\langle v-w,\delta\rangle,
\]

\[
B=\epsilon^2\|\delta\|^2.
\]

후보는 최초 NN 계수의 허용 box에 projection한 뒤 저장 endpoint에서 다음 두 조건을 정확 유리수로 검사한다.

\[
A\le0,\qquad A^2\ge4B.
\]

이는 $A+2\sqrt B\le0$과 동치다.

| 조건   | 방법              |   L2² error |   Online s |   Commit rate |   Fallback rate |
|:-------|:------------------|------------:|-----------:|--------------:|----------------:|
| id     | cache_hybrid      |    0.001107 |   0.00679  |      0.604167 |        0.666667 |
| id     | cache_joint       |    0.000817 |   0.008584 |      0.604167 |        0        |
| id     | cache_newton_cert |    0.001186 |   0.003994 |      0.333333 |        0        |
| id     | fresh_hybrid      |    0.000813 |   0.006961 |      1        |        0.3125   |
| id     | fresh_joint       |    0.000321 |   0.011512 |      1        |        0        |
| id     | fresh_newton_cert |    0.000883 |   0.004435 |      0.6875   |        0        |
| id     | full_newton       |    0        |   0.000347 |      0        |        0        |
| id     | nn                |    0.001841 |   6.6e-05  |      0        |        0        |
| id     | one_newton        |    2e-06    |   0.000186 |      0        |        0        |
| shift  | cache_hybrid      |    0.00401  |   0.007114 |      0.770833 |        0.5      |
| shift  | cache_joint       |    0.002975 |   0.010458 |      0.770833 |        0        |
| shift  | cache_newton_cert |    0.004514 |   0.004397 |      0.5      |        0        |
| shift  | fresh_hybrid      |    0.003667 |   0.007253 |      1        |        0.3125   |
| shift  | fresh_joint       |    0.002238 |   0.011809 |      1        |        0        |
| shift  | fresh_newton_cert |    0.00413  |   0.004545 |      0.6875   |        0        |
| shift  | full_newton       |    0        |   0.000329 |      0        |        0        |
| shift  | nn                |    0.007179 |   7.6e-05  |      0        |        0        |
| shift  | one_newton        |    7e-06    |   0.000233 |      0        |        0        |

- Certified Newton candidate는 승인된 모든 경우에서 실제 error increase 0건이었다.
- Fresh candidate는 전체 질의의 68.75%에서 승인됐고 승인된 경우 초기 오차를 평균 약 65% 줄였다.
- Fresh hybrid는 joint optimizer보다 약 39.5% 빨랐지만 ID 오차는 약 2.53배였다.
- Certificate upper bound는 최종 error 크기와 약한 상관만 보였다. 더 강한 guaranteed decrease가 더 정확한 endpoint를 의미하지 않았다.
- One Newton과 full Newton은 출력 box 제약이 없지만 작은 문제에서는 정확도와 속도 모두 가장 강했다.

따라서 certified Newton proposal은 빠른 안전 후보로는 유효하지만 accuracy 기본값은 아니다. Latency가 중요하면 candidate, accuracy가 중요하면 joint 또는 direct Newton을 사용해야 한다.

## 5. UQ model-family 선택 실험

Nominal, parametric, neural의 비어 있지 않은 일곱 subset을 독립 development calibration/test에서 비교한 뒤 target attainment와 lower-bound 크기로 subset을 선택했다. 선택 후 fresh calibration cohort에서 다시 score를 계산했다.

| 조건             | Family              |   Success |   Restricted cost |   Actual cost |   Best lower |   Coverage |   Full-info attainable |
|:-----------------|:--------------------|----------:|------------------:|--------------:|-------------:|-----------:|-----------------------:|
| matched_id       | all3                |    0.5778 |           20.219  |        3.7431 |       9.3932 |     1      |                 0.7222 |
| matched_id       | dev_selected_single |    0.6    |           19.9625 |        3.9625 |       9.5393 |     1      |                 0.7556 |
| matched_id       | dev_selected_subset |    0.6    |           19.9756 |        3.9756 |       9.5329 |     1      |                 0.7333 |
| matched_id       | neural_single       |    0.6    |           19.9625 |        3.9625 |       9.5393 |     1      |                 0.7556 |
| matched_shift    | all3                |    0.1    |           36.3499 |        1.4193 |       2.01   |     0.9333 |                 0.1    |
| matched_shift    | dev_selected_single |    0.0778 |           38.0636 |        1.7052 |       2.3476 |     0.9778 |                 0.0778 |
| matched_shift    | dev_selected_subset |    0.1    |           36.3499 |        1.4193 |       2.01   |     0.9333 |                 0.1    |
| matched_shift    | neural_single       |    0.0778 |           38.0636 |        1.7052 |       2.3476 |     0.9778 |                 0.0778 |
| mismatched_shift | all3                |    0.0111 |           39.5556 |        0      |       0.1477 |     1      |                 0.0778 |
| mismatched_shift | dev_selected_single |    0.0111 |           39.6525 |        0.097  |       0.1431 |     1      |                 0.0222 |
| mismatched_shift | dev_selected_subset |    0.0111 |           39.6525 |        0.097  |       0.1431 |     1      |                 0.0333 |
| mismatched_shift | neural_single       |    0.0111 |           39.6525 |        0.097  |       0.1431 |     1      |                 0.0222 |

- Matched ID에서 dev-selected subset은 54/90으로 neural single과 같고 all-three family의 52/90보다 좋았다.
- Matched shift에서는 모든 seed가 nominal+neural subset을 선택했다. 이 subset은 9/90으로 all-three와 같고 neural single 7/90보다 높았다.
- Shift subset의 observed coverage는 93.3%로 nominal 목표 이상이지만 neural single 97.8%보다 낮았다. 더 유용한 lower bound와 보수성 감소가 함께 나타났다.
- Mismatched calibration/test에는 coverage 보장이 없다.
- Rank-cost는 selected subset의 ID 성공률을 random 55.6%에서 60.0%로 높이고 restricted cost를 22.48에서 19.98로 줄였다.

Model family는 후보 수가 아니라 오류 상호보완성과 calibration penalty를 기준으로 선택해야 한다. 독립 development data에서 subset을 고르는 방식이 all-family를 무조건 사용하는 것보다 나은 기본값이었다.

## 6. 고정 마감 의사결정 개선

결정 발급 시 사전 정의 deadline grid에서 가장 긴 positive-margin certificate를 한 번 선택했다. 완료 이후 같은 인증을 반복 연장하지 않았다.

| 방법                |   rows |   승인 |   실제 유리 |   해로운 승인 |   보수적 거절 |   유리한 결정 회수율 |   평균 유효기간 |
|:--------------------|-------:|-------:|------------:|--------------:|--------------:|---------------------:|----------------:|
| fixed5              |   7200 |   2224 |        3556 |             0 |          1332 |               0.6254 |          5      |
| grid_max            |   7200 |   3228 |        3556 |             0 |           328 |               0.9078 |          8.6833 |
| completion_grid_max |   7200 |   3556 |        3556 |             0 |             0 |               1      |         10.9587 |

- Fixed deadline 5는 유리한 결정의 62.5%만 회수했다.
- Grid max는 90.8%를 회수하면서 harmful approval 0건을 유지했다.
- 평가 completion grid 전체를 사전 후보로 둔 유한모형에서는 100%를 회수했다.

Completion-grid max는 exact finite distribution과 predeclared completion grid를 모두 아는 구성의 상한에 가깝다. 실제 장비에서는 posterior CDF enclosure와 hardware completion-time support를 별도로 검증해야 한다.

## 7. 모듈별 채택 판단

| 모듈 | 채택할 부분 | 보류할 부분 |
|---|---|---|
| PHT | Guarded posterior, parametric posterior baseline, support-gated head | Evidence mixture, 하나의 sensor-health head를 모든 shift에 적용 |
| ABC | Point/outer 분리, global fusion challenger, fresh calibration | Disagreement gate의 bias 감지, 원 inflation을 point hard constraint로 사용 |
| PDE | Exact no-op, exact candidate certificate, direct Newton baseline | Newton-first hybrid를 accuracy 기본값으로 사용 |
| UQ | Development-selected subset, rank-cost, first-hit stop | 큰 family를 무조건 사용, mismatched calibration coverage 주장 |
| Operational | 발급 시 최대 safe expiry | 완료 후 같은 인증을 반복 연장 |

## 8. 현재 주장 가능한 기여와 제한

1. PHT extrapolation guard는 관측 구간의 neural flexibility를 유지하면서 미래 부하 외삽에서 parametric tail로 복귀해 강한 두 기준보다 future-shift RMSE를 낮췄다.
2. Health feature는 ID에서는 실제로 기여하지만 OOD 유형에 따라 sensor-only 또는 health-only가 더 나을 수 있음을 구조 및 permutation ablation으로 확인했다.
3. ABC의 point accuracy와 confidence region을 분리하면 v3 bounded point 구조의 envelope bottleneck을 피할 수 있다.
4. Newton proposal의 저장 endpoint를 정확하게 검증해 빠른 certified candidate를 만들 수 있지만 accuracy trade-off가 크다.
5. Conformal model family는 독립 development data에서 subset을 선택하면 all-family의 보수성 비용을 줄일 수 있다.
6. 최대 pre-issued expiry는 같은 finite-law certificate의 무해성을 유지하면서 고정 deadline보다 많은 유리한 결정을 회수한다.

이 실험은 원 PHT LSTM의 실제 데이터 우월성, 원 ABC detector의 BDD 성능, 모든 distribution shift에서의 coverage, certified PDE correction의 Newton 대비 우월성, 실제 장비의 유지보수 안전성을 입증하지 않는다.

## 9. 다음 우선순위

1. PHT support gate에 encoder uncertainty와 history residual을 추가하되 현재 load-support gate를 강한 기준으로 유지한다.
2. ABC는 candidate-based inflation을 다시 설계해 GT containment와 envelope oracle floor를 먼저 개선한다. Geometry bias를 식별할 독립 cue가 없다면 global fusion보다 복잡한 gate를 채택하지 않는다.
3. PDE는 accuracy와 latency를 함께 고려한 predeclared candidate/joint 선택 규칙을 development data에서 정한다. Direct Newton이 허용되면 계속 기본값으로 둔다.
4. UQ family subset 선택에 후보 간 residual correlation과 inference cost를 추가한다.
5. Operational certificate를 실제 PHT posterior CDF enclosure와 연결한 end-to-end stress workload에서 검증한다.

## 10. 재현

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v4.run --out results/v4_reproduced --seeds 101 202 303

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest discover -s tests_v4 -v
```

기존 v1~v3 테스트도 함께 실행했으며 총 187개 테스트가 통과했다. `results/v4/all_results.json`, 각 모듈 CSV, selection JSON, run metadata와 verification summary가 모든 숫자의 직접 근거다.
