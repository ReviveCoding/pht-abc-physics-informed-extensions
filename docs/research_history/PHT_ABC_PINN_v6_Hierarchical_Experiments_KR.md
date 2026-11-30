# PHT·ABC·PINN v6: Physics-First Calibrated Boundary Routing 구현 및 실험 분석

릴리스 0.6.0. 작성일 2026-11-27.

본 실험은 v5에서 설계한 계층형 구조를 합성 기전 환경에 구현한 결과다. 원 PHT 3단계 LSTM·C-MAPSS, 원 ABC RGB detector·BDD100K, 대규모 sparse PDE를 재현한 실험은 아니다.

## 1. 실험 범위와 검증

v6의 공통 비교는 다음 네 계열이다.

1. Rule-only: 물리·지원범위 규칙만 사용
2. Learned-only: 기존 soft router 또는 learned fusion 사용
3. Hierarchical: hard rule 뒤 Amber 영역에만 calibrated baseline-relative regret model 사용
4. Oracle 또는 강한 수치 기준: 실제 정답 또는 직접 solver로 남은 가능 이득 평가

| 검증 항목 | 결과 |
|---|---:|
| 독립 data seed | 3개, 101·202·303 |
| 전체 테스트 | 195개 |
| 테스트 실패 | 0개 |
| v5 baseline manifest 검산 | 630개 파일 통과 |
| 기존 파일 변경·누락 | 0개 |
| branch 실행시간 합 | 58.080초 |
| PDE 인증 후 실제 오차 증가 | 0건 |
| PDE uncertified commit | 0건 |
| UQ 계약 위반 | 0건 |
| Operational harmful approval | 0건 |

Regret upper bound의 전체 pooled test violation은 PHT clock 9.5%, PHT representation 10.2%, vision 9.72%였다. 이는 alpha 0.1의 pooled marginal calibration과 대체로 일치한다. 단, 조건별 violation은 더 높을 수 있으며 per-regime 보장이 아니다.

## 2. 전체 판단

| 모듈 | 계층 구조 결과 | 판정 |
|---|---|---|
| PHT clock | 평균 RMSE가 rule-only보다 0.47% 나쁨 | 추가 이득 미확인 |
| PHT representation | rule-only보다 평균 RMSE 3.03% 개선, learned-only보다 2.28% 나쁨 | 부분 성공 |
| ABC point | rule-only와 거의 같고 learned-only보다 낮음 | 안전 fallback과 정확도 사이 trade-off |
| ABC outer | Coverage-area Pareto 확인, joint shift는 미해결 | 미완료 |
| PDE | Joint 대비 ID 14.6%, shift 4.7% 빠르고 오차 거의 동일 | 제한적 성공 |
| UQ | Rescue selector가 shift에서 multi-model을 유지했으나 fresh test 우위 미확인 | 음성·중립 결과 |
| Operational | 평균 utility와 deadline miss 사이 중간 Pareto점 확보 | 부분 성공 |

가장 중요한 결과는 다음과 같다.

- Hard physical rule은 여전히 강한 기준이다.
- Boundary model은 PHT representation과 PDE 계산시간에는 일부 이득을 냈다.
- Clock과 vision에서는 boundary model이 지나치게 보수적이거나 Amber 영역이 거의 없어 learned-only를 넘지 못했다.
- Calibration된 upper bound가 pooled population에서는 맞더라도, 특정 shift 조건의 선택 품질까지 보장하지 않는다.

---

## 3. PHT clock 계층 실험

### 3.1 모델

Clock expert는 parametric, neural, guarded posterior다.

Rule-only는 다음을 사용했다.

- Past-load OOD: neural posterior
- Past는 ID이고 future-only OOD: guarded posterior
- ID 또는 noise-only: neural posterior

Learned-only는 v5 soft router의 convex posterior mixture다.

Hierarchical은 명확한 Green 사례에서는 hard rule을 유지하고, Amber 사례에서만 learned-only 후보의 baseline-relative squared-error regret upper bound가 0보다 작을 때 후보를 선택했다.

### 3.2 RMSE

| 조건 | Rule-only | Learned-only | Hierarchical | Oracle |
|---|---:|---:|---:|---:|
| ID | 2.7014 | 2.7081 | 2.7082 | 2.6869 |
| Noise | 5.0871 | 5.1293 | 5.1316 | 5.0763 |
| Past-load OOD | 0.2431 | 0.2574 | 0.2431 | 0.2248 |
| Past-load OOD + noise | 0.7282 | 0.7209 | 0.7214 | 0.6959 |
| Future-only shift | 0.9141 | 0.9031 | 0.9151 | 0.8387 |
| 다섯 조건 평균 | **1.9348** | 1.9438 | 1.9439 | 1.9045 |

Hierarchical은 rule-only보다 평균 0.47% 나빴고 learned-only와 사실상 같았다.

### 3.3 선택 작동

| 조건 | Amber 비율 | Hierarchical candidate 사용 | Oracle candidate 사용 |
|---|---:|---:|---:|
| ID | 37.0% | 2.67% | 47.8% |
| Noise | 69.2% | 4.17% | 50.8% |
| Past-load OOD | 47.5% | 1.33% | 41.2% |
| Past-load OOD + noise | 45.3% | 1.67% | 49.7% |
| Future-only shift | 51.8% | 0.67% | 49.0% |

Regret bound가 지나치게 보수적이어서 후보 사용률이 0.7~4.2%에 그쳤다. Oracle은 약 절반의 사례에서 candidate를 선택했다. Future-only shift에서도 learned-only는 rule-only보다 1.20% 좋았지만 hierarchy는 그 이득을 거의 회수하지 못했다.

### 3.4 결론

- Hard OOD-type rule을 기본값으로 유지하는 것이 타당하다.
- Pooled one-sided calibration은 전체 violation을 약 9.5%로 제어했지만 조건별 후보 선택에는 너무 보수적이었다.
- 다음 단계는 candidate error의 절대 크기나 condition-specific regret calibration을 사용해야 한다.
- 현재 설계로는 clock boundary layer의 추가 복잡성이 정당화되지 않는다.

---

## 4. PHT representation 계층 실험

### 4.1 모델

Expert는 sensor-only, health-only, sensor+health mixed다.

Rule-only는 v4 support gate다.

- Past-load OOD: health-only
- Future-only OOD: sensor-only
- ID·noise: mixed

Learned-only는 v5 uncertainty-aware convex router다.

Hierarchical은 낮은 불확실성의 명확한 ID 사례에서는 rule-only를 유지하고, 나머지 Amber 사례에서 learned-only의 calibrated regret upper bound가 0보다 작을 때만 candidate를 사용했다.

### 4.2 RMSE

| 조건 | Rule-only | Learned-only | Hierarchical | Oracle |
|---|---:|---:|---:|---:|
| ID | 4.5105 | 4.5627 | **4.4955** | 4.1946 |
| Noise | 6.5556 | **6.2806** | 6.5084 | 5.6505 |
| Past-load OOD | 2.4374 | **2.4087** | 2.4325 | 2.2167 |
| Past-load OOD + noise | 2.2925 | **2.2726** | 2.2918 | 2.1120 |
| Future-only shift | 2.6594 | **1.9727** | 2.1677 | 1.6553 |
| 다섯 조건 평균 | 3.6911 | **3.4995** | 3.5792 | 3.1658 |

Hierarchical은 rule-only 대비 평균 RMSE를 3.03% 줄였지만 learned-only보다 2.28% 나빴다.

ID에서는 hierarchy가 learned-only보다 1.47% 좋고 rule-only보다 0.33% 좋았다. 반면 future-only shift에서는 learned-only보다 9.89% 나빴다.

### 4.3 선택 작동

| 조건 | Amber 비율 | Candidate 사용 | Oracle candidate 사용 |
|---|---:|---:|---:|
| ID | 71.7% | 3.83% | 49.8% |
| Noise | 98.3% | 8.83% | 55.3% |
| Past-load OOD | 100% | 0.67% | 32.0% |
| Past-load OOD + noise | 100% | 1.17% | 39.2% |
| Future-only shift | 100% | 14.17% | 60.2% |

Hierarchy는 ID 비열등성은 어느 정도 보호했으나 OOD에서 learned candidate의 이득을 대부분 거절했다.

### 4.4 별도 error-ranking model

Hierarchical prediction의 out-of-fold absolute error를 예측한 별도 모델로 높은 predicted error를 제거했다.

| 조건 | 100% coverage RMSE | 90% | 80% |
|---|---:|---:|---:|
| ID | 4.4955 | 4.2756 | 4.0303 |
| Noise | 6.5084 | 6.1668 | 5.9532 |
| Past-load OOD | 2.4325 | 2.0901 | 1.8708 |
| Past-load OOD + noise | 2.2918 | 2.0746 | 1.8897 |
| Future-only shift | 2.1677 | 2.1685 | 2.1525 |

기존 router entropy와 달리 네 조건에서는 coverage 감소에 따라 위험이 명확히 줄었다. Future-only shift는 90%에서 소폭 악화됐고 80%에서만 약간 개선됐다. 따라서 error-ranking model은 유망하지만 아직 formal selective-risk control은 아니다.

### 4.5 결론

- Hierarchical representation은 hard baseline의 ID 안정성을 일부 유지하면서 평균 성능을 개선했다.
- learned-only가 전체 평균과 OOD에서는 더 강했다.
- 별도 absolute-error predictor가 router entropy보다 유용한 신뢰도 지표였다.
- 다음 단계는 pooled regret 상한보다 group-conditional 또는 ID non-inferiority 제약을 직접 사용해야 한다.

---

## 5. ABC vision 계층 실험

### 5.1 Point IoU

| 조건 | ABC | Rule-only | Learned-only | Hierarchical | Oracle |
|---|---:|---:|---:|---:|---:|
| ID | 0.8206 | 0.8240 | 0.8240 | 0.8240 | 0.8297 |
| Range shift | 0.6607 | 0.7346 | **0.7348** | 0.7346 | 0.7360 |
| Geometry bias | **0.6697** | 0.6693 | 0.6672 | 0.6693 | 0.6729 |
| Joint shift | 0.5909 | 0.6001 | **0.6092** | 0.6006 | 0.6159 |
| 네 조건 평균 | 0.6855 | 0.7070 | **0.7088** | 0.7071 | 0.7136 |
| 최악 조건 | 0.5909 | 0.6001 | **0.6092** | 0.6006 | 0.6159 |

Hierarchical은 geometry-bias에서 learned-only의 손실을 회복했지만 joint shift의 이득을 크게 잃었다. 평균과 worst-regime 모두 learned-only가 더 좋았다.

### 5.2 영역 분할

| 조건 | Green | Red | Amber | Hierarchical candidate 사용 | Oracle 사용 |
|---|---:|---:|---:|---:|---:|
| ID | 100.0% | 0.0% | 0.0% | 100.0% | 60.6% |
| Range shift | 99.8% | 0.2% | 0.0% | 99.8% | 86.3% |
| Geometry bias | 16.1% | 80.2% | 3.7% | 16.1% | 36.7% |
| Joint shift | 51.3% | 45.1% | 3.6% | 52.8% | 68.9% |

현재 scene score가 거의 이진 분류처럼 작동해 Amber 영역이 0~3.7%에 불과했다. 따라서 learned boundary model이 실제로 개입할 공간이 거의 없었다.

Geometry bias는 잘 식별했지만 joint shift에서는 절반가량을 Red로 보내 유용한 geometry candidate를 과도하게 제거했다.

### 5.3 Regret calibration

전체 pooled regret-bound violation은 9.72%였지만 joint shift에서는 20.3%였다. Pooled calibration을 개별 shift 보장으로 해석하면 안 된다.

### 5.4 Coverage-area Pareto

ID calibration, alpha 0.1에서:

| 조건 | Scene coverage | Outer/GT area |
|---|---:|---:|
| ID | 92.3% | 2.482 |
| Range shift | 32.0% | 1.833 |
| Geometry bias | 85.1% | 2.821 |
| Joint shift | 14.6% | 2.047 |

Stress calibration, alpha 0.1에서:

| 조건 | Scene coverage | Outer/GT area |
|---|---:|---:|
| ID | 99.6% | 4.779 |
| Range shift | 80.2% | 3.214 |
| Geometry bias | 99.6% | 5.624 |
| Joint shift | 69.1% | 4.050 |

Stress alpha 0.05, 즉 목표 95%에서도 range coverage는 90.4%, joint는 84.3%였다. 개별 shift의 nominal target은 달성되지 않았다.

### 5.5 결론

- Hard geometry fallback은 geometry-bias 보호에는 효과가 있었다.
- 현재 score는 joint shift에서 과도하게 Red 판정한다.
- Amber가 거의 없어 boundary model의 추가 기여가 검증되지 않았다.
- learned-only가 평균·최악 IoU에서 더 강했다.
- 독립적인 temporal reprojection, camera residual 또는 metric depth cue가 없으면 계층 구조의 추가 이득이 제한된다.

---

## 6. PDE 계층 실험

### 6.1 성능과 시간

| 조건 | 방법 | L2 제곱오차 | 온라인 시간 |
|---|---|---:|---:|
| ID | One Newton | 1.36e-7 | 0.103 ms |
| ID | Joint certificate | 9.92e-6 | 13.624 ms |
| ID | Rule-only | 1.00e-5 | 11.518 ms |
| ID | Learned-only | 9.92e-6 | 13.624 ms |
| ID | Hierarchical | 9.95e-6 | 11.639 ms |
| Shift | One Newton | 6.60e-5 | 0.107 ms |
| Shift | Joint certificate | 3.875e-4 | 14.781 ms |
| Shift | Rule-only | 3.884e-4 | 13.655 ms |
| Shift | Learned-only | 4.491e-4 | 14.711 ms |
| Shift | Hierarchical | 3.875e-4 | 14.092 ms |

Hierarchical은 joint 대비:

- ID에서 14.57% 빠르고 오차 0.27% 증가
- Shift에서 4.66% 빠르고 오차 0.009% 증가

Rule-only는 ID에서 15.46%, shift에서 7.62% 빠르며 오차 증가는 각각 0.93%, 0.25%였다.

### 6.2 정확도 budget 실패

Learned boundary는 candidate/joint error ratio 1.25 이하를 목표로 학습했다. 그러나 hierarchical이 candidate를 사용한 모든 사례에서 실제 per-case ratio가 1.25를 초과했다. Joint error가 거의 0인 사례에서는 ratio가 매우 크게 폭증했다.

Aggregate error는 작은 절대오차 때문에 joint와 거의 같았지만, 선언한 per-case relative accuracy budget은 충족하지 못했다.

따라서 다음을 명확히 구분해야 한다.

- Exact certificate: 초기 NN 대비 비증가를 보장
- Learned router: joint 대비 상대 정확도를 보장하지 않음

### 6.3 안전성

| 검사 | 위반 |
|---|---:|
| 인증 후 실제 오차 증가 | 0 |
| Uncertified commit | 0 |
| Envelope 위반 | 0 |

안전성은 learned router가 아니라 exact endpoint certificate가 담당했다.

### 6.4 결론

- 계층 routing은 joint 정확도를 거의 유지하며 소폭 latency를 줄였다.
- 간단한 hard rule도 비슷하거나 더 큰 latency 이득을 냈다.
- Learned relative-accuracy bound는 실패했다.
- 작은 PDE에서는 direct Newton이 여전히 압도적이다.
- 다음 실험은 relative ratio가 아니라 절대 error budget 또는 QoI budget을 사용해야 한다.

---

## 7. UQ family selection 실험

### 7.1 Budget 40, rank-cost

| 조건 | Family | 성공률 | Coverage | 제한 비용 |
|---|---|---:|---:|---:|
| Matched ID | Neural single | 57.8% | 98.9% | 20.983 |
| Matched ID | All 4 | 57.8% | 98.9% | 21.330 |
| Matched ID | Best single | **65.6%** | 97.8% | **19.405** |
| Matched ID | Rescue-selected | **65.6%** | 97.8% | 19.405 |
| Matched shift | Neural single | 3.33% | 100% | 38.940 |
| Matched shift | All 4 | 7.78% | 96.7% | 37.500 |
| Matched shift | Best single | 7.78% | 96.7% | 37.492 |
| Matched shift | Rescue-selected | 7.78% | 96.7% | 37.500 |

Rescue selector는 shift 개발자료에서 multi-model family를 선택했지만 fresh test에서 correlation selector 또는 best single보다 성공률을 높이지 못했다.

### 7.2 해석

- ID에서는 best single이 가장 강했다.
- Shift에서는 multi-model family가 neural single보다 좋았지만, rescue-specific 추가 이득은 재현되지 않았다.
- 개발자료의 rescue event가 fresh cohort에서 충분히 반복되지 않았다.
- 30 cohort/seed는 tail-rescue frequency를 안정적으로 선택하기에 작을 수 있다.

### 7.3 결론

Lower-tail rescue는 residual correlation보다 목표와 더 가까운 기준이지만, 이번 fresh test에서는 우위를 입증하지 못했다. 현재 기본값은 ID best single, matched shift에서는 development-validated small family다.

---

## 8. Latency·expiry 계층 실험

| 정책 | Started | Deadline miss | Accepted | 평균 순이익 | 평균 비용 |
|---|---:|---:|---:|---:|---:|
| Fast-only | 719 | 11 | 708 | 0.3995 | 0.0266 |
| Mean latency | 714 | 27 | 687 | **0.5440** | 0.0603 |
| Fixed q90 | 680 | **7** | 673 | 0.5238 | 0.0553 |
| Dev-selected quantile | 709 | 13 | **696** | 0.5387 | 0.0571 |
| Hierarchical expected utility | 714 | 21 | 693 | 0.5418 | 0.0587 |

모든 정책에서 harmful approval은 0이었다. 실제 완료시점의 pre-issued certificate를 다시 검사했기 때문이다.

Dev-selected quantile은 세 seed 모두 beta=0.2를 선택했다. q90보다 평균 순이익을 2.86% 높였지만 miss를 7건에서 13건으로 늘렸다.

Hierarchical expected utility는 mean-latency 대비 평균 순이익이 0.41% 낮고, miss를 27건에서 21건으로 22.2% 줄였다.

### 결론

정책들은 하나가 다른 정책을 완전히 지배하지 않고 Pareto frontier를 형성했다.

- 평균 utility: mean-latency
- 최소 miss: q90
- 중간 절충: dev-selected quantile 또는 hierarchical expected
- 최소 비용: fast-only

선택은 SLA의 deadline miss 비용을 사전에 정한 뒤 해야 한다.

---

## 9. 핵심 ablation 결론

| 모듈 | Rule-only | Learned-only | Hierarchical | Oracle/강한 기준 | 결론 |
|---|---|---|---|---|---|
| PHT clock | 가장 강함 | future 일부 개선 | 평균 개선 없음 | 추가 gap 작음 | Boundary 불필요 |
| PHT representation | 안정적이나 OOD 약함 | 평균 최강 | ID 보호·평균 개선 | gap 큼 | 발전 가치 있음 |
| Vision | bias 보호 | 평균·worst 최강 | bias 보호, joint 손실 | gap 존재 | 독립 cue 필요 |
| PDE | 빠르고 거의 joint | 불안정 | joint에 근접하며 약간 빠름 | Newton 압도 | hard rule 우선 |
| UQ | Best single 강함 | correlation selector | rescue 추가 이득 없음 | full-info gap 큼 | predictor가 우선 |
| Operational | q90 안전 | mean utility | 절충점 | actual completion upper | SLA 기반 선택 |

## 10. 현재 주장 가능한 기여

1. 물리 hard rule과 learned boundary를 결합하면 PHT representation에서 rule-only의 안정성을 일부 유지하면서 평균 RMSE를 개선할 수 있다.
2. 별도 absolute-error model은 v5 router entropy보다 selective risk ranking에 더 유용했다.
3. Geometry applicability hard fallback은 geometry-bias 손실을 줄였지만 joint shift에는 독립 cue가 더 필요하다.
4. PDE hierarchy는 exact certificate를 유지하면서 joint solver의 latency를 일부 줄일 수 있다.
5. Lower-tail rescue는 목적에 가까운 family-selection 기준이지만 이번 표본에서는 fresh-test 우위를 입증하지 못했다.
6. Latency policy는 평균 효용과 miss 사이의 Pareto 문제이며, final certificate recheck가 안전성을 담당한다.

## 11. 주장하면 안 되는 것

1. PF-CBR이 모든 모듈에서 learned-only보다 우월하다.
2. Pooled regret calibration이 각 shift regime에서 90% 상한을 보장한다.
3. PDE boundary model이 joint 대비 per-case 25% accuracy budget을 지킨다.
4. Vision stress calibration이 arbitrary joint shift에서 nominal coverage를 제공한다.
5. Rescue selector가 일반적으로 all-family 또는 best single보다 좋다.
6. 본 합성 결과가 C-MAPSS·BDD100K·대규모 PDE 성능을 입증한다.

## 12. 다음 개선 우선순위

1. PHT clock은 hard router 유지. Learned boundary는 폐기하거나 condition-specific absolute regret로 재설계.
2. PHT representation은 group-conditional regret calibration과 ID non-inferiority 제약 추가.
3. Representation error ranker를 formal risk-control 절차와 결합.
4. Vision은 joint-shift를 식별할 temporal reprojection·camera residual·metric depth cue 추가.
5. PDE는 relative error ratio를 폐기하고 absolute QoI budget 기반 routing 사용.
6. UQ rescue selection은 cohort 수를 늘리고 rescue event의 재현성을 확인.
7. Latency quantile은 SLA별 miss penalty를 사전 정의해 선택.

## 13. 재현

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pht_abc_pinn_v6.run --out results/v6 --seeds 101 202 303

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m unittest discover -s tests_v6 -v
```

전체 수치는 `results/v6/all_results.json`, 각 branch의 CSV·JSON, `results/v6/verification_summary.json`에 저장되어 있다.
