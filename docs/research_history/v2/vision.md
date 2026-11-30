# ABC 비전 후속 실험: 구현, 검증 범위, 해석

## 이번 변경의 기준

원본 `pht_abc_pinn/vision.py`, 기존 테스트와 `results/release`는 수정하지 않았다. 기존 비대칭 확장, 부호를 허용한 잔차 보정, 초기 raw box가 정의하는 고정 탐색 범위, deterministic hard NMS와 잠재 상호작용 그래프를 유지했다. 추가 구현은 `pht_abc_pinn_v2/vision.py`에 있다.

이 실험은 RGB detector 학습이 아니다. 합성 pinhole camera의 관측 특징 19개를 입력받는 작은 MLP이며, 정답은 완전한 물체의 투영 box다. 관측된 후보들의 같은 물체 소속과 class를 알고 있다는 조건을 유지한다. 실제 데이터셋의 검출, 분류, 추적이나 원 논문의 재현 결과로 해석할 수 없다. 원래 probability-based bounding-box 연구는 다음 문헌으로 구분한다.

[Probability-Based Bounding Box With Confident Object Localization](https://www.researchwithrutgers.org/en/publications/probability-based-bounding-box-with-confident-object-localization/)

## 사전 고정 프로토콜과 독립 단위

기본 독립 데이터 seed는 101, 202, 303이다. 각 데이터 seed마다 초기화 11, 29를 반복한다. 서로 다른 초기화는 같은 학습, 검증, calibration, test 데이터를 보므로 6개의 독립 데이터셋으로 세지 않는다.

각 데이터 seed의 분할은 다음과 같다.

| 분할 | 객체 수 | 역할 |
| --- | ---: | --- |
| Train | 800 | MLP 학습 |
| Validation | 256 | 정답에 대한 residual MSE로 checkpoint 선택 |
| Fusion fit | 600 | fusion의 오차 2차 모멘트와 conformal scale 추정 |
| Calibration | 599 | 최종 보정 뒤의 conformal quantile 계산 |
| Test | 조건별 800 | 4개 조건의 고정 평가 |

각 분할 seed는 `1000 * data_seed + offset`으로 재현되며, offset은 서로 겹치지 않는다. Gate는 별도의 fresh scene seed, NMS는 또 다른 독립 scene seed를 사용한다. 실험을 실행한 후 test에 맞춰 final policy, gate 목표, physics weight를 다시 선택하지 않는다.

모든 MLP는 입력 19개, hidden layer 32/32, 출력 4개, tanh, 파라미터 1,828개로 같다. 같은 데이터 seed와 초기화 안에서는 minibatch 순서, 800회 학습, learning rate 0.003, validation 규칙도 같다. 모델별 차이는 기준 box와 목적함수로 제한했다. NumPy CPU 구현이며, 실행 시 BLAS/OpenMP thread를 각각 1개로 제한한다.

## 누락됐던 비교군과 physics loss의 해석

| 기준 box | 데이터 목적함수 | 데이터 + camera 일치 목적함수 |
| --- | --- | --- |
| Raw | direct | physics_direct |
| 확장된 ABC | abc | physics_abc |

이 2×2 비교로 ABC 확장의 효과와 camera target shrinkage의 효과를 구분한다. 모든 셀에 같은 geometry 관측 특징을 준다. 별도로 geometry 단독과 geometry를 기준으로 하는 learned residual을 유지한다. 따라서 physics_abc가 단순 raw/inflation을 이겼다는 이유로 geometry보다 좋다고 판단하지 않는다.

정규화 center와 log-size 좌표에서 데이터 목표를 y, 관측 geometry 목표를 g라고 하면 다음 항등식이 성립한다.

\[
\|z-y\|^2+\lambda\|z-g\|^2
=(1+\lambda)\left\|z-\frac{y+\lambda g}{1+\lambda}\right\|^2
+\frac{\lambda}{1+\lambda}\|y-g\|^2.
\]

여기서는 λ=0.5를 사전 고정했다. Physics loss는 2/3 데이터 목표와 1/3 geometry 목표를 섞은 weighted regression과 정확히 같다. 같은 minibatch, 초기화, Adam 경로로 direct와 ABC 각각의 동등한 shrink-control NN도 실제 학습한다. 상수항을 포함한 loss, gradient, parameter, validation box의 차이를 기록한다. 이 항등식은 새로운 PDE PINN 구조라는 주장을 배제하며, 결과에 차이가 있으면 구현 또는 수치 오차를 조사하도록 한다.

## 상관과 편향을 포함한 조건부 fusion

ABC 예측과 geometry를 raw box 기준의 같은 정규화 좌표 z로 변환한다. Fusion-fit 객체에서 e_A=z_A−z_true, e_G=z_G−z_true를 계산하고, 각 좌표의 2차 모멘트 a=E[e_A²], b=E[e_G²], c=E[e_A e_G]를 구한다. 평균을 빼지 않으므로 편향도 포함된다.

\[
\gamma=\operatorname{clip}_{[0,1]}\frac{a-c}{a+b-2c},\qquad
\hat z=(1-\gamma)z_A+\gamma z_G.
\]

분모가 사실상 0이면 두 오류가 같아서 γ=0.5를 사용한다. 비교군은 고정 0.5, 전역 모멘트 γ, class×관측 depth 삼분위의 6개 bin별 γ다. Bin에 20개보다 적은 객체가 있으면 전역 값을 사용한다. Final policy는 결과를 보기 전에 conditional_fusion으로 고정했다. 추론은 class, 관측 depth와 예측 box만 사용한다. Geometry를 신뢰할지 판단하는 데 test 정답, true depth 또는 true dimensions를 주지 않는다.

이 가중치는 해당 좌표의 squared error를 최소화하는 모멘트 해이며, IoU나 scene detection loss의 최적값이라는 보장은 없다. 새 도메인에서 오차 상관과 편향이 달라지면 효용이 떨어질 수 있다. 복잡한 learned gate가 추가 이득을 준다고 가정하지 않고, 해석 가능한 조건부 모멘트 gate를 먼저 검증한다.

## 분리한 shift 조건

| 조건 | Detector/거리/센서 잡음 | Geometry 체계적 오차 |
| --- | --- | --- |
| ID | 원래 nominal 분포 | 없음 |
| detection_range_shift | 더 큰 truncation, 넓은 거리 범위, depth noise 증가 | 추가 calibration bias 없음 |
| geometry_bias | ID와 동일 | geometry center를 geometry 크기의 (+0.15,−0.12)만큼 이동, 크기를 (1.25,0.80)배 |
| joint_shift | detection_range_shift | geometry_bias도 적용 |

Geometry bias는 관측값만으로 계산한다. 원본 관측을 바꾸면 geometry-derived feature도 함께 갱신한다. 정답은 이 과정에 쓰지 않는다. ID와 geometry_bias를 같은 seed로 만들었을 때 raw와 정답은 그대로이고 geometry 입력만 달라지는 것을 테스트한다. 실제 배치에서 관측할 모든 오류 분포를 포괄한다는 뜻은 아니다.

## 보정이 끝난 뒤의 conformal outer box

확장된 box가 어떤 containment를 가졌더라도 learned signed correction으로 줄어들면 그 성질은 사라질 수 있다. 최종 point box 이후에 별도 calibration을 한다. l,t,r,b를 point prediction, L,T,R,B를 정답, s를 미리 고정한 양의 좌표 scale로 두면 다음 점수를 사용한다.

\[
S=\max\left(0,\frac{l-L}{s_l},\frac{t-T}{s_t},
\frac{R-r}{s_r},\frac{B-b}{s_b}\right).
\]

Scale은 fusion-fit 분할의 평균 절대 좌표오차를 raw 크기로 정규화해 구하고 0.02의 양의 하한을 적용한다. 추론 시 raw width/height를 곱한다. Calibration 분할로 scale을 다시 학습하지 않는다. n=599, α=0.1이면 rank ceil((n+1)(1−α))=540의 점수를 q로 쓴다. 최종 outer box는 (l−qs_l,t−qs_t,r+qs_r,b+qs_b)이다. 구현은 subtraction과 division의 score를 위쪽으로 반올림하고 expansion과 최종 좌표를 바깥쪽으로 반올림한다. 따라서 binary64 경계의 tie가 불리하게 inward rounding되는 것을 피한다. 이 처리는 유한 입력과 정상적인 IEEE basic arithmetic을 전제로 한다.

교환가능한 matched 객체에서 calibration과 새로운 test 객체의 rank 대칭성을 통해 box 전체를 포함하는 marginal 확률을 최소 0.9로 얻는다. 각 좌표별 별도 확률을 결합하는 대신 하나의 max score를 사용한다. 이 정리는 missing detection, 잘못된 class/grouping, scene 전체의 동시 coverage, NMS 이후 선택된 객체의 조건부 coverage에 적용한 것이 아니다. Shift 조건의 coverage는 보장 범위 밖의 관측 결과로 보고한다. Point box는 NMS에 사용하고 outer box는 별도로 반환한다.

Bounding-box conformal uncertainty 자체는 기존 연구 영역이다. [Ries 외, 2026](https://proceedings.mlr.press/v329/ries26a.html)은 box와 class uncertainty를 다룬다. 이 구현에서 검증할 요소는 ABC 보정 후의 재보정 순서와 명시된 관측 단위다.

## Fresh-scene gate

각 데이터 seed의 첫 초기화 11만 gate 대상으로 고정한다. 아래 4개 비교를 4개 조건에서 각각 1,024개의 새로운 3객체 scene으로 평가한다.

| Candidate | Incumbent |
| --- | --- |
| physics_abc | abc |
| abc | direct |
| conditional_fusion | geometry |
| conditional_fusion | geometry_residual |

총 비교는 3×4×4=48개이며 family δ=0.05를 48개에 나눈다. Policy 선택이나 gate 목표의 변경에 fresh data를 재사용하지 않는다. 초기화, 조건, 비교를 통틀어 같은 family를 적용하고 승인되지 않은 결과도 모두 보존한다.

Scene loss는 실제 class별 hard NMS, 같은 class Hungarian IoU assignment, IoU≥0.5 TP와 FP/FN의 비율 (FP+FN)/(예측수+정답수)이다. 따라서 scene loss는 [0,1], paired difference D는 [−1,1]이다. Gate의 독립 단위는 객체 3개가 아니라 scene이다. 평균 차이에 다음 고정 n 상한을 더한다.

\[
U=\bar D+\sqrt{\frac{2s_D^2\log(2/\delta_i)}{n}}
+\frac{14\log(2/\delta_i)}{3(n-1)}.
\]

이는 [Maurer와 Pontil의 Theorem 4](https://arxiv.org/html/0907.3740v1)를 (D+1)/2에 적용한 것이다. ID에서는 U<0.01의 비열등성, 각 shift에서는 U<−0.005의 우월성을 사전 목표로 한다. Hoeffding 상한도 진단용으로 기록하지만 두 상한 중 작은 것을 사후 선택하지 않는다. 승인에는 empirical Bernstein 하나만 사용한다. Fixed sample size이며 sequential stopping이나 confidence sequence를 구현했다고 주장하지 않는다. [Learn then Test](https://arxiv.org/abs/2110.01052)와 마찬가지로 학습과 통계적 검정을 분리하는 관점이다.

Gate 미승인은 동등성의 증명도, 열등성의 확정도 아니다. 이 fresh scene 수와 허용 오차로 해당 개선 주장을 인증하지 못했다는 결과다. 작은 평균 차이를 통계적으로 승인하기 위해 임의로 margin을 완화하지 않는다.

## 실제 learned endpoint와 NMS를 연결한 실험

각 데이터 seed에서 sparse와 dense 각각 독립 scene 2개를 사용한다. Scene당 64개 box다. Sparse는 4개 box씩 떨어진 군집을 이루고, dense는 중심 근처에 겹치는 형태다. 관측 box와 labels를 함께 이동하되 이동량은 raw 관측과 미리 생성한 배치 좌표만으로 결정한다. 변경된 center feature를 실제 MLP에 넣어 endpoint를 새로 계산한다.

Base는 ABC inflation이고 endpoint는 실제 conditional_fusion 출력이다. Fixed score, class, tie order 아래 각 box의 correction strength가 [0,1]인 affine family를 정의한다. Query당 3개 box를 바꾸며 K=1,8,64,256의 prefix를 비교한다. 17번째 query마다 다른 실제 learned policy인 physics_abc의 출력을 제안한다. Affine family 밖이면 cache를 사용하지 않고 full NMS로 돌아간다. 모든 query에서 survivor와 그 survivor에 대한 matching risk를 full NMS 참조와 비교한다.

비용에는 실제 endpoint NN 추론, candidate 생성, graph 구축과 초기 NMS, family membership 검사, local 재계산과 fallback을 포함한다. Full 기준법에도 같은 endpoint 추론과 candidate 생성 비용을 넣는다. Matching risk 계산은 두 경로 모두 timing에서 제외한다. 이것은 같은 endpoint를 재사용하는 correction-strength query 작업의 비교이며, detector 전체 inference 시간이나 optimized GPU/C++ NMS보다 빠르다는 주장이 아니다. K별 행은 같은 scene의 query prefix를 재사용하므로 서로 독립된 sample로 세지 않는다.

Graph의 coordinate-hull 상계, score-directed descendant 갱신은 원래 구현을 유지한다. 안전성은 해당 상계의 수학적 성질과 확인된 family membership에 의존한다. 수천 개 query의 일치만으로 새 수학적 증명을 만들었다고 표현하지 않는다. 그래프 기반 NMS와 영향 전파 자체는 [Graph NMS 연구](https://arxiv.org/abs/2409.20520)와 구분해서 읽어야 한다.

## 결과 파일과 재현

`results/v2/vision/summary.json`은 설정, 요약 지표, paired contrasts, fusion 모멘트, calibration, gate의 모든 판정과 NMS 비용을 담는다. `metrics.csv`, `coverage.csv`, `risk_gate.csv`, `nms.csv`는 행 단위 결과다. NN 가중치와 scaler, test predictions, calibration scores, gate scene loss, NMS candidate/changed-index/실제 시간은 NPZ 파일로 저장한다.

실행 명령은 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v2.vision --output results/v2/vision --seeds 101 202 303`이다. `python -m unittest tests_v2.test_vision_v2 -v`는 12개의 목적에 맞는 contract tests를 실행한다. 테스트는 손실 동등성, truth-free 관측 경계, 편향/상관 gate, n+1 conformal rank, joint-side containment, correction 뒤 coverage 상실, 범위 밖 NMS fallback과 tie 보존을 다룬다.

## 해석의 제한

Paired IoU 효과는 데이터 seed별로 초기화 2개를 평균한 뒤 n=3의 차이를 보고한다. 제공하는 t 구간은 작은 표본의 기술적 구간이며 다중비교를 거친 효능 증명이 아니다. Gate는 별도 fresh scene을 통한 한정된 통계적 판단이다. Region Recall_R, Precision_R, F1_R은 각각 intersection/정답면적, intersection/예측면적, 두 값의 조화평균으로 유지한다. AP, HOTA, 전체 detector recall과 혼동하지 않는다.

실제 카메라 intrinsics 오차, 물체별 dimension 변화, 가려짐, class/grouping 실패, 이미지 특징, 반복 frame의 상관, 현실 데이터 학습은 이 합성 실험만으로 해결되지 않는다. 기존에 잘 작동한 ABC 확장을 바꾸지 않고, 불리한 geometry와 dense interaction 조건에서 새 요소가 언제 도움이 되지 않는지까지 기록한다.

## 최종 순차 실행에서 확인한 결과

아래는 최종 순차 실행의 `results/v2/vision/summary.json`에서 확인한 독립 데이터 seed 3개와 각 초기화 2개의 평균 IoU다. 개별 객체, 초기화, 데이터 seed를 섞어서 독립 반복 수를 부풀리지 않았다. 아래 NMS 시간도 같은 최종 실행 값이다.

| Method | ID | 검출·거리 shift | Geometry bias | Joint shift |
| --- | ---: | ---: | ---: | ---: |
| raw | 0.503657 | 0.200831 | 0.506152 | 0.202602 |
| inflation | 0.671777 | 0.307088 | 0.671850 | 0.308445 |
| geometry | 0.790301 | 0.726688 | 0.572122 | 0.554676 |
| direct | 0.818216 | 0.657570 | 0.677196 | 0.591472 |
| physics_direct | 0.819234 | 0.676125 | 0.654296 | 0.596188 |
| abc | 0.818491 | 0.666020 | 0.693849 | 0.608280 |
| physics_abc | 0.820923 | 0.684579 | 0.676695 | 0.612013 |
| geometry_residual | 0.821877 | 0.747339 | 0.650095 | 0.609929 |
| fixed_fusion | 0.821232 | 0.729189 | 0.643827 | 0.606378 |
| global_fusion | 0.827227 | 0.765791 | 0.660077 | 0.650444 |
| conditional_fusion | 0.830330 | 0.770482 | 0.653575 | 0.646934 |

새 비교군에서 가장 중요한 점은 검출·거리 shift의 physics 이득이 direct와 ABC에 거의 같다는 것이다. Direct의 이득은 +0.018555, ABC는 +0.018559다. 두 이득의 차이는 약 0.000004로, 이 조건에서 ABC와 physics 사이의 고유한 상승작용을 관측했다고 주장할 근거가 없다. Weighted target shrinkage control의 가중치 차이는 최대 약 5×10⁻¹⁶, validation box 차이는 약 1.2×10⁻¹³ pixel 이하였으므로 구현에서도 항등식이 확인됐다.

Physics 항의 장점은 입력 geometry가 비교적 유효한 경우에 한정된다. Geometry bias에서는 physics_abc가 abc보다 0.017153 낮고 physics_direct도 direct보다 0.022900 낮다. 잘못된 sensor target에 대한 추가 수축이 실제로 해를 줄 수 있다는 반례다. ABC의 원래 확장·부호 보정 구조는 이 조건에서 유지할 이유가 있다.

Conditional fusion은 ID에서 ABC보다 +0.011840, 검출·거리 shift에서 +0.104462이고, geometry_residual도 각각 +0.008453, +0.023143 앞선다. 반면 geometry bias에서는 ABC보다 −0.040274다. Geometry 자체보다는 나아도 ABC를 대체하는 정책으로 모든 조건에서 우월하지 않다. Global fusion이 geometry bias와 joint shift에서 conditional fusion보다 높았다는 점도 남긴다. Class와 depth를 조건으로 한 모멘트가 새로운 calibration bias를 충분히 식별하지 못한다는 해석이며, test 결과에 맞춰 gate를 더 복잡하게 바꾸지는 않았다.

### 최종 보정 뒤 coverage

다음 표는 outward rounding을 포함한 최종 소스 실행 결과다. 각 조건의 고유 test 객체는 2,400개이며, 같은 객체에 대한 초기화 두 개의 결과를 평균했다. 4,800개의 예측 평가를 4,800개의 독립 객체로 세지 않는다.

| Final conditional_fusion | Point box의 완전 포함률 | Calibration 뒤 outer box 포함률 | 평균 면적비 outer/point |
| --- | ---: | ---: | ---: |
| ID | 0.034167 | 0.897500 | 1.622098 |
| 검출·거리 shift | 0.010000 | 0.360625 | 1.392025 |
| Geometry bias | 0.000000 | 0.272083 | 1.632852 |
| Joint shift | 0.000000 | 0.065625 | 1.401537 |

ID의 0.8975라는 유한 test 비율을 0.9 marginal 정리의 반례로 볼 수는 없다. 정리는 무작위 calibration과 새로운 객체에 대한 확률이며, 모든 유한 sample 비율이 0.9 이상이라는 명제가 아니다. 다만 shift의 큰 undercoverage는 nominal calibration을 그대로 옮길 수 없음을 분명하게 보여 준다. 특히 point IoU가 개선된 검출·거리 shift에서도 containment calibration은 무너진다. Point 정확도 향상과 confidence set의 distribution-shift 견고성은 별도 과제다.

### Fresh gate의 승인과 미승인

48개의 사전 비교 중 13개가 개별 목표를 통과했다. Conditional fusion 대 geometry의 세 shift 비교는 각 데이터 seed에서 모두 통과해 9개이고, conditional fusion 대 geometry_residual의 joint shift가 3개, ABC 대 direct의 검출·거리 shift가 한 데이터 seed에서 1개였다. Physics_ABC 대 ABC의 작은 차이는 어느 조건에서도 gate 승인을 얻지 못했다.

ID의 noninferiority 목표와 세 shift superiority를 동시에 충족하는 12개 정책 비교 묶음은 하나도 승인되지 않았다. IoU의 평균 향상이 관측됐다는 말과 scene loss의 목표를 이 표본 크기로 승인했다는 말을 구분해야 한다. ID에서는 대다수 정책의 thresholded scene loss가 이미 작고 paired difference의 관측 효과도 작아, 1,024 scene과 전체 비교 오차예산의 보수적 상한이 0.01 기준을 넘는다. 이것은 ID에서 실제로 열등하다는 결론이 아니다.

### NMS 연결과 계산 효율

12개 독립 scene의 3,072 query가 full NMS와 survivor 및 matching risk에서 모두 일치했다. 이 중 180개는 실제 다른 learned endpoint 제안으로 affine family를 벗어나 full NMS fallback을 거쳤다. 새 endpoint에서 cache를 무조건 재사용하지 않았다는 점이 중요하다.

최종 순차 실행의 아래 시간은 밀도별 독립 scene 6개의 합이다. 두 경로 모두 실제 NN endpoint 추론과 candidate 생성을 포함하며, incremental 경로에는 graph 구축, 초기 NMS, membership 검사 및 fallback도 포함한다. 배율은 full 시간/incremental 시간으로, 1보다 작으면 incremental 방식이 더 느리다.

| 밀도 | Scene당 query K | Full 합계 초 | Incremental 합계 초 | 합계 비용 기준 배율 | Scene별 배율 median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | 1 | 0.090827 | 0.145711 | 0.623338 | 0.545264 |
| Sparse | 8 | 0.358168 | 0.249599 | 1.434975 | 1.529582 |
| Sparse | 64 | 2.714839 | 0.886619 | 3.062014 | 3.122028 |
| Sparse | 256 | 10.551280 | 3.156448 | 3.342770 | 3.468431 |
| Dense | 1 | 0.044914 | 0.065245 | 0.688397 | 0.608760 |
| Dense | 8 | 0.158499 | 0.274534 | 0.577337 | 0.578583 |
| Dense | 64 | 1.130368 | 1.500112 | 0.753522 | 0.708844 |
| Dense | 256 | 4.502638 | 5.482062 | 0.821340 | 0.876446 |

Sparse scene도 K=1에서는 구축 비용 때문에 손해이고, K=8부터 이 실행에서 이득이었다. K=256에서는 3.342770배로 실제 learned endpoint를 반복 탐색하는 작업의 효용을 확인했다. Dense scene은 모든 K에서 느렸으며, K=256에서도 full보다 약 21.8% 더 많은 시간을 썼다. 영향받는 box가 많으면 local 재계산의 장점이 없어지는 실패 조건이다. K별 행은 같은 query prefix를 재사용하므로 별도의 독립 반복이 아니고, 이 수치는 NumPy 기준 구현 및 해당 실행 환경에 한정한다. 최적화된 detector 전체나 GPU/C++ NMS보다 빠르다는 근거는 아니다.

### 유지할 것과 다음 검증이 필요한 것

2×2 비교군, geometry_residual, 독립 calibration, family 검사와 fallback은 그대로 유지할 근거가 확보됐다. Conditional fusion은 geometry가 유효한 shift에서 유망하지만, geometry가 체계적으로 틀릴 때 기존 ABC보다 불리하므로 전역 교체를 권할 결과는 아니다. 다음 실험이 필요하다면 먼저 관측 가능한 geometry calibration 진단과 재보정된 별도 calibration cohort가 필요하다. 새 nominal test 결과를 보고 선택한 임계값으로 기존 gate의 보장을 소급 적용할 수는 없다.

이번 실험이 실제로 뒷받침한 개선은 누락된 강한 기준법의 복원, 계산 경계와 coverage 적용 단위의 명확화, 그리고 실패 조건까지 포함한 평가다. 새로운 범용 detector, 모든 shift에서 유효한 uncertainty, dense scene에서도 빠른 NMS라는 결론은 포함되지 않는다.
