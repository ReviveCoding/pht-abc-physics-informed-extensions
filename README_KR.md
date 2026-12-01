# PHT-ABC Physics-Informed Extensions

잔여수명 예측, 객체 위치 보정, 불확실성 보정, 인증 가능한 PDE 계산, 가치 기반 관측 의사결정을 연구하는 비공개 저장소입니다.

현재 체크포인트는 **v0.13.0-private**입니다.

## 연구 구성

- **PHT 예후 예측**: 물리적 건강시간 표현, 운전조건 기반 clock, OOD hard shield, specialist routing, 선택적 RUL 예측
- **ABC 위치 보정**: 신뢰도 기반 box correction, geometry 및 range 진단, NMS-aware 후보 선택, outer-region calibration
- **인증 가능한 수치 계산**: QoI certificate를 사용하는 sparse PDE solve, pre-solve routing, 안전한 fallback
- **가치 기반 관측**: 서로 다른 비용과 정보량을 가진 측정 action, uncertainty-aware selection, deadline-aware execution

## v0.13.0 결과

| 실험 | 결과 |
|---|---|
| 합성 PHT, 평가 시드 30개 | 전환 규칙을 추가하자 38,400건 중 해로운 전환이 1,696건에서 1,344건으로 줄었고, macro RMSE는 3.414에서 3.426으로 변했습니다. |
| C-MAPSS, 4개 하위 데이터셋 × 학습 시드 30개 | 평균 RMSE는 수정 전 gate 25.212, 축 수정 후 24.444, HGB 23.179, 검증 엔진에서 전환을 제한한 gate 23.153이었습니다. 마지막 두 방법의 차이에 대한 신뢰구간은 0을 포함합니다. |
| 합성 ABC joint shift | 개별 shift로 학습한 정책이 복합 shift의 NMS 손실을 0.04339에서 0.02631로 낮췄습니다. 별도로 joint-shift 데이터를 사용해 보정한 영역은 새 장면 2,400개에서 coverage 91.25%, 평균 면적비 2.417을 기록했습니다. |
| BDD100K 기존 검증 영상 2,498장 | 7개 클래스 AP는 기본 검출기 0.152641, 전체 ABC 0.149248, 개발 영상에서 클래스별 보정량을 선택한 방법 0.153368이었습니다. 매칭 객체의 영역은 90.98%를 포함했으며 평균 면적비는 3.282였습니다. |
| PDE 4,096 자유도 | 인증을 포함한 전체 요청의 평균 처리시간은 cold 8.688 ms, 고정 warm start 6.924 ms, 학습 라우터 14.424 ms였습니다. 두 실행 모두 4,800건 전체가 허용오차를 충족했습니다. |

[실험별 코드와 근거](docs/v13/EVIDENCE.md) · [성과와 적용 범위](docs/v13/CLAIM_MATRIX.md) · [실데이터 검산](docs/v13/REAL_DATA_AUDIT.json) · [재현 절차](docs/v13/REPRODUCE.md)

## v0.12.0 핵심 결과

- 다축 PHT quality gate가 선언된 합성 조건의 동일 가중 macro RMSE를 **7.6204에서 3.3337로 감소**시켰으며, load-OOD branch는 hard shield로 보존했습니다.
- 보수적인 ABC cross-family selector가 detection-range NMS loss를 **0.03317에서 0.02717로 감소**시켰습니다. Geometry-bias와 joint-shift 일반화는 아직 해결되지 않았습니다.
- Observable-group metric-depth calibration은 joint shift에서 **88.5% coverage, area ratio 3.09**를 기록했습니다.
- PDE pre-solve router는 선언된 4,096-DOF manufactured family에서 certified mean time을 **8.412 ms에서 6.412 ms로 감소**시켰고 bound violation은 0건이었습니다.
- 서로 다른 정보 품질과 비용을 가진 observation action을 추가하자 shift budget 10에서 성공률이 **58.1%에서 92.2%로 증가**하고 평균 비용은 감소했습니다.

모든 결과는 명시된 실험 범위에 한정됩니다. 자세한 범위는 [Claim Boundaries](docs/CLAIM_BOUNDARIES.md)를 참고하십시오.

## 설치

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

## 검증

```bash
python scripts/repository_audit.py
python scripts/verify_v13.py
python scripts/run_tests.py
```

v13은 누적 테스트 241개와 결과표 재집계 검증을 수행합니다.

## v0.12 합성 benchmark 재현

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pht_abc_pinn_v12.run --out results/v12_reproduced
```

## 데이터 범위

외부 데이터는 저장소에 포함하지 않습니다.

- C-MAPSS 실험에는 승인된 NASA 데이터 사본이 필요합니다.
- BDD100K 실험에는 승인된 이미지, annotation, detector prediction이 필요합니다.
- v0.12.0-private은 real-data superiority를 주장하지 않습니다.

## 라이선스

Copyright 2026 Jinwoo Bae. All rights reserved. 오픈소스 라이선스는 부여하지 않습니다.
