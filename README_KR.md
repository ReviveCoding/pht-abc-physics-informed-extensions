# PHT-ABC Physics-Informed Extensions

잔여수명 예측, 객체 위치 보정, 불확실성 보정, 인증 가능한 PDE 계산, 가치 기반 관측 의사결정을 연구하는 비공개 저장소입니다.

현재 체크포인트는 **v0.12.0-private**입니다.

## 연구 구성

- **PHT 예후 예측**: 물리적 건강시간 표현, 운전조건 기반 clock, OOD hard shield, specialist routing, 선택적 RUL 예측
- **ABC 위치 보정**: 신뢰도 기반 box correction, geometry 및 range 진단, NMS-aware 후보 선택, outer-region calibration
- **인증 가능한 수치 계산**: QoI certificate를 사용하는 sparse PDE solve, pre-solve routing, 안전한 fallback
- **가치 기반 관측**: 서로 다른 비용과 정보량을 가진 측정 action, uncertainty-aware selection, deadline-aware execution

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
python scripts/run_tests.py
```

정리된 v1-v12 스냅샷은 **229개 테스트를 통과**합니다.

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
