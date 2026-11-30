# PHT refinement 지연 뒤의 maintenance 결정 검증

## 목적과 실행 경계

`pht_abc_pinn_v2/delay.py`는 PHT의 실제 저장된 refinement runtime을 사용해 완료 시점의 maintenance 결정을 검증한다. 입력은 같은 결과 디렉터리의 `pht/refinement_traces.json`, 여섯 개의 `refinement_case_<seed>_<law>.npz`, init 11의 학습된 clock checkpoint다. PHT 입력과 학습 결과를 다시 생성하거나 변경하지 않는다.

실험은 측정 CPU 시간을 선언된 단조 damage dynamics에 넣는 replay다. 실제 기계를 운전하거나 유지보수를 실행하지 않는다. 원래 forecast origin으로부터 horizon `H=20`을 고정한다. incumbent는 H까지 계속 운전하며, maintenance는 완료 시점에 살아 있는 자산에만 시행한다고 정의한다. Failure cost는 1, maintenance cost는 각 refinement trace의 decision threshold다.

비교 단위는 동일한 posterior case와 threshold에서의 stale 결정과 completion 검증 결정이다. 두 정책은 동일한 실제 완료시각과 이미 실행한 prefix를 공유한다. 이 비교로 selector 자체의 CPU 속도 우위를 주장하지 않는다.

## 같은 prefix를 계상하는 비용식

고정된 학습 clock과 generator uniform prior 아래의 수치 posterior에서 `F(t)`를 origin 후 t까지의 failure probability라고 둔다. 완료시간 d가 H보다 작고 자산이 살아 있다면 잔여 구간의 조건부 위험은

\[
p_{\mathrm{remaining}}(d)=\frac{F(H)-F(d)}{1-F(d)}.
\]

계산 중 이미 발생한 failure의 비용 `F(d)`를 두 정책에 공통으로 부여한다. 계속 운전하면 전체 비용은 `F(H)`이다. 유지보수로 전환하면 비용은

\[
C_{\mathrm{maintain}}(d)=F(d)+(1-F(d))c
\]

이고, incumbent 대비 이득은

\[
G(d)=\{F(H)-F(d)\}-(1-F(d))c.
\]

따라서 origin에서 `F(H)>c`였다는 사실만으로 완료 시점에도 유지보수가 유리하다고 할 수 없다. prefix 중 실패한 자산에는 뒤늦은 maintenance가 이득을 만들지 못한다. 실제 완료시각이 H 이후이면 양 정책 모두 새 action을 실행하지 않는다. 평가에서도 prefix를 H까지로 잘라 원래 목적 horizon 이후의 failure를 추가하지 않는다.

## 완료 검사의 알고리즘

각 case/method/threshold에 대해 최초로 interval이 결정을 확정한 row를 선택한다. 끝까지 unresolved이면 마지막 row까지의 실제 비용을 기록하고 전환하지 않는다. interval 상한이 c 미만이어서 operate가 선택되면 incumbent를 계속하므로 정책 전환이 없다.

초기 interval 하한 L이 c보다 큰 replace 후보에 대해 verification budget `.02`초와 commit budget `.0001`초를 사전 할당한다. 물리 시간 단위당 초를 s라 두면 완료 상한은

\[
d_{\mathrm{bound}}
=\frac{t_{\mathrm{refine}}+.02+.0001}{s}.
\]

`d_bound >= H`이면 completion policy는 거부한다. 그렇지 않으면 `F(d_bound)`를 실제로 계산하고

\[
L_{\mathrm{remaining}}
=\max\left(0,\frac{L-F(d_{\mathrm{bound}})}{1-F(d_{\mathrm{bound}})}\right)>c
\]

일 때만 전환을 준비한다. 모든 CDF 호출은 수치 posterior 계산을 새로 수행한다. evaluator가 미리 계산한 `F(H)`나 실제 완료시점의 remaining risk를 정책이 읽지 않는다.

verification 및 commit 기록 작업의 실제 CPU 시간을 측정한다. 어느 단계든 할당 예산을 넘으면 양 비교 정책을 공통 abort하고 sunk 시간을 기록한다. commit은 실제 maintenance actuator가 아니라 결정 기록을 생성하는 CPU 작업이다. 현장 actuation latency가 추가되면 이 실험의 budget과 모델을 다시 정의해야 한다.

정상 종료하면 실제 `d <= d_bound`이고 F는 단조다. 정확한 initial lower bound 및 정확한 CDF를 가정하면 `F(H) >= L`, `F(d) <= F(d_bound)`로부터 실제 conditional remaining risk가 위의 transformed lower보다 크거나 같다. 따라서 승인된 전환은 같은 prefix를 가진 incumbent보다 기대 operational cost를 증가시키지 않는다.

현재 구현의 PHT interval과 CDF는 수치 계산이며 outward-rounded 물리적 진실 보장이 아니다. 이 논리를 기계 장비의 formal safety guarantee로 옮기지 않는다.

## 지연 스트레스와 비용의 분리

물리 시간 단위당 초는 `[1, .01, .001]`로 사전에 고정한다. refinement의 저장된 실제 `cumulative_seconds`를 이 scale로 변환한다. 임의의 gain decay나 사후 조정된 위험 감소율을 붙이지 않는다. 빠른 scale에서는 동일 CPU 시간이 더 큰 물리 노화를 의미한다.

이 실험은 operational cost만 비교한다. CPU 자원의 금전 비용, 다른 작업의 기회 비용, scheduler의 전체 경제성은 별도 `clock.py` 실험에서 다룬다. 안전한 continuation 승인과 양의 net computation value는 다른 주장이다.

`evaluator_seconds_excluded_from_policy_delay`는 정책 결정이 완료된 뒤 실제 prefix probability와 operational cost를 계산한 시간이다. 이 값은 알고리즘이 이용한 정보나 decision latency에 섞지 않는다.

모델 checkpoint 복원은 replay 준비 단계다. 실제 verification 시간은 메모리에 적재된 모델과 수치적분 코드를 사용하는 호출 시간으로 해석한다. 프로세스의 cold start, 모델 파일 전송, 장비 통신 비용까지 포함한 현장 latency 측정은 아니다.

이 문서에서 CPU 작업시간이라 부른 값은 `perf_counter`로 측정한 호스트 경과시간이다. 순수 프로세스 CPU 사용시간을 뜻하지 않는다. Replay의 물리 지연에는 이 실제 경과시간을 사용한다.

## 결과 수와 해석

기본 실행은 여섯 posterior case, 세 refinement 방법, 세 threshold, 세 physical scale로 162개 반복 비교 행을 만든다. 고유 데이터 replication은 세 개이고 고유 선택 case는 여섯 개다. 162행을 독립 표본 162개처럼 사용한 유의성 주장은 하지 않는다.

각 scale/method에 unresolved, 완료 상한 deadline, 실제 deadline, verification overrun, commit overrun, stale harmful switch, completion harmful switch를 따로 집계한다. `delay_trials.csv`와 JSON에는 같은 prefix failure, 살아 있는 확률 질량, 조건부 remaining failure, 두 정책의 비용과 이득이 모두 있다. 보수적인 `.02`초 검증 budget 때문에 유익한 switch를 놓칠 수도 있다.

순수 계약 테스트에서는 uniform RUL CDF를 사용해 origin에서는 유리하지만 계산 후에는 해로운 stale maintenance의 반례를 확인한다. 별도 테스트는 scalar CDF 검사, common prefix identity, normal approval, verification overrun, commit overrun, deadline, operate continuation, 최초 resolve 선택과 unresolved의 마지막 비용을 확인한다. 실제 여섯 PHT case에서 harmful switch가 관측되지 않더라도 이 반례의 가능성과 실제 관측된 빈도를 구분한다.

## 해석 제한

같은 고정 learned clock과 generator-uniform oracle prior를 사용한다. clock 학습 불확실성, prior 오지정, 누락된 물리 법칙 및 새로운 센서 관측으로 인한 posterior 갱신은 포함하지 않는다. 계산 중 추가한 정보는 완료시점 생존 조건이다. 수치 posterior에서 얻은 무해성 결과와 현실의 조건부 안전성을 동일시하지 않는다. 공식 결과는 최종 공통 실행의 `results/v2/delay/summary.json`을 사용한다.

## 최종 실행 결과

수치적분이 수정된 최종 PHT trace를 사용해 여섯 case의 162개 반복 비교를 완료했다. 모듈 내부 실행시간은 `.578`초였다. 아래 값은 `summary.json`과 `delay_trials.csv`의 최종 결과이며 이전 개발 smoke를 포함하지 않는다.

각 scale에는 여섯 case, 세 refinement 방법, 세 maintenance cost가 포함된 54개 행이 있다. 표의 unresolved는 초기 interval의 상태이고 deadline은 실제 시간의 상태이므로 두 항은 중복될 수 있다. 이 수를 서로 더해 새로운 표본 수로 만들면 안 된다.

| 물리 시간 단위당 초 | 반복 행 | 초기 unresolved | 완료상한 / 실제 deadline | 검증 / commit overrun | Stale / completion 전환 | Stale / completion harmful | 두 정책의 동일한 평균 gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 54 | 50 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 | 0.00600765 |
| .01 | 54 | 50 | 54 / 54 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| .001 | 54 | 50 | 54 / 54 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |

Scale 1에서 방법별 결과는 다음과 같다. 여기의 평균 gain 역시 서로 다른 threshold를 포함한 선언된 scenario 평균이며 모집단 성능 추정이나 독립 반복의 confidence interval로 해석하지 않는다.

| Refinement 방법 | 반복 행 | 초기 unresolved | Operate 결정 | Replace 전환, 양 정책 동일 | 평균 gain, 양 정책 동일 | 평균 측정 완료시간, 초 |
|---|---:|---:|---:|---:|---:|---:|
| Axis box | 18 | 18 | 0 | 0 | 0 | 0.70309 |
| Joint | 18 | 17 | 1 | 0 | 0 | 0.60345 |
| Event-aligned box | 18 | 15 | 2 | 1 | 0.01802294 | 0.57420 |

유일한 실제 replace 전환은 `seed202_nonlinear_clock_unit35`, event-aligned box, cost `.2`였다. 95개 cell에서 최초로 하한 `0.20060497`이 cost를 넘었고 refinement 시간은 `.748463`초였다. 검증은 `.000847`초, commit 기록은 약 `.00000104`초가 걸려 실제 완료시각은 `.749311` PHT 시간이었다. Completion 상한 `.768563`까지의 posterior failure probability가 0이었으므로 transformed lower는 그대로 `0.20060497`이었다. 두 정책 모두 전환했으며 horizon 위험 `.52441299`에서 maintenance 비용 `.2`를 뺀 operational gain은 `.32441299`였다.

Initial interval의 reference 포함 위반, 저장된 reference와 재계산 CDF의 불일치, CDF 단조성 위반, 공통 prefix 비용 identity 위반은 0이었다. Deadline 또는 overrun 이후 completion 전환도 없었다. Verification/commit overrun을 거부하는 분기는 계약 테스트에서 확인했으며, 실제 162행에서는 overrun 자체가 발생하지 않았다.

### 이 결과가 지지하는 범위

실제 최종 trace에서 stale와 completion 정책의 harmful switch는 모두 0이었고 operational gain도 동일했다. 따라서 이 162행으로 completion verifier가 harmful switch를 줄였거나 비용을 개선했다고 주장할 수 없다. Scale 1에서는 대부분 unresolved였고 유일한 replace 후보의 prefix failure probability가 0이었다. 빠른 두 scale에서는 모든 행이 이미 H를 넘어서 공통 deadline 규칙만으로 전환이 중단됐다. 이번 workload는 두 정책의 차이가 실제로 드러나는 잔여위험 경계를 충분히 포함하지 않았다.

Uniform RUL 계약 반례는 다른 의미를 가진다. 그 반례에서는 `F(H)=.7`, maintenance cost `.4`라서 초기에는 replace가 유리하지만, 긴 공통 prefix 후에는 조건부 remaining risk가 `.4`보다 작아져 stale 전환이 해롭다. Completion 검사는 이를 거부한다. 이는 잘못된 stale 결정이 가능하다는 논리적 반례와 구현 분기 검증이다. 실제 PHT trace에서 그 개선 효과를 관측한 것으로 집계하지 않는다.

그럼에도 static posterior 계산의 해상도와 실제 완료시점 사이의 관계를 측정된 trace로 연결하고, 공통 prefix를 보존한 비용 비교, deadline, unresolved, overrun을 구분하는 경로는 완성됐다. 후속 성능 실험은 이 연결을 그대로 유지하면서 잔여위험의 결정 경계를 포함하는 별도 workload를 사전에 정의해야 한다. 이번 결과를 본 뒤 scale이나 threshold를 바꿔 성공 사례를 만들어 최종 표에 섞지 않았다.
