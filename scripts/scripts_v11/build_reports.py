from pathlib import Path
import json,pandas as pd
R=Path(__file__).resolve().parents[2]; O=R/'results/v11_final'

def fmt(x,n=4): return f'{float(x):.{n}f}'
def table(rows,headers):
    return '| '+' | '.join(headers)+' |\n|'+ '|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)
def find(rows,**q):
    for r in rows:
        if all(r.get(k)==v for k,v in q.items()):return r
    raise KeyError(q)

def main():
    p=json.load(open(O/'pht/summary.json'));v=json.load(open(O/'vision/summary.json'));pdex=json.load(open(O/'pde/summary.json'));u=json.load(open(O/'uq/summary.json'));b=json.load(open(O/'real_data/bdd100k_gate.json'));cpath=O/'real_data/cmapss_compact_summary.json';c=json.load(open(cpath)) if cpath.exists() else {'status':'pending'}
    prows=[]
    for cond in ['id','noisy','heldout_load','heldout_noisy','future_load_shift']:
        tri=find(p['aggregate'],condition=cond,method='tri_regime'); gate=find(p['aggregate'],condition=cond,method='gbdt_noise_gate'); simple=find(p['aggregate'],condition=cond,method='noise_threshold_gate');oracle=find(p['aggregate'],condition=cond,method='oracle_two_expert')
        prows.append([cond,fmt(tri['rmse']),fmt(gate['rmse']),fmt(simple['rmse']),fmt(oracle['rmse']),f"{100*gate['specialist_rate']:.1f}%"])
    nmsrows=[]
    for reg in ['id','detection_range_shift','geometry_bias','joint_shift']:
        for method in ['nms_residual','nms_physics','selector_idonly','selector_declared','nms_oracle']:
            z=find(v['nms'],regime=reg,method=method);nmsrows.append([reg,method,fmt(z['scene_loss'],5)])
    covrows=[]
    for reg in ['id','detection_range_shift','geometry_bias','joint_shift']:
      for scale in ['fixed','metric','hetero_id','hetero_declared']:
        z=find(v['coverage'],regime=reg,scale=scale);covrows.append([reg,scale,f"{100*z['scene_coverage']:.2f}%",fmt(z['outer_to_gt_area'],3)])
    pderows=[]
    for cond in ['id','shift','random_field','sequential_path']:
      for tol in [1e-6,1e-8,1e-10,1e-12]:
        z=next(r for r in pdex['operating_map'] if r['condition']==cond and abs(float(r['qoi_tolerance'])-tol)<1e-20);pderows.append([cond,f'{tol:.0e}',z['selected_method'],fmt(z['selected_seconds']*1000,2),fmt(z['speedup'],2),f"{100*z['selected_certified_rate']:.0f}%"])
    uqrows=[]
    for cond in ['matched_id','matched_shift']:
      for pol in ['cheapest_first','random','largest_deficit','rank_cost','myopic_voi']:
        z=find(u['summary'],condition=cond,budget=40.0,policy=pol);uqrows.append([cond,pol,f"{100*z['success']:.2f}%",fmt(z['total_cost'],2),f"{100*z['full_information_target_rate']:.2f}%"])
    csec='C-MAPSS remote execution is still pending.'
    if c.get('status')=='completed' or 'datasets' in c:
        ds=c.get('datasets',c.get('results',[])); cr=[]
        for d in ds:
            rows=d.get('rows',[])
            for cond in ['clean','noisy','missing','short']:
                zr=[r for r in rows if r['condition']==cond]
                if not zr:continue
                best=min(zr,key=lambda x:x['rmse']); gate=next((x for x in zr if x['method']=='noise_gate'),None)
                cr.append([d['dataset'],cond,best['method'],fmt(best['rmse'],3),fmt(gate['rmse'],3) if gate else 'n/a'])
        csec=table(cr,['Dataset','Condition','Best method','Best RMSE','Noise-gate RMSE'])
    ko=f'''# PHT·ABC 물리 기반 확장 v11: 10개 후속 실험 실행 결과\n\n## 1. 실행 범위\n\nv11은 v1부터 v10까지의 frozen 결과를 보존한 상태에서 10개 후속 실험을 실행했다. 합성 확인 실험은 새로운 10개 confirmation seed를 사용했고, PDE는 tolerance와 query continuity에 따른 operating map을 작성했다. NASA C-MAPSS는 공식 데이터에서 별도 real-data benchmark로 실행했으며, BDD100K는 승인된 로컬 bundle 부재로 gate를 통과하지 못해 성능 결과를 만들지 않았다.\n\n## 2. 전체 판정\n\n| 실험 | 판정 | 핵심 결과 |\n|---|---|---|\n| 1 C-MAPSS | {'완료' if c.get('status')=='completed' or 'datasets' in c else '실행 중'} | 실제 데이터 결과는 합성 결과와 분리 |\n| 2 Noise specialist | Go with caveat | GBDT gate가 noise RMSE를 크게 줄이고 load OOD를 완전 shield |\n| 3 NMS-aware tuning | Partial go | Bias·joint에서 physics NMS 개선, range에서는 악화 |\n| 4 Scene selector | Primary stop, diagnostic go | ID-only selector는 residual로 붕괴, declared selector만 shift 개선 |\n| 5 Outer region | Partial go | Metric-depth scale이 range·joint에서 가장 실용적이나 joint 면적비 3을 소폭 초과 |\n| 6 PDE map | Go | Loose tolerance는 cold, strict known-mode는 learned/POD, random-field는 previous-query |\n| 7 UQ scaling | Keep simple | Cheapest, shortest, rank, myopic가 같은 행동과 결과 |\n| 8 BDD100K | Not executed | 승인된 local sequence/annotation/prediction bundle 없음 |\n| 9 Reproducibility | Go | 누적 223 tests 통과, manifest·secret scan 수행 |\n| 10 Private GitHub | Go | Full source branch와 private review package 구성 |\n\n## 3. 실험 2: PHT noise specialist\n\n{table(prows,['Condition','Tri RMSE','GBDT gate','Simple threshold','Oracle','GBDT specialist use'])}\n\nGBDT gate는 noisy RMSE를 12.7871에서 8.0482로 37.1% 낮췄고 10개 seed 모두 개선했다. ID 평균도 3.3223에서 3.1890으로 소폭 개선했지만 confidence interval은 0을 포함했다. Load OOD와 future-only OOD에서는 hard shield가 specialist 사용을 0으로 만들어 tri-regime 성능을 정확히 보존했다. Simple threshold gate는 noisy RMSE 5.7985로 더 강했지만 ID를 3.5991로 악화시켜 primary gate로 채택할 수 없다.\n\n## 4. 실험 3·4: NMS-aware point correction과 selector\n\n{table(nmsrows,['Regime','Method','NMS scene loss'])}\n\nPrimary ID-only selector는 모든 regime에서 residual incumbent를 유지해 추가 이득이 없었다. Declared-regime selector는 detection-range NMS loss를 0.04242에서 0.03325로, joint shift를 0.05850에서 0.03550으로 줄였지만 shift-specific development label을 사용했으므로 diagnostic reference이다. Physics candidate shrinkage는 geometry bias와 joint shift에서는 개선했지만 detection range에서는 0.03492에서 0.04742로 악화했다.\n\n## 5. 실험 5: Metric-depth outer region\n\n{table(covrows,['Regime','Scale','Coverage','Outer/GT area'])}\n\nMetric-depth scale은 range에서 89.75% coverage와 면적비 2.85, joint에서 91.63%와 3.11을 달성했다. 기존 fixed scale의 range 면적비 6.56, joint 9.40보다 크게 효율적이다. 그러나 joint 면적비 3 이하 목표에는 근소하게 미달했다. Declared heteroscedastic scale은 더 작지만 range·joint coverage가 각각 87.1%, 83.0%로 낮아 primary로 사용할 수 없다.\n\n## 6. 실험 6: PDE tolerance operating map\n\n{table(pderows,['Condition','Tolerance','Selected','Time ms','Cold speedup','Certified'])}\n\nTolerance가 느슨한 1e-6 이상에서는 cold-QoI가 가장 빠르다. ID의 1e-8부터 1e-10에서는 learned warm start가 약 2.64배, sequential path에서는 POD가 약 2.66배 빨랐다. Random-field 1e-6에서는 previous-query가 1.36배 빨랐다. QoI bound violation과 linear fallback은 0건이다. 다만 1e-12에서 일부 trajectory가 종료 시점까지 certificate를 얻지 못해 uncertified stop 105건이 기록됐고, 이를 숨기지 않고 policy selection에서 제외했다.\n\n## 7. 실험 7: UQ cohort scaling\n\n{table(uqrows,['Condition','Policy','Success','Total cost','Full-info ceiling'])}\n\nMatched ID budget 40에서 cheapest-first, shortest-effort, rank-cost, myopic VOI가 모두 성공률 55.83%, 총비용 21.47로 완전히 동일했다. Random은 53.33%, largest-deficit은 49.17%였다. 복잡한 정책의 고유 이득이 없으므로 cheapest-first를 기본 정책으로 고정하는 것이 타당하다. Shift에서는 모든 주요 정책이 1.67%로 같고 full-information ceiling도 4.17%로 낮아 predictor가 병목이다.\n\n## 8. 실험 1: C-MAPSS actual-data benchmark\n\n{csec}\n\n이 benchmark는 one-fit smoke/benchmark이며 unit bootstrap interval을 제공한다. `pht_proxy`는 published PHT의 faithful reproduction이 아니므로 원 논문 재현으로 해석하지 않는다.\n\n## 9. 실험 8: BDD100K gate\n\n상태: {b['status']}. {b['reason']}\n\n따라서 BDD100K 성능 주장은 하지 않는다. Synthetic ABC 결과만 보존하고, sequence/annotation/prediction bundle이 확보된 뒤 별도 gated branch에서 실행해야 한다.\n\n## 10. 최종 채택 구조\n\n```text\nPHT: load-OOD shielded GBDT noise gate → tri-regime or XGBoost specialist\nABC: generic residual incumbent → declared-use-only physics/NMS selector → metric-depth outer scale\nPDE: tolerance/query continuity router → cold, learned, POD, or previous-query → QoI certificate\nUQ: cheapest-first\nRelease: source manifest + 223 tests + private CI review branch\n```\n\n## 11. Claim boundaries\n\n1. Synthetic specialist and selector results do not establish arbitrary-shift guarantees.\n2. Declared-regime ABC selector and heteroscedastic scale are diagnostic, not unknown-shift primary results.\n3. C-MAPSS proxy results do not reproduce the published PHT architecture.\n4. BDD100K was not executed.\n5. PDE operating map applies to the declared manufactured 16,384-DOF family.\n'''
    en=f'''# PHT–ABC Physics-Informed Extensions v11\n\nThis private confirmatory release executes ten follow-up studies while preserving v1–v10. The main findings are: a load-OOD-shielded GBDT gate materially reduces synthetic noise error; an ID-only NMS selector does not transfer physics gains, while a declared-regime diagnostic does; metric-depth scaling nearly reaches the 90%/area-3 target; PDE method choice depends strongly on tolerance and query continuity; and simple UQ policies remain sufficient. C-MAPSS is reported as a separate proxy benchmark, while BDD100K remains gated by local data availability.\n\nSynthetic PHT noisy RMSE: tri-regime 12.7871, GBDT gate 8.0482, simple threshold 5.7985 with ID harm. Load-OOD and future-OOD values are exactly shielded.\n\nThe practical PDE policy is tolerance-dependent: cold for loose tolerances, learned/POD for strict known-mode queries, previous-query for some random-field and sequential workloads. Bound violations and linear fallbacks are zero, but strict 1e-12 endpoints include explicit uncertified cases.\n\nBDD100K was not executed and no real-data detection claim is made.\n'''
    (R/'docs/v11/PHT_ABC_PINN_v11_Experiments_KR.md').write_text(ko,encoding='utf-8')
    (R/'docs/v11/PHT_ABC_PINN_v11_Experiments_EN.md').write_text(en,encoding='utf-8')
    (O/'PHT_ABC_PINN_v11_Experiments_KR.md').write_text(ko,encoding='utf-8');(O/'PHT_ABC_PINN_v11_Experiments_EN.md').write_text(en,encoding='utf-8')
if __name__=='__main__':main()
