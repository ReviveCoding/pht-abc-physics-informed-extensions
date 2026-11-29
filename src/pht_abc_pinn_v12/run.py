from __future__ import annotations
import argparse,json,platform,sys
from pathlib import Path
from time import perf_counter
from . import pht,vision,pde,uq
from .common import dump_json

def main(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results/v12_final');ap.add_argument('--experiments',default='pht,vision,pde,uq');a=ap.parse_args(argv);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);sel={x.strip() for x in a.experiments.split(',') if x.strip()};res={};times={};t0=perf_counter()
    for name,fn in [('pht',pht.run_experiment),('vision',vision.run_experiment),('pde',pde.run_experiment),('uq',uq.run_experiment)]:
        if name in sel:
            t=perf_counter();res[name]=fn(out/name);times[name]=perf_counter()-t
    meta={'release':'0.12.0','experiments':sorted(sel),'times':times,'total_seconds':perf_counter()-t0,'python':sys.version.split()[0],'platform':platform.platform()};dump_json(out/'v12_results.json',{'metadata':meta,'results':res});return 0
if __name__=='__main__':raise SystemExit(main())
