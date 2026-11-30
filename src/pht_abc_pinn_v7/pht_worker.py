from __future__ import annotations
import argparse,json
from pathlib import Path
from pht_abc_pinn_v7.pht import _clock_experiment,_representation_experiment

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    clock=_clock_experiment(a.out/'clock',[a.seed]);rep=_representation_experiment(a.out/'representation',[a.seed])
    (a.out/'seed_summary.json').write_text(json.dumps({'clock':clock,'representation':rep},indent=2,allow_nan=False))
