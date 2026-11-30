import json, unittest
from pathlib import Path
import numpy as np
from pht_abc_pinn_v10.common import SEED_POOLS
from pht_abc_pinn_v10.vision import _expand
from pht_abc_pinn.vision import boxes_from_parameters,box_parameters

class V10Contracts(unittest.TestCase):
    def test_seed_pools_disjoint(self):
        vals=[]
        for v in SEED_POOLS.values():vals.extend(v)
        self.assertEqual(len(vals),len(set(vals)))
    def test_expand_valid(self):
        b=boxes_from_parameters(np.array([[.5,.5,.2,.3]]));z=_expand(b,.1);p=box_parameters(z)
        self.assertTrue(np.all(p[:,2:] > 0));self.assertGreater(p[0,2],.2)
    def test_frozen_registry(self):
        p=Path(__file__).resolve().parents[2]/'benchmarks/v10/registry/frozen_v9_metrics.json'
        d=json.loads(p.read_text());self.assertAlmostEqual(d['tri_regime_macro_rmse'],2.0310)
    def test_primary_registry(self):
        p=Path(__file__).resolve().parents[2]/'benchmarks/v10/registry/baseline_registry.yaml'
        t=p.read_text();self.assertIn('vanilla_lstm',t);self.assertIn('weighted_box_fusion',t);self.assertIn('cold_qoi',t)
if __name__=='__main__':unittest.main()
