import tempfile, unittest
from pathlib import Path
import numpy as np
from pht_abc_pinn_v11.common import aggregate, paired_ci, SEED_POOLS
from pht_abc_pinn_v11.pde import _sequential
from pht_abc_pinn_v11.audit import generate_manifest, scan

class V11Contracts(unittest.TestCase):
    def test_seed_pools_are_disjoint(self):
        seen=set()
        for vals in SEED_POOLS.values():
            self.assertFalse(seen.intersection(vals)); seen.update(vals)

    def test_aggregate_and_ci(self):
        rows=[{'g':'a','x':1.0},{'g':'a','x':3.0},{'g':'b','x':2.0}]
        z=aggregate(rows,['g'],['x'])
        self.assertEqual(z[0]['n'],2); self.assertAlmostEqual(z[0]['x'],2.0)
        lo,hi=paired_ci([1,2,3,4]); self.assertLess(lo,2.5); self.assertGreater(hi,2.5)

    def test_sequential_pde_path(self):
        p=_sequential(5,123)
        self.assertEqual(p.shape,(5,6)); self.assertTrue(np.all(np.isfinite(p)))
        self.assertTrue(np.all((p[:,:3]>0)))

    def test_manifest_excludes_generated_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'a.py').write_text('x=1\n'); (root/'results').mkdir(); (root/'results'/'x.json').write_text('{}')
            items=generate_manifest(root); self.assertEqual([p for _,p in items],['a.py'])
            sec,paths=scan(root); self.assertEqual(sec,[]); self.assertEqual(paths,[])

if __name__=='__main__': unittest.main()
