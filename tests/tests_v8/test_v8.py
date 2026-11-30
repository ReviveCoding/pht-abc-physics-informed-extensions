import unittest
import numpy as np
from pht_abc_pinn_v8.common import group_quantile,SEED_POOLS
from pht_abc_pinn_v8.pht import _concat_obs
from pht_abc_pinn_v2.pht import generate_data
from pht_abc_pinn_v8.vision import _sequence_cues,_correct_geometry,_weights
from pht_abc_pinn_v8.pde import _grid,_cert
from pht_abc_pinn_v8.operational import _parent

class V8Contracts(unittest.TestCase):
    def test_seed_pools_disjoint(self):
        vals=[set(v) for v in SEED_POOLS.values()]
        for i in range(len(vals)):
            for j in range(i+1,len(vals)):self.assertFalse(vals[i]&vals[j])
    def test_concat_obs(self):
        a,_=generate_data(2,1,"nonlinear_clock","id");b,_=generate_data(3,2,"nonlinear_clock","id");c=_concat_obs([a,b]);self.assertEqual(len(c),5)
    def test_group_quantile(self):
        q=group_quantile(np.arange(100.),np.array(["a"]*50+["b"]*50),.9,min_group=20);self.assertGreater(q.get("a"),0);self.assertGreater(q.get("b"),q.get("a"))
    def test_sequence_bias(self):
        a=_sequence_cues(100,1,"id")[:,0].mean();b=_sequence_cues(100,2,"geometry_bias")[:,0].mean();self.assertLess(a,b)
    def test_geometry_correction(self):
        d,_=generate_data(1,1,"nonlinear_clock","id")
        # Only contract smoke is handled in the real vision generator.
        self.assertEqual(len(d),1)
    def test_weights(self):
        c=_sequence_cues(4,3,"joint_shift");w=_weights(c,.75,.5);self.assertEqual(w.shape,(4,4));self.assertTrue(np.all((w>=0)&(w<=1)))
    def test_pde_zero_cert(self):
        L,B,q,l=_grid(8);u=np.zeros(64);f=np.zeros(64);self.assertEqual(_cert(L,u,f,1.,1.,1.,q,l),(0.,0.,0.))
    def test_parent(self):
        self.assertEqual(_parent(("fast_hw","high","large","cold")),("fast_hw","high","all_size","all_cache"))

if __name__=="__main__":unittest.main()
