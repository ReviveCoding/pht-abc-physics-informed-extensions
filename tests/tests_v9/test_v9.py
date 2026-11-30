import unittest
import numpy as np
from pht_abc_pinn_v9.common import SEED_POOLS,upper_order
from pht_abc_pinn_v9.pde import _linear_solve
from pht_abc_pinn_v8.pde import _grid
from pht_abc_pinn_v9.operational import _ucb

class V9Contracts(unittest.TestCase):
    def test_seed_pools_disjoint(self):
        vals=[set(v) for v in SEED_POOLS.values()]
        for i in range(len(vals)):
            for j in range(i+1,len(vals)):self.assertFalse(vals[i]&vals[j])
    def test_upper_order(self):
        self.assertEqual(upper_order(np.arange(10),.2),8.)
    def test_pcg_zero(self):
        L,_,_,_=_grid(8);x,it,fb,reason,secs=_linear_solve(L,np.zeros(64));self.assertFalse(fb);self.assertTrue(np.allclose(x,0))
    def test_ucb(self):
        self.assertGreater(_ucb(0,39),0);self.assertLess(_ucb(0,200),_ucb(0,39))

if __name__=='__main__':unittest.main()
