import unittest
import numpy as np
from pht_abc_pinn_v6.boundary import CalibratedRegretModel,conformal_upper
from pht_abc_pinn_v6.pht import _clock_clear_mask
from pht_abc_pinn_v6.vision import _select_by_scene
from pht_abc_pinn_v6.operational import _route

class V6Contracts(unittest.TestCase):
    def test_regret_upper_finite(self):
        x=np.arange(20.)[:,None];d=.1*x[:,0]-1
        m=CalibratedRegretModel.fit(x[:10],d[:10],x[10:15],d[10:15],alpha=.2)
        self.assertTrue(np.all(np.isfinite(m.upper(x[15:]))))
    def test_clock_clear_mask_shape(self):
        f=np.zeros((4,5));f[0,0]=1;f[1,1]=1
        m=_clock_clear_mask(f,np.zeros(4),(.5,.5,1.,1.))
        self.assertEqual(m.shape,(4,))
    def test_scene_selection_repeats(self):
        a=np.zeros((6,4));b=np.ones((6,4));out=_select_by_scene(a,b,[True,False])
        self.assertTrue(np.all(out[:3]==1));self.assertTrue(np.all(out[3:]==0))
    def test_operational_red_rejected(self):
        cal={"fast":np.array([10.,11.]),"slow":np.array([20.,21.])}
        self.assertIsNone(_route(cal,1.,"hierarchical_expected"))
    def test_conformal_upper(self):
        self.assertGreaterEqual(conformal_upper([1,2,3,4],.2),4)

if __name__=="__main__":unittest.main()
