import unittest
import numpy as np
from pht_abc_pinn_v5.pht import SoftmaxRouter
from pht_abc_pinn_v5.vision import SceneBiasModel
from pht_abc_pinn_v5.pde import _multi_radius
from pht_abc_pinn_v5.operational import _upper_quantile

class V5Contracts(unittest.TestCase):
    def test_router_weights_sum_to_one(self):
        x=np.array([[0.],[1.],[2.]]);p=np.column_stack((x[:,0],2*x[:,0],3*x[:,0]));y=p[:,1]
        r=SoftmaxRouter(1,3);r.fit(x,p,y,np.array([0,0,0]));w=r.weights(x)
        np.testing.assert_allclose(w.sum(axis=1),1.)
        self.assertTrue(np.all(w>=0))
    def test_bias_model_scores_reference_finite(self):
        class O:pass
        class D:pass
        d=D();d.observations=O();d.observations.features=np.zeros((6,19));m=SceneBiasModel.fit(d,d)
        s=m.score(d);self.assertEqual(s.shape,(2,));self.assertTrue(np.all(np.isfinite(s)))
    def test_latency_quantile_is_upper(self):
        x=[1,2,3,4,5,6,7,8,9,10]
        self.assertGreaterEqual(_upper_quantile(x,.2),8)

if __name__=="__main__":unittest.main()
