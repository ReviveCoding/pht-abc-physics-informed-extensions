import unittest
import numpy as np
from pht_abc_pinn_v7.common import observable_group,GroupErrorModel,PairwiseMarginModel,gap_record
from pht_abc_pinn_v7.pht import CompactResidualClock
from pht_abc_pinn_v7.vision import CueBiasModel,_edge_weights
from pht_abc_pinn_v7.pde import _grid,_cert

class V7Contracts(unittest.TestCase):
    def test_group(self):
        x=np.zeros((5,5));x[1,2]=.03;x[2,0]=.1;x[3,0]=.1;x[3,2]=.03;x[4,1]=.2
        self.assertEqual(observable_group(x).tolist(),["id","noisy","heldout_load","heldout_noisy","future_load_shift"])
    def test_compact_tail(self):
        c=CompactResidualClock(.7,-.5,.5,np.ones(5)*.2)
        self.assertAlmostEqual(float(c(np.array([1.]))[0]),float(np.exp(.7)),places=10)
    def test_error_model(self):
        x=np.arange(100.)[:,None];e=.1+.01*x[:,0]
        m=GroupErrorModel.fit(x[:50],e[:50],np.array(["id"]*50),x[50:80],e[50:80],np.array(["id"]*30),alpha=.2)
        self.assertTrue(np.all(np.isfinite(m.upper(x[80:],np.array(["id"]*20)))))
    def test_margin(self):
        x=np.arange(100.)[:,None];b=np.zeros(100);c=np.ones(100);y=np.r_[np.zeros(50),np.ones(50)]
        m=PairwiseMarginModel.fit(x[:40],b[:40],c[:40],y[:40],np.array(["id"]*40),x[40:80],b[40:80],c[40:80],y[40:80],np.array(["id"]*40),alpha=.2)
        self.assertEqual(m.lower(x[80:],b[80:],c[80:],np.array(["id"]*20)).shape,(20,))
    def test_cue(self):
        x=np.r_[np.zeros((20,3)),np.ones((20,3))];y=np.r_[np.zeros(20),np.ones(20)];m,_=CueBiasModel.fit(x,y)
        self.assertLess(m.score(np.zeros((1,3)))[0],m.score(np.ones((1,3)))[0])
    def test_edge_weight(self):
        c=np.ones((2,8))*.1;s=np.array([.1,.9]);w=_edge_weights(c,s,.75,.1,.5)
        self.assertEqual(w.shape,(2,4));self.assertTrue(np.all((w>=0)&(w<=1)))
    def test_pde_certificate(self):
        A,B,q,l=_grid(8);u=np.zeros(64);f=np.zeros(64);eb,qb,r=_cert(A,u,f,1.,1.,q,l)
        self.assertEqual((eb,qb,r),(0.,0.,0.))
    def test_gap(self):
        g=gap_record([2,2],[1,1],[0,0]);self.assertAlmostEqual(g["gap_recovered"],.5)

if __name__=="__main__":unittest.main()
