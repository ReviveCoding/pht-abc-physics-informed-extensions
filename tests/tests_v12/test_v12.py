import unittest, numpy as np
from pht_abc_pinn_v12.pht import _quality_pack,_hard_multi_axis_choices
from pht_abc_pinn_v12.uq import _run
from pht_abc_pinn_v12.vision import _hier_quantile

class V12Tests(unittest.TestCase):
    def test_quality_modes(self):
        q=_quality_pack(1,5,'missing_noisy',1);self.assertEqual(q.n,5);self.assertGreater(q.missing_rate.mean(),0)
        s=_quality_pack(2,5,'short',2);self.assertLess(s.prefix_fraction.mean(),1);self.assertTrue(np.all(np.isfinite(s.pack.sensor)))
    def test_hard_gate_shields_load_ood(self):
        q=_quality_pack(3,4,'id',3);X=np.zeros((4,20),float);X[0,9]=1;X[1,10]=1;q.missing_rate[2]=.2;q.prefix_fraction[3]=.5
        ch=_hard_multi_axis_choices(X,q,.1,{"id":0,"noisy":1,"missing":2,"missing_noisy":2,"short":1,"short_noisy":1})
        self.assertEqual(int(ch[0]),0);self.assertEqual(int(ch[1]),0);self.assertEqual(int(ch[2]),2);self.assertEqual(int(ch[3]),1)
    def test_uq_action(self):
        r=_run('myopic_voi',123,10);self.assertIn(r['success'],(0,1));self.assertLessEqual(r['cost'],10)
    def test_hier_quantile(self):
        sc=np.arange(1,11,dtype=float);f=np.array(['a']*5+['b']*5);p=np.array(['p']*10);d=np.array(['d']*10);q,g=_hier_quantile(sc,f,p,d,.1,min_group=2);self.assertIn('a',q);self.assertGreaterEqual(g,1)
if __name__=='__main__':unittest.main()
